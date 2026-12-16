"""Diagnose why active underperforms random. Tests three hypotheses:
  H1: init doesn't cover all workloads  -> cold-start problem
  H2: model is miscalibrated            -> EI picks wrong workload
  H3: acquisition has no exploration    -> pure exploitation, misses true best
"""
import _env  # noqa: F401
import argparse, random
import numpy as np
from collections import defaultdict

from schema import Candidate
from prod_candidates import generate_space
from prod_features import featurize, calibrate_machine
from prod_runner import Runner
from prod_model import TwoTierRanker
from prod_acquire import expected_improvement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workloads', type=int, default=6)
    ap.add_argument('--budget', type=int, default=60)
    ap.add_argument('--init', type=int, default=15)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    machine = calibrate_machine()
    convs = []
    for shp in [(64, 64), (96, 96)]:
        for (ci, co) in [(8, 16), (8, 32), (16, 32)]:
            convs.append(Candidate(op='conv', dims=2, variant='direct',
                                   in_shape=shp, channels_in=ci, channels_out=co, kernel=3))
    convs = convs[: args.workloads]

    space = []
    for w in convs:
        space.extend(generate_space(w, budget=200))
    X = featurize(space, machine=machine)
    n = len(space)
    print(f'[space] {n} candidates from {len(convs)} workloads\n')

    print('[gt] labeling all...')
    r = Runner(pin_cpu=0, min_reps=5, max_reps=15)
    y = np.array([r.measure(c, ax).latency_ns for c, ax in space], dtype=float)
    true_best_idx = int(np.argmin(y))
    true_best_wl = space[true_best_idx][0].key()
    print(f'[gt] true best={y[true_best_idx]/1000:.2f}us '
          f'(workload {list(dict.fromkeys(c.key() for c,_ in space)).index(true_best_wl)})\n')

    by_wl = defaultdict(list)
    for i, (c, ax) in enumerate(space):
        by_wl[c.key()].append(i)
    wl_keys = list(by_wl.keys())
    wl_id = [wl_keys.index(space[i][0].key()) for i in range(n)]

    # --- H1: does init cover all workloads? ---
    rng = random.Random(args.seed)
    init_idx = []
    for wl in by_wl:
        if len(init_idx) < args.init:
            init_idx.append(rng.choice(by_wl[wl]))
    if len(init_idx) < args.init:
        seen = set(init_idx)
        rest = [i for i in range(n) if i not in seen]
        rng.shuffle(rest)
        init_idx += rest[: args.init - len(init_idx)]

    init_wls = sorted(set(wl_id[i] for i in init_idx))
    init_counts = {wl: sum(1 for i in init_idx if wl_id[i] == wl) for wl in range(len(wl_keys))}
    print('=== H1: init coverage ===')
    print(f'  workloads with >=1 init label: {len(init_wls)}/{len(wl_keys)}')
    print(f'  labels per workload: {init_counts}')
    h1_ok = len(init_wls) == len(wl_keys)
    print(f'  verdict: {"OK" if h1_ok else "COLD START"}\n')

    # --- H2: is the model calibrated on true-best? ---
    ranker = TwoTierRanker().fit(X[init_idx], y[init_idx])
    pred_all = ranker.predict(X)
    pred_rank_of_true_best = int(np.where(np.argsort(pred_all) == true_best_idx)[0][0])
    print('=== H2: model calibration ===')
    print(f'  true best at predicted rank: {pred_rank_of_true_best} / {n} '
          f'(perfect=0, random≈{n//2})')
    print(f'  predicted latency for true best: {pred_all[true_best_idx]/1000:.2f}us '
          f'(true: {y[true_best_idx]/1000:.2f}us)')
    # rank of each workload's predicted best
    pred_best_per_wl = {}
    for wl, idxs in by_wl.items():
        pred_best_per_wl[wl] = min(pred_all[i] for i in idxs)
    print(f'  predicted-best per workload (us): '
          f'{[f"{v/1000:.1f}" for v in pred_best_per_wl.values()]}')
    print(f'  true-best per workload (us):       '
          f'{[f"{min(y[i] for i in idxs)/1000:.1f}" for idxs in by_wl.values()]}')
    h2_ok = pred_rank_of_true_best < 50
    print(f'  verdict: {"OK" if h2_ok else "MISCALIBRATED"}\n')

    # --- H3: what does EI actually pick each round? ---
    print('=== H3: acquisition exploration ===')
    active_idx = list(init_idx)
    labeled_set = set(active_idx)
    per_round = max(1, (args.budget - args.init) // 4)
    for rnd in range(1, 5):
        unl = [i for i in range(n) if i not in labeled_set]
        if not unl:
            break
        take = min(per_round, len(unl))

        # per-workload best (same as compare_active_random)
        best_per_wl = {}
        for i in active_idx:
            wl = wl_id[i]
            best_per_wl[wl] = min(best_per_wl.get(wl, float('inf')), y[i])

        unl_by_wl = defaultdict(list)
        for i in unl:
            unl_by_wl[wl_id[i]].append(i)

        scored = []
        for wl, idxs in unl_by_wl.items():
            ei_order = expected_improvement(ranker, X[idxs], n=len(idxs),
                                            best_so_far=best_per_wl.get(wl, y.max() * 10))
            for rank, j in enumerate(ei_order):
                scored.append((float(rank), idxs[j]))
        scored.sort(reverse=True)
        picks = [g for _, g in scored[:take]]

        pick_wls = [wl_id[i] for i in picks]
        from collections import Counter
        wl_dist = dict(Counter(pick_wls))
        print(f'  round {rnd}: picked from workloads {sorted(wl_dist.items())}, '
              f'true best in picks: {true_best_idx in picks}')
        active_idx += picks
        labeled_set.update(picks)
        ranker = TwoTierRanker().fit(X[active_idx], y[active_idx])

    # workload distribution if only one was ever picked
    wl_counter = Counter(wl_id[i] for i in active_idx)
    print(f'  total labels per workload: {dict(sorted(wl_counter.items()))}')
    max_share = max(wl_counter.values()) / len(active_idx)
    h3_ok = max_share < 0.5
    print(f'  verdict: {"OK" if h3_ok else "EXPLOITING ONE WORKLOAD"}\n')

    # --- summary ---
    print('=== Summary ===')
    print(f'  H1 (init coverage):  {"PASS" if h1_ok else "FAIL — init cold starts"}')
    print(f'  H2 (calibration):    {"PASS" if h2_ok else "FAIL — model ranks wrong"}')
    print(f'  H3 (exploration):    {"PASS" if h3_ok else "FAIL — EI exploits one workload"}')


if __name__ == '__main__':
    from collections import Counter
    main()
