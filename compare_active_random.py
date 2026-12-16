"""Active vs random at the same label budget, with proper budget enforcement."""
import _env  # noqa: F401
import argparse, random
import numpy as np
from collections import defaultdict

from generate_candidates import generate
from prod_candidates import generate_space
from prod_features import featurize, calibrate_machine
from prod_runner import Runner
from prod_model import TwoTierRanker
from prod_acquire import expected_improvement
from prod_acquire_balanced import balanced_ei
from prod_acquire import thompson_sampling
from model import regret_at_k


def pick_init(by_wl, n, args_init, rng):
    """Init: 1 per workload up to n, then random top-up. Never exceeds n."""
    picks = []
    wl_keys = list(by_wl.keys())
    rng.shuffle(wl_keys)
    for k in wl_keys:
        if len(picks) >= args_init:
            break
        picks.append(rng.choice(by_wl[k]))
    if len(picks) < args_init:
        seen = set(picks)
        rest = [i for k in by_wl for i in by_wl[k] if i not in seen]
        rng.shuffle(rest)
        picks.extend(rest[: args_init - len(picks)])
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workloads', type=int, default=50)
    ap.add_argument('--budget', type=int, default=60)
    ap.add_argument('--init', type=int, default=15)
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--acquisition', choices=('ei', 'balanced_ei', 'thompson', 'eps_greedy'),
                    default='ei')
    ap.add_argument('--epsilon', type=float, default=0.3)
    ap.add_argument('--large', action='store_true',
                    help='use large workloads where L1 blocking matters')
    args = ap.parse_args()

    machine = calibrate_machine()
    print(f'[calibrate] gflops={machine["measured_gflops"]:.1f} '
          f'gbps={machine["measured_gbps"]:.1f}')

    if args.large:
        from schema import Candidate
        shapes = [(64, 64), (96, 96)]
        cin_o = [(8, 16), (8, 32), (16, 32)]
        convs = []
        for shp in shapes:
            for (ci, co) in cin_o:
                convs.append(Candidate(
                    op='conv', dims=2, variant='direct',
                    in_shape=shp, channels_in=ci, channels_out=co, kernel=3))
        convs = convs[: args.workloads]
        print(f'[workloads] using {len(convs)} LARGE workloads')
    else:
        convs = [c for c in generate() if c.op == 'conv' and c.dims == 2][: args.workloads]
    space = []
    for w in convs:
        space.extend(generate_space(w, budget=200))
    X = featurize(space, machine=machine)
    n = len(space)
    print(f'[space] {n} candidates from {len(convs)} workloads')

    # Ground truth
    print('[gt] labeling all candidates...')
    r = Runner(pin_cpu=0, min_reps=5 if args.large else 15,
               max_reps=15 if args.large else 25)
    y = np.array([r.measure(c, ax).latency_ns for c, ax in space], dtype=float)
    global_min = y.min()
    print(f'[gt] true best={global_min/1000:.2f}us  worst={y.max()/1000:.2f}us  '
          f'spread={y.max()/global_min:.1f}x')

    by_wl = defaultdict(list)
    wl_keys_in_order = []
    for i, (c, ax) in enumerate(space):
        if c.key() not in by_wl:
            wl_keys_in_order.append(c.key())
        by_wl[c.key()].append(i)
    wl_id = [0] * n
    for wl_idv, wl in enumerate(wl_keys_in_order):
        for i in by_wl[wl]:
            wl_id[i] = wl_idv

    init_idx = pick_init(by_wl, n, args.init, random.Random(args.seed))
    print(f'[init] {len(init_idx)} candidates')
    init_set = set(init_idx)
    assert len(init_set) == args.init

    budget = min(args.budget, n)
    if budget <= args.init:
        print(f'[warn] space too small for active loop; budget={budget} <= init={args.init}')
    per_round = max(1, (budget - args.init) // args.rounds)
    print(f'[budget] init={args.init}  per_round={per_round}  '
          f'total={args.init + per_round*args.rounds}  / {n}')

    # --- ACTIVE ---
    active_idx = list(init_idx)
    active_best = [y[active_idx].min()]
    ranker_a = TwoTierRanker().fit(X[active_idx], y[active_idx])

    for rnd in range(1, args.rounds + 1):
        remaining_budget = budget - len(active_idx)
        if remaining_budget <= 0:
            break
        unl = [i for i in range(n) if i not in set(active_idx)]
        if not unl:
            break
        take = min(per_round, remaining_budget, len(unl))

        # Per-workload EI
        best_per_wl = {}
        for i in active_idx:
            wl = wl_id[i]
            best_per_wl[wl] = min(best_per_wl.get(wl, float('inf')), y[i])
        unl_by_wl = defaultdict(list)
        for i in unl:
            unl_by_wl[wl_id[i]].append(i)

        if args.acquisition == 'eps_greedy':
            n_explore = max(1, int(take * args.epsilon))
            n_exploit = take - n_explore
            # Exploit: EI from top workloads
            exploit_picks = []
            if n_exploit > 0:
                scored = []
                for wl, idxs in unl_by_wl.items():
                    ei_order = expected_improvement(ranker_a, X[idxs], n=len(idxs),
                                                    best_so_far=best_per_wl.get(wl, y.max()*10))
                    for rank, j in enumerate(ei_order):
                        scored.append((float(rank), idxs[j]))
                scored.sort(reverse=True)
                exploit_picks = [g for _, g in scored[:n_exploit]]
            # Explore: random picks
            rng_e = random.Random(args.seed * 1000 + rnd)
            remaining_after_exploit = [i for i in unl if i not in set(exploit_picks)]
            explore_picks = rng_e.sample(remaining_after_exploit,
                                          min(n_explore, len(remaining_after_exploit)))
            picks = exploit_picks + explore_picks
        elif args.acquisition == 'balanced_ei':
            wl_list = [wl_id[i] for i in unl]
            picks_local = balanced_ei(ranker_a, X[unl], wl_list, take,
                                       best_per_wl, method='ei')
            picks = [unl[j] for j in picks_local]
        elif args.acquisition == 'thompson':
            scored = []
            for wl, idxs in unl_by_wl.items():
                th_order = thompson_sampling(ranker_a, X[idxs], n=len(idxs))
                for rank, j in enumerate(th_order):
                    scored.append((float(-rank), idxs[j]))
            scored.sort(reverse=True)
            picks = [g for _, g in scored[:take]]
        else:  # 'ei' (default, legacy)
            scored = []
            for wl, idxs in unl_by_wl.items():
                ei_order = expected_improvement(ranker_a, X[idxs], n=len(idxs),
                                                best_so_far=best_per_wl.get(wl, y.max()*10))
                for rank, j in enumerate(ei_order):
                    scored.append((float(rank), idxs[j]))
            scored.sort(reverse=True)
            picks = [g for _, g in scored[:take]]

        active_idx += picks
        ranker_a = TwoTierRanker().fit(X[active_idx], y[active_idx])
        active_best.append(y[active_idx].min())

    # --- RANDOM ---
    rng2 = random.Random(args.seed)
    random_idx = list(init_idx)
    random_best = [y[random_idx].min()]
    for rnd in range(1, args.rounds + 1):
        remaining_budget = budget - len(random_idx)
        if remaining_budget <= 0:
            break
        take = min(per_round, remaining_budget, len(unl))
        seen = set(random_idx)
        rest = [i for i in range(n) if i not in seen]
        take = min(take, len(rest))
        if take <= 0: break
        picks = rng2.sample(rest, take)
        random_idx += picks
        random_best.append(y[random_idx].min())

    # --- report ---
    print('\n=== Best-so-far (us), budget <= ' + str(args.budget) + ' ===')
    hdr = f'{"rnd":>4}  {"n":>4}  {"active":>10}  {"random":>10}  {"ratio":>8}'
    print(hdr)
    for rnd in range(len(active_best)):
        n_a = len(init_idx) + rnd * per_round
        n_r = len(init_idx) + rnd * per_round
        ratio = active_best[rnd] / random_best[rnd]
        mark = '  active' if ratio < 0.98 else ('  random' if ratio > 1.02 else '')
        print(f'{rnd:>4}  {n_a:>4}  {active_best[rnd]/1000:>10.2f}  '
              f'{random_best[rnd]/1000:>10.2f}  {ratio:>7.2f}x{mark}')

    ranker_r = TwoTierRanker().fit(X[random_idx], y[random_idx])

    print('\n=== Regret@K on full space ===')
    print(f'{"k":>3}  {"active":>10}  {"random":>10}')
    pred_a = ranker_a.predict(X)
    pred_r = ranker_r.predict(X)
    for k in (1, 5, 10, 20):
        denom = np.sort(y)[:k].sum()
        ra = regret_at_k(pred_a, y, k=k) / denom * 100
        rr = regret_at_k(pred_r, y, k=k) / denom * 100
        print(f'{k:>3}  {ra:>9.1f}%  {rr:>9.1f}%')

    print(f'\n[final] active labels={len(active_idx)}  random labels={len(random_idx)}')


if __name__ == '__main__':
    main()
