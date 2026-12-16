"""End-to-end production loop: candidates -> features -> labels -> ranker -> dispatch.

Stratified init + per-workload EI acquisition. On NumPy+tiled-C, configs
differ mainly by `unroll` (5.8x spread); tile is nearly free. So the
search space has real signal, and active sampling can find it.

Run:
  python prod_loop.py --workloads 50 --budget 200 --workers 4 --rounds 4
"""
import _env  # noqa: F401
import argparse, json, pickle, random
from pathlib import Path
from collections import defaultdict

import numpy as np

from generate_candidates import generate
from prod_candidates import generate_space
from prod_features import extract as prod_extract, featurize as prod_featurize, \
    calibrate_machine, FEATURE_NAMES
from prod_model import TwoTierRanker
from prod_acquire import expected_improvement
from prod_orchestrator import Orchestrator
from prod_dispatch import build_dispatch_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workloads', type=int, default=5)
    ap.add_argument('--budget', type=int, default=100)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--out', type=str, default='data/prod_model.pkl')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    print('[calibrate] measuring machine...')
    machine = calibrate_machine()
    print(f'  gflops={machine["measured_gflops"]:.1f}  '
          f'gbps={machine["measured_gbps"]:.1f}')

    # --- workloads: distinct 2D conv shapes ---
    all_cands = generate()
    convs = [c for c in all_cands if c.op == 'conv' and c.dims == 2]
    workloads = convs[: args.workloads]

    print('[space] generating configs per workload...')
    space = []
    per_wl = max(40, args.budget)
    for w in workloads:
        space.extend(generate_space(w, budget=per_wl))
    print(f'  total candidates: {len(space)}')

    # --- features ---
    print('[features] extracting...')
    X = prod_featurize(space, machine=machine)
    print(f'  shape: {X.shape}, names: {len(FEATURE_NAMES)}')

    # --- index candidates by workload ---
    by_wl = defaultdict(list)
    for i, (c, ax) in enumerate(space):
        by_wl[c.key()].append(i)
    wl_key_to_id = {k: j for j, k in enumerate(by_wl.keys())}
    wl_id = [0] * len(space)
    for k, idxs in by_wl.items():
        for i in idxs:
            wl_id[i] = wl_key_to_id[k]
    n_wl = len(by_wl)
    print(f'  {n_wl} workloads indexed')

    # --- stratified init: every workload gets at least 1 label ---
    n_init = min(len(space), max(15, args.budget // 2))
    rng = random.Random(args.seed)
    init_idx = []
    for k, idxs in by_wl.items():
        pool = list(idxs)
        rng.shuffle(pool)
        init_idx.append(pool[0])  # at least 1 per workload
    seen = set(init_idx)
    rest = [i for i in range(len(space)) if i not in seen]
    rng.shuffle(rest)
    init_idx.extend(rest[: max(0, n_init - len(init_idx))])
    init_idx = init_idx[:n_init]

    n_per_round = max(1, (args.budget - n_init) // max(1, args.rounds))

    # --- label init ---
    orch = Orchestrator(workers=args.workers)
    y = np.full(len(space), np.nan)
    for i in init_idx:
        c, ax = space[i]
        r = orch.label([(c, ax)])[0]
        if r.get('accepted') and r.get('latency_ns', 0) > 0:
            y[i] = float(r['latency_ns'])
    labeled_idx = list(init_idx)
    labeled_set = set(labeled_idx)
    valid = [i for i in labeled_idx if np.isfinite(y[i])]
    print(f'[init] labeled {len(labeled_idx)} ({len(valid)} accepted, {n_wl} workloads)')
    ranker = TwoTierRanker().fit(X[valid], y[valid])

    # --- active loop: per-workload EI ---
    for rnd in range(1, args.rounds + 1):
        unlabeled = [i for i in range(len(space)) if i not in labeled_set]
        if not unlabeled:
            break

        # per-workload current best
        best_per_wl = {}
        for i in labeled_idx:
            if not np.isfinite(y[i]):
                continue
            wl = wl_id[i]
            best_per_wl[wl] = min(best_per_wl.get(wl, float('inf')), y[i])

        # group unlabeled by workload
        unlabeled_by_wl = defaultdict(list)
        for i in unlabeled:
            unlabeled_by_wl[wl_id[i]].append(i)

        # score each workload's unlabeled configs by its own EI
        scored = []  # (score, global_idx)
        for wl, idxs in unlabeled_by_wl.items():
            if wl in best_per_wl:
                order = expected_improvement(
                    ranker, X[idxs], n=len(idxs),
                    best_so_far=best_per_wl[wl])
                # expected_improvement returns descending EI, so later = better
                for rank, local_j in enumerate(order):
                    scored.append((float(rank), idxs[local_j]))
            else:
                # never labeled this workload -> take predicted fastest
                preds_wl = ranker.predict(X[idxs])
                for local_j in np.argsort(preds_wl)[:3]:
                    scored.append((float(-preds_wl[local_j]), idxs[local_j]))

        scored.sort(key=lambda t: t[0], reverse=True)
        picks = [g for _, g in scored[: n_per_round]]

        for i in picks:
            c, ax = space[i]
            r = orch.label([(c, ax)])[0]
            if r.get('accepted') and r.get('latency_ns', 0) > 0:
                y[i] = float(r['latency_ns'])
        labeled_idx.extend(picks)
        labeled_set.update(picks)
        valid = [i for i in labeled_idx if np.isfinite(y[i])]
        ranker = TwoTierRanker().fit(X[valid], y[valid])
        print(f'[round {rnd}] labels={len(labeled_idx)} ({len(valid)} accepted)  '
              f'best_so_far={y[valid].min()/1000:.2f}us')

    orch.close()
    print(f'[orchestrator] {orch.stats()}')

    # --- dispatch table ---
    print('[dispatch] building table...')
    wkey_to_idx = defaultdict(list)
    for i, (c, ax) in enumerate(space):
        wkey_to_idx[c.key()].append(i)

    def tune(w):
        idxs = wkey_to_idx.get(w.key(), [])
        if not idxs:
            return []
        preds = ranker.predict(X[idxs])
        order = np.argsort(preds)
        out = []
        for j in order[:5]:
            c, ax = space[idxs[j]]
            out.append({
                'variant': c.variant, 'dims': c.dims,
                'in_shape': list(c.in_shape),
                'channels_in': c.channels_in,
                'channels_out': c.channels_out, 'kernel': c.kernel,
                'axes': None if ax is None else {
                    'tile_h': ax.tile_h, 'tile_w': ax.tile_w,
                    'vector': ax.vector, 'unroll': ax.unroll,
                    'threads': ax.threads,
                },
                'predicted_latency_ns': float(preds[j]),
            })
        return out

    build_dispatch_table(workloads, tune, out_path='data/dispatch.json')

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'wb') as f:
        pickle.dump({'ranker': ranker, 'machine': machine,
                     'feature_names': FEATURE_NAMES}, f)
    print(f'[saved] {args.out}, data/dispatch.json')


if __name__ == '__main__':
    main()
