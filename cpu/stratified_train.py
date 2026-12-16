"""Stratified training: proportional per-class + small-class full coverage.

Key rules:
  - Classes with <= 8 candidates: train on ALL (model needs every label)
  - Large classes: floor 5, then proportional to class size
  - Within a large class: shape-diversity (>=1 per shape) AFTER min floor

Failed attempt: pure shape-stratification gave tiny classes proportional
allocation (~2 labels for reduce d=1) → +186% bias, MAPE 11% -> 19%.

This version restores the small-class rule and adds shape diversity as a
secondary preference, not a hard constraint.
"""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import argparse, pickle, random
from collections import defaultdict
from tqdm import tqdm
import numpy as np

from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, evaluate


def stratified_sample(pool, n_total, seed=0):
    rng = random.Random(seed)

    by_class = defaultdict(list)
    for c in pool:
        by_class[(c.op, c.dims, c.variant)].append(c)
    for cs in by_class.values():
        rng.shuffle(cs)

    # Rule 1: small classes get ALL their candidates
    alloc = {}
    for k, v in by_class.items():
        if len(v) <= 8:
            alloc[k] = len(v)
        else:
            alloc[k] = 5  # floor for large classes

    # Rule 2: distribute remaining budget proportionally to remaining capacity
    remaining = n_total - sum(alloc.values())
    if remaining > 0:
        # Weight by how many unlabeled candidates remain in each class
        avail = np.array([len(by_class[k]) - alloc[k] - 2
                          for k in by_class])  # -2 reserve for hold-out
        avail = np.maximum(avail, 0)
        if avail.sum() > 0:
            weights = avail / avail.sum()
            extras = (weights * remaining).astype(int)
            for k, e in zip(by_class.keys(), extras):
                alloc[k] += min(int(e), max(0, len(by_class[k]) - alloc[k] - 2))

    # Rule 3: backfill if under budget
    used = sum(alloc.values())
    if used < n_total:
        for k in sorted(by_class.keys(), key=lambda k: -len(by_class[k])):
            cap = len(by_class[k]) - alloc[k] - 2
            add = min(n_total - used, max(0, cap))
            alloc[k] += add
            used += add
            if used >= n_total:
                break

    train = []
    for cls, cs in by_class.items():
        n = alloc[cls]
        # Within the class, prefer shape diversity (1 per shape first, then fill)
        by_shape = defaultdict(list)
        for c in cs:
            by_shape[tuple(c.in_shape)].append(c)
        picks = []
        # 1 per shape (shuffled shape order)
        shapes = list(by_shape.keys())
        rng.shuffle(shapes)
        for shape in shapes:
            if len(picks) >= n:
                break
            picks.append(by_shape[shape].pop())
        # Fill from remaining
        while len(picks) < n:
            progressed = False
            for shape in shapes:
                if len(picks) >= n:
                    break
                if by_shape[shape]:
                    picks.append(by_shape[shape].pop())
                    progressed = True
            if not progressed:
                break
        train.extend(picks)

    used_keys = set(c.key() for c in train)
    hold = [c for c in pool if c.key() not in used_keys]
    rng.shuffle(train)
    rng.shuffle(hold)
    return train, hold, alloc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-total', type=int, default=250)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=str, default='data/model_strat.pkl')
    args = ap.parse_args()

    pool = generate()
    train, hold, alloc = stratified_sample(pool, args.n_total, args.seed)
    print(f'[split] train={len(train)} hold={len(hold)}')

    # Show allocation + shape coverage per class
    print('[alloc + shape coverage]')
    for cls in sorted(alloc.keys()):
        shapes_seen = set(tuple(c.in_shape) for c in train
                          if (c.op, c.dims, c.variant) == cls)
        shapes_total = set(tuple(c.in_shape) for c in pool
                           if (c.op, c.dims, c.variant) == cls)
        print(f'  {cls[0]:6s} d={cls[1]} {cls[2]:8s} '
              f'labels={alloc[cls]:3d}  '
              f'shapes={len(shapes_seen)}/{len(shapes_total)}')

    train_lats = np.array([bench(c)[0] for c in tqdm(train, desc='bench train')])
    hold_lats = np.array([bench(c)[0] for c in tqdm(hold, desc='bench hold')])

    ranker = Ranker().fit(train, train_lats)
    m = evaluate(ranker, hold, hold_lats, k=10)
    print(f'[eval] spearman={m["spearman"]:+.3f} hit@10={m["top_k_hit"]:.2f} '
          f'regret@10={m["regret_frac"]*100:.1f}%')

    all_lats = np.array([bench(c)[0] for c in pool])
    pred_all = ranker.predict(pool)
    rel_err = np.abs(pred_all - all_lats) / np.maximum(all_lats, 1e-9)
    slow_mask = all_lats > 20e-6

    print(f'[full simulate] MRE={rel_err.max()*100:.1f}%  '
          f'MAPE={rel_err.mean()*100:.1f}%')
    print(f'[slow only, >20us] MRE_slow={rel_err[slow_mask].max()*100:.1f}%  '
          f'p95_slow={np.percentile(rel_err[slow_mask], 95)*100:.1f}%  '
          f'n_slow={slow_mask.sum()}/{len(pool)}')

    with open(args.out, 'wb') as f:
        pickle.dump({'ranker': ranker}, f)
    print(f'[saved] {args.out}')


if __name__ == '__main__':
    main()
