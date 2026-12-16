import _env  # noqa: F401  pins BLAS threads before numpy
import argparse, pickle, random
import numpy as np
from generate_candidates import generate
from benchmark import run as bench
from model import Ranker, regret_at_k, evaluate
from acquire_quantile import acquire_quantile


KS = (1, 5, 10, 20)


def _regret_row(ranker, test_set, test_lat, ks=KS):
    pred = ranker.predict(test_set)
    parts = []
    for k in ks:
        kk = min(k, len(test_lat))
        reg = regret_at_k(pred, test_lat, k=kk)
        denom = float(np.sort(test_lat)[:kk].sum()) + 1e-12
        parts.append(f'k={kk}:{reg*1e3:+.3f}ms/{reg/denom*100:4.1f}%')
    return '  '.join(parts)


def _acquire(ranker, remaining, n, mode='topk'):
    """Return indices of candidates to sample next."""
    pred = ranker.predict(remaining)
    if mode == 'topk':
        return sorted(range(len(remaining)), key=lambda i: pred[i])[:n]

    if mode == 'perclass':
        # Top-1 per (op, dims, variant) class, then global fill
        best = {}
        for i, c in enumerate(remaining):
            key = (c.op, c.dims, c.variant)
            if key not in best or pred[i] < pred[best[key]]:
                best[key] = i
        picks = sorted(best.values(), key=lambda i: pred[i])
        seen = set(picks)
        extra = sorted((i for i in range(len(remaining)) if i not in seen),
                       key=lambda i: pred[i])
        return (picks + extra)[:n]

    if mode == 'quantile':
        return acquire_quantile(ranker, remaining, n, n_q=3)

    if mode == 'hybrid':
        half = max(1, n // 2)
        topk = sorted(range(len(remaining)), key=lambda i: pred[i])[:half]
        seen = set(topk)
        perclass = _acquire(ranker, remaining, n, mode='perclass')
        perclass = [i for i in perclass if i not in seen]
        picks = topk + perclass
        if len(picks) < n:
            # backfill from global top-K so we use the full budget
            seen = set(picks)
            extra = sorted((i for i in range(len(remaining)) if i not in seen),
                           key=lambda i: pred[i])
            picks += extra[: n - len(picks)]
        return picks[:n]

    raise ValueError(mode)



def _regret_culprit(ranker, test_set, test_lat, k=20):
    """Return the test candidate contributing most to regret@k."""
    pred = ranker.predict(test_set)
    topk = np.argsort(pred)[:k]
    diffs = [(test_lat[i] - pred[i], i) for i in topk]
    diffs.sort(reverse=True)
    return diffs[0][1] if diffs else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', type=int, default=40)
    ap.add_argument('--per-round', type=int, default=30)
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--test', type=int, default=100)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--acquire', choices=('topk', 'perclass', 'hybrid', 'quantile'),
                    default='topk')
    ap.add_argument('--out', type=str, default='data/model_active.pkl')
    args = ap.parse_args()

    pool = generate()
    random.Random(args.seed).shuffle(pool)

    # Stratified by (op, dims, variant) so every class that can be split
    # appears in BOTH test_set and train_pool. Classes too small to split
    # (len < 3) go entirely to train_pool -- they need active sampling more
    # than they need to appear in the test set.
    from collections import defaultdict
    by_class = defaultdict(list)
    for c in pool:
        by_class[(c.op, c.dims, c.variant)].append(c)

    n_classes = max(1, len(by_class))
    test_per_class = max(1, args.test // n_classes)
    test_set, train_pool = [], []
    for cls, cs in by_class.items():
        if len(cs) < 3:
            train_pool.extend(cs)
            continue
        n_test = max(1, min(test_per_class, len(cs) - 2))
        test_set.extend(cs[:n_test])
        train_pool.extend(cs[n_test:])

    random.Random(args.seed).shuffle(test_set)
    random.Random(args.seed + 1).shuffle(train_pool)
    test_set = test_set[: args.test]

    test_lat = np.array([bench(c)[0] for c in test_set])

    cands = train_pool[: args.init]
    lats = [bench(c)[0] for c in cands]
    remaining = train_pool[args.init:]

    ranker = Ranker().fit(cands, lats)
    m = evaluate(ranker, test_set, test_lat, k=10)
    print(f'[round 0] n={len(cands):4d}  spearman={m["spearman"]:+.3f}  '
          f'hit@10={m["top_k_hit"]:.2f}')
    print(f'          regret  {_regret_row(ranker, test_set, test_lat)}')

    for r in range(1, args.rounds + 1):
        take = _acquire(ranker, remaining, args.per_round, mode=args.acquire)
        new_c = [remaining[i] for i in take]
        new_l = [bench(c)[0] for c in new_c]
        cands += new_c
        lats += new_l
        taken = set(take)
        remaining = [c for i, c in enumerate(remaining) if i not in taken]

        ranker = Ranker().fit(cands, lats)
        m = evaluate(ranker, test_set, test_lat, k=10)
        print(f'[round {r}] n={len(cands):4d}  spearman={m["spearman"]:+.3f}  '
              f'hit@10={m["top_k_hit"]:.2f}')
        print(f'          regret  {_regret_row(ranker, test_set, test_lat)}')

    with open(args.out, 'wb') as f:
        pickle.dump({'ranker': ranker}, f)
    print(f'[saved] {args.out}')
    print(f'[done] benchmarked {len(cands)} / {len(pool)} candidates '
          f'({100*len(cands)/len(pool):.1f}%)')


if __name__ == '__main__':
    main()
