import _env  # noqa: F401
"""Does active sampling beat random at this pool size?

The original handoff asserts, as one of the project's two headline negative
findings:

    "on a ~600-candidate space with ~49 features, active sampling (EI,
     Thompson, eps-greedy) ties or loses to random. The crossover is ~10^3
     configs; below that, uniform sampling wins on representativeness."

That claim was never tested here. This does test it, on the 400 real ARM64
labels, with the budget held identical between strategies.

Protocol
--------
  * 80 candidates are held out and never labelled; they are the fixed
    evaluation set.
  * The remaining 320 form the unlabelled pool.
  * Every strategy starts from the same 40 random labels, then adds 20 per
    round for 6 rounds (40 -> 160 labels).
  * Quality is measured on the held-out 80 at each budget: top-20 hit rate,
    top-20 regret, and p90 relative error.
  * Acquisition uses a 5-member bagged GBM ensemble for the uncertainty
    estimates that EI and Thompson need.

A strategy only wins if it produces a better model for the same number of
labels. Anything else is bookkeeping.
"""
import numpy as np
import pandas as pd

import features
import schema
from model import from_dataframe, regret_at_k

HOLD = 80
INIT = 40
ROUND = 20
ROUNDS = 6
K = 20
ENSEMBLE = 5
TREES = 200


def _gbm(seed):
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(
        n_estimators=TREES, max_depth=3, learning_rate=0.05,
        subsample=0.9, random_state=seed)


class Ensemble:
    def __init__(self, seed=0):
        self.members = [_gbm(seed * 100 + i) for i in range(ENSEMBLE)]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def mean_std(self, X):
        P = np.array([m.predict(X) for m in self.members])
        return P.mean(axis=0), P.std(axis=0)


def acquire(strategy, ens, X_pool, rng, eps=0.1):
    mean, std = ens.mean_std(X_pool)
    n = len(X_pool)
    if strategy == 'random':
        return rng.permutation(n)[:ROUND]
    if strategy == 'uncertainty':          # largest predictive std
        return np.argsort(-std)[:ROUND]
    if strategy == 'ei':                   # expected improvement vs current best
        best = mean.min()
        z = (best - mean) / np.maximum(std, 1e-9)
        from scipy.stats import norm
        ei = (best - mean) * norm.cdf(z) + std * norm.pdf(z)
        return np.argsort(-ei)[:ROUND]
    if strategy == 'thompson':
        sample = mean + std * rng.standard_normal(n)
        return np.argsort(sample)[:ROUND]
    if strategy == 'eps_greedy':
        if rng.random() < eps:
            return rng.permutation(n)[:ROUND]
        return np.argsort(mean)[:ROUND]
    if strategy == 'exploit':              # pure greed, for reference
        return np.argsort(mean)[:ROUND]
    raise ValueError(strategy)


def score(ens, X_te, lat_te):
    mean, _ = ens.mean_std(X_te)
    p = np.exp(mean)
    t = lat_te
    pi = np.argsort(p)[:K]
    ti = np.argsort(t)[:K]
    hit = len(set(pi) & set(ti)) / K
    reg = regret_at_k(p, t, K) / (np.sort(t)[:K].sum() + 1e-12)
    rel = np.abs(p - t) / t
    return hit * 100, reg * 100, float(np.percentile(rel, 90)) * 100


def run_strategy(strategy, cands, lat, X, seeds=5):
    """Returns arrays over budgets: hit, regret, p90 (mean across seeds)."""
    budgets = [INIT + ROUND * r for r in range(ROUNDS + 1)]
    acc = {b: [] for b in budgets}
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        idx = rng.permutation(len(cands))
        te, pool = idx[:HOLD], idx[HOLD:]
        labelled = list(pool[:INIT])
        for r in range(ROUNDS + 1):
            ens = Ensemble(seed=s).fit(X[labelled], np.log(lat[labelled]))
            acc[budgets[r]].append(score(ens, X[te], lat[te]))
            if r == ROUNDS:
                break
            remaining = [j for j in pool if j not in set(labelled)]
            Xr = X[remaining]
            pick = acquire(strategy, ens, Xr, rng)
            labelled += [remaining[i] for i in pick]
    return budgets, {b: np.mean(np.array(v), axis=0) for b, v in acc.items()}


def main():
    global ENSEMBLE, TREES
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--strategies', nargs='*',
                    default=['random', 'uncertainty', 'ei', 'thompson',
                             'eps_greedy'])
    ap.add_argument('--ensemble', type=int, default=ENSEMBLE)
    ap.add_argument('--trees', type=int, default=200)
    args = ap.parse_args()
    ENSEMBLE = args.ensemble
    TREES = args.trees
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    lat = np.asarray(lat, dtype=float)
    X = np.array([[features.extract(c)[k] for k in features.V2_NAMES]
                  for c in cands])

    strategies = args.strategies
    rows = []
    print(f'Pool {len(cands)} = {HOLD} held out + {len(cands) - HOLD} to sample from')
    print(f'Budget {INIT} -> {INIT + ROUND * ROUNDS} labels, {K=}\n')
    print(f'{"strategy":13s} {"labels":>6s} {"hit":>7s} {"regret":>8s} {"p90":>7s}')
    for st in strategies:
        budgets, res = run_strategy(st, cands, lat, X, seeds=args.seeds)
        for b in budgets:
            h, r, p90 = res[b]
            rows.append(dict(strategy=st, labels=b, hit=h, regret=r, p90=p90))
            print(f'{st:13s} {b:6d} {h:6.1f}% {r:7.1f}% {p90:6.1f}%')
        print()

    df = pd.DataFrame(rows)
    df.to_csv('results_active_learning.csv', index=False)

    print('Delta vs random at the final budget (negative regret is better):')
    final = df[df.labels == INIT + ROUND * ROUNDS].set_index('strategy')
    base = final.loc['random']
    for st in strategies[1:]:
        r = final.loc[st]
        print(f'  {st:13s} hit {r.hit - base.hit:+6.1f} pp   '
              f'regret {r.regret - base.regret:+6.1f} pp   '
              f'p90 {r.p90 - base.p90:+6.1f} pp')
    print('\n[saved] results_active_learning.csv')


if __name__ == '__main__':
    main()
