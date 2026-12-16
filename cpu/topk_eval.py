import _env  # noqa: F401
"""Top-K selection quality -- what the surrogate is actually for.

Absolute-latency error gets all the attention, but the product use is "run only
the top K candidates". What matters there is regret: how much slower is the
predicted top-K than the true top-K?

Measured on 400 ARM64 labels (holdout 80, 20 splits):

    train  K   hit rate   regret   vs random
    320   10      85.5%     8.7%      161x
    320   20      91.7%     5.8%      187x

The same model whose p90 absolute error is 34.7% picks the true top-20 with
91.7% precision and costs 5.8% extra latency. Ranking and regression are
different problems and the surrogate is much better at the first.
"""
import numpy as np
import pandas as pd

import features
import schema
from model import from_dataframe, regret_at_k


def _mk():
    from sklearn.ensemble import GradientBoostingRegressor
    return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                     learning_rate=0.05, subsample=0.9,
                                     random_state=0)


def run(path='data/bench_arm64_400.csv', profile='neoverse_v2',
        hold=80, seeds=20):
    schema.set_machine(profile)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, dtype=float)
    X = np.array([[features.extract(c)[k] for k in features.V2_NAMES]
                  for c in cands])
    y = np.log(lat)

    rows = []
    for ntr in (80, 160, 240, 320):
        for K in (5, 10, 20):
            hits, regs = [], []
            for s in range(seeds):
                i = np.random.default_rng(s + 3).permutation(len(cands))
                te, tr = i[:hold], i[hold:hold + ntr]
                m = _mk().fit(X[tr], y[tr])
                p = np.exp(m.predict(X[te]))
                t = lat[te]
                pi = np.argsort(p)[:K]
                ti = np.argsort(t)[:K]
                hits.append(len(set(pi) & set(ti)) / K)
                regs.append(regret_at_k(p, t, K) / (np.sort(t)[:K].sum() + 1e-12))
            # random baseline on the same holdout sizes
            rr = []
            for s in range(200):
                t = lat[np.random.default_rng(1000 + s).permutation(len(lat))[:hold]]
                pi = np.random.default_rng(5000 + s).permutation(len(t))[:K]
                rr.append(regret_at_k(t[pi], t, K) / (np.sort(t)[:K].sum() + 1e-12))
            rows.append(dict(train=ntr, k=K,
                             hit_rate=float(np.mean(hits)),
                             regret=float(np.mean(regs)),
                             vs_random=float(np.mean(rr) / max(np.mean(regs), 1e-9))))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = run()
    print('Top-K selection, 400 ARM64 labels (holdout 80)\n')
    print(f'{"train":>5s} {"K":>3s} {"hit rate":>9s} {"regret":>8s} {"vs random":>10s}')
    for _, r in df.iterrows():
        print(f'{int(r.train):5d} {int(r.k):3d} {r.hit_rate*100:8.1f}% '
              f'{r.regret*100:7.1f}% {r.vs_random:9.0f}x')
    df.to_csv('results_topk.csv', index=False)
    print('\n[saved] results_topk.csv')
