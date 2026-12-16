import _env  # noqa: F401
"""Is the remaining error learnable, or is it label noise?

Compares in-sample fit against 5-fold cross-validated error on the same
features. If a high-capacity model cannot fit the training points either,
the ceiling is in the labels, not in the feature set, and no amount of
extra analytical features will close it.

Also reports sample-size-invariant metrics, because the repo's headline
metric (MRE_slow = max relative error over the slow subset) grows with the
number of points it is maximised over and so cannot be compared across
experiments with different holdout sizes.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import schema
from generate_candidates import generate

warnings.filterwarnings('ignore')


def load(profile='x86_avx2'):
    schema.set_machine(profile)
    df = pd.read_csv('data/bench.csv')
    pool = {c.key(): c for c in generate()}
    cands = [pool[k] for k in df.key]
    lat = df.latency_s.to_numpy(float)
    X = np.array([[features.extract(c)[k] for k in features.OLD_FEATURE_NAMES]
                  for c in cands])
    return cands, lat, X


def score(true, pred):
    rel = np.abs(pred - true) / np.maximum(true, 1e-12)
    slow = true > 20e-6
    return {
        'p50': float(np.median(rel)) * 100,
        'p90': float(np.percentile(rel, 90)) * 100,
        'p95': float(np.percentile(rel, 95)) * 100,
        'max': float(rel.max()) * 100,
        'within_2x': float(np.mean(rel <= 1.0)) * 100,
        'within_1_5x': float(np.mean(rel <= 0.5)) * 100,
        'spearman': float(spearmanr(pred, true).statistic),
        'max_slow': float(rel[slow].max()) * 100 if slow.any() else 0.0,
    }


MODELS = {
    'Ridge(100)': lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
    'Huber':      lambda: make_pipeline(StandardScaler(),
                                        HuberRegressor(max_iter=5000)),
    'GBM':        lambda: GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.9, random_state=0),
}


def main():
    cands, lat, X = load()
    y = np.log(lat)
    print(f'labels={len(lat)}  features={X.shape[1]}  '
          f'slow>20us={int((lat > 20e-6).sum())}\n')

    hdr = (f'{"model":12s} {"fit":10s} {"p50":>6s} {"p90":>7s} {"p95":>7s} '
           f'{"max":>8s} {"<=2x":>6s} {"<=1.5x":>7s} {"rho":>6s} {"maxSlow":>8s}')
    print(hdr)
    print('-' * len(hdr))
    rows = []
    for name, mk in MODELS.items():
        # in-sample
        m = mk().fit(X, y)
        pred = np.exp(m.predict(X))
        s = score(lat, pred)
        rows.append(dict(model=name, fit='in-sample', **s))
        print(f'{name:12s} {"in-sample":10s} {s["p50"]:5.1f}% {s["p90"]:6.1f}% '
              f'{s["p95"]:6.1f}% {s["max"]:7.1f}% {s["within_2x"]:5.1f}% '
              f'{s["within_1_5x"]:6.1f}% {s["spearman"]:6.3f} {s["max_slow"]:7.1f}%')

        # 5-fold CV, pooled out-of-fold predictions
        oof = np.zeros_like(lat)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
            m = mk().fit(X[tr], y[tr])
            oof[te] = np.exp(m.predict(X[te]))
        s = score(lat, oof)
        rows.append(dict(model=name, fit='5-fold CV', **s))
        print(f'{name:12s} {"5-fold CV":10s} {s["p50"]:5.1f}% {s["p90"]:6.1f}% '
              f'{s["p95"]:6.1f}% {s["max"]:7.1f}% {s["within_2x"]:5.1f}% '
              f'{s["within_1_5x"]:6.1f}% {s["spearman"]:6.3f} {s["max_slow"]:7.1f}%')

    pd.DataFrame(rows).to_csv('results_ceiling.csv', index=False)
    print('\n[saved] results_ceiling.csv')


if __name__ == '__main__':
    main()
