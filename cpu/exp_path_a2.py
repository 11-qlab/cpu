import _env  # noqa: F401
"""Path A, corrected: scaled models + an L1-based cache feature.

Fixes two defects in the first pass:
  * Ridge/Huber were fed raw features whose scales span ~8 orders of
    magnitude, so L-BFGS never converged. Everything is now standardised
    inside a Pipeline (fit on train only -- no leakage).
  * The v1 cache features divided by L2/L3, which never bind at this pool's
    working-set sizes, so they were constant. v2 adds L1-based versions.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import schema
from generate_candidates import generate

SLOW_US = 20.0
N_SEEDS = 5
TEST_FRAC = 0.30


def load(path='data/bench.csv', drop_variants=()):
    df = pd.read_csv(path)
    if drop_variants:
        df = df[~df.variant.isin(drop_variants)].reset_index(drop=True)
    pool = {c.key(): c for c in generate()}
    return [pool[k] for k in df.key], df.latency_s.to_numpy(float), df


def featurize(cands, names):
    return np.array([[features.extract(c)[k] for k in names] for c in cands],
                    dtype=np.float64)


def models():
    def scaled(m):
        return lambda: make_pipeline(StandardScaler(), m)
    return {
        'Ridge(10)':   scaled(Ridge(alpha=10.0)),
        'Ridge(100)':  scaled(Ridge(alpha=100.0)),
        'Huber':       scaled(HuberRegressor(max_iter=5000, epsilon=1.35)),
        'GBM':         lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=0),
    }


def group_idx(cands):
    g = {}
    for i, c in enumerate(cands):
        g.setdefault((c.op, c.dims, c.variant), []).append(i)
    return {k: np.array(v) for k, v in g.items()}


def metrics(cands, true, pred):
    rel = np.abs(pred - true) / np.maximum(true, 1e-12)
    slow = true > SLOW_US * 1e-6
    cb = [float(np.mean((pred[i] - true[i]) / true[i]))
          for i in group_idx(cands).values()]
    return {
        'MAPE': float(rel.mean()),
        'MRE_slow': float(rel[slow].max()) if slow.any() else 0.0,
        'p95_slow': float(np.percentile(rel[slow], 95)) if slow.any() else 0.0,
        'median_slow': float(np.median(rel[slow])) if slow.any() else 0.0,
        'max_class_bias': float(max(abs(v) for v in cb)),
        'spearman': float(spearmanr(pred, true).statistic),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/bench.csv')
    ap.add_argument('--drop-variant', action='append', default=[])
    ap.add_argument('--tag', default='a2')
    ap.add_argument('--profiles', nargs='*',
                    default=['x86_avx2', 'neoverse_v2', 'apple_m1'])
    args = ap.parse_args()
    cands, lat, _ = load(args.data, tuple(args.drop_variant))
    y = np.log(lat)
    n = len(cands)
    n_test = int(round(n * TEST_FRAC))

    feature_sets = {
        'S45_old': features.OLD_FEATURE_NAMES,
        'S52_v1':  features.V1_NAMES,
        'S54_v2':  features.V2_NAMES,
    }
    profiles = args.profiles
    rows = []
    for prof in profiles:
        schema.set_machine(prof)
        for fs, names in feature_sets.items():
            X = featurize(cands, names)
            for mname, mk in models().items():
                per = []
                for seed in range(N_SEEDS):
                    rng = np.random.default_rng(seed)
                    idx = rng.permutation(n)
                    te, tr = idx[:n_test], idx[n_test:]
                    m = mk().fit(X[tr], y[tr])
                    pred = np.exp(m.predict(X[te]))
                    per.append(metrics([cands[i] for i in te], lat[te], pred))
                agg = {k: (np.mean([s[k] for s in per]),
                           np.min([s[k] for s in per]),
                           np.max([s[k] for s in per])) for k in per[0]}
                rows.append(dict(profile=prof, features=fs, model=mname,
                                 n_features=len(names),
                                 **{f'{k}_mean': v[0] for k, v in agg.items()},
                                 **{f'{k}_min': v[1] for k, v in agg.items()},
                                 **{f'{k}_max': v[2] for k, v in agg.items()}))
                print(f'{prof:12s} {fs:8s} {mname:10s} '
                      f'MRE_slow={agg["MRE_slow"][0]*100:6.1f}% '
                      f'[{agg["MRE_slow"][1]*100:5.0f}-{agg["MRE_slow"][2]*100:5.0f}] '
                      f'p95={agg["p95_slow"][0]*100:5.1f}% '
                      f'med={agg["median_slow"][0]*100:5.1f}% '
                      f'MAPE={agg["MAPE"][0]*100:5.1f}% '
                      f'rho={agg["spearman"][0]:.3f}', flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(f'results_path_{args.tag}.csv', index=False)
    print(f'\n[saved] results_path_{args.tag}.csv')


if __name__ == '__main__':
    main()
