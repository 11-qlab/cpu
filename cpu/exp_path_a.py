import _env  # noqa: F401  must precede numpy
"""SUPERSEDED -- kept only as an audit trail. Use exp_path_a2.py.

This was the first pass. Its models were fed raw features whose scales span
~8 orders of magnitude, so Huber never converged and the comparison is
meaningless. exp_path_a2.py fixes that with StandardScaler and adds the v2
L1-based cache features; every number in HANDOFF_REPORT.md comes from there.
The only finding retained from this file is that the unscaled Huber warning
was a scaling problem, not a max_iter problem.

Controlled A/B for the Path A cache/SIMD features.

Only `key` and `latency_s` are taken from data/bench.csv: those are the
ARM64 measurements. Every feature is recomputed from the candidate spec,
so the stale feature columns in the CSV are irrelevant.

Three feature sets, to separate the 9 shape-disambiguation features that
were added after the labels were written from the 7 Path A features:

  S36  exactly the columns present in bench.csv (the reported baseline)
  S45  current code minus the 7 Path A features
  S52  current code, all features
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge

import features
import schema
from generate_candidates import generate

SLOW_US = 20.0
N_SEEDS = 5
TEST_FRAC = 0.30


def load():
    df = pd.read_csv('data/bench.csv')
    pool = {c.key(): c for c in generate()}
    cands = [pool[k] for k in df.key]
    lat = df.latency_s.to_numpy(dtype=float)
    csv_cols = [c for c in df.columns
                if c not in ('key', 'op', 'variant', 'latency_s', 'synthetic')]
    return cands, lat, csv_cols


def featurize(cands, names):
    return np.array([[features.extract(c)[k] for k in names] for c in cands],
                    dtype=np.float64)


def models():
    return {
        'Ridge(1)':    lambda: Ridge(alpha=1.0),
        'Ridge(10)':   lambda: Ridge(alpha=10.0),
        'Ridge(100)':  lambda: Ridge(alpha=100.0),
        'Huber':       lambda: HuberRegressor(max_iter=2000, epsilon=1.35),
        'GBM':         lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=0),
    }


def class_bias(cands, true, pred):
    out = {}
    for (op, dims, var), idx in _group(cands).items():
        t, p = true[idx], pred[idx]
        out[f'{op}/d{dims}/{var}'] = float(np.mean((p - t) / t))
    return out


def _group(cands):
    g = {}
    for i, c in enumerate(cands):
        g.setdefault((c.op, c.dims, c.variant), []).append(i)
    return {k: np.array(v) for k, v in g.items()}


def metrics(cands, true, pred):
    rel = np.abs(pred - true) / np.maximum(true, 1e-12)
    slow = true > SLOW_US * 1e-6
    cb = class_bias(cands, true, pred)
    rho = spearmanr(pred, true).statistic
    return {
        'MAPE': float(rel.mean()),
        'MRE_slow': float(rel[slow].max()) if slow.any() else 0.0,
        'p95_slow': float(np.percentile(rel[slow], 95)) if slow.any() else 0.0,
        'max_class_bias': float(max(abs(v) for v in cb.values())),
        'spearman': float(rho),
    }


def run(feature_sets, profiles, tag):
    cands, lat, csv_cols = load()
    y = np.log(lat)
    rows = []
    n = len(cands)
    n_test = int(round(n * TEST_FRAC))

    for prof in profiles:
        schema.set_machine(prof)
        F_all = {name: featurize(cands, names)
                 for name, names in feature_sets.items()}
        for fs_name, X in F_all.items():
            for mname, mk in models().items():
                per_seed = []
                for seed in range(N_SEEDS):
                    rng = np.random.default_rng(seed)
                    idx = rng.permutation(n)
                    te, tr = idx[:n_test], idx[n_test:]
                    m = mk()
                    m.fit(X[tr], y[tr])
                    pred = np.exp(m.predict(X[te]))
                    per_seed.append(metrics([cands[i] for i in te], lat[te], pred))
                agg = {k: (float(np.mean([s[k] for s in per_seed])),
                           float(np.min([s[k] for s in per_seed])),
                           float(np.max([s[k] for s in per_seed])))
                       for k in per_seed[0]}
                rows.append(dict(profile=prof, features=fs_name, model=mname,
                                 n_features=len(feature_sets[fs_name]),
                                 **{f'{k}_mean': v[0] for k, v in agg.items()},
                                 **{f'{k}_min': v[1] for k, v in agg.items()},
                                 **{f'{k}_max': v[2] for k, v in agg.items()}))
                print(f'{tag} {prof:12s} {fs_name:4s} {mname:10s} '
                      f'MRE_slow={agg["MRE_slow"][0]*100:6.1f}% '
                      f'(range {agg["MRE_slow"][1]*100:.0f}-{agg["MRE_slow"][2]*100:.0f}) '
                      f'p95={agg["p95_slow"][0]*100:5.1f}% '
                      f'MAPE={agg["MAPE"][0]*100:5.1f}% '
                      f'rho={agg["spearman"][0]:.3f}', flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    cands, lat, csv_cols = load()
    feature_sets = {
        'S36': csv_cols,
        'S45': features.OLD_FEATURE_NAMES,
        'S52': features.FEATURE_NAMES,
    }
    print(f'labels={len(lat)} slow>20us={int((lat > 20e-6).sum())} '
          f'pool_features={len(features.FEATURE_NAMES)}')
    print(f'feature sets: ' + ', '.join(f'{k}={len(v)}' for k, v in feature_sets.items()))
    profiles = list(schema.MACHINE_PROFILES)
    out = run(feature_sets, profiles, 'A')
    out.to_csv('results_path_a.csv', index=False)
    print('\n[saved] results_path_a.csv')
