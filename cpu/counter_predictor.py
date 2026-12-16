import _env  # noqa: F401
"""Path B: analytical features -> perf counters -> latency.

Architecture
------------
    stage 1   shape features  ->  counters   (cache misses, IPC, ...)
    stage 2   shape features + PREDICTED counters  ->  log latency

At predict time no kernel is run, so the counters must themselves be
predicted from shape. That is the whole idea, and it is also the whole risk:
stage 2 only ever sees stage 1's output, so the counters must be predictable
from shape alone. If they are not, the architecture cannot work regardless of
how informative the counters are about latency.

That risk is why this file has an ORACLE mode. Feeding stage 2 the *true*
counters bounds the best case: if oracle counters do not improve on the direct
model, then no counter predictor can help and Path B is dead. Run the oracle
first -- it costs nothing and settles the question before anyone builds the
rest.

Usage (on a machine that has a PMU)
-----------------------------------
    python3 counter_predictor.py --data data/bench_counters.csv
    python3 counter_predictor.py --data ... --oracle

`--data` must be a bench CSV written by `train.py --counters`, i.e. carrying
per-label counter columns.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import schema
from model import from_dataframe

warnings.filterwarnings('ignore')

# Counters that are literally elapsed time. Including them makes stage 1 a
# clock, not a performance model, and stage 2 then trivially reproduces the
# label. Excluded unless explicitly requested.
TIMING_PROXIES = {'task_clock_ms', 'cpu_clock_ms', 'wall_ns', 'duration_ns'}

# Counters whose usefulness is the point of Path B.
INFORMATIVE = ['cycles', 'instructions', 'cache_references', 'cache_misses',
               'branch_instructions', 'branch_misses', 'bus_cycles']

DERIVED = ('ipc', 'cpi', 'miss_rate', 'ref_miss_rate', 'branch_miss_rate')


def load(path, drop_proxies=True):
    df = pd.read_csv(path)
    cands, lat, _ = from_dataframe(df)
    y = np.asarray(lat, dtype=float)

    cols = [c for c in df.columns if c in INFORMATIVE or c in DERIVED]
    if not cols:
        raise SystemExit(
            f'{path} has no counter columns. Expected some of {INFORMATIVE}.\n'
            'Regenerate labels with: python3 train.py --counters')
    if drop_proxies:
        proxy = [c for c in df.columns if c in TIMING_PROXIES]
        if proxy:
            print(f'[drop] timing proxies excluded: {proxy}')
    return df, cands, y, cols


def add_derived(C: pd.DataFrame) -> pd.DataFrame:
    C = C.copy()
    eps = 1e-9
    if {'instructions', 'cycles'} <= set(C.columns):
        C['ipc'] = C['instructions'] / (C['cycles'] + eps)
        C['cpi'] = C['cycles'] / (C['instructions'] + eps)
    if {'cache_misses', 'cache_references'} <= set(C.columns):
        C['miss_rate'] = C['cache_misses'] / (C['cache_references'] + eps)
        C['ref_miss_rate'] = C['cache_references'] / (C['instructions'] + eps)
    if {'branch_misses', 'branch_instructions'} <= set(C.columns):
        C['branch_miss_rate'] = (C['branch_misses']
                                 / (C['branch_instructions'] + eps))
    return C


def featurize(cands, names=None):
    names = names or features.FEATURE_NAMES
    return np.array([[features.extract(c)[k] for k in names] for c in cands],
                    dtype=np.float64)


def score(true, pred):
    rel = np.abs(pred - true) / np.maximum(true, 1e-12)
    return {
        'p50': float(np.median(rel)) * 100,
        'p90': float(np.percentile(rel, 90)) * 100,
        'p95': float(np.percentile(rel, 95)) * 100,
        'within_2x': float(np.mean(rel <= 1.0)) * 100,
        'spearman': float(spearmanr(pred, true).statistic),
    }


def _stage1(seed=0):
    return make_pipeline(StandardScaler(), MultiOutputRegressor(Ridge(alpha=10.0)))


def _stage2(seed=0):
    return make_pipeline(StandardScaler(),
                         Ridge(alpha=10.0))


def run(cands, y, C, mode, seed=0, test_frac=0.30):
    """mode: 'direct' | 'two_stage' | 'oracle'."""
    X = featurize(cands)
    ylog = np.log(np.maximum(y, 1e-12))
    Clog = np.log1p(np.maximum(np.asarray(C, dtype=np.float64), 0))

    n = len(cands)
    n_test = int(round(n * test_frac))
    idx = np.random.default_rng(seed).permutation(n)
    te, tr = idx[:n_test], idx[n_test:]

    if mode == 'direct':
        m = _stage2().fit(X[tr], ylog[tr])
        pred = np.exp(m.predict(X[te]))
    elif mode == 'oracle':
        # stage 2 sees the TRUE counters for the held-out rows. Upper bound.
        m = _stage2().fit(np.hstack([X[tr], Clog[tr]]), ylog[tr])
        pred = np.exp(m.predict(np.hstack([X[te], Clog[te]])))
    elif mode == 'two_stage':
        s1 = _stage1().fit(X[tr], Clog[tr])
        C_hat_te = s1.predict(X[te])
        m = _stage2().fit(np.hstack([X[tr], s1.predict(X[tr])]), ylog[tr])
        pred = np.exp(m.predict(np.hstack([X[te], C_hat_te])))
    else:
        raise ValueError(mode)
    return score(y[te], pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/bench_counters.csv')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--profile', default='x86_avx2')
    ap.add_argument('--keep-timing-proxies', action='store_true')
    ap.add_argument('--oracle', action='store_true',
                    help='run the oracle bound only')
    args = ap.parse_args()

    schema.set_machine(args.profile)
    df, cands, y, cols = load(args.data,
                              drop_proxies=not args.keep_timing_proxies)
    C = add_derived(df[cols])
    print(f'labels={len(y)}  counters={list(C.columns)}')

    modes = ['oracle'] if args.oracle else ['direct', 'two_stage', 'oracle']
    print(f'\n{"mode":11s} {"p50":>7s} {"p90":>7s} {"p95":>7s} {"<=2x":>7s} '
          f'{"rho":>6s}   (mean over {args.seeds} seeds)')
    print('-' * 62)
    out = {}
    for mode in modes:
        rows = [run(cands, y, C, mode, seed=s) for s in range(args.seeds)]
        agg = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
        out[mode] = agg
        print(f'{mode:11s} {agg["p50"]:6.1f}% {agg["p90"]:6.1f}% '
              f'{agg["p95"]:6.1f}% {agg["within_2x"]:6.1f}% '
              f'{agg["spearman"]:6.3f}')

    if 'oracle' in out and 'direct' in out:
        gain = out['direct']['p90'] - out['oracle']['p90']
        print(f'\noracle p90 gain over direct: {gain:+.1f} pp')
        if gain < 5:
            print('VERDICT: oracle counters do not help -> Path B is dead. '
                  'The counters carry no information the shape features lack.')
        else:
            print('VERDICT: oracle counters help. Now check two_stage: the '
                  'gain must survive stage 1 predicting the counters.')
            if 'two_stage' in out:
                kept = out['direct']['p90'] - out['two_stage']['p90']
                print(f'  two_stage retains {kept:+.1f} pp of the '
                      f'{gain:.1f} pp oracle gain')


if __name__ == '__main__':
    main()
