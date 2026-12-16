import _env  # noqa: F401
"""Does an op x variant interaction fix the unphysical weight?

Reading the weights (wsp.py) showed bytes_rw_log at -29.6 cancelled by
bytes_per_call_log at +30.7. The diagnosis was that bytes_per_call_log carries
a log(py_calls) term the model cannot represent, because it has op_* and
variant_* dummies but no op x variant span.

This tests that diagnosis directly. If it is right, making the variation
explicit should turn the weight positive without costing accuracy.

    v2  54 features, the published set
    v3  68 features: v2 + py_calls_log + 13 class indicators
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import schema
from model import from_dataframe

SPLITS = 10


def _mk():
    return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))


def run(path='data/bench_arm64_400.csv', profile='neoverse_v2'):
    schema.set_machine(profile)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    y = np.log(lat)
    n = len(lat)
    nte = int(round(0.30 * n))
    rows = []
    for fs, names in (('v2', features.V2_NAMES), ('v3', features.V3_NAMES)):
        X = np.array([[features.get(c, k) for k in names] for c in cands])
        P50, P90, P95, W2, RHO = [], [], [], [], []
        for s in range(SPLITS):
            i = np.random.default_rng(s).permutation(n)
            te, tr = i[:nte], i[nte:]
            m = _mk().fit(X[tr], y[tr])
            p = np.exp(m.predict(X[te]))
            t = lat[te]
            r = np.abs(p - t) / t
            P50.append(np.median(r)); P90.append(np.percentile(r, 90))
            P95.append(np.percentile(r, 95)); W2.append(np.mean(r <= 1.0))
            RHO.append(spearmanr(p, t).statistic)
        full = _mk().fit(X, y)
        w = full[1].coef_ / full[0].scale_
        rows.append(dict(
            feature_set=fs, n_features=len(names),
            w_bytes_rw_log=float(w[names.index('bytes_rw_log')]),
            physical=bool(w[names.index('bytes_rw_log')] > 0),
            p50=float(np.mean(P50)) * 100, p90=float(np.mean(P90)) * 100,
            p95=float(np.mean(P95)) * 100, within_2x=float(np.mean(W2)) * 100,
            spearman=float(np.mean(RHO))))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = run()
    print(f'Huber, {SPLITS} splits, 400 ARM64 labels\n')
    print(f'{"set":5s} {"feats":>6s} {"w[bytes_rw_log]":>16s} {"p50":>7s} '
          f'{"p90":>7s} {"p95":>7s} {"<=2x":>7s} {"rho":>6s}')
    for _, r in df.iterrows():
        flag = 'physical' if r.physical else 'UNPHYSICAL'
        print(f'{r.feature_set:5s} {r.n_features:6d} {r.w_bytes_rw_log:+9.2f} '
              f'{flag:>6s} {r.p50:6.1f}% {r.p90:6.1f}% {r.p95:6.1f}% '
              f'{r.within_2x:6.1f}% {r.spearman:6.3f}')
    df.to_csv('results_interactions.csv', index=False)
    print('\n[saved] results_interactions.csv')
