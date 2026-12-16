import _env  # noqa: F401
"""Weight-space transfer: is the surrogate a shared program plus an offset?

Two label sets exist over the same feature space from different machines:

    data/bench_arm64_400.csv   ARM64, C kernels + XNNPACK, 400 candidates
    data/bench_numpy.csv       x86 Xeon, pure NumPy, 441 candidates

Task arithmetic treats a model as a base plus a task vector, and those vectors
compose. Applied here the question is concrete and useful: do the two models
differ only by a scale factor (an intercept), or do they have genuinely
different slopes?

If the slopes agree, the surrogate transfers across machines with a single
scalar recalibration -- label a handful of candidates on a new box, shift the
intercept, done. If they disagree, every machine needs its own labelling run,
which is a very different engineering story.

Both models are fitted with the SAME machine profile so the feature definitions
are identical; the only difference is which machine produced the latencies.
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


def fit(path, profile='x86_avx2', feature_set='v3'):
    schema.set_machine(profile)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    names = features.V3_NAMES if feature_set == 'v3' else features.V2_NAMES
    X = np.array([[features.get(c, k) for k in names] for c in cands])
    m = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
    m.fit(X, np.log(lat))
    return dict(cands=cands, lat=lat, X=X, names=names, model=m,
                w=m[1].coef_.copy(), b=float(m[1].intercept_))


def score(pipe, X, lat, shift=0.0):
    # predict through the full pipeline: model[1] expects standardised input,
    # and passing it raw features is silently catastrophic (errors ~1e14%).
    p = np.exp(pipe.predict(X) + shift)
    rel = np.abs(p - lat) / lat
    return {'p50': float(np.median(rel)) * 100,
            'p90': float(np.percentile(rel, 90)) * 100,
            'spearman': float(spearmanr(p, lat).statistic),
            'median_ratio': float(np.median(p / lat))}


def main():
    a = fit('data/bench_arm64_400.csv')
    b = fit('data/bench_numpy.csv')
    print(f'ARM64  {len(a["lat"])} labels   x86  {len(b["lat"])} labels   '
          f'{len(a["names"])} features (same definition for both)\n')

    # ---- are the weight vectors aligned? -------------------------------
    wa, wb = a['w'], b['w']
    cos = float(wa @ wb / (np.linalg.norm(wa) * np.linalg.norm(wb)))
    print('WEIGHT VECTORS (standardised space)')
    print(f'  cosine similarity      {cos:+.3f}')
    print(f'  ||w_ARM64||            {np.linalg.norm(wa):.3f}')
    print(f'  ||w_x86||              {np.linalg.norm(wb):.3f}')
    print(f'  ||w_x86 - w_ARM64||    {np.linalg.norm(wb - wa):.3f}   '
          f'(the "task vector")')
    print(f'  intercept ARM64 / x86  {a["b"]:+.3f} / {b["b"]:+.3f}   '
          f'delta {b["b"] - a["b"]:+.3f}')
    print()

    # ---- which features disagree most --------------------------------
    d = wb - wa
    order = np.argsort(-np.abs(d))[:8]
    print('LARGEST WEIGHT DIFFERENCES (x86 - ARM64)')
    for i in order:
        print(f'  {a["names"][i]:26s} ARM64 {wa[i]:+7.3f}  x86 {wb[i]:+7.3f}  '
              f'diff {d[i]:+7.3f}')
    print()

    # ---- transfer: can ARM64 weights predict x86 latencies? ----------
    print('TRANSFER: ARM64 model applied to x86 labels')
    raw = score(a['model'], b['X'], b['lat'])
    # one-scalar recalibration: match the median log ratio
    p = np.exp(a['model'].predict(b['X']))
    shift = float(np.median(np.log(b['lat']) - np.log(p)))
    cal = score(a['model'], b['X'], b['lat'], shift=shift)
    indom = score(b['model'], b['X'], b['lat'])
    print(f'  {"":26s} {"p50":>7s} {"p90":>7s} {"rho":>6s} {"pred/true":>10s}')
    print(f'  {"no recalibration":26s} {raw["p50"]:6.1f}% {raw["p90"]:6.1f}% '
          f'{raw["spearman"]:6.3f} {raw["median_ratio"]:10.3f}')
    print(f'  {"+ one intercept shift":26s} {cal["p50"]:6.1f}% {cal["p90"]:6.1f}% '
          f'{cal["spearman"]:6.3f} {cal["median_ratio"]:10.3f}')
    print(f'  {"x86 model, in-domain":26s} {indom["p50"]:6.1f}% {indom["p90"]:6.1f}% '
          f'{indom["spearman"]:6.3f} {indom["median_ratio"]:10.3f}')
    print(f'\n  recalibration shift: {shift:+.3f} in log space '
          f'(x{np.exp(shift):.2f} on latency)')

    # ---- does pooling the two machines help? -------------------------
    Xp = np.vstack([np.hstack([a['X'], np.ones((len(a['X']), 1))]),
                    np.hstack([b['X'], np.zeros((len(b['X']), 1))])])
    yp = np.log(np.concatenate([a['lat'], b['lat']]))
    pool = make_pipeline(StandardScaler(),
                         HuberRegressor(max_iter=5000)).fit(Xp, yp)
    print('\nPOOLING BOTH MACHINES INTO ONE MODEL (machine as an indicator)')
    print(f'  {"evaluated on":14s} {"per-machine":>20s} {"pooled":>20s}')
    for tag, dom, X in (
            ('ARM64', a, np.hstack([a['X'], np.ones((len(a['X']), 1))])),
            ('x86', b, np.hstack([b['X'], np.zeros((len(b['X']), 1))]))):
        own = score(dom['model'], dom['X'], dom['lat'])
        pl = score(pool, X, dom['lat'])
        print(f'  {tag:14s} p50 {own["p50"]:5.1f}% p90 {own["p90"]:5.1f}% | '
              f'p50 {pl["p50"]:5.1f}% p90 {pl["p90"]:5.1f}%')
    print('\n  Caveat: these two sets differ in BOTH machine and implementation')
    print('  (C kernels + XNNPACK vs pure NumPy), so this measures')
    print('  cross-(machine, implementation) transfer, not machine alone.')


if __name__ == '__main__':
    main()
