import _env  # noqa: F401
"""Which acceptance metric can actually be measured?

§13.19 showed MRE_slow varies 6-304x more with the holdout draw than with the
measurement. That makes it a report on the draw, not on the model. This asks the
constructive question: is there a metric on the same data that is stable enough
to compare configurations, and still discriminating?

Candidates are all computed from the same relative errors, so they differ only
in how the tail is summarised.

    python3 exp_metric_stability.py
"""
import numpy as np
import pandas as pd

import features
import schema
import simulate_full as SF

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def model(name):
    if name == 'huber':
        return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
    return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                     learning_rate=0.05, subsample=0.9,
                                     random_state=0)


def draw(X, med, seed, mdl, test_frac=0.30):
    i = np.random.default_rng(seed).permutation(len(X))
    k = int(round(len(X) * test_frac))
    te, tr = i[:k], i[k:]
    m = model(mdl).fit(X[tr], np.log(med[tr]))
    p = np.exp(m.predict(X[te]))
    t = med[te]
    r = np.abs(p - t) / t
    slow = t > 20e-6
    rs = r[slow]
    return dict(max=rs.max() * 100, p99=np.percentile(rs, 99) * 100,
                p95=np.percentile(rs, 95) * 100, p90=np.percentile(rs, 90) * 100,
                median=np.median(rs) * 100, band40=np.mean(rs <= 0.40) * 100)


def main():
    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    med = np.median(S, axis=1)
    X = SF.matrix(cands, 'v2')

    D = pd.DataFrame([draw(X, med, s, 'huber') for s in range(40)])
    print('stability across 40 holdout draws (same model, same data):')
    print(f'{"metric":8s} {"median":>8s} {"sd":>7s} {"p5":>7s} {"p95":>7s} '
          f'{"cv":>6s} {"vs max":>8s}')
    base = D['max'].std()
    for c in D.columns:
        v = D[c]
        print(f'{c:8s} {v.median():8.2f} {v.std():7.2f} {v.quantile(.05):7.2f} '
              f'{v.quantile(.95):7.2f} {v.std()/max(v.mean(),1e-9):6.2f} '
              f'{base/max(v.std(),1e-9):7.0f}x')

    print('\ndoes the stable metric still discriminate configurations?')
    print(f'{"config":12s} {"band40":>9s} {"sd":>6s} {"max":>8s} {"sd":>7s}')
    rows = []
    for fs in ('v2', 'v3'):
        Xf = SF.matrix(cands, fs)
        for mdl in ('huber', 'gbm'):
            d = pd.DataFrame([draw(Xf, med, s, mdl) for s in range(40)])
            rows.append(dict(config=f'{fs}/{mdl}', band40=d.band40.median(),
                             band40_sd=d.band40.std(), mx=d['max'].median(),
                             max_sd=d['max'].std()))
            print(f'{fs}/{mdl:8s} {d.band40.median():8.2f}% {d.band40.std():6.2f} '
                  f'{d["max"].median():7.1f}% {d["max"].std():7.1f}')

    R = pd.DataFrame(rows).set_index('config')
    best, worst = R.band40.idxmax(), R.band40.idxmin()
    gap = R.loc[best, 'band40'] - R.loc[worst, 'band40']
    se = np.sqrt(R.loc[best, 'band40_sd'] ** 2 / 40 + R.loc[worst, 'band40_sd'] ** 2 / 40)
    print(f'\n  band40: {best} beats {worst} by {gap:.2f}pp, '
          f'SE {se:.2f}pp -> {gap/se:.1f} sigma')
    mg = R.loc[best, 'mx'] - R.loc[worst, 'mx']
    se_m = np.sqrt(R.loc[best, 'max_sd'] ** 2 / 40 + R.loc[worst, 'max_sd'] ** 2 / 40)
    print(f'  max   : same pair differs by {mg:.1f}pp, SE {se_m:.1f}pp '
          f'-> {abs(mg)/se_m:.1f} sigma')
    print('\n  Recommendation: report band40 (fraction of candidates within')
    print('  +-40%), which is what the original criterion actually described.')
    R.to_csv('results_metric_stability.csv')
    print('\n[saved] results_metric_stability.csv')


if __name__ == '__main__':
    main()
