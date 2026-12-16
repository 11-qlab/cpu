import _env  # noqa: F401
"""Can the surrogate predict an operator class it has never been trained on?

Every other evaluation mixes classes: a held-out candidate is always a sibling
of something in the training set. This asks the harder question, which decides
whether onboarding a new operator needs a labelling run.

Method: hold out one (op, dims, variant) class entirely, train on the rest,
predict the held-out class. Both a linear model (which extrapolates freely) and
a tree model (which cannot extrapolate at all) are tested, because the failure
modes are different and the choice matters.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import features
import schema
from model import Ranker, from_dataframe
from shortlist import DistributionGuard

MIN_CLASS = 12


def run(path='data/bench_arm64_400.csv', profile='neoverse_v2',
        feature_set='v3', models=('huber', 'gbm')):
    schema.set_machine(profile)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    keys = np.array([f'{c.op}/d{c.dims}/{c.variant}' for c in cands])

    rows = []
    for k in sorted(set(keys)):
        m = keys == k
        if m.sum() < MIN_CLASS:
            continue
        tr = [cands[i] for i in np.where(~m)[0]]
        te = [cands[i] for i in np.where(m)[0]]
        guard = DistributionGuard(tr, features.V3_NAMES)
        _, ood = guard.score(te)
        row = dict(cls=k, n=int(m.sum()), ood_flag=float(ood.mean()) * 100)
        for mdl in models:
            r = Ranker(mdl, feature_set=feature_set).fit(tr, lat[~m])
            p = r.predict(te)
            t = lat[m]
            rel = np.abs(p - t) / t
            row[f'{mdl}_p50'] = float(np.median(rel)) * 100
            row[f'{mdl}_p90'] = float(np.percentile(rel, 90)) * 100
            rho = spearmanr(p, t).statistic
            row[f'{mdl}_rho'] = float(rho) if np.isfinite(rho) else float('nan')
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = run()
    print('LEAVE-ONE-CLASS-OUT: train without a class, predict it\n')
    cols = [c for c in df.columns if c.endswith('_p50')]
    print(f'{"held-out class":22s} {"n":>4s} ' +
          ' '.join(f'{c.replace("_p50",""):>10s}' for c in cols) +
          f' {"OOD":>5s}')
    for _, r in df.iterrows():
        print(f'{r.cls:22s} {r.n:4d} ' +
              ' '.join(f'{r[c]:9.1f}%' for c in cols) +
              f' {r.ood_flag:4.0f}%')
    print()
    for c in cols:
        print(f'  median {c.replace("_p50",""):8s} {df[c].median():7.1f}%   '
              f'(in-distribution is ~11%)')
    print(f'\n  OOD guard fires for {int((df.ood_flag > 50).sum())}/{len(df)} '
          f'held-out classes')
    df.to_csv('results_loco.csv', index=False)
    print('\n[saved] results_loco.csv')
