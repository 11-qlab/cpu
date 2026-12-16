import _env  # noqa: F401
"""What does a new backend cost you? A handful of labels, not a relabelling run.

XNNPACK was absent from every label set until 2026-12-16. That makes it a clean
test of onboarding a new implementation of a known operator:

    hold XNNPACK out entirely -> the model ranks it correctly (spearman 0.971)
    but is ~8x wrong in level (p50 732%)

So the failure is calibration, not structure. A single multiplicative shift
estimated from a few labels should fix it, and it does.

Contrast with cross-machine transfer (13.8), where the same trick fails: there
the slopes differ, so ranking breaks and no scalar helps.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import schema
import features
from model import Ranker, from_dataframe

NEW = 'conv/d2/xnnpack'
SEEDS = 20


def run(path='data/bench_arm64_xnn.csv', profile='neoverse_v2',
        feature_set='v2', model='huber'):
    schema.set_machine(profile)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    keys = np.array([f'{c.op}/d{c.dims}/{c.variant}' for c in cands])
    m = keys == NEW
    if m.sum() < 12:
        raise SystemExit(f'{NEW} has only {m.sum()} labels; need 12+')

    tr = [cands[i] for i in np.where(~m)[0]]
    te = [cands[i] for i in np.where(m)[0]]
    tl = lat[m]
    r = Ranker(model, feature_set=feature_set).fit(tr, lat[~m])
    p0 = r.predict(te)

    rel = np.abs(p0 - tl) / tl
    rows = [dict(calib=0, p50=float(np.median(rel)) * 100,
                 p90=float(np.percentile(rel, 90)) * 100,
                 spearman=float(spearmanr(p0, tl).statistic))]

    for k in (5, 10, 20):
        P50, P90, RHO = [], [], []
        for s in range(SEEDS):
            idx = np.random.default_rng(s).permutation(len(te))
            cal, rest = idx[:k], idx[k:]
            shift = np.median(np.log(tl[cal]) - np.log(p0[cal]))
            p = p0[rest] * np.exp(shift)
            e = np.abs(p - tl[rest]) / tl[rest]
            P50.append(np.median(e) * 100)
            P90.append(np.percentile(e, 90) * 100)
            RHO.append(spearmanr(p, tl[rest]).statistic)
        rows.append(dict(calib=k, p50=float(np.mean(P50)),
                         p90=float(np.mean(P90)),
                         spearman=float(np.mean(RHO))))
    return pd.DataFrame(rows), len(te)


def generalise(path='data/bench_arm64_xnn.csv', profile='neoverse_v2',
               min_class=15, seeds=15):
    """Apply the shift to every held-out class, not just the one it came from."""
    schema.set_machine(profile)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    keys = np.array([f'{c.op}/d{c.dims}/{c.variant}' for c in cands])
    rows = []
    for k in sorted(set(keys)):
        m = keys == k
        if m.sum() < min_class:
            continue
        tr = [cands[i] for i in np.where(~m)[0]]
        te = [cands[i] for i in np.where(m)[0]]
        tl = lat[m]
        r = Ranker('huber', feature_set='v2').fit(tr, lat[~m])
        p0 = r.predict(te)
        base = float(np.median(np.abs(p0 - tl) / tl)) * 100
        rho = spearmanr(p0, tl).statistic
        vals = []
        for s in range(seeds):
            idx = np.random.default_rng(s).permutation(len(te))
            cal, rest = idx[:5], idx[5:]
            if len(rest) < 3:
                continue
            shift = np.median(np.log(tl[cal]) - np.log(p0[cal]))
            p = p0[rest] * np.exp(shift)
            vals.append(np.median(np.abs(p - tl[rest]) / tl[rest]) * 100)
        after = float(np.mean(vals)) if vals else float('nan')
        rows.append(dict(cls=k, n=int(m.sum()), p50_before=base,
                         p50_after_5=after,
                         gain=base / max(after, 1e-9),
                         spearman=float(rho) if np.isfinite(rho) else float('nan')))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df, n = run()
    print(f'A new backend ({NEW}, {n} held-out candidates) with zero labels for it,')
    print('then a few calibration labels and one multiplicative shift.\n')
    print(f'{"labels":>7s} {"p50":>9s} {"p90":>9s} {"spearman":>9s}')
    for _, r in df.iterrows():
        print(f'{int(r.calib):7d} {r.p50:8.1f}% {r.p90:8.1f}% {r.spearman:9.3f}')
    print('\nRanking is already right at zero labels; only the level is wrong.')
    print('Five labels and a shift recover in-distribution accuracy (~11% p50).')
    df.to_csv('results_new_backend.csv', index=False)
    print('\n[saved] results_new_backend.csv')

    print('\n\nDOES THE RECIPE GENERALISE? Hold out each class in turn:\n')
    g = generalise()
    print(f'{"held-out class":22s} {"0 lbl":>9s} {"5 lbl":>9s} {"gain":>7s} {"rho@0":>7s}')
    for _, r in g.sort_values('gain', ascending=False).iterrows():
        print(f'{r.cls:22s} {r.p50_before:8.1f}% {r.p50_after_5:8.1f}% '
              f'{r.gain:6.1f}x {r.spearman:7.3f}')
    print('\nIt helps single-implementation classes with a level offset, and')
    print('fails where a class mixes implementations (winograd: real F(2,3)')
    print('for some candidates, direct fallback for others).')
    g.to_csv('results_new_backend_general.csv', index=False)
    print('\n[saved] results_new_backend_general.csv')
