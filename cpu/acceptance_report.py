import _env  # noqa: F401
"""The acceptance report the project should be running.

Replaces MRE_slow as the pass/fail number with `band40` -- the fraction of
candidates whose prediction lands within +-40% -- for the reasons established in
§13.19 and §13.20:

  - MRE_slow is a maximum, so it reports the holdout draw, not the model: its sd
    across draws is ~135pp against ~2pp for band40.
  - MRE_slow cannot separate configurations that band40 resolves at 5.6 sigma,
    and on one pair it ranks them backwards.
  - band40 is what the original criterion actually described: "predicted 100us,
    actual between 60 and 140us" is a +-40% band, not a maximum.

MRE_slow is still computed, as a diagnostic: it identifies WHICH kernels are
badly wrong, which is the question it is actually good at.

    python3 acceptance_report.py
    python3 acceptance_report.py --data data/bench_median_full.csv --seeds 30
"""
import argparse

import numpy as np
import pandas as pd

import features
import schema
import simulate_full as SF

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Defensible bars. band40 is stable to +-2pp, so 90% is a real threshold.
BAR_BAND40 = 90.0
BAR_REGRET = 10.0


def model(name):
    """Model factory. Raises on an unknown name.

    This used to return GBM for anything that was not 'huber', which meant a
    typo or an unsupported name (notably 'gp') silently produced a tree model.
    A claims run comparing 'gp' against 'gbm' scored them identically before
    anyone noticed.
    """
    if name == 'huber':
        return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
    if name == 'gbm':
        return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                         learning_rate=0.05, subsample=0.9,
                                         random_state=0)
    raise ValueError(f'unknown model {name!r}; use model._make for the full set')


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h) * 100, min(1.0, c + h) * 100


def evaluate(cands, S, fs, mdl, seeds=20, test_frac=0.30):
    """All metrics over `seeds` holdout draws."""
    X = SF.matrix(cands, fs)
    med = np.median(S, axis=1)
    rows = []
    worst = {}
    for s in range(seeds):
        i = np.random.default_rng(s).permutation(len(X))
        k = int(round(len(X) * test_frac))
        te, tr = i[:k], i[k:]
        m = model(mdl).fit(X[tr], np.log(med[tr]))
        p = np.exp(m.predict(X[te]))
        t = med[te]
        r = np.abs(p - t) / t
        slow = t > 20e-6
        kk = min(10, len(te))
        pi, ti = np.argsort(p)[:kk], np.argsort(t)[:kk]
        rows.append(dict(
            band40=float(np.mean(r[slow] <= 0.40)) * 100,
            median=float(np.median(r[slow])) * 100,
            p90=float(np.percentile(r[slow], 90)) * 100,
            mre_slow=float(r[slow].max()) * 100,
            regret=float((t[pi].sum() - t[ti].sum()) / max(t[ti].sum(), 1e-12)) * 100,
        ))
        # accumulate per-candidate error for the diagnostic
        for j, rel in zip(te[slow], r[slow]):
            worst.setdefault(j, []).append(rel)
    df = pd.DataFrame(rows)
    diag = pd.DataFrame([
        dict(op=cands[j].op, dims=cands[j].dims, variant=cands[j].variant,
             median_err=float(np.median(v)) * 100, n=len(v))
        for j, v in worst.items()]).sort_values('median_err', ascending=False)
    return df, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/bench_median_full.csv')
    ap.add_argument('--seeds', type=int, default=20)
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    print(f'ACCEPTANCE REPORT -- {len(cands)} candidates, {S.shape[1]} sessions')
    print('=' * 72)

    results = []
    for fs in ('v2', 'v3'):
        for mdl in ('huber', 'gbm'):
            df, diag = evaluate(cands, S, fs, mdl, seeds=args.seeds)
            k = int((df.band40 >= BAR_BAND40).sum())
            lo, hi = wilson(k, len(df))
            results.append(dict(config=f'{fs}/{mdl}',
                                band40=df.band40.median(), band40_sd=df.band40.std(),
                                pass_k=k, pass_n=len(df), pass_lo=lo, pass_hi=hi,
                                median=df['median'].median(),
                                p90=df.p90.median(),
                                regret=df.regret.median(),
                                mre=df.mre_slow.median(), diag=diag))

    print(f'\n{"config":10s} {"band40":>7s} {"sd":>5s} {"median":>8s} '
          f'{"p90":>7s} {"regret":>8s} {"MRE":>8s} {"passes":>9s} {"verdict":>9s}')
    print('-' * 78)
    for r in results:
        ok_band = r['band40'] >= BAR_BAND40
        ok_reg = r['regret'] <= BAR_REGRET
        verdict = 'PASS' if (ok_band and ok_reg) else 'FAIL'
        print(f'{r["config"]:10s} {r["band40"]:6.2f}% {r["band40_sd"]:5.2f} '
              f'{r["median"]:7.2f}% {r["p90"]:6.1f}% {r["regret"]:7.1f}% '
              f'{r["mre"]:7.1f}% {r["pass_k"]:4d}/{r["pass_n"]:<4d} {verdict:>9s}')

    print(f'\nbars: band40 >= {BAR_BAND40:.0f}%  and  top-10 regret <= {BAR_REGRET:.0f}%')
    print('band40 sd is the draw-to-draw spread of the metric itself (+-2pp),')
    print('which is why the bar can be stated as a threshold at all.')
    best = max(results, key=lambda r: r['band40'])
    print(f'best: {best["config"]} at {best["band40"]:.2f}% band40')

    print(f'\nDIAGNOSTIC -- worst kernels for {best["config"]}')
    print('(MRE_slow is kept for this: it names the kernels to fix)')
    d = best['diag'].head(8)
    print(f'{"op":7s} {"dims":>4s} {"variant":10s} {"median err":>11s} {"n":>4s}')
    for _, r in d.iterrows():
        print(f'{r.op:7s} {int(r.dims):4d} {r.variant:10s} '
              f'{r["median_err"]:10.1f}% {int(r.n):4d}')

    pd.DataFrame([{k: v for k, v in r.items() if k != 'diag'} for r in results]) \
        .to_csv('results_acceptance_report.csv', index=False)
    print('\n[saved] results_acceptance_report.csv')


if __name__ == '__main__':
    main()
