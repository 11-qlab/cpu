import _env  # noqa: F401
"""Test at the candidate level, not the split level.

Repeated random splits are not independent draws (they overlap), so a split-level
test needs the Nadeau-Bengio correction and its width depends on how many splits
you happened to run. The independent unit is the *candidate*: 477 of them, each
predicted out-of-fold many times.

Design:
  - RepeatedKFold(5 folds x R repeats) gives every candidate many out-of-fold
    predictions with no overlap in any single fit
  - each candidate is scored inside +-40% by majority vote across its repeats
  - configurations are compared with McNemar on the paired binary outcomes,
    which has no J to choose and needs no overlap correction

Multiplicity: with ~15 comparisons the Bonferroni threshold is 0.05/15.

    python3 exp_candidate_test.py
"""
import argparse
from math import erfc, sqrt

import numpy as np
import pandas as pd

import acceptance_report as AR
import schema
import simulate_full as SF

from sklearn.model_selection import RepeatedKFold


def oof_band(cands, med, fs, mdl, repeats=10, band=0.40):
    """Per-candidate fraction of out-of-fold predictions inside +-band."""
    X = SF.matrix(cands, fs)
    acc = np.zeros(len(X))
    cnt = np.zeros(len(X))
    rkf = RepeatedKFold(n_splits=5, n_repeats=repeats, random_state=0)
    for tr, te in rkf.split(X):
        m = AR.model(mdl).fit(X[tr], np.log(med[tr]))
        r = np.abs(np.exp(m.predict(X[te])) - med[te]) / med[te]
        acc[te] += (r <= band).astype(float)
        cnt[te] += 1
    return acc / cnt


def mcnemar(a, b):
    """Paired binary comparison. a, b are boolean arrays."""
    b_only = int((b & ~a).sum())
    a_only = int((a & ~b).sum())
    n = b_only + a_only
    if n == 0:
        return dict(b_only=0, a_only=0, chi2=0.0, p=1.0)
    chi2 = (abs(b_only - a_only) - 1) ** 2 / n
    return dict(b_only=b_only, a_only=a_only, chi2=chi2,
                p=erfc(sqrt(chi2 / 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--baseline', default='v2/huber')
    ap.add_argument('--comparisons', type=int, default=15)
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    med = np.median(S, axis=1)
    print(f'{len(cands)} candidates, {args.repeats} x 5-fold out-of-fold\n')

    frac = {}
    for fs, mdl in (('v2', 'huber'), ('v2', 'gbm'), ('v3', 'huber'), ('v3', 'gbm')):
        frac[f'{fs}/{mdl}'] = oof_band(cands, med, fs, mdl, repeats=args.repeats)

    thr = 0.05 / args.comparisons
    print(f'{"config":10s} {"band40":>8s}   paired against {args.baseline}')
    print('-' * 62)
    base = frac[args.baseline] >= 0.5
    rows = []
    for k, f in frac.items():
        ind = f >= 0.5
        line = f'{k:10s} {ind.mean()*100:7.2f}%'
        if k != args.baseline:
            r = mcnemar(base, ind)
            sig = 'YES' if r['p'] < thr else 'no'
            line += (f'   +{int(ind.sum()-base.sum()):3d} net  '
                     f'b={r["b_only"]:3d} c={r["a_only"]:3d} '
                     f'chi2={r["chi2"]:5.2f} p={r["p"]:.5f}  {sig}')
            rows.append(dict(config=k, **r, sig=r['p'] < thr,
                             net_candidates=int(ind.sum() - base.sum())))
        print(line)

    print(f'\nBonferroni threshold for {args.comparisons} comparisons: '
          f'p < {thr:.5f}')
    print('\nThe candidate is the independent unit, so no overlap correction is')
    print('needed and there is no split count to choose. This is the test that')
    print('should decide the comparison; the split-level one is underpowered.')
    pd.DataFrame(rows).to_csv('results_candidate_test.csv', index=False)
    print('\n[saved] results_candidate_test.csv')


if __name__ == '__main__':
    main()
