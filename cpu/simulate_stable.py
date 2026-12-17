import _env  # noqa: F401
"""A simulation with statistics that survive scrutiny.

Corrected after review. Five errors in the previous version:

  1. Wilson CI used n = splits x sessions. The five sessions of one split share
     the same holdout and the same predictions, so the independent unit is the
     SPLIT. n is now the number of splits.
  2. IQR columns were labelled as if they were confidence intervals. They are
     labelled IQR now.
  3. "Sessions needed" was computed from the split sd, so it was really splits
     needed; it also used 1.96 sigma, which is ~50% power. Comparisons need the
     factor 2 for two arms, and 80% power needs 2.8 sigma.
  4. The session-vs-split ratio compared a half-range of 5 draws (~1.16 sigma)
     against an sd of a 5-session mean. Both are now sds.
  5. If a session had no slow kernels, `one_cell` skipped it and the per-split
     matrix came out ragged. Splits are now kept only if complete.

And one that invalidates significance claims: **repeated random splits overlap
heavily, so they are not independent draws.** The Nadeau-Bengio correction
(Nadeau & Bengio, 2003) replaces sd/sqrt(J) with

    sqrt((1/J + n_test/n_train) * var(d))

which at a 30% holdout and J splits widens the interval by sqrt(1 + 0.43*J) --
about 3x at 20 splits and 4.3x at 40. More splits makes it WIDER, because the
draws become more redundant. All paired intervals here are corrected.

    python3 simulate_stable.py
"""
import argparse
import itertools

import numpy as np
import pandas as pd

import schema
import simulate_full as SF

METRICS = ['band40', 'median', 'p95_slow', 'regret', 'mre_slow']
HOLDOUT = 0.30


def cells(cands, S, fs, mdl, splits):
    """One row per split, all sessions averaged. Ragged splits are dropped."""
    X = SF.matrix(cands, fs)
    n_sess = S.shape[1]
    rows = []
    for s in range(splits):
        got = SF.one_cell(X, S, s, mdl)
        if len(got) != n_sess:          # a session had no slow kernel
            continue
        rows.append({m: float(np.mean([c[m] for c in got])) for m in METRICS}
                    | {'split': s})
    return pd.DataFrame(rows).set_index('split')


def nb_se(d, J, holdout=HOLDOUT):
    """Nadeau-Bengio corrected standard error of a mean difference.

    d      per-split differences
    J      number of splits (kept for clarity; equals len(d) after filtering)
    """
    ratio = holdout / (1.0 - holdout)
    return float(np.sqrt((1.0 / J + ratio) * d.var(ddof=1)))


def naive_se(d, J):
    return float(d.std(ddof=1) / np.sqrt(J))


def paired(a, b, m, z=1.96):
    """Paired difference b - a, with both the naive and the corrected CI."""
    d = (b[m] - a[m]).to_numpy()
    J = len(d)
    sn, sc = naive_se(d, J), nb_se(d, J, HOLDOUT)
    return dict(diff=float(d.mean()), naive=z * sn, nb=z * sc, J=J)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h) * 100, min(1.0, c + h) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', type=int, default=40)
    ap.add_argument('--baseline', default='v2/huber')
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    print(f'{len(cands)} candidates, {S.shape[1]} sessions, '
          f'{args.splits} splits (unit of independence = split)\n')

    per = {}
    for fs, mdl in itertools.product(('v2', 'v3'), ('huber', 'gbm')):
        per[f'{fs}/{mdl}'] = cells(cands, S, fs, mdl, args.splits)

    # ---- 1. each configuration, mean over splits with a CI on the MEAN
    print('MEAN OVER SPLITS, 95% CI (n = splits)')
    print(f'{"config":10s} ' + ' '.join(f'{m:>15s}' for m in METRICS))
    print('-' * (11 + 16 * len(METRICS)))
    for k, df in per.items():
        out = []
        for m in METRICS:
            v = df[m]
            ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
            out.append(f'{v.mean():8.2f}+-{ci:5.2f}')
        print(f'{k:10s} ' + ' '.join(f'{o:>15s}' for o in out))
    print('  (+- is a 95% CI on the mean, not an IQR)')

    # ---- 2. paired, naive vs corrected
    base = per[args.baseline]
    print(f'\nPAIRED vs {args.baseline}: naive vs Nadeau-Bengio')
    print(f'{"config":10s} {"metric":10s} {"diff":>8s} {"naive":>8s} '
          f'{"N-B":>8s} {"survives":>9s}')
    print('-' * 58)
    surv = {}
    for k, df in per.items():
        if k == args.baseline:
            continue
        for m in METRICS:
            r = paired(base, df, m)
            ok = abs(r['diff']) > r['nb']
            surv[(k, m)] = ok
            print(f'{k:10s} {m:10s} {r["diff"]:+8.2f} {r["naive"]:8.2f} '
                  f'{r["nb"]:8.2f} {"YES" if ok else "no":>9s}')

    print('\n  The N-B interval is {:.1f}x the naive one at J={}. More splits'
          .format(np.sqrt(1 + (HOLDOUT / (1 - HOLDOUT)) * args.splits), args.splits))
    print('  makes it wider, not narrower: the draws overlap more.')

    # ---- 3. what this design can resolve, at 80% power
    print('\nDETECTABLE DIFFERENCE AT 80% POWER (2.8 sigma, N-B corrected)')
    print(f'{"metric":10s} {"best N-B se":>12s} {"min diff":>9s} '
          f'{"splits for 2pp":>15s}')
    for m in METRICS:
        ses = [nb_se((per[b][m] - per[a][m]).to_numpy(),
                     len(per[a])) for a, b in itertools.combinations(per, 2)]
        best = float(np.min(ses))
        n2 = int(np.ceil((2.8 * best / 2.0) ** 2))
        print(f'{m:10s} {best:12.2f} {2.8 * best:9.2f} {n2:15d}')

    print('\nReading: a claim is only supported if its diff exceeds the N-B')
    print('interval. With repeated 30% holdouts that is a high bar, and most')
    print('of the differences reported earlier do not clear it.')

    rows = []
    for k, df in per.items():
        for m in METRICS:
            rows.append(dict(config=k, metric=m, mean=df[m].mean(),
                             iqr_lo=df[m].quantile(.25), iqr_hi=df[m].quantile(.75)))
    pd.DataFrame(rows).to_csv('results_stable_simulation.csv', index=False)
    pd.DataFrame([{'config': k, 'metric': m, 'survives': v}
                  for (k, m), v in surv.items()]) \
        .to_csv('results_significance.csv', index=False)
    print('\n[saved] results_stable_simulation.csv, results_significance.csv')


if __name__ == '__main__':
    main()
