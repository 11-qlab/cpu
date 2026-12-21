import _env  # noqa: F401
"""Selective risk: does rejecting distant workloads actually improve predictions?

Distance-to-training showed rho = +0.153, the best of three uncertainty mechanisms and
the only one whose halves separated. That is a lead, not a gate. The question that
decides whether it has practical value:

    at matched coverage, does rejecting the most distant predictions
    beat rejecting random ones?

Without the random control the answer is always yes: discarding any samples raises the
apparent quality, because the population shrank. The control is the experiment.

    python3 gpu_selective_risk.py
    python3 gpu_selective_risk.py --within     # distance within the operator only
    python3 gpu_selective_risk.py --json

Distance is computed against training data only. The target latency of a validation
workload is never used to build its distance, and the threshold is never chosen from the
test labels -- both would leak.
"""
import argparse
import json
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np

from scipy.spatial import cKDTree


def load():
    import gpu_hierarchical as GH
    df = GH.load('shaped').reset_index(drop=True)
    X = GH.workload_features(df)
    return df, X


def distances(df, X, i_tr, i_te, mode='cross'):
    """Distance from each test point to the training set.

    mode='cross'  -- against the whole training set
    mode='within' -- against that operator's training rows only (falls back to cross
                     when the operator has no training rows)
    """
    mu, sd = X[i_tr].mean(0), X[i_tr].std(0)
    sd[sd == 0] = 1
    Ztr, Zte = (X[i_tr] - mu) / sd, (X[i_te] - mu) / sd
    if mode == 'cross':
        d, _ = cKDTree(Ztr).query(Zte, k=1)
        return d
    ops_tr = df.iloc[i_tr].op.to_numpy()
    ops_te = df.iloc[i_te].op.to_numpy()
    out = np.full(len(i_te), np.nan)
    for op in np.unique(ops_te):
        m_tr = ops_tr == op
        m_te = ops_te == op
        if m_tr.sum() >= 3:
            d, _ = cKDTree(Ztr[m_tr]).query(Zte[m_te], k=1)
        else:
            d, _ = cKDTree(Ztr).query(Zte[m_te], k=1)
        out[m_te] = d
    return out


def one_fold(df, X, seed, mode):
    """One grouped split: half of each operator trains, the rest is held out."""
    rng = np.random.default_rng(seed)
    tr_i, te_i = [], []
    for op, sub in df.groupby('op'):
        idx = sub.index.to_numpy()
        if len(idx) < 4:
            continue
        perm = rng.permutation(len(idx))
        k = max(2, len(idx) // 2)
        tr_i.extend(idx[perm[:k]])
        te_i.extend(idx[perm[k:]])
    if len(tr_i) < 20 or len(te_i) < 8:
        return None

    import gpu_hierarchical as GH
    import model as M
    i_tr, i_te = np.array(tr_i), np.array(te_i)
    tr, te = df.iloc[i_tr], df.iloc[i_te]
    btr = GH.level_predict(2, tr, tr)
    bte = GH.level_predict(2, te, te)
    resid = (np.log(tr.ref_ms.to_numpy(float) / tr.best_ms.to_numpy(float))
             - np.log(btr))
    mu, sd = X[i_tr].mean(0), X[i_tr].std(0)
    sd[sd == 0] = 1
    m = M._make('gp').fit((X[i_tr] - mu) / sd, resid)
    p = m.predict((X[i_te] - mu) / sd)
    if isinstance(p, tuple):
        p = p[0]
    pred = te.ref_ms.to_numpy(float) / np.exp(np.log(bte) + p)
    true = te.best_ms.to_numpy(float)
    err = np.abs(pred - true) / true * 100
    d = distances(df, X, i_tr, i_te, mode)
    return err, d


def risk_curve(err, dist, coverages):
    """Median error among the closest `coverage` fraction."""
    order = np.argsort(dist)
    out = []
    for c in coverages:
        k = max(1, int(round(c * len(order))))
        out.append(float(np.median(err[order[:k]])))
    return np.array(out)


def random_curve(err, coverages, rng, reps=200):
    out = np.zeros((reps, len(coverages)))
    for r in range(reps):
        order = rng.permutation(len(err))
        for j, c in enumerate(coverages):
            k = max(1, int(round(c * len(order))))
            out[r, j] = np.median(err[order[:k]])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--within', action='store_true',
                    help='distance within the operator only')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    df, X = load()
    mode = 'within' if args.within else 'cross'
    coverages = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]

    curves, randoms, rhos = [], [], []
    for seed in range(args.seeds):
        r = one_fold(df, X, seed, mode)
        if r is None:
            continue
        err, d = r
        curves.append(risk_curve(err, d, coverages))
        randoms.append(random_curve(err, coverages,
                                    np.random.default_rng(seed)))
        from scipy.stats import spearmanr
        rho = spearmanr(d, err).correlation
        if np.isfinite(rho):
            rhos.append(rho)
    if not curves:
        print('no feasible fold')
        return 1

    curves = np.array(curves)
    randoms = np.array(randoms)          # (folds, reps, coverages)
    print(f'distance mode: {mode}   folds: {len(curves)}   '
          f'seeds: {args.seeds}\n')
    print(f'{"coverage":>9s} {"distance":>10s} {"random":>9s} '
          f'{"random 5-95%":>16s} {"beats random":>13s}')
    rows = []
    for j, c in enumerate(coverages):
        dm = float(np.median(curves[:, j]))
        rm = float(np.median(randoms[:, :, j]))
        lo, hi = np.percentile(randoms[:, :, j], [5, 95])
        # fraction of folds where distance beats the median random draw
        wins = float(np.mean(curves[:, j] < randoms[:, :, j].mean(1)))
        flag = 'YES' if dm < lo else ('no' if dm > hi else 'within noise')
        print(f'{c:9.2f} {dm:9.1f}% {rm:8.1f}% '
              f'{lo:7.1f}-{hi:5.1f}% {flag:>13s}')
        rows.append(dict(coverage=c, distance=dm, random=rm,
                         rand_lo=float(lo), rand_hi=float(hi),
                         beats_random=flag, win_rate=wins))

    print(f'\nSpearman(distance, error) over folds: median '
          f'{np.median(rhos):+.3f}, range [{min(rhos):+.2f}, {max(rhos):+.2f}]')
    ok = sum(1 for r in rows if r['beats_random'] == 'YES')
    print(f'\ncoverage points where distance beats the random 5th percentile: '
          f'{ok} of {len(rows)}')
    if ok == 0:
        print('Distance does not beat random rejection at any coverage.')
        print('The signal seen in rho is not usable for selective prediction.')
    elif ok == len(rows):
        print('Distance beats random rejection at every coverage tested.')
    else:
        print('Distance helps at some coverages only; report the curve, not a')
        print('single threshold.')

    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
