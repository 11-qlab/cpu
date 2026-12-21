import _env  # noqa: F401
"""Does prediction uncertainty become informative as per-operator data grows?

§13.82 found the GPU model's sd does not track error (Spearman +0.268) and that gating
on it changes nothing. That is a fact about the current 104 cells. It is not evidence
that the gate would work at 20 shapes per operator, and the report said so too
confidently -- the 20-shape figure was a design target, never a measured threshold.

This script asks the question the claim depends on:

    as the number of training shapes per operator grows, does
    Spearman(sd, |error|) rise above zero?

Two outcomes with different fixes:

    rho rises with n      -> the gate is a data problem; collect more shapes
    rho stays near zero   -> the gate is a mechanism problem; GP posterior sd does
                             not represent error on this population, and more of the
                             same data will not fix it

    python3 gpu_uncertainty_scaling.py
    python3 gpu_uncertainty_scaling.py --json

Design notes:
  - splits are grouped by problem, so near-identical shapes never straddle the split
  - each (n, seed) draws a different training subset; results are medians over seeds
  - the held-out set is every problem not in training for that operator, so it shrinks
    as n grows; the error metrics are therefore not comparable across n in absolute
    terms, but the CORRELATION is, because it is computed within one held-out set
"""
import argparse
import json
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import model as M


def load():
    import gpu_hierarchical as GH
    df = GH.load('shaped')
    X = GH.workload_features(df)
    return df, X


def run_point(df, X, n_per_op, seed, min_holdout=2):
    """Train with n_per_op shapes per operator, predict the held-out problems."""
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for op, sub in df.groupby('op'):
        idx = sub.index.to_numpy()
        if len(idx) < n_per_op + min_holdout:
            continue
        perm = rng.permutation(len(idx))
        tr_idx.extend(idx[perm[:n_per_op]])
        te_idx.extend(idx[perm[n_per_op:]])
    if len(tr_idx) < 20 or len(te_idx) < 5:
        return None
    tr = df.loc[tr_idx]
    te = df.loc[te_idx]
    i_tr = np.array([df.index.get_loc(i) for i in tr_idx])
    i_te = np.array([df.index.get_loc(i) for i in te_idx])

    import gpu_hierarchical as GH
    base_tr = GH.level_predict(2, tr, tr)
    base_te = GH.level_predict(2, te, te)
    resid = np.log(tr.ref_ms / tr.best_ms) - np.log(base_tr)
    mu, sd = X[i_tr].mean(0), X[i_tr].std(0)
    sd[sd == 0] = 1
    m = M._make('gp').fit((X[i_tr] - mu) / sd, resid)
    p, s = m.predict((X[i_te] - mu) / sd, return_std=True)
    if isinstance(p, tuple):
        p, s = p
    pred = te.ref_ms.to_numpy(float) / np.exp(np.log(base_te) + p)
    true = te.best_ms.to_numpy(float)
    err = np.abs(pred - true) / true * 100
    return dict(n=n_per_op, seed=seed, err=err, sd=np.asarray(s),
                n_train=len(tr_idx), n_test=len(te_idx))


def summarise(points):
    rows = []
    for n in sorted({p['n'] for p in points}):
        grp = [p for p in points if p['n'] == n]
        rho = [spearmanr(p['sd'], p['err']).correlation for p in grp]
        rho = [r for r in rho if np.isfinite(r)]
        errs = np.concatenate([p['err'] for p in grp])
        sds = np.concatenate([p['sd'] for p in grp])
        # error in the low- and high-uncertainty halves, pooled over seeds
        q = np.median(sds)
        lo = errs[sds <= q]
        hi = errs[sds > q]
        rows.append(dict(
            n=n,
            seeds=len(grp),
            n_train=int(np.median([p['n_train'] for p in grp])),
            n_test=int(np.median([p['n_test'] for p in grp])),
            median_err=float(np.median(errs)),
            p90_err=float(np.percentile(errs, 90)),
            rho_median=float(np.median(rho)) if rho else float('nan'),
            rho_lo=float(np.min(rho)) if rho else float('nan'),
            rho_hi=float(np.max(rho)) if rho else float('nan'),
            err_low_sd=float(np.median(lo)) if len(lo) else float('nan'),
            err_high_sd=float(np.median(hi)) if len(hi) else float('nan'),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    df, X = load()
    sizes = [4, 8, 12, 16, 20, 30, 40]
    per_op = df.groupby('op').size()
    print(f'{len(df)} cells, {df.op.nunique()} operators\n')
    print('cells available per operator:')
    print('  ' + ', '.join(f'{o}={c}' for o, c in per_op.sort_values().items()))
    feasible = [n for n in sizes if (per_op >= n + 2).any()]
    print(f'\nfeasible training sizes (at least one operator can supply n+2): '
          f'{feasible}')

    points = []
    for n in feasible:
        for seed in range(args.seeds):
            r = run_point(df, X, n, seed)
            if r:
                points.append(r)
    rows = summarise(points)

    print(f'\n{"n/op":>5s} {"seeds":>6s} {"train":>6s} {"test":>5s} '
          f'{"med err":>8s} {"p90":>8s} {"rho":>7s} {"rho range":>14s} '
          f'{"err|low sd":>11s} {"err|high sd":>12s}')
    for r in rows:
        print(f'{r["n"]:5d} {r["seeds"]:6d} {r["n_train"]:6d} {r["n_test"]:5d} '
              f'{r["median_err"]:7.1f}% {r["p90_err"]:7.1f}% '
              f'{r["rho_median"]:+7.3f} '
              f'[{r["rho_lo"]:+.2f},{r["rho_hi"]:+.2f}] '
              f'{r["err_low_sd"]:10.1f}% {r["err_high_sd"]:11.1f}%')

    # the decision this experiment exists to make
    rhos = [r['rho_median'] for r in rows if np.isfinite(r['rho_median'])]
    print()
    if not rhos:
        print('No feasible point: the dataset is too small to sweep.')
    elif max(rhos) < 0.4:
        print(f'rho never exceeds {max(rhos):+.2f} at any feasible n.')
        print('This is a MECHANISM problem, not a data problem: the gate does not')
        print('appear as data grows, so collecting more of the same will not create')
        print('it. The uncertainty method itself needs replacing -- ensemble')
        print('disagreement, distance-to-training or conformal are the candidates.')
    else:
        print(f'rho reaches {max(rhos):+.2f}: the gate does improve with data.')
        print('This is a DATA problem; more shapes per operator is the fix.')

    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
