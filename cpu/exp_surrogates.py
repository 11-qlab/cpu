import _env  # noqa: F401
"""Systematic surrogate comparison, including the approaches that lose.

Negative results are recorded deliberately: knowing which surrogate families do
NOT work on this pool is as useful as knowing which does, and it stops the next
person retrying them.

Every candidate is scored on the same splits as the incumbent (GBM on log
latency), so the comparison is paired. Paired win counts are given because a
median difference alone hides how often the ordering flips.

    python3 exp_surrogates.py
"""
import argparse

import numpy as np
import pandas as pd

import schema
import simulate_full as SF

from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def registry():
    """name -> (factory, target transform)."""
    def gp():
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(1e-2),
            normalize_y=True, alpha=1e-6, random_state=0))

    return {
        'gbm_log (incumbent)': (lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
            random_state=0), 'log'),
        'gbm_raw_target': (lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9,
            random_state=0), 'raw'),
        'gbm_deep': (lambda: GradientBoostingRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.9,
            random_state=0), 'log'),
        'random_forest': (lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1), 'log'),
        'extra_trees': (lambda: ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1), 'log'),
        'huber': (lambda: make_pipeline(StandardScaler(),
                                        HuberRegressor(max_iter=5000)), 'log'),
        'ridge': (lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)), 'log'),
        'knn_k5': (lambda: make_pipeline(StandardScaler(),
                                         KNeighborsRegressor(n_neighbors=5,
                                                             weights='distance')), 'log'),
        'mlp': (lambda: make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), max_iter=2000, random_state=0)), 'log'),
        'gp': (gp, 'log'),
    }


def score(mk, mode, Xtr, ytr, Xte, yte):
    y = np.log(ytr) if mode == 'log' else ytr
    m = mk().fit(Xtr, y)
    p = m.predict(Xte)
    p = np.exp(p) if mode == 'log' else p
    p = np.clip(p, 1e-9, None)
    r = np.abs(p - yte) / yte
    kk = min(20, len(yte))
    pi, ti = np.argsort(p)[:kk], np.argsort(yte)[:kk]
    return (float(np.median(r)) * 100, float(np.mean(r <= 0.40)) * 100,
            float((yte[pi].sum() - yte[ti].sum()) / yte[ti].sum()) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--train', type=int, default=320)
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    med = np.median(S, axis=1)
    X = SF.matrix(cands, 'v3')
    reg = registry()

    out = {}
    for name, (mk, mode) in reg.items():
        rows = []
        for s in range(args.seeds):
            idx = np.random.default_rng(s).permutation(len(X))
            tr, te = idx[:args.train], idx[args.train:]
            rows.append(score(mk, mode, X[tr], med[tr], X[te], med[te]))
        out[name] = np.array(rows)

    base = out['gbm_log (incumbent)']
    print(f'{args.train} training labels, {args.seeds} splits\n')
    print(f'{"surrogate":20s} {"median":>8s} {"band40":>8s} {"regret":>8s} '
          f'{"wins (median)":>14s} {"wins (regret)":>13s}  verdict')
    print('-' * 92)
    rows = []
    for name, v in out.items():
        if name == 'gbm_log (incumbent)':
            continue
        wm = int((v[:, 0] < base[:, 0]).sum())
        wr = int((v[:, 2] < base[:, 2]).sum())
        # a win is only called when it beats the incumbent on most splits
        good = (wm >= 0.75 * args.seeds) and (wr >= 0.75 * args.seeds)
        bad = (wm <= 0.25 * args.seeds) and (wr <= 0.25 * args.seeds)
        verdict = 'BETTER' if good else ('WORSE' if bad else 'no clear difference')
        print(f'{name:20s} {np.median(v[:,0]):7.2f}% {np.median(v[:,1]):7.2f}% '
              f'{np.median(v[:,2]):7.1f}% {wm:9d}/{args.seeds} {wr:8d}/{args.seeds}  {verdict}')
        rows.append(dict(surrogate=name, median=float(np.median(v[:, 0])),
                         band40=float(np.median(v[:, 1])),
                         regret=float(np.median(v[:, 2])),
                         wins_median=wm, wins_regret=wr, verdict=verdict))
    b = out['gbm_log (incumbent)']
    print(f'{"gbm_log (incumbent)":20s} {np.median(b[:,0]):7.2f}% '
          f'{np.median(b[:,1]):7.2f}% {np.median(b[:,2]):7.1f}% '
          f'{"":>15s} {"":>14s}  baseline')

    print('\nA verdict of BETTER/WORSE requires winning at least 75% of the')
    print('paired splits on BOTH median error and regret. Anything between is')
    print('recorded as no clear difference rather than rounded to a winner.')
    pd.DataFrame(rows).to_csv('results_surrogates.csv', index=False)
    print('\n[saved] results_surrogates.csv')


if __name__ == '__main__':
    main()
