import _env  # noqa: F401
"""Bound the failure rate of active label selection.

A claim like "active selection never fails" is only strong if it comes with a
bound. This runs N independent trials per cell and reports the Clopper-Pearson
one-sided 95% upper bound on the failure rate, so the claim can be stated as
"failed in 0 of N trials, so the failure rate is at most X% at 95% confidence"
rather than as an anecdote.

Writes results_active_selection.json.
"""
import json
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import beta

import features
import generate_candidates as G
import model as M
import schema
import shortlist as SL


def trial(Z, y, seed, k, mode, shortlist=20):
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(y)))
    lab, pool = order[:10], order[10:]
    while len(lab) < k and pool:
        if mode == 'random':
            pick = pool.pop(0)
        else:
            L = np.array(lab)
            P = np.array(pool)
            m = M._make('gp').fit(Z[L], np.log(y[L]))
            _mu, sd = m.predict(Z[P], return_std=True)
            if mode == 'uncertainty':
                pick = pool.pop(int(np.argmax(sd)))
            else:
                d = ((Z[P][:, None, :] - Z[L][None, :, :]) ** 2).sum(-1).min(1)
                pick = pool.pop(int(np.argmax(d)))
        lab.append(pick)
    L = np.array(lab)
    P = np.array(pool)
    m = M._make('gp').fit(Z[L], np.log(y[L]))
    pk = P[np.argsort(np.exp(m.predict(Z[P])))[:shortlist]]
    best = min(y[pk].min(), y[L].min())
    return (best - y.min()) / y.min() * 100


def main():
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    schema.set_machine('neoverse_v2')
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    X = d[list(features.V3_NAMES)].to_numpy(float)
    y = d.latency_s.to_numpy(float)
    floor, _ = SL.at_floor(cands, y)
    X, y = X[~floor], y[~floor]
    Z = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))

    out = {}
    print(f'{n_trials} trials per cell, floor-excluded, {len(y)} candidates\n')
    print(f'{"k":>4s} {"mode":12s} {"failures":>12s} {"95% UB":>9s} '
          f'{"median":>8s} {"max":>8s}')
    for k in (40, 100):
        for mode in ('random', 'uncertainty', 'diversity'):
            r = np.array([trial(Z, y, s, k, mode) for s in range(n_trials)])
            fails = int(np.sum(r > 1e-9))
            ub = float(beta.ppf(0.95, fails + 1, n_trials - fails)) \
                if fails < n_trials else 1.0
            out[f'k{k}_{mode}'] = dict(
                n=n_trials, failures=fails, ub95=ub * 100,
                median=float(np.median(r)), mean=float(np.mean(r)),
                max=float(r.max()))
            print(f'{k:4d} {mode:12s} {fails:5d}/{n_trials:<6d} '
                  f'{ub * 100:8.2f}% {np.median(r):7.2f}% {r.max():7.1f}%')
            sys.stdout.flush()

    with open('results_active_selection.json', 'w') as f:
        json.dump(out, f, indent=2)
    print('\n[saved] results_active_selection.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
