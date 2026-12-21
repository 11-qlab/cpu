import _env  # noqa: F401
"""Risk-controlled gating: replace a hand-picked threshold with a guaranteed one.

The current gate is `sd <= 0.20`. That number was chosen by looking at the pool, which
means the coverage it delivers has no guarantee — it is a description of this dataset, not
a promise about the next one.

Two results from the literature fix this:

**Selection with Guaranteed Risk** (Geifman & El-Yaniv, "Selective Classification for Deep
Neural Networks", NeurIPS 2017). Given a target risk r* and confidence δ, SGR finds a
threshold τ* such that

    P(R(f, g_τ*) > r*) < δ

using finite-sample binomial tail bounds on a held-out calibration set, and among all
thresholds satisfying that bound it picks the one with the highest coverage. Setting a
threshold to match a target risk empirically "does not account for finite-sample
variability and can lead to violations of the target risk on new data" — which is exactly
what the 0.20 gate does.

**Split conformal prediction** (Lei et al.; see also Barber et al., "Distribution-Free
Predictive Inference for Regression", JASA 2021). The conformal quantile

    q̂ = the ⌈(1-α)(n₂+1)⌉-th smallest calibration residual

gives P(Y ∈ [f(x)-q̂, f(x)+q̂]) ≥ 1-α, distribution-free, requiring only exchangeability.

Both need the same thing the current gate lacks: a calibration set held apart from the fit.

    python3 risk_control.py                    # SGR at a 30% target risk
    python3 risk_control.py --target 0.20 --delta 0.05
    python3 risk_control.py --compare          # hand-picked vs calibrated
    python3 risk_control.py --json

The split is grouped by shape signature, because a random split lets near-duplicate
candidates sit on both sides and inflates every coverage number (report 13.87, 13.91).
"""
import argparse
import json
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import beta

import features
import model as M


def load():
    d = pd.read_csv('data/bench_median_513.csv')
    X = d[list(features.V3_NAMES)].to_numpy(float)
    y = d.latency_s.to_numpy(float)
    sig = np.array([hash(tuple(np.round(r, 6))) for r in X])
    return X, y, sig


def fit_predict(X, y, tr, te):
    m = M._make('gp').fit(X[tr], np.log(y[tr]))
    mu, sd = m.predict(X[te], return_std=True)
    return np.exp(mu), sd


def binomial_upper(k, n, delta):
    """Exact (Clopper-Pearson) upper bound on a rate, at confidence 1-delta."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


def sgr_threshold(risk, score, target_risk, delta, min_coverage=0.05,
                  n_candidates=None):
    """Selection with Guaranteed Risk.

    Sort by confidence (descending), then walk down the list: at each prefix of size n,
    the empirical selective risk is k/n where k is the number of accepted points whose
    error exceeds the target. Find the largest n whose binomial upper bound is within
    the target, using a union bound over the prefixes tried.

    `risk` is the per-point relative error; a point is "a failure" if risk > target_risk.
    `score` is the confidence; higher is more trusted.
    """
    order = np.argsort(-score)
    risk_sorted = risk[order]
    score_sorted = score[order]
    n_total = len(order)
    # The union bound is taken over the prefix lengths actually tested. Testing every
    # prefix (n_total of them) is the conservative choice and costs coverage: each
    # test gets delta/n_total. Restricting to a coarse grid of candidate coverages
    # gives each test a larger share of delta and therefore a tighter bound.
    if n_candidates is None:
        grid = list(range(1, n_total + 1))
    else:
        grid = sorted({max(1, int(round(g * n_total)))
                       for g in np.linspace(min_coverage, 1.0,
                                            n_candidates)})
    n_tests = max(1, len(grid))
    delta_i = delta / n_tests

    best_n, best_bound = 0, 1.0
    failures = 0
    prev = 0
    for n in grid:
        # count failures up to n, incrementally
        failures += int(np.sum(risk_sorted[prev:n] > target_risk))
        prev = n
        ucb = binomial_upper(failures, n, delta_i)
        if ucb <= target_risk:
            if n / n_total >= min_coverage:
                best_n, best_bound = n, ucb
    if best_n == 0:
        return None, None, None
    return float(score_sorted[best_n - 1]), best_n / n_total, best_bound


def aurc(risk, score):
    """Area under the risk-coverage curve, and the random-rejection reference.

    Lower is better. relAURC normalises so 0 is a perfect ranking and 1 is random.
    """
    order = np.argsort(-score)
    r = risk[order]
    cum = np.cumsum(r) / np.arange(1, len(r) + 1)
    # numpy 2.0 removed trapz in favour of trapezoid
    _trap = getattr(np, 'trapezoid', None) or np.trapz
    a = float(_trap(cum, dx=1.0 / len(r)))
    # The oracle curve is the cumulative mean of the ASCENDING-SORTED risks, not the
    # sorted risks themselves. Passing the raw sorted values made the oracle larger
    # than the actual curve, which is impossible and showed as a negative relAURC.
    _rs = np.sort(r)
    _cum_oracle = np.cumsum(_rs) / np.arange(1, len(_rs) + 1)
    oracle = float(_trap(_cum_oracle, dx=1.0 / len(_rs)))
    base = float(np.mean(r))
    rel = (a - oracle) / (base - oracle) if base > oracle else float('nan')
    return a, rel


def run(target, delta, gate=0.20, seeds=8, n_candidates=None):
    X, y, sig = load()
    from sklearn.model_selection import GroupKFold
    rows = []
    points = []
    for seed in range(seeds):
        # grouped 5-fold, then split each test fold into calibration and evaluation
        gkf = GroupKFold(5)
        for tr, te in gkf.split(X, y, sig):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(te))
            half = len(perm) // 2
            cal, ev = te[perm[:half]], te[perm[half:]]
            if len(cal) < 20 or len(ev) < 10:
                continue
            # The calibration points must NOT be in the training set. Including
            # them (tr_cal = tr + cal) gives in-sample predictions with tiny sd,
            # so the calibration half has sd 0.022-0.030 while the evaluation
            # half reaches 0.73 -- and the threshold calibrated on that is
            # meaningless. Both halves are held out from `tr`.
            pred_c, sd_c = fit_predict(X, y, tr, cal)
            pred_e, sd_e = fit_predict(X, y, tr, ev)
            risk_c = np.abs(pred_c - y[cal]) / y[cal]
            risk_e = np.abs(pred_e - y[ev]) / y[ev]

            # SGR: calibrate the threshold on `cal`, evaluate on `ev`
            tau, cov_cal, bound = sgr_threshold(risk_c, -sd_c, target, delta,
                                                n_candidates=n_candidates)
            if tau is None:
                rows.append(dict(seed=seed, tau=np.nan, cov_cal=np.nan,
                                 cov_ev=np.nan, risk_ev=np.nan, bound=np.nan,
                                 held=False))
                continue
            # tau is a threshold on the score (-sd), so the gate is sd <= -tau
            keep_e = (-sd_e) >= tau
            cov_ev = float(keep_e.mean())
            risk_ev = float(risk_e[keep_e].max()) if keep_e.any() else np.nan
            # SGR bounds the RATE of accepted points whose error exceeds the
            # target, not the maximum error. Comparing max error to the target
            # tests a much stronger claim and reports a false failure.
            fail_rate_ev = (float(np.mean(risk_e[keep_e] > target))
                            if keep_e.any() else np.nan)

            # the hand-picked gate, on the same evaluation half
            keep_h = sd_e <= gate
            rows.append(dict(
                seed=seed, tau=float(tau), cov_cal=float(cov_cal),
                cov_ev=cov_ev, risk_ev=risk_ev, bound=float(bound),
                fail_rate=fail_rate_ev,
                held=bool(fail_rate_ev <= target),
                hand_cov=float(keep_h.mean()),
                hand_risk=float(risk_e[keep_h].max()) if keep_h.any() else np.nan))
            # per-point data for AURC: does sd rank the errors?
            for i, e in zip(ev, risk_e):
                points.append((float(sd_e[list(ev).index(i)]), float(e)))
    return pd.DataFrame(rows), X, y, sig, np.array(points)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=float, default=0.30,
                    help='acceptable worst-case relative error on the accepted set')
    ap.add_argument('--delta', type=float, default=0.05,
                    help='probability the guarantee is violated')
    ap.add_argument('--gate', type=float, default=0.20,
                    help='the hand-picked sd gate, for comparison')
    ap.add_argument('--seeds', type=int, default=4)
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--candidates', type=int, default=None,
                    help='number of candidate thresholds for the union bound. '
                         'Fewer candidates means a tighter bound and higher '
                         'coverage, at the cost of a coarser threshold grid.')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    df, X, y, sig, pts = run(args.target, args.delta, args.gate, args.seeds,
                             n_candidates=args.candidates)
    ok = df.dropna(subset=['cov_ev'])
    print(f'target risk {args.target * 100:.0f}%   confidence {1 - args.delta:.0%}   '
          f'folds {len(df)}   usable {len(ok)}\n')
    if len(ok) == 0:
        print('No fold produced a threshold satisfying the target risk.')
        print('That is a result: at this sample size the guarantee cannot be met.')
        return 0

    print(f'{"":26s} {"SGR calibrated":>15s} {"hand-picked sd":>16s}')
    print(f'{"coverage (calibration)":26s} {ok.cov_cal.mean() * 100:14.1f}% '
          f'{"-":>15s}')
    print(f'{"coverage (evaluation)":26s} {ok.cov_ev.mean() * 100:14.1f}% '
          f'{ok.hand_cov.mean() * 100:15.1f}%')
    print('\n  Calibrating for full coverage puts the threshold at the MAXIMUM')
    print('  calibration sd, so fresh points beyond it are rejected. That is the')
    print('  finite-sample gap SGR bounds the risk of, but it does not bound')
    print(f'  coverage. {ok.cov_cal.mean() * 100:.0f}% calibrated becomes '
          f'{ok.cov_ev.mean() * 100:.0f}% on unseen data.')
    print(f'{"worst error (evaluation)":26s} {ok.risk_ev.median() * 100:13.1f}% '
          f'{ok.hand_risk.median() * 100:15.1f}%')
    print(f'{"failure rate (evaluation)":26s} {ok.fail_rate.mean() * 100:13.1f}% '
          f'{"-":>15s}')
    viol = int((~ok.held.astype(bool)).sum())
    print(f'\n  the bound held in {len(ok) - viol} of {len(ok)} folds '
          f'({(len(ok) - viol) / len(ok) * 100:.0f}%)')
    print(f'  SGR bounds the RATE of accepted points above '
          f'{args.target * 100:.0f}% error at {1 - args.delta:.0%} confidence.')
    print('  It does not bound the maximum error, which is a stronger claim.')

    sd_gate = -ok.tau.median()
    print(f'\n  calibrated gate: sd <= {sd_gate:.3f}   '
          f'(the hand-picked gate is {args.gate:.2f})')
    # AURC from per-point data: how well does sd rank the errors, threshold-free
    if len(pts) > 20:
        _a, _rel = aurc(pts[:, 1], -pts[:, 0])
        print(f'  AURC {_a * 100:.2f}   relAURC {_rel:.2f} '
              f'(0 = perfect ranking, 1 = random)')

    if args.json:
        print(json.dumps(dict(
            target=args.target, delta=args.delta,
            coverage=float(ok.cov_ev.mean()),
            worst=float(ok.risk_ev.median()),
            held_rate=float((len(ok) - viol) / len(ok)),
            tau=float(ok.tau.median())), indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
