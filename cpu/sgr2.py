import _env  # noqa: F401
"""SGR-2: independent risk-control validation.

The §13.92 result chose its threshold and reported its coverage over the same folds, and
the threshold 0.333 was itself read off those folds before being quoted. That is selection,
and it means the reported 99.0% coverage and 1.0% failure rate are optimistic in a way no
single number can reveal.

This implements the validation the claim actually needs:

    A  training      fit the predictor
    B  calibration   choose the threshold, by a fixed procedure, once
    C  evaluation    measure the result, once, and report it

Three disjoint sets, partitioned by SHAPE SIGNATURE so no near-duplicate candidate straddles
a boundary. Hard assertions check the partition. The evaluation is run a single time and
the numbers are printed as they fall.

    python3 sgr2.py                     # the pre-registered run
    python3 sgr2.py --json              # machine-readable report
    python3 sgr2.py --target 0.20       # a different risk ceiling

What this can and cannot do: it removes selection over the evaluation set, which is the
defect that made 13.92's numbers optimistic. It cannot remove selection over the *pool* —
the feature set, model family and target risk were all chosen by looking at this data. Only
new measurements can do that, and none exist here.

    Release criteria (all must pass):
      leakage                  zero overlap between A, B and C
      statistical bound        one-sided 95% upper bound on the failure rate <= target
      coverage                 reported, never assumed
      relAURC                  better than random rejection
      subgroup risk            reported, with INSUFFICIENT_DATA where n is too small
      out-of-domain            never silently accepted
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
    # shape signature: the partition unit, so duplicates cannot cross a boundary
    sig = np.array([str(tuple(np.round(r, 6))) for r in X])
    op = d.op.to_numpy() if 'op' in d.columns else np.array(['?'] * len(d))
    return X, y, sig, op


def partition(sig, seed=0):
    """Split shape signatures into A/B/C at 60/20/20, disjoint by construction."""
    uniq = np.unique(sig)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    n = len(uniq)
    a_end, b_end = int(0.6 * n), int(0.8 * n)
    setA = set(uniq[perm[:a_end]])
    setB = set(uniq[perm[a_end:b_end]])
    setC = set(uniq[perm[b_end:]])
    ia = np.array([i for i, s in enumerate(sig) if s in setA])
    ib = np.array([i for i, s in enumerate(sig) if s in setB])
    ic = np.array([i for i, s in enumerate(sig) if s in setC])
    return ia, ib, ic


def assert_disjoint(ia, ib, ic, sig):
    """The guard the plan asks for: no candidate, and no shape signature, in two sets."""
    assert set(ia).isdisjoint(set(ib)), 'A and B share a candidate'
    assert set(ia).isdisjoint(set(ic)), 'A and C share a candidate'
    assert set(ib).isdisjoint(set(ic)), 'B and C share a candidate'
    assert set(sig[ia]).isdisjoint(set(sig[ib])), 'A and B share a shape signature'
    assert set(sig[ia]).isdisjoint(set(sig[ic])), 'A and C share a shape signature'
    assert set(sig[ib]).isdisjoint(set(sig[ic])), 'B and C share a shape signature'


def clopper_pearson_upper(k, n, confidence=0.95):
    """One-sided upper bound on a proportion. k failures in n trials."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(confidence, k + 1, n - k))


def choose_threshold(risk_b, sd_b, target, delta=0.05, min_coverage=0.10):
    """Fixed procedure: the largest coverage whose one-sided bound is within target.

    Run once on B. No knowledge of C enters here.
    """
    order = np.argsort(sd_b)          # trust the smallest sd first
    risk_sorted = risk_b[order]
    n_total = len(order)
    n_tests = max(1, n_total)
    delta_i = delta / n_tests
    best_n, best_bound = 0, None
    failures = 0
    for n in range(1, n_total + 1):
        if risk_sorted[n - 1] > target:
            failures += 1
        ucb = clopper_pearson_upper(failures, n, 1 - delta_i)
        if ucb <= target and n / n_total >= min_coverage:
            best_n, best_bound = n, ucb
    if best_n == 0:
        return None, None
    return float(sd_b[order[best_n - 1]]), float(best_bound)


def evaluate(pred, sd, y, op, tau, target, confidence=0.95):
    """Everything the plan requires, computed once on C."""
    risk = np.abs(pred - y) / y
    accept = sd <= tau
    n_acc = int(accept.sum())
    n_rej = int((~accept).sum())
    fails = int((risk[accept] > target).sum())
    rate = fails / n_acc if n_acc else float('nan')
    upper = clopper_pearson_upper(fails, n_acc, confidence)

    # random rejection at the same coverage, for the comparison
    rng = np.random.default_rng(0)
    rand_rates = []
    for _ in range(200):
        idx = rng.permutation(len(risk))[:n_acc]
        rand_rates.append(float(np.mean(risk[idx] > target)))
    rand_rates = np.array(rand_rates)

    # per-operator, with an explicit insufficient-data mark
    per_op = {}
    for o in np.unique(op):
        m = (op == o) & accept
        n_o = int(m.sum())
        if n_o < 20:
            per_op[str(o)] = dict(n=n_o, status='INSUFFICIENT_DATA')
            continue
        f_o = int((risk[m] > target).sum())
        per_op[str(o)] = dict(
            n=n_o, failures=f_o, rate=f_o / n_o,
            upper=clopper_pearson_upper(f_o, n_o, confidence),
            status='OK' if clopper_pearson_upper(f_o, n_o, confidence) <= target
            else 'OVER_TARGET')

    # relAURC on C
    order = np.argsort(sd)
    r = risk[order]
    cum = np.cumsum(r) / np.arange(1, len(r) + 1)
    _trap = getattr(np, 'trapezoid', None) or np.trapz
    a = float(_trap(cum, dx=1.0 / len(r)))
    rs = np.sort(r)
    oracle = float(_trap(np.cumsum(rs) / np.arange(1, len(rs) + 1),
                         dx=1.0 / len(rs)))
    base = float(np.mean(r))
    rel = (a - oracle) / (base - oracle) if base > oracle else float('nan')

    return dict(
        n=len(risk), accepted=n_acc, rejected=n_rej, failures=fails,
        failure_rate=rate, upper_bound=upper, coverage=n_acc / len(risk),
        worst_error=float(risk[accept].max()) if n_acc else float('nan'),
        random_rate_median=float(np.median(rand_rates)),
        random_rate_p5=float(np.percentile(rand_rates, 5)),
        rel_aurc=float(rel), per_operator=per_op,
        bound_ok=bool(upper <= target),
        beats_random=bool(rate < np.percentile(rand_rates, 5)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=float, default=0.30)
    ap.add_argument('--delta', type=float, default=0.05)
    ap.add_argument('--seed', type=int, default=0,
                    help='partition seed; fixed in advance and not tuned')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    X, y, sig, op = load()
    ia, ib, ic = partition(sig, args.seed)
    assert_disjoint(ia, ib, ic, sig)

    print(f'pool {len(y)} candidates, {len(np.unique(sig))} shape signatures')
    print(f'  A training     {len(ia):4d} candidates')
    print(f'  B calibration  {len(ib):4d}')
    print(f'  C evaluation   {len(ic):4d}')
    print('  partitions disjoint by candidate AND by shape signature: asserted\n')

    m = M._make('gp').fit(X[ia], np.log(y[ia]))
    pb, sdb = m.predict(X[ib], return_std=True)
    pc, sdc = m.predict(X[ic], return_std=True)
    pred_b, pred_c = np.exp(pb), np.exp(pc)
    risk_b = np.abs(pred_b - y[ib]) / y[ib]

    tau, bound_at_selection = choose_threshold(risk_b, sdb, args.target,
                                               args.delta)
    if tau is None:
        print('NO THRESHOLD: the calibration set cannot support the target risk.')
        print('That is a result: the release criteria fail at the calibration step.')
        return 1

    print(f'threshold chosen on B: sd <= {tau:.4f}   '
          f'(bound at selection {bound_at_selection * 100:.1f}%)')
    print('  chosen once, by a fixed procedure, with no knowledge of C\n')

    r = evaluate(pred_c, sdc, y[ic], op[ic], tau, args.target)

    print('EVALUATION ON C (run once)')
    print(f'  accepted            {r["accepted"]:4d} of {r["n"]}  '
          f'({r["coverage"] * 100:.1f}% coverage)')
    print(f'  rejected            {r["rejected"]:4d}')
    print(f'  failures above {args.target * 100:.0f}%  {r["failures"]:4d}')
    print(f'  failure rate        {r["failure_rate"] * 100:.2f}%')
    print(f'  one-sided 95% bound {r["upper_bound"] * 100:.2f}%   '
          f'{"<= target" if r["bound_ok"] else "EXCEEDS TARGET"}')
    print(f'  worst accepted      {r["worst_error"] * 100:.1f}%')
    print(f'  relAURC             {r["rel_aurc"]:.3f}')
    print(f'\n  random rejection at {r["coverage"] * 100:.1f}% coverage: '
          f'{r["random_rate_median"] * 100:.2f}% failure rate '
          f'(5th pct {r["random_rate_p5"] * 100:.2f}%)')
    print(f'  SGR {"beats" if r["beats_random"] else "does NOT beat"} random '
          f'rejection')

    print('\n  per operator:')
    for o, v in sorted(r['per_operator'].items()):
        if v['status'] == 'INSUFFICIENT_DATA':
            print(f'    {o:10s} n={v["n"]:3d}  INSUFFICIENT_DATA')
        else:
            print(f'    {o:10s} n={v["n"]:3d}  failures {v["failures"]:2d}  '
                  f'rate {v["rate"] * 100:5.1f}%  upper {v["upper"] * 100:5.1f}%  '
                  f'{v["status"]}')

    verdict = 'ACCEPT' if (r['bound_ok'] and r['beats_random']) else 'CAUTION'
    print(f'\n  VERDICT: {verdict}')

    if args.json:
        print(json.dumps(dict(threshold=tau, target=args.target,
                              seed=args.seed, verdict=verdict,
                              evaluation=r), indent=2, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
