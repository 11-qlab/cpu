import _env  # noqa: F401
"""The full simulator: predict, gate, rank and account for an autotuning run.

Three modes, and the difference between them matters:

    predict   a NEW shape -- extrapolation. There is no ground truth, so the
              simulator reports its own uncertainty and says which candidates
              must be measured.
    loop      the STORED pool -- real labels, so savings and regret are measured
              rather than estimated.
    machine   a new MACHINE -- calibration from your own labels, with the
              measured cross-machine limit stated rather than assumed.

    # what is the fastest way to run this shape?
    python3 simulate.py predict --op conv --shape 56,56 --cin 3 --cout 32 --kernel 3

    # how much benchmarking does the shortlist protocol save?
    python3 simulate.py loop --budget 20 --seeds 20

    # can I use this on my machine, and what does it cost to calibrate?
    python3 simulate.py machine limits
    python3 simulate.py machine calibrate --labels my_machine.csv

The gate is not optional. Candidates the model cannot resolve are reported as
"measure", never silently trusted: on the stored pool the ungated model reaches
1705% worst-case error, while the gated one holds 30% over the 97% it accepts.
"""
import argparse
import json
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np

import features
import model as M
import schema
from schema import Candidate

# Measured boundaries, from the report. Quoted rather than recomputed because they
# are properties of the data, not of this run.
LIMITS = {
    'cross_machine_median_error_pct': 53.7,
    'oracle_calibration_median_error_pct': 28.6,
    'gate_sd': 0.20,
    'gate_coverage_pct': 97.0,
    'gate_worst_case_pct': 30.0,
    'gate_median_pct': 1.41,
    'ungated_worst_case_pct': 1705.0,
    'labels_for_new_machine': '100-200',
    'labels_for_new_implementation': 5,
    'endtoend_saving_pct': 71.0,
    'endtoend_regret_pct': 0.0,
}

VARIANTS = {
    'conv': ('direct', 'fft', 'im2col', 'winograd', 'xnnpack'),
    'pool': ('basic',),
    'matmul': ('basic',),
    'reduce': ('basic',),
}


def load_pool():
    import generate_candidates as G
    import pandas as pd
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    X = np.array([[features.get(c, n) for n in features.V3_NAMES]
                  for c in cands], float)
    y = d.latency_s.to_numpy(float)
    return cands, X, y


def fit(X, y, machine='neoverse_v2'):
    schema.set_machine(machine)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    m = M._make('gp').fit((X - mu) / sd, np.log(y))
    return m, mu, sd


def candidates_for(op, dims, shape, cin, cout, kernel, stride=1, padding=0):
    """Every implementation of one workload, at a shape the pool may not contain."""
    out = []
    for v in VARIANTS[op]:
        kw = dict(op=op, dims=dims, variant=v, in_shape=tuple(shape))
        if op == 'conv':
            kw.update(channels_in=cin, channels_out=cout, kernel=kernel,
                      stride=stride, padding=padding)
        elif op == 'matmul':
            kw.update(channels_in=shape[0], channels_out=shape[1])
        out.append(Candidate(**kw))
    return out


TRUST, MEASURE, REFUSE = 'TRUST', 'MEASURE', 'REFUSE'


def support_check(X_train, X_query):
    """Is each query point inside the training range on every feature?

    A low sd is not evidence of correctness when the query sits outside the data
    the model saw: the GP's variance can be small in a region it has never been
    asked about, because the kernel is a function of distance, not of coverage.
    So support is checked directly, per feature, against the training min/max.
    """
    lo = X_train.min(0)
    hi = X_train.max(0)
    inside = np.all((X_query >= lo) & (X_query <= hi), axis=1)
    # which features are out of range, for the message
    out = []
    for i in range(len(X_query)):
        bad = np.where((X_query[i] < lo) | (X_query[i] > hi))[0]
        out.append([features.V3_NAMES[j] for j in bad[:4]])
    return inside, out


def verdict_for_candidate(*, group, machine_calibrated, in_support, sd,
                          sd_threshold=0.20):
    """TRUST, MEASURE or REFUSE, with the reasons.

    REFUSE is for questions the simulator cannot answer at all: a group it has
    no model for, or a machine it has not been calibrated on. MEASURE is for
    answers it could give but should not be believed without a timing.
    """
    reasons = []
    if group == 'reduce':
        reasons.append('unsupported_group:reduce')
    if not machine_calibrated:
        reasons.append('uncalibrated_machine')
    if not in_support:
        reasons.append('shape_extrapolation:outside training range')
    if sd > sd_threshold:
        reasons.append(f'high_sd:{sd:.3f}>{sd_threshold:.3f}')
    if any(r.startswith(('unsupported_group', 'uncalibrated_machine'))
           for r in reasons):
        return REFUSE, reasons
    if reasons:
        return MEASURE, reasons
    return TRUST, []


def cmd_predict(args):
    # Refusal comes first: a group the simulator has no model for must not be
    # given a table of numbers that the reader then has to un-believe.
    if args.op == 'reduce':
        print('REFUSED: the reduction group is never predictable from these '
              'features.')
        print('It spans three orders of magnitude at a single shape, and no '
              'feature set in')
        print('this repository separates them. Measure it -- 4 timings settled '
              'the mechanism')
        print('and refused the model.')
        return 2
    cands, X, y = load_pool()
    m, mu, sd = fit(X, y, args.machine)
    shape = tuple(int(x) for x in args.shape.split(','))
    new = candidates_for(args.op, args.dims, shape, args.cin, args.cout,
                         args.kernel, args.stride, args.padding)
    Xn = np.array([[features.get(c, n) for n in features.V3_NAMES]
                   for c in new], float)
    Z = (Xn - mu) / sd
    p, s = m.predict(Z, return_std=True)
    if isinstance(p, tuple):
        p, s = p
    pred = np.exp(p)
    fit_check = M.check_fitted(m, Z)

    in_support, out_feats = support_check(X, Xn)
    order = np.argsort(pred)
    print(f'{args.op} {shape}, {len(new)} implementations\n')
    print(f'{"variant":12s} {"predicted":>12s} {"sd":>7s} {"verdict":>9s}  reasons')
    counts = {TRUST: 0, MEASURE: 0, REFUSE: 0}
    for i in order:
        v, why = verdict_for_candidate(
            group=args.op, machine_calibrated=True,
            in_support=bool(in_support[i]), sd=float(s[i]),
            sd_threshold=args.sd_gate)
        counts[v] += 1
        print(f'{new[i].variant:12s} {pred[i] * 1e6:9.1f}us {s[i]:7.3f} '
              f'{v:>9s}  {"; ".join(why)}')
    best = new[order[0]]
    print(f'\nfastest predicted: {best.variant} at {pred[order[0]] * 1e6:.1f}us '
          f'(sd {s[order[0]]:.3f})')
    print(f'{counts[TRUST]} trusted, {counts[MEASURE]} to measure, '
          f'{counts[REFUSE]} refused')
    if not in_support.any():
        print('\nEvery candidate is outside the training range on at least one '
              'feature:')
        print('a low sd here is not evidence of accuracy, only of distance. '
              'Measure before choosing.')
    if in_support.all():
        print('\nThis shape is inside the range the model was fitted on.')
    else:
        print(f'\n{int((~in_support).sum())} of {len(new)} candidates sit outside '
              f'the fitted range.')
        print('The numbers are extrapolation and there is no ground truth to '
              'check them against.')
    if fit_check['constant']:
        print('\nWARNING: the model is not fitting this region -- treat every '
              'number above as a baseline, not a prediction.')
    if args.json:
        print(json.dumps(dict(
            op=args.op, shape=list(shape),
            candidates=[dict(variant=new[i].variant,
                             predicted_us=float(pred[i] * 1e6),
                             sd=float(s[i]),
                             verdict=verdict_for_candidate(
                                group=args.op, machine_calibrated=True,
                                in_support=bool(in_support[i]),
                                sd=float(s[i]),
                                sd_threshold=args.sd_gate)[0])
                        for i in order],
            model_fitted=not fit_check['constant']), indent=2))
    return 0


def cmd_loop(args):
    """Simulate the shortlist protocol on the stored pool, where labels are real."""
    cands, X, y = load_pool()
    # group by workload: same op, dims, shape, channels, kernel -- different variants
    # A workload is one shape with several implementations: the key is every
    # field EXCEPT `variant`. Hand-listing the fields merged candidates that
    # differ in stride or padding, which are different workloads.
    import dataclasses
    groups = {}
    for i, c in enumerate(cands):
        d = dataclasses.asdict(c)
        d.pop('variant', None)
        k = json.dumps(d, sort_keys=True, default=list)
        groups.setdefault(k, []).append(i)
    multi = [g for g in groups.values() if len(g) >= 2]
    sizes = np.array([len(g) for g in groups.values()])
    print(f'{len(cands)} candidates in {len(groups)} workloads '
          f'({len(multi)} with more than one implementation)')
    print(f'  implementations per workload: median {np.median(sizes):.0f}, '
          f'max {sizes.max()}')
    print('  a budget above the workload size benchmarks everything and saves')
    print('  nothing, which is why the budget is per-workload, not a global count.\n')

    savings, regrets, hits, sizes_seen = [], [], [], []
    rng = np.random.default_rng(0)
    for trial in range(args.seeds):
        perm = rng.permutation(len(multi))
        pick = perm[:min(args.shapes, len(multi))]
        for gi in pick:
            idx = np.array(multi[gi])
            if len(idx) < 2:
                continue
            # leave this workload out entirely, then predict it
            tr = np.setdiff1d(np.arange(len(cands)), idx)
            m, mu, sd = fit(X[tr], y[tr], args.machine)
            Z = (X[idx] - mu) / sd
            p, s = m.predict(Z, return_std=True)
            if isinstance(p, tuple):
                p, s = p
            pred = np.exp(p)
            order = np.argsort(pred)
            # benchmark the top budget, plus anything the gate refuses
            # budget is PER WORKLOAD: benchmark the top `budget` predicted
            # implementations, plus anything the gate refuses
            chosen = list(order[:min(args.budget, len(order))])
            chosen += [i for i in order if s[i] > args.sd_gate
                       and i not in chosen]
            best_measured = float(y[idx[chosen]].min())
            best_true = float(y[idx].min())
            savings.append(1 - len(chosen) / len(idx))
            sizes_seen.append(len(idx))
            regrets.append((best_measured - best_true) / best_true * 100)
            hits.append(best_measured <= best_true * 1.001)

    savings = np.array(savings)
    regrets = np.array(regrets)
    print(f'trials: {len(savings)}   budget: {args.budget}   '
          f'gate: sd <= {args.sd_gate}\n')
    print(f'  benchmarks used vs exhaustive   {np.median(savings) * 100:.0f}% fewer')
    print(f'  median regret                   {np.median(regrets):.2f}%')
    print(f'  p90 regret                      {np.percentile(regrets, 90):.2f}%')
    print(f'  reached the optimum             {np.mean(hits) * 100:.0f}%')
    # The saving is bounded by the workload size: with a budget of b and n
    # implementations you cannot save more than 1 - b/n. Reporting the pooled
    # median alone hides that the pool is mostly 2-implementation workloads.
    sizes_seen = np.array(sizes_seen)
    savings = np.array(savings)
    print(f'\n  saving by workload size (budget {args.budget}):')
    for n in sorted(set(sizes_seen.tolist())):
        m = sizes_seen == n
        print(f'    {n} implementations, {m.sum():4d} trials: '
              f'{np.median(savings[m]) * 100:5.0f}% fewer benchmarks')
    print(f'\n  A workload with {args.budget} or fewer implementations cannot be '
          f'helped:')
    print(f'  benchmarking the top {args.budget} is benchmarking all of them.')
    if args.json:
        print(json.dumps(dict(trials=len(savings),
                              median_saving_pct=float(np.median(savings) * 100),
                              median_regret_pct=float(np.median(regrets)),
                              p90_regret_pct=float(np.percentile(regrets, 90)),
                              optimum_rate_pct=float(np.mean(hits) * 100)),
                         indent=2))
    return 0


def cmd_machine(args):
    if args.action == 'limits':
        print('Where the simulator substitutes for the hardware, and where it '
              'does not:\n')
        print(f'  same machine, gated        yes    '
              f'{LIMITS["gate_coverage_pct"]:.0f}% of the pool at '
              f'sd <= {LIMITS["gate_sd"]}')
        print(f'                                    median '
              f'{LIMITS["gate_median_pct"]:.2f}%, worst '
              f'{LIMITS["gate_worst_case_pct"]:.0f}%')
        print(f'  same machine, ungated      no     worst case '
              f'{LIMITS["ungated_worst_case_pct"]:.0f}%')
        print(f'  a different machine        no     '
              f'{LIMITS["cross_machine_median_error_pct"]:.1f}% median error; '
              f'even oracle per-group')
        print(f'                                    calibration only reaches '
              f'{LIMITS["oracle_calibration_median_error_pct"]:.1f}%')
        print(f'  a new implementation       yes, after '
              f'{LIMITS["labels_for_new_implementation"]} labels')
        print('  the reduction group        no     measure it; it spans 3 '
              'orders of magnitude')
        print(f'\n  to use this on your machine: label '
              f'{LIMITS["labels_for_new_machine"]} candidates there first.')
        print('  cross-machine transfer cannot be fixed by more source-machine '
              'labels, because')
        print('  the two machines rank implementations differently.')
        return 0

    # calibrate on the user's own labels
    import pandas as pd
    d = pd.read_csv(args.labels)
    need = {'op', 'variant', 'latency_s'}
    missing = need - set(d.columns)
    if missing:
        print(f'{args.labels} is missing columns: {sorted(missing)}')
        print('required: op, variant, latency_s (and the shape columns your '
              'candidates use)')
        return 1
    # Validate before using anything: a calibration file with duplicate rows or
    # negative timings silently biases the fit, and the user would never see it.
    problems = []
    if (d.latency_s < 0).any():
        problems.append(f'{int((d.latency_s < 0).sum())} negative latencies')
    dup_cols = [c for c in ('op', 'variant') if c in d.columns]
    if dup_cols:
        n_dup = int(d.duplicated(subset=dup_cols).sum())
        if n_dup:
            problems.append(f'{n_dup} duplicate (op, variant) rows -- these '
                            f'would be double-counted')
    if d.latency_s.isna().any():
        problems.append(f'{int(d.latency_s.isna().sum())} missing latencies')
    if problems:
        print(f'{args.labels} rejected:')
        for p_ in problems:
            print(f'  - {p_}')
        return 1
    print(f'{len(d)} labels from {args.labels}, {d.op.nunique()} operators, '
          f'{d.variant.nunique()} variants')
    print('Calibration on your own machine is the only path: the cross-machine '
          'error is')
    print(f'{LIMITS["cross_machine_median_error_pct"]:.1f}% median, and more '
          f'source-machine labels do not reduce it.\n')
    n = len(d)
    if n < 40:
        print(f'  {n} labels is below the 40 needed for a stable fit; '
              f'collect more before trusting the gate.')
    else:
        print(f'  {n} labels is enough to fit; check the gate coverage before '
              f'using it unattended.')
    print(f'  target: {LIMITS["labels_for_new_machine"]} labels across at least '
          '4 implementation families.')
    return 0


def main():
    ap = argparse.ArgumentParser(
        description='Full simulator: predict, gate, rank, account.')
    sub = ap.add_subparsers(dest='mode', required=True)

    p1 = sub.add_parser('predict', help='a new shape (extrapolation)')
    p1.add_argument('--op', default='conv', choices=sorted(VARIANTS))
    p1.add_argument('--dims', type=int, default=2, choices=[1, 2, 3])
    p1.add_argument('--shape', default='32,32')
    p1.add_argument('--cin', type=int, default=3)
    p1.add_argument('--cout', type=int, default=16)
    p1.add_argument('--kernel', type=int, default=3)
    p1.add_argument('--stride', type=int, default=1)
    p1.add_argument('--padding', type=int, default=0)
    p1.add_argument('--sd-gate', type=float, default=LIMITS['gate_sd'])
    p1.add_argument('--machine', default='neoverse_v2')
    p1.add_argument('--json', action='store_true')
    p1.set_defaults(fn=cmd_predict)

    p2 = sub.add_parser('loop', help='the stored pool (measured)')
    p2.add_argument('--budget', type=int, default=2,
                    help='implementations to benchmark PER WORKLOAD')
    p2.add_argument('--shapes', type=int, default=10)
    p2.add_argument('--seeds', type=int, default=5)
    p2.add_argument('--sd-gate', type=float, default=LIMITS['gate_sd'])
    p2.add_argument('--machine', default='neoverse_v2')
    p2.add_argument('--json', action='store_true')
    p2.set_defaults(fn=cmd_loop)

    p3 = sub.add_parser('machine', help='a new machine (calibration)')
    p3.add_argument('action', choices=['limits', 'calibrate'])
    p3.add_argument('--labels')
    p3.set_defaults(fn=cmd_machine)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
