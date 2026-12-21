import _env  # noqa: F401
"""Calibrate the surrogate on a new machine: emit the plan, then ingest the results.

The external check (§13.94) showed the gate is a property of a calibrated
population: on ViperBench it accepted 0% of predictions, because its threshold
belonged to an ARM64 pool. A new machine therefore needs its own labels before
the surrogate says anything trustworthy about it.

This is the whole loop, in two commands:

    # 1. emit what to measure
    python3 measure_plan.py --n 150 -o my_machine.csv

    # 2. time each row on YOUR machine, fill the latency_s column
    #    (any harness: time.perf_counter around the call, median of >= 5 runs)

    # 3. ingest and see whether it calibrated
    python3 measure_plan.py --ingest my_machine.csv

The plan is stratified so every operator family and every implementation is
represented, and the shapes span the range rather than clustering. A plan that
measured 150 near-identical shapes would calibrate a level and nothing else.

What "calibrated" means here, and what it does not:

  it does     fit the model on your labels and report accuracy, ranking and
              gate coverage ON YOUR DATA
  it does not  guarantee the gate will hold on shapes you did not measure. The
              coverage number it prints is descriptive, exactly like the one in
              the report -- §13.92/13.93 showed what happens when that
              distinction is lost.
"""
import argparse
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

import features
import model as M
import schema

COLS = ['op', 'dims', 'in_shape', 'variant', 'kernel', 'channels_in',
        'channels_out', 'stride', 'padding', 'latency_s']


def row_of(c):
    return dict(op=c.op, dims=c.dims, in_shape=','.join(str(x) for x in c.in_shape),
                variant=getattr(c, 'variant', ''), kernel=getattr(c, 'kernel', ''),
                channels_in=getattr(c, 'channels_in', ''),
                channels_out=getattr(c, 'channels_out', ''),
                stride=getattr(c, 'stride', ''), padding=getattr(c, 'padding', ''),
                latency_s='')


def emit(n, out):
    """A stratified plan: every (op, variant) represented, shapes spread out."""
    import generate_candidates as G
    cands = list(G.generate())
    groups = {}
    for c in cands:
        groups.setdefault((c.op, getattr(c, 'variant', '?')), []).append(c)

    per = max(1, n // len(groups))
    picked = []
    for key, g in sorted(groups.items()):
        # spread within the group by input size rather than sampling at random,
        # so the plan covers the range instead of clustering in the middle
        g = sorted(g, key=lambda c: int(np.prod(c.in_shape)))
        idx = np.linspace(0, len(g) - 1, min(per, len(g))).astype(int)
        picked.extend(g[i] for i in sorted(set(idx.tolist())))
    # top up to n by taking the largest remaining shapes
    if len(picked) < n:
        have = {id(c) for c in picked}
        rest = [c for c in cands if id(c) not in have]
        rest.sort(key=lambda c: -int(np.prod(c.in_shape)))
        picked.extend(rest[:n - len(picked)])

    df = pd.DataFrame([row_of(c) for c in picked], columns=COLS)
    df.to_csv(out, index=False)
    print(f'wrote {len(df)} candidates to {out}\n')
    print('  coverage of the plan:')
    for key, g in sorted(groups.items()):
        n_p = int(((df.op == key[0]) & (df.variant == key[1])).sum())
        print(f'    {key[0]:8s} {key[1]:10s} {n_p:3d} of {len(g):3d} available')
    print('\n  next: time each row on your machine, fill the latency_s column.')
    print('  Use the median of at least 5 runs after a warm-up; a single timing')
    print('  carries the harness noise into every number downstream.')
    print(f'  then: python3 measure_plan.py --ingest {out}')
    return 0


def ingest(path):
    d = pd.read_csv(path)
    if 'latency_s' not in d.columns:
        print(f'{path} has no latency_s column'); return 1
    d['latency_s'] = pd.to_numeric(d['latency_s'], errors='coerce')
    n_all = len(d)
    d = d.dropna(subset=['latency_s'])
    if len(d) < n_all:
        print(f'{n_all - len(d)} rows have no latency and are skipped')
    if (d.latency_s <= 0).any():
        print('rejected: non-positive latencies'); return 1
    if len(d) < 40:
        print(f'only {len(d)} labels. Below ~40 the fit is unstable and the gate')
        print('coverage is not worth reading. Collect more.')
        return 1

    # rebuild candidates from the rows
    from schema import Candidate
    cands = []
    for r in d.itertuples():
        shape = tuple(int(x) for x in str(r.in_shape).split(','))
        kw = dict(op=r.op, dims=int(r.dims), variant=str(r.variant),
                  in_shape=shape)
        for f in ('kernel', 'channels_in', 'channels_out', 'stride', 'padding'):
            v = getattr(r, f)
            if pd.notna(v) and str(v) != '':
                kw[f] = int(v)
        try:
            cands.append(Candidate(**kw))
        except TypeError as e:
            print(f'could not rebuild a candidate from {r.op}/{r.variant}: {e}')
            return 1
    X = np.array([[features.get(c, n) for n in features.V3_NAMES]
                  for c in cands], float)
    y = d.latency_s.to_numpy(float)

    print(f'\n{len(y)} labels, {d.op.nunique()} operators, '
          f'{d.variant.nunique()} implementations\n')

    # leave one workload out
    keys = (d.op.astype(str) + '|' + d.variant.astype(str) + '|' +
            d.in_shape.astype(str)).to_numpy()
    errs, sds = [], []
    for k in np.unique(keys):
        te = keys == k
        tr = ~te
        if tr.sum() < 30 or te.sum() < 1:
            continue
        m = M._make('gp').fit(X[tr], np.log(y[tr]))
        mu, sd = m.predict(X[te], return_std=True)
        errs.extend(np.abs(np.exp(mu) - y[te]) / y[te] * 100)
        sds.extend(sd)
    if not errs:
        print('no workload had enough training data left to evaluate')
        return 1
    errs, sds = np.array(errs), np.array(sds)
    keep = sds <= 0.20
    print('leave one workload out on YOUR data:')
    print(f'  median error       {np.median(errs):.1f}%')
    print(f'  p90 error          {np.percentile(errs, 90):.1f}%')
    print(f'  within 2x          {np.mean(errs <= 100) * 100:.0f}%')
    print(f'  gate sd <= 0.20    covers {keep.mean() * 100:.0f}%, '
          f'worst accepted {errs[keep].max() if keep.any() else float("nan"):.1f}%')
    from scipy.stats import spearmanr
    rho = spearmanr(sds, errs).correlation
    print(f'  Spearman(sd, err)  {rho:+.3f}')
    print()
    if not keep.any():
        print('  The gate accepts nothing on this data: the model is not fitting')
        print('  these shapes. Check that the shapes overlap what the plan')
        print('  sampled, and that the timings are steady.')
    elif rho < 0.1:
        print('  sd does not rank the errors here. Use the predictions as a')
        print('  ranking and measure the top few; do not trust a point value.')
    else:
        print('  sd carries signal on this data; the gate is usable at the')
        print('  coverage above, on these shapes only.')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('-o', '--out', default='calibration_plan.csv')
    ap.add_argument('--ingest', default=None)
    ap.add_argument('--machine', default='neoverse_v2')
    args = ap.parse_args()
    schema.set_machine(args.machine)
    return ingest(args.ingest) if args.ingest else emit(args.n, args.out)


if __name__ == '__main__':
    sys.exit(main())
