import _env  # noqa: F401
"""Can the surrogate be used for this compute? A decision, with reasons.

    python3 can_surrogate.py --op conv --dims 2 --shape 32,32 --cin 3 --cout 16 --kernel 3
    python3 can_surrogate.py --op matmul --M 512 --N 512 --K 512

It answers four questions and says which one failed:

  1. Is this op/variant in the fitted pool at all?
  2. Is the shape inside the covered range?
  3. Does the model's own uncertainty clear the gate?
  4. Does the prediction stay monotonic in work against a neighbouring shape?

Any "no" means measure rather than trust. A "yes" on all four means the number is
usable for this pool and this machine.
"""
import argparse
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np

# Import the heavy libraries at module level, before any data is loaded. Importing
# sklearn after pandas has read a parquet fragments memory and raises
# "failed to map segment from shared object" under a 1.6 GB cap. Third time this
# class of bug has appeared in this project.
import coverage as CV
import features
import model as M
import schema
from schema import Candidate

GATE = 0.20


def coverage():
    """Bounds of the fitted pool, per op/variant."""
    import pandas as pd
    import generate_candidates as G
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    out = {}
    for c in cands:
        key = f'{c.op}/{c.variant}'
        b = out.setdefault(key, dict(dims=set(), work=[], cin=[], cout=[],
                                     kernel=[]))
        b['dims'].add(c.dims)
        b['work'].append(2.0 * c.M * c.N * c.K if c.op == 'matmul'
                         else int(np.prod(c.in_shape)))
        b['cin'].append(c.channels_in)
        b['cout'].append(c.channels_out)
        b['kernel'].append(c.kernel)
    for b in out.values():
        b['work'] = (min(b['work']), max(b['work']))
        for k in ('cin', 'cout', 'kernel'):
            b[k] = (min(b[k]), max(b[k]))
        b['dims'] = sorted(b['dims'])
    return out


def work_of(c):
    return 2.0 * c.M * c.N * c.K if c.op == 'matmul' else int(np.prod(c.in_shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--op', default='conv')
    ap.add_argument('--dims', type=int, default=2)
    ap.add_argument('--shape', default='32,32')
    ap.add_argument('--cin', type=int, default=None)
    ap.add_argument('--cout', type=int, default=None)
    ap.add_argument('--kernel', type=int, default=None)
    ap.add_argument('--M', type=int, default=None)
    ap.add_argument('--N', type=int, default=None)
    ap.add_argument('--K', type=int, default=None)
    ap.add_argument('--machine', default='neoverse_v2')
    args = ap.parse_args()

    # Reject arguments that do not apply to the chosen op. Silently ignoring
    # --M on a conv invocation looks like it worked and did nothing, which is the
    # worst of both.
    # None means "not supplied", so no default value has to be hardcoded here.
    # Hardcoding them was the first version's bug: it compared against cout=32
    # while this script's default was 16, and rejected every matmul invocation.
    _mdefaults = any(v is not None for v in (args.M, args.N, args.K))
    _cdefaults = any(v is not None for v in (args.cin, args.cout, args.kernel))
    if args.op != 'matmul' and _mdefaults:
        ap.error(f'--M/--N/--K apply to matmul only, but --op is {args.op!r}. '
                 'Use --op matmul, or drop them.')
    if args.op == 'matmul' and _cdefaults:
        ap.error('--cin/--cout/--kernel apply to conv/pool/reduce, but --op is '
                 'matmul. Drop them.')

    args.cin = 3 if args.cin is None else args.cin
    args.cout = (16 if 'can_surrogate' in __file__ else 32) \
        if args.cout is None else args.cout
    args.kernel = 3 if args.kernel is None else args.kernel
    args.M = 128 if args.M is None else args.M
    args.N = 128 if args.N is None else args.N
    args.K = 128 if args.K is None else args.K

    schema.set_machine(args.machine)
    pass

    if args.op == 'matmul':
        c = Candidate(op='matmul', dims=2, variant='basic',
                      in_shape=(args.M, args.N), M=args.M, N=args.N, K=args.K)
        variants = [c]
        label = f'matmul {args.M}x{args.N}x{args.K}'
    else:
        variants = ['direct'] if args.dims == 3 else (
            ['direct', 'fft'] if args.dims == 1
            else ['direct', 'im2col', 'winograd', 'xnnpack'])
        shape = [int(x) for x in str(args.shape).split(',')]
        variants = [Candidate(op=args.op, dims=args.dims, variant=v,
                              in_shape=tuple(shape), channels_in=args.cin,
                              channels_out=args.cout, kernel=args.kernel)
                    for v in variants]
        label = f'{args.op}{args.dims}d {args.shape} cin={args.cin} ' \
                f'cout={args.cout} k={args.kernel}'

    print(f'{label}\n')
    verdicts = []
    import pandas as pd
    import generate_candidates as G
    d = pd.read_csv('data/bench_median_513.csv')
    by = {x.key(): x for x in G.generate()}
    pool = [by[k] for k in d.key]
    X = np.array([[features.get(x, n) for n in features.V3_NAMES]
                  for x in pool], float)
    mu_f = X.mean(0)
    sd_f = X.std(0)
    sd_f[sd_f == 0] = 1
    m = M._make('gp').fit((X - mu_f) / sd_f, np.log(d.latency_s.to_numpy(float)))

    for c in variants:
        xc = np.array([[features.get(c, n) for n in features.V3_NAMES]], float)
        mu, sd = m.predict((xc - mu_f) / sd_f, return_std=True)
        sd = float(sd[0])
        r = CV.check(c, sd=sd, gate=GATE)
        ok = r['prediction_authorized']
        status = r['status']
        print(f'  {c.variant:10s} {np.exp(mu[0]) * 1e6:8.1f}us  sd {sd:.3f}  '
              f'{status:18s} {"PREDICT" if ok else "MEASURE"}')
        for why in r['reasons']:
            print(f'             - {why}')
        if not ok:
            print(f'             action: {r["action"]}')
        verdicts.append(ok)

    n_ok = sum(verdicts)
    print(f'\n  {n_ok} of {len(verdicts)} variants usable without measuring.')
    if n_ok < len(verdicts):
        print('  For the rest, benchmark -- the surrogate ranks but does not '
              'calibrate outside its range.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
