import _env  # noqa: F401
"""Apply the surrogate to arbitrary matrix multiplies.

    python3 matmul_demo.py                 # predict a sweep of shapes
    python3 matmul_demo.py --bench         # also measure, and show the error
    python3 matmul_demo.py --sizes 32,64,128,256

The point is to show what the surrogate does for a family of matrix computes:
it predicts latency, it says how far to trust each prediction, and it ranks
shapes against the FLOPs-based rule of thumb that people actually use.

Coverage matters here. The pool contains matmul only for M, N, K in
{32, 64, 128}, so anything outside that is extrapolation and is flagged.
"""
import argparse
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np

import schema
from schema import Candidate


def fit():
    import pandas as pd
    import generate_candidates as G
    from point_simulator import PointSimulator
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    return PointSimulator().fit(cands, d.latency_s.to_numpy(float)), cands, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sizes', default='32,64,128,256,512')
    ap.add_argument('--bench', action='store_true',
                    help='also measure each shape and report the error')
    ap.add_argument('--machine', default='neoverse_v2')
    args = ap.parse_args()

    schema.set_machine(args.machine)
    sim, pool, d = fit()

    # what the pool actually covers, so the reader knows where the edges are
    mm = [c for c in pool if c.op == 'matmul']
    cov = sorted({c.M for c in mm} | {c.N for c in mm} | {c.K for c in mm})
    print(f'matmul coverage in the fitted pool: M,N,K in {cov} '
          f'({len(mm)} shapes)\n')

    sizes = [int(x) for x in args.sizes.split(',')]
    shapes = [(s, s, s) for s in sizes]
    cands = [Candidate(op='matmul', dims=2, variant='basic',
                       in_shape=(M, N), M=M, N=N, K=K) for M, N, K in shapes]

    lat, reliable, sd = sim.predict(cands)
    flops = np.array([2.0 * M * N * K for M, N, K in shapes])

    bench = {}
    if args.bench:
        import benchmark
        for c in cands:
            try:
                t, _ = benchmark.run(c, repeat=7, warmup=3, use_min=False)
                bench[(c.M, c.N, c.K)] = t * 1e6
            except Exception as e:
                bench[(c.M, c.N, c.K)] = None
                print(f'  {c.M}x{c.N}x{c.K}: {type(e).__name__}', file=sys.stderr)

    hdr = f'{"M x N x K":>15s} {"GFLOP":>8s} {"predicted":>11s} {"sd":>7s} {"trust":>7s}'
    if args.bench:
        hdr += f' {"measured":>10s} {"error":>8s}'
    print(hdr)
    print('-' * len(hdr))
    for i, (M, N, K) in enumerate(shapes):
        trust = 'yes' if reliable[i] else 'NO'
        line = (f'{M:5d}x{N:3d}x{K:3d} {flops[i] / 1e9:8.3f} '
                f'{lat[i] * 1e6:9.1f}us {sd[i]:7.3f} {trust:>7s}')
        if args.bench:
            m = bench.get((M, N, K))
            if m:
                err = (m - lat[i] * 1e6) / m * 100
                line += f' {m:8.1f}us {err:+7.1f}%'
            else:
                line += f' {"failed":>10s}'
        print(line)

    # ranking: the surrogate against FLOPs, which is what people use by default
    order_s = np.argsort(lat)
    order_f = np.argsort(flops)
    print(f'\ncheapest by the surrogate: {shapes[order_s[0]]}')
    print(f'cheapest by FLOPs:         {shapes[order_f[0]]}')
    same = int(np.sum(order_s == order_f))
    print(f'the two orderings agree on {same} of {len(shapes)} positions')

    # Latency usually increases with work, but not always: dispatch thresholds,
    # blocking, vectorisation switches and cache behaviour produce legitimate
    # discontinuities. So a violation here is SUSPICIOUS rather than impossible,
    # and the honest response is to measure rather than to assert physics.
    viol = []
    for i in range(1, len(shapes)):
        if flops[i] > flops[i - 1] and lat[i] < lat[i - 1]:
            viol.append((shapes[i - 1], shapes[i], lat[i - 1] * 1e6,
                         lat[i] * 1e6))
    if viol:
        print(f'\n  ! {len(viol)} non-monotonic step(s) -- larger work, '
              f'predicted faster:')
        for a, b, pa, pb in viol:
            print(f'    {a} predicted {pa:.1f}us, {b} predicted {pb:.1f}us, '
                  f'but {b} does {2 * b[0] * b[1] * b[2] / (2 * a[0] * a[1] * a[2]):.1f}x '
                  f'the work')
        print('    Usually a model failure, occasionally a real dispatch '
              'threshold. Either way: measure.')

    n_out = int(np.sum(~np.asarray(reliable)))
    if n_out:
        print(f'\n  {n_out} of {len(shapes)} shapes are outside the fitted pool '
              f'and are flagged.')
        if viol:
            # "ranking survives extrapolation" is true only while the predictions
            # stay monotonic in work. Once they are not, the order is broken too.
            print('  Here the ranking is broken as well as the magnitudes: a '
                  'violation means the')
            print('  model ordered a larger computation ahead of a smaller one, '
                  'so neither')
            print('  the numbers nor the order can be used. Measure these '
                  'shapes.')
        else:
            print('  Their ranking is still usable; their absolute values are '
                  'not.')


if __name__ == '__main__':
    sys.exit(main())
