import _env  # noqa: F401
"""Autotune a kernel: given a shape, find the fastest implementation.

This is the usable entry point. The demo measures the surrogate; this uses it.

    # what is the fastest way to run a 64x64 2-D convolution?
    python3 autotune.py --op conv --dims 2 --shape 64,64 --cin 3 --cout 32 --kernel 3

    # a matmul
    python3 autotune.py --op matmul --M 256 --N 256 --K 256

    # just the prediction, no benchmarking
    python3 autotune.py --op conv --dims 2 --shape 32,32 --dry-run

    # machine-readable
    python3 autotune.py ... --json

It fits the surrogate on the stored 513-candidate pool, predicts every candidate
variant for your shape, benchmarks the most promising `--budget` of them, and
reports the winner with its measured latency.

How it stays honest:
  - candidates the model cannot resolve (high predictive sd) are benchmarked
    rather than trusted, so the answer is measured when it has to be;
  - the dispatch floor is excluded, because timings near it are harness overhead
    rather than kernel time;
  - the report always says how many benchmarks it used, so the saving is visible.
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
import shortlist as SL
from schema import Candidate

# Which variants exist per op. A variant only makes sense for some shapes; the
# list is deliberately permissive -- the model will rank a bad fit low and the
# benchmark will confirm it.
VARIANTS = {
    ('conv', 1): ['direct', 'fft'],
    ('conv', 2): ['direct', 'im2col', 'winograd', 'xnnpack'],
    ('conv', 3): ['direct'],
    ('pool', 2): ['basic'],
    ('pool', 1): ['basic'],
    ('reduce', 1): ['basic'],
    ('reduce', 2): ['basic'],
}


def build_candidates(args):
    """Every implementation variant of the requested shape."""
    if args.op == 'matmul':
        return [Candidate(op='matmul', dims=2, variant='basic',
                          in_shape=(args.M, args.N), M=args.M, N=args.N,
                          K=args.K)]
    if args.op == 'conv':
        variants = VARIANTS.get(('conv', args.dims), ['direct'])
    else:
        variants = VARIANTS.get((args.op, args.dims), ['basic'])
    shape = tuple(args.shape)
    out = []
    for v in variants:
        kw = dict(op=args.op, dims=args.dims, variant=v, in_shape=shape,
                  channels_in=args.cin, channels_out=args.cout,
                  kernel=args.kernel, stride=args.stride,
                  dilation=args.dilation, padding=args.padding)
        out.append(Candidate(**kw))
    return out


CACHE = 'data/surrogate_cache.pkl'


def _cache_key(feature_set):
    """Identity of everything that would change the fitted model.

    A cache that cannot tell when it is stale is worse than no cache: it returns
    a confident prediction from a model trained on data that no longer exists.
    The key covers the label file's contents, the feature set, the machine
    profile and the model factory, so any of those changing forces a refit.
    """
    import hashlib

    import os
    parts = [feature_set, getattr(schema, '_ACTIVE_MACHINE', '')]
    try:
        with open('data/bench_median_513.csv', 'rb') as f:
            parts.append(hashlib.sha256(f.read()).hexdigest())
    except FileNotFoundError:
        return None
    names = features.V3_NAMES if feature_set == 'v3' else features.V2_NAMES
    parts.append(','.join(names))
    parts.append(repr(schema.MACHINE))
    for mod in ('model.py', 'features.py'):
        try:
            parts.append(str(os.path.getmtime(mod)))
        except OSError:
            pass
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()[:32]


def load_surrogate(feature_set='v3', use_cache=True):
    """Fit the surrogate on the stored pool, reusing a cache when it is valid."""
    import pickle
    import pandas as pd
    import generate_candidates as G

    key = _cache_key(feature_set)
    store = {}
    if use_cache and key:
        try:
            with open(CACHE, 'rb') as f:
                store = pickle.load(f)
            if not isinstance(store, dict):
                store = {}
        except (OSError, pickle.UnpicklingError, EOFError):
            store = {}
        blob = store.get(key)
        if blob is not None:
            return blob['model'], blob['names'], blob['n_fit']

    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    lat = d.latency_s.to_numpy(float)
    floor, _ = SL.at_floor(cands, lat)
    names = features.V3_NAMES if feature_set == 'v3' else features.V2_NAMES
    X = np.array([[features.get(c, n) for n in names] for c in cands], float)
    model = M._make('gp').fit(X[~floor], np.log(lat[~floor]))
    n_fit = int((~floor).sum())

    if use_cache and key:
        # One file holds every key, so switching machine profile does not evict
        # the previous one -- comparing profiles is a normal thing to do.
        store[key] = dict(model=model, names=names, n_fit=n_fit)
        try:
            with open(CACHE, 'wb') as f:
                pickle.dump(store, f, protocol=4)
        except OSError:
            pass  # a read-only tree is not a reason to fail
    return model, names, n_fit


def predict(model, names, cands):
    X = np.array([[features.get(c, n) for n in names] for c in cands], float)
    mu, sd = model.predict(X, return_std=True)
    return np.exp(mu), sd


def main():
    ap = argparse.ArgumentParser(
        description='Find the fastest implementation of a kernel shape.')
    ap.add_argument('--op', default='conv',
                    choices=['conv', 'pool', 'matmul', 'reduce'])
    ap.add_argument('--dims', type=int, default=2, choices=[1, 2, 3])
    # The default must be INSIDE the fitted pool, or the first invocation anyone
    # runs comes back flagged and looks broken. 32x32 cin=3 cout=16 k=3 is the
    # centre of the conv coverage; 64x64 cout=32 is outside it.
    ap.add_argument('--shape', default='32,32',
                    help='spatial shape, comma separated (default 32,32)')
    ap.add_argument('--cin', type=int, default=None)
    ap.add_argument('--cout', type=int, default=None)
    ap.add_argument('--kernel', type=int, default=None)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--dilation', type=int, default=1)
    ap.add_argument('--padding', type=int, default=0)
    ap.add_argument('--M', type=int, default=None)
    ap.add_argument('--N', type=int, default=None)
    ap.add_argument('--K', type=int, default=None)
    ap.add_argument('--budget', type=int, default=20,
                    help='how many candidates to benchmark (default 20)')
    ap.add_argument('--sd-gate', type=float, default=0.20,
                    help='predictive sd above which a candidate is measured '
                         'regardless of rank (default 0.20)')
    ap.add_argument('--dry-run', action='store_true',
                    help='predict only, benchmark nothing')
    ap.add_argument('--json', action='store_true', help='machine-readable output')
    ap.add_argument('--diagnose', action='store_true',
                    help='check that each variant can actually run, and say what '
                         'is missing when it cannot')
    ap.add_argument('--machine', default='neoverse_v2')
    ap.add_argument('--no-cache', action='store_true',
                    help='refit the surrogate instead of using the cache')
    ap.add_argument('--repeats', type=int, default=3,
                    help='measure the shortlist this many times and take the '
                         'median, reporting the spread (default 3). One '
                         'measurement of a fast kernel moves by tens of percent '
                         'between runs, so a single sample cannot name a winner.')
    ap.add_argument('--max-spread', type=float, default=10.0,
                    help='warn when a variant\'s measured spread exceeds this '
                         'percentage (default 10)')
    args = ap.parse_args()

    args.shape = [int(x) for x in str(args.shape).split(',') if x.strip()]
    if args.op == 'conv' and len(args.shape) != args.dims:
        ap.error(f'--dims {args.dims} needs {args.dims} spatial values, '
                 f'got {len(args.shape)}')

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
    args.cout = 16 if args.cout is None else args.cout
    args.kernel = 3 if args.kernel is None else args.kernel
    args.M = 128 if args.M is None else args.M
    args.N = 128 if args.N is None else args.N
    args.K = 128 if args.K is None else args.K

    schema.set_machine(args.machine)

    if args.diagnose:
        return diagnose()

    cands = build_candidates(args)
    if not cands:
        print(f'no variants known for op={args.op} dims={args.dims}',
              file=sys.stderr)
        return 2

    model, names, n_fit = load_surrogate(use_cache=not args.no_cache)
    pred, sd = predict(model, names, cands)

    order = np.argsort(pred)
    chosen = list(order[:args.budget])
    # Candidates the model cannot resolve are measured whatever their rank.
    unreliable = [i for i in range(len(cands))
                  if sd[i] > args.sd_gate and i not in chosen]
    measured_idx = chosen + unreliable

    if args.dry_run:
        rows = [dict(candidate=cands[i].variant,
                     predicted_us=round(float(pred[i] * 1e6), 3),
                     sd=round(float(sd[i]), 3),
                     rank=int(list(order).index(i)) + 1)
                for i in range(len(cands))]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(f'{len(cands)} variants for {describe(args)}\n')
            print(f'{"variant":12s} {"predicted":>12s} {"sd":>7s} {"rank":>5s}')
            for r in sorted(rows, key=lambda r: r['rank']):
                flag = ' !' if r['sd'] > args.sd_gate else ''
                print(f'{r["candidate"]:12s} {r["predicted_us"]:10.2f}us '
                      f'{r["sd"]:7.3f} {r["rank"]:5d}{flag}')
            n_flag = sum(1 for r in rows if r['sd'] > args.sd_gate)
            if n_flag:
                print(f'\n  ! {n_flag} of {len(rows)} flagged (sd > '
                      f'{args.sd_gate}): shape is outside the fitted pool.')
                print('    The ranking is still usable; the magnitudes are not.')
            print(f'\nPrediction only -- nothing measured. Drop --dry-run to '
                  f'benchmark the top {args.budget}.')
        return 0

    import benchmark
    results, failures = [], []
    for i in measured_idx:
        c = cands[i]
        samples = []
        err = None
        for _ in range(max(1, args.repeats)):
            try:
                t, _ = benchmark.run(c, repeat=7, warmup=3, use_min=False)
                samples.append(t * 1e6)
            except Exception as e:
                err = (type(e).__name__, str(e)[:120])
                break
        if err is not None or not samples:
            if err:
                failures.append((c.variant, err[0], err[1]))
            continue
        arr = np.array(samples)
        results.append(dict(variant=c.variant,
                            latency_us=float(np.median(arr)),
                            lo=float(arr.min()), hi=float(arr.max()),
                            spread=float((arr.max() - arr.min()) / arr.min() * 100),
                            n=len(arr),
                            predicted_us=float(pred[i] * 1e6),
                            sd=float(sd[i])))

    if not results:
        print('every candidate failed to benchmark:', file=sys.stderr)
        for v, k, msg in failures:
            print(f'  {v}: {k}: {msg}', file=sys.stderr)
        return 1

    results.sort(key=lambda r: r['latency_us'])
    best = results[0]

    if args.json:
        print(json.dumps(dict(shape=describe(args),
                              best=best,
                              measured=results,
                              failures=[dict(variant=v, error=k, message=m)
                                        for v, k, m in failures],
                              benchmarks_used=len(results),
                              variants_available=len(cands)),
                         indent=2))
        return 0

    print(f'\n{describe(args)}')
    print(f'{len(cands)} implementation variants\n')
    print(f'{"variant":12s} {"measured":>12s} {"range":>19s} {"predicted":>12s} '
          f'{"error":>9s} {"sd":>6s}')
    for r in results:
        err = (r['latency_us'] - r['predicted_us']) / r['latency_us'] * 100
        mark = ' <- best' if r is best else ''
        flag = ' !' if r['sd'] > args.sd_gate else ''
        rng = (f'{r["lo"]:.1f}-{r["hi"]:.1f}'
               if r['n'] > 1 else 'single sample')
        print(f'{r["variant"]:12s} {r["latency_us"]:10.2f}us {rng:>19s} '
              f'{r["predicted_us"]:10.2f}us {err:+8.1f}% {r["sd"]:6.3f}{flag}{mark}')

    # The ranges above are WITHIN this process. Three repeats in one process cannot
    # see variance that changes between processes -- CPU frequency, cache state,
    # other load -- so a tight range is a lower bound on the real variability, not
    # an estimate of it. Measured on one shape: run 1 reported an 8.6% range, run 2
    # reported 0.4%, and the two medians differed by 8.6%.
    if len(results) and min(r['n'] for r in results) > 1:
        print(f'\n  Ranges are within this process ({args.repeats} repeats). '
              f'Between-run variance can be larger;')
        print('  compare two invocations before treating a narrow range as stable.')
    noisy = [r for r in results if r['spread'] > args.max_spread]
    if noisy:
        print(f'\n  ! {len(noisy)} of {len(results)} variants measured with a '
              f'spread above {args.max_spread:.0f}%:')
        for r in sorted(noisy, key=lambda r: -r['spread']):
            print(f'    {r["variant"]}: {r["spread"]:.0f}% '
                  f'({r["lo"]:.1f}-{r["hi"]:.1f}us over {r["n"]} runs)')
        print('    Raise --repeats, or pin CPU frequency, before trusting the order.')

    if len(results) > 1:
        second = results[1]
        if not separated(best, second):
            print('\n  ! The winner is not separated from the runner-up:')
            print(f'    {best["variant"]} {best["lo"]:.1f}-{best["hi"]:.1f}us '
                  f'vs {second["variant"]} {second["lo"]:.1f}-{second["hi"]:.1f}us')
            print('    Treat these as tied on this evidence.')
        else:
            gap = (second['latency_us'] - best['latency_us']) / best['latency_us'] * 100
            print(f'\n  {best["variant"]} is {gap:.0f}% clear of '
                  f'{second["variant"]} on every sample.')

    # A flagged prediction is one the model did not trust, so a large error
    # against it is expected rather than a defect. Saying so stops the error
    # column being read as model quality when it is out-of-distribution behaviour.
    n_flag = sum(1 for r in results if r['sd'] > args.sd_gate)
    if n_flag:
        print(f'\n  ! {n_flag} of {len(results)} predictions were flagged '
              f'(sd > {args.sd_gate}): this shape is outside the fitted pool.')
        print('    The model is being asked to extrapolate. Expect the measured '
              'values to differ substantially,')
        print('    and prefer the ranking over the magnitudes -- the ranking '
              'survives extrapolation, the magnitudes do not.')
    if failures:
        print(f'\n{len(failures)} variant(s) could not run:')
        for v, k, msg in failures:
            print(f'  {v}: {k}: {msg[:100]}')

    print(f'\nBest: {best["variant"]} at {best["latency_us"]:.2f}us')
    print(f'Benchmarks used: {len(results)} of {len(cands)} variants')
    # A variant that failed is not a variant that was skipped: counting failures as
    # savings would report a 75% reduction when three kernels simply would not run.
    skipped = len(cands) - len(results) - len(failures)
    if skipped > 0:
        print(f'  ({skipped} skipped by the shortlist -- '
              f'{100 * skipped / len(cands):.0f}% fewer than measuring every variant)')
    if failures:
        print(f'  ({len(failures)} could not run and are not a saving)')
    return 0


def diagnose():
    """Check the toolchain and say exactly what is missing.

    A RuntimeError from a missing shared library is unhelpful on its own: the shim
    is present, the library it links is not on the loader path, and the message
    does not say where that library might be. This looks for it.
    """
    import ctypes
    import os
    import pathlib
    import shutil

    print('toolchain check\n')
    ok = True

    for tool in ('gcc', 'make'):
        path = shutil.which(tool)
        print(f'  {tool:10s} {path if path else "MISSING"}')
        ok = ok and bool(path)

    shim = pathlib.Path('ckernels/libxnnpack_conv.so')
    print(f'  {"shim":10s} {shim.resolve() if shim.exists() else "MISSING"}')
    if not shim.exists():
        print('             build it: gcc -shared -fPIC ckernels/xnnpack_conv.c '
              '-o ckernels/libxnnpack_conv.so -lxnnpack')
        ok = False
    else:
        try:
            ctypes.CDLL(str(shim.resolve()))
            print('             loads OK')
        except OSError as e:
            ok = False
            print(f'             cannot load: {e}')
            print('             it links libXNNPACK.so, which is not on the '
                  'loader path.')
            found = []
            for root in ('/usr/lib', '/usr/local/lib', os.path.expanduser('~'),
                         '/opt', '/root/projects', '/scratch/input'):
                if not os.path.isdir(root):
                    continue
                for dirpath, _dirs, files in os.walk(root):
                    if 'libXNNPACK.so' in files:
                        found.append(os.path.join(dirpath, 'libXNNPACK.so'))
                    if len(found) > 3 or dirpath.count(os.sep) > 6:
                        break
            if found:
                print(f'             found {len(found)} candidate(s):')
                for f in found[:3]:
                    print(f'               {f}')
                print('             try:')
                print(f'               export LD_LIBRARY_PATH='
                      f'{os.path.dirname(found[0])}:$LD_LIBRARY_PATH')
            else:
                print('             no libXNNPACK.so found in the usual places; '
                      'build XNNPACK and point LD_LIBRARY_PATH at it.')

    print(f'\n  {"verdict":10s} ' +
          ('all variants should run' if ok else
           'some variants will fail -- see above'))
    return 0 if ok else 1


def separated(a, b):
    """True when a's worst sample still beats b's best sample.

    A single measurement of a fast kernel moves by tens of percent between runs,
    so the winner is only a winner if its interval is clear of the runner-up's.
    Comparing medians alone would call a coin flip a result.
    """
    return a['hi'] < b['lo']


def describe(args):
    if args.op == 'matmul':
        return f'matmul {args.M}x{args.N}x{args.K}'
    shp = 'x'.join(str(s) for s in args.shape)
    if args.op == 'conv':
        return (f'conv{args.dims}d {shp} cin={args.cin} cout={args.cout} '
                f'k={args.kernel}')
    return f'{args.op}{args.dims}d {shp} cin={args.cin}'


if __name__ == '__main__':
    sys.exit(main())
