import _env  # noqa: F401
"""Does raising the repeat count stabilise labels, or just shift them?

The recommended next experiment on the target box is to relabel ~50 candidates
with repeat=21 instead of repeat=7 and see whether run-to-run spread narrows.
That needs the ARM64 machine. This runs the same experiment on the x86 harness
(bench_numpy.py) to answer the methodological half, which is machine-independent:

  1. min-of-N is biased downward. Taking the minimum of more samples can only
     lower the reported latency, so repeat=21 labels sit systematically below
     repeat=7 labels for the same candidate. Mixing the two in one dataset
     would corrupt the model -- worth knowing before anyone relabels half the
     pool.
  2. Whether more repeats actually reduce variance, or only tighten the bias.

Method: label the same candidates S independent times at repeat=7 and at
repeat=21. Compare (a) the median ratio between the two, which is the bias, and
(b) the spread across sessions within each, which is the noise.
"""
import time

import numpy as np

import bench_numpy as bn
from generate_candidates import generate

SESSIONS = 5
N_CAND = 40


def pick(n=N_CAND, seed=0):
    """A spread across the latency range, not a random clump."""
    pool = [c for c in generate() if c.variant != 'xnnpack']
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))
    # stratify by a cheap proxy for cost so fast and slow are both represented
    proxy = np.array([abs(np.log1p(c.channels_in * c.channels_out
                                  * c.kernel ** c.dims
                                  * int(np.prod(c.in_shape)))) for c in pool])
    idx = np.argsort(proxy)[order]
    step = max(1, len(idx) // n)
    return [pool[i] for i in idx[::step][:n]]


def label(cands, repeat, warmup=3):
    out = []
    for c in cands:
        f = bn.fn(c)
        for _ in range(warmup):
            f()
        best = float('inf')
        for _ in range(repeat):
            t0 = time.perf_counter()
            f()
            dt = time.perf_counter() - t0
            if dt < best:
                best = dt
        out.append(best)
    return np.array(out)


def main():
    cands = pick()
    print(f'{len(cands)} candidates, {SESSIONS} independent labelling sessions each\n')
    r7 = np.array([label(cands, 7) for _ in range(SESSIONS)])
    r21 = np.array([label(cands, 21) for _ in range(SESSIONS)])

    # bias: min-of-21 sits at or below min-of-7 for the same candidate
    ratio = r21 / r7
    print('BIAS from changing the repeat count (repeat=21 / repeat=7)')
    print(f'  median ratio  {np.median(ratio):.4f}')
    print(f'  candidates where repeat=21 is lower: {np.mean(ratio < 1) * 100:.0f}%')
    print(f'  median drop   {(1 - np.median(ratio)) * 100:+.1f}%')
    print()

    # noise: spread across sessions, per candidate, within each method
    def spread(mat):
        return np.median(mat.max(axis=0) / mat.min(axis=0))
    s7, s21 = spread(r7), spread(r21)
    print('NOISE across sessions (max/min per candidate, median over candidates)')
    print(f'  repeat=7   {s7:.4f}x')
    print(f'  repeat=21  {s21:.4f}x')
    print(f'  improvement {(s7 - s21) / s7 * 100:+.1f}%')
    print()
    print('Reading: if the improvement is small, more repeats buy little and the')
    print('floor is machine noise. If the median drop is non-trivial, labels made')
    print('at different repeat counts are not on the same scale and must not be')
    print('mixed in one dataset.')


def saturation(n_cand=20, repeats=(7, 21, 51, 101), sessions=3, seed=1):
    """How far does spread fall as N grows, and what does the bias cost?

    Both effects matter: more repeats tighten the estimate and lower it. A
    tighter-but-lower label is not obviously better, and relabelling part of a
    pool at a different N puts the two halves on different scales.
    """
    cands = pick(n=n_cand, seed=seed)
    rows = []
    for N in repeats:
        mats = []
        for _ in range(sessions):
            vals = []
            for c in cands:
                f = bn.fn(c)
                for _ in range(3):
                    f()
                best = float('inf')
                for _ in range(N):
                    t0 = time.perf_counter()
                    f()
                    dt = time.perf_counter() - t0
                    if dt < best:
                        best = dt
                vals.append(best)
            mats.append(vals)
        m = np.array(mats)
        rows.append(dict(repeat=N,
                         spread=float(np.median(m.max(axis=0) / m.min(axis=0))),
                         median_us=float(np.median(m) * 1e6)))
    return rows


if __name__ == '__main__':
    main()
    print('\n\nSATURATION: spread and level as the repeat count grows')
    print(f'{"repeat":>7s} {"spread":>9s} {"vs N=7":>8s} {"median us":>10s}')
    rows = saturation()
    base = rows[0]['spread']
    for r in rows:
        print(f'{r["repeat"]:7d} {r["spread"]:8.4f}x '
              f'{r["spread"]/base:7.2f}x {r["median_us"]:9.1f}')
