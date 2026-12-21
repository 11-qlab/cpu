import _env  # noqa: F401
"""Settle the reduce channel mechanism from four timings.

The six existing reduce candidates cannot distinguish a size-independent channel
penalty from one that grows with the reduction size, because along a fixed
element count log N is constant and `[C>1]*log N` is collinear with `[C>1]`.

This takes the four timings that break that collinearity and reports the answer.

    python3 reduce_factorial.py --n1 4096 --t1c1 2.08 --t1c4 9.85 \
                                --n2 16384 --t2c1 <us> --t2c4 <us>

Times in microseconds. Use the same repeat policy as the rest of the label set
(median of repeats), not min-of-N -- the two must not be mixed.

Decision rule
-------------
    Delta(N) = log T(N, C=4) - log T(N, C=1)

  * Delta(N2) ~= Delta(N1)
        the penalty is a size-independent multiplier: a binary indicator model
        is correct, and the exponent-shift form overfits.
  * Delta(N2) - Delta(N1) ~= g * log(N2/N1)
        the exponent-shift form holds, and g is identified directly with no
        interaction term spent.
  * anything else
        neither family fits; report it and do not fit a curve.

With two points per size the test has one degree of freedom, so the tolerance
below is deliberately wide: it is a mechanism test, not a parameter estimate.
"""
import argparse
import numpy as np


TOL = 0.15   # log-space tolerance for "approximately equal"

# The 2-parameter refit (log T - g*[C>1]*log N = a + b*log N) is only safe when
# g is measured accurately. Leave-one-out on the six existing points:
#
#     g = 0.00   median 74.9%        g = 0.20   median 31.4%   <- optimum
#     g = 0.25   median 41.3%        g = 0.50   median 244.6%
#     g = 0.75   median 1016%        g = 1.00   median 3692%
#
# A g outside this band is worse than not modelling the channel effect at all,
# so the refit refuses rather than producing a confident wrong answer.
G_SAFE = (0.10, 0.35)


def analyse(n1, t1c1, t1c4, n2, t2c1, t2c4, tol=TOL):
    for name, v in (('t1c1', t1c1), ('t1c4', t1c4), ('t2c1', t2c1), ('t2c4', t2c4)):
        if v <= 0:
            raise ValueError(f'{name} must be a positive time in microseconds')
    if n2 <= n1:
        raise ValueError('n2 must exceed n1 for the sizes to differ')

    d1 = np.log(t1c4) - np.log(t1c1)
    d2 = np.log(t2c4) - np.log(t2c1)
    g_obs = (d2 - d1) / np.log(n2 / n1)

    if abs(d2 - d1) <= tol:
        verdict = 'SIZE-INDEPENDENT'
        detail = ('the channel penalty is the same at both sizes, so a binary '
                  'indicator model is correct and the exponent-shift form is '
                  'overfitting the six points')
    elif g_obs > 0:
        verdict = 'EXPONENT SHIFT'
        detail = (f'the penalty grows with size; g = {g_obs:.3f}, meaning the '
                  f'channel factor scales as C^{g_obs:.2f} beyond the linear term')
    else:
        verdict = 'NEITHER'
        detail = ('the penalty shrinks with size, which neither family predicts; '
                  'do not fit a curve to four points')

    return dict(delta_n1=d1, delta_n2=d2, g=g_obs,
                penalty_ratio_n1=np.exp(d1), penalty_ratio_n2=np.exp(d2),
                verdict=verdict, detail=detail)


def refit_2param(cands, lat, g):
    """Apply the fixed-g procedure: subtract g*[C>1]*logN, fit a + b*logN.

    Returns (predicted_latency_us, g_used). Raises if g is outside G_SAFE,
    because at those values the refit is worse than the plain GP.
    """
    if not (G_SAFE[0] <= g <= G_SAFE[1]):
        raise ValueError(
            f'g = {g:.3f} is outside the safe band {G_SAFE}. Leave-one-out on the '
            f'six points gives 31% median error at g=0.20 but 245% at g=0.50, so '
            f'the refit would be worse than not modelling the channel effect. '
            f'Measure the six reduce candidates instead.')
    lat = np.asarray(lat, float)
    N = np.log([int(np.prod(c.in_shape)) if c.in_shape else 1 for c in cands]
               * np.array([c.channels_in for c in cands], float))
    c4 = np.array([1.0 if c.channels_in > 1 else 0.0 for c in cands])
    yprime = np.log(lat) - g * c4 * N
    A = np.column_stack([np.ones(len(N)), N])
    coef, *_ = np.linalg.lstsq(A, yprime, rcond=None)
    return np.exp(coef[0] + coef[1] * N + g * c4 * N), g


# Three of the four (N, C) cells already exist in the five-session label set.
# Only (N=16384, C=1) is missing, so one measurement completes the factorial.
KNOWN = {
    (4096, 1): 2.08,     # in_shape (4096,)
    (4096, 4): 9.85,     # in_shape (1024,)
    (16384, 1): 4.231,   # in_shape (16384,) -- measured on the ARM64 box
    (16384, 4): 35.08,   # in_shape (4096,)
}


def read_off(t_16384_c1, known=KNOWN):
    """One timing -> the mechanism verdict, using the three known cells.

    The candidate to benchmark is a reduce with N = 16384 and channels_in = 1,
    e.g. in_shape (16384,) with one channel. Expected value is about 5-6 us if
    the exponent-shift model holds at g ~ 0.2.
    """
    return analyse(4096, known[(4096, 1)], known[(4096, 4)],
                   16384, t_16384_c1, known[(16384, 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n1', type=float)
    ap.add_argument('--n2', type=float)
    ap.add_argument('--t1c1', type=float, help='T(N1, C=1) in us')
    ap.add_argument('--t1c4', type=float, help='T(N1, C=4) in us')
    ap.add_argument('--t2c1', type=float, help='T(N2, C=1) in us')
    ap.add_argument('--t2c4', type=float, help='T(N2, C=4) in us')
    ap.add_argument('--read-off', type=float, metavar='US',
                    help='the ONE missing timing: reduce N=16384, C=1. '
                         'Uses the three cells already in the label set.')
    args = ap.parse_args()

    if args.read_off is not None:
        r = read_off(args.read_off)
        print(f'read-off from t(N=16384, C=1) = {args.read_off} us')
        print('  the other three cells are already measured: '
              '2.08 / 9.85 / 35.08 us\n')
        print(f'  Delta(4096)  = {r["delta_n1"]:+.3f}  ({r["penalty_ratio_n1"]:.2f}x)')
        print(f'  Delta(16384) = {r["delta_n2"]:+.3f}  ({r["penalty_ratio_n2"]:.2f}x)')
        print(f'  g            = {r["g"]:+.3f}\n')
        print(f'VERDICT: {r["verdict"]}')
        print(f'  {r["detail"]}')
        if r['verdict'] == 'EXPONENT SHIFT':
            safe = G_SAFE[0] <= r['g'] <= G_SAFE[1]
            print(f'\n2-parameter refit: {"SAFE" if safe else "REFUSED"} '
                  f'(safe band {G_SAFE[0]}-{G_SAFE[1]})')
        return

    missing = [k for k in ('n1', 'n2', 't1c1', 't1c4', 't2c1', 't2c4')
               if getattr(args, k) is None]
    if missing:
        ap.error('missing ' + ', '.join('--' + m for m in missing)
                 + ' (or use --read-off)')

    r = analyse(args.n1, args.t1c1, args.t1c4, args.n2, args.t2c1, args.t2c4)
    print(f'N1 = {args.n1:g}   N2 = {args.n2:g}\n')
    print(f'  Delta(N1) = {r["delta_n1"]:+.3f}  -> C=4 is {r["penalty_ratio_n1"]:.2f}x C=1')
    print(f'  Delta(N2) = {r["delta_n2"]:+.3f}  -> C=4 is {r["penalty_ratio_n2"]:.2f}x C=1')
    print(f'  g         = {r["g"]:+.3f}\n')
    print(f'VERDICT: {r["verdict"]}')
    print(f'  {r["detail"]}')
    if r['verdict'] == 'EXPONENT SHIFT':
        safe = G_SAFE[0] <= r['g'] <= G_SAFE[1]
        print(f'\n2-parameter refit: {"SAFE" if safe else "REFUSED"} '
              f'(safe band {G_SAFE[0]}-{G_SAFE[1]})')
        if not safe:
            print('  g is outside the band where the refit beats the plain GP;')
            print('  measure the six reduce candidates instead.')


if __name__ == '__main__':
    main()
