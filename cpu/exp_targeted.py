import _env  # noqa: F401
"""Targeted features for the two groups that dominate MRE_slow.

MRE_slow is a MAX over candidates slower than 20us, so a handful of kernels set
it. On the 400-label ARM64 set the worst ten are 7x conv/im2col, 2x conv/direct
and 1x pool/basic, and the single worst is a 2-D pooling kernel over-predicted
by 2.4x.

Two representational gaps explain why:

  1. conv and pool candidates carry M = N = K = 0. Only matmul gets GEMM
     dimensions, so an im2col convolution -- which IS a GEMM after the buffer
     write -- is described only by flops/bytes, with its real cost structure
     (M = out elements, K = C_in * k^dims, N = C_out) invisible.
  2. pooling has no window-volume feature. Its FLOPs are near zero (a max
     reduction), so flops_log and arith_intensity describe it as if it were a
     convolution, which is why the model over-predicts it by 2.4x.

These are added as an experimental block rather than folded into V2, so the
effect is measurable rather than assumed.

    python3 exp_targeted.py
"""
import numpy as np
import pandas as pd

import features
import schema

TARGETED = [
    'out_elems_log',
    'gemm_M_log', 'gemm_K_log', 'gemm_N_log',
    'gemm_expansion',
    'window_vol_log', 'window_overlap', 'reads_per_out_log',
]


def _out_spatial(c):
    """Output spatial extent per axis, honouring stride/dilation/padding."""
    out = []
    for s in c.in_shape:
        eff = c.dilation * (c.kernel - 1) + 1
        o = (s + 2 * c.padding - eff) // c.stride + 1
        out.append(max(o, 1))
    return out


def targeted(c):
    """Extra features aimed at pooling and im2col convolutions."""
    sp = _out_spatial(c)
    out_spatial = int(np.prod(sp))
    ch_out = c.channels_out if c.op == 'conv' else c.channels_in
    out_elems = max(out_spatial * ch_out, 1)
    win = float(c.kernel) ** c.dims
    stride_vol = float(c.stride) ** c.dims

    if c.op == 'conv':
        M = out_elems
        K = max(c.channels_in, 1) * win
        N = max(c.channels_out, 1)
    elif c.op == 'pool':
        M = out_elems
        K = win
        N = 1
    else:
        M, K, N = max(c.M, 1), max(c.K, 1), max(c.N, 1)

    return {
        'out_elems_log': np.log10(out_elems),
        'gemm_M_log': np.log10(M),
        'gemm_K_log': np.log10(K),
        'gemm_N_log': np.log10(N),
        'gemm_expansion': float(np.log10(K / max(M, 1))),
        'window_vol_log': np.log10(win),
        'window_overlap': float(stride_vol / win),
        'reads_per_out_log': np.log10(max(win, 1)),
    }


def matrix(cands, names):
    return np.array([[features.get(c, k) for k in names] for c in cands], float)


def targeted_matrix(cands):
    return np.array([[targeted(c)[k] for k in TARGETED] for c in cands], float)


def evaluate(cands, lat, extra, seeds=15, test_frac=0.30):
    """MRE_slow, p95_slow and median over seeds, with and without the block."""
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    lat = np.asarray(lat, float)
    X = matrix(cands, features.V2_NAMES)
    if extra is not None:
        X = np.hstack([X, extra])

    out = {'mre_slow': [], 'p95_slow': [], 'median': []}
    for s in range(seeds):
        i = np.random.default_rng(s).permutation(len(cands))
        k = int(round(len(cands) * test_frac))
        te, tr = i[:k], i[k:]
        m = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
        m.fit(X[tr], np.log(lat[tr]))
        r = np.abs(np.exp(m.predict(X[te])) - lat[te]) / lat[te]
        slow = lat[te] > 20e-6
        if not slow.any():
            continue
        out['mre_slow'].append(float(r[slow].max()) * 100)
        out['p95_slow'].append(float(np.percentile(r[slow], 95)) * 100)
        out['median'].append(float(np.median(r[slow])) * 100)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}


def main():
    schema.set_machine('neoverse_v2')
    from model import from_dataframe
    cands, lat, syn = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    extra = targeted_matrix(cands)

    base = evaluate(cands, lat, None)
    with_t = evaluate(cands, lat, extra)

    print(f'{len(cands)} labels, {len(features.V2_NAMES)} base features '
          f'+ {len(TARGETED)} targeted\n')
    print(f'{"metric":12s} {"base":>16s} {"+targeted":>16s} {"change":>9s}')
    for k in ('mre_slow', 'p95_slow', 'median'):
        b, t = base[k][0], with_t[k][0]
        print(f'{k:12s} {b:12.1f} +-{base[k][1]:4.0f} {t:12.1f} +-{with_t[k][1]:4.0f} '
              f'{t-b:+8.1f}')

    print('\nThe target was MRE_slow < 40%. A max over ~80 slow candidates is')
    print('set by its single worst member, so read the median and p95 too:')
    print(f'  p95_slow {base["p95_slow"][0]:.1f}% -> {with_t["p95_slow"][0]:.1f}%')

    # The decisive view: the distribution of the max across seeds. If the best
    # split cannot reach the bar, no feature set will.
    print('\nMRE_slow across 25 seeds:')
    for name, extra in (('base', None), ('+targeted', extra)):
        v = per_seed(cands, lat, extra)
        print(f'  {name:10s} min {v.min():6.1f}  median {np.median(v):6.1f}  '
              f'max {v.max():6.1f}   <120%: {(v < 120).sum():2d}/25   '
              f'<40%: {(v < 40).sum():2d}/25')

    print('\nPer-op median error (25 seeds):')
    for op in ('conv', 'matmul', 'pool', 'reduce'):
        b = per_op(cands, lat, None, op)
        t = per_op(cands, lat, extra, op)
        print(f'  {op:7s} {b:6.1f}% -> {t:6.1f}%  ({t-b:+.1f}pp)')


def per_seed(cands, lat, extra, seeds=25, test_frac=0.30):
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lat = np.asarray(lat, float)
    X = matrix(cands, features.V2_NAMES)
    if extra is not None:
        X = np.hstack([X, extra])
    v = []
    for s in range(seeds):
        i = np.random.default_rng(s).permutation(len(cands))
        k = int(round(len(cands) * test_frac))
        te, tr = i[:k], i[k:]
        m = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
        m.fit(X[tr], np.log(lat[tr]))
        r = np.abs(np.exp(m.predict(X[te])) - lat[te]) / lat[te]
        slow = lat[te] > 20e-6
        if slow.any():
            v.append(float(r[slow].max()) * 100)
    return np.array(v)


def per_op(cands, lat, extra, op, seeds=25, test_frac=0.30):
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lat = np.asarray(lat, float)
    X = matrix(cands, features.V2_NAMES)
    if extra is not None:
        X = np.hstack([X, extra])
    v = []
    for s in range(seeds):
        i = np.random.default_rng(s).permutation(len(cands))
        k = int(round(len(cands) * test_frac))
        te, tr = i[:k], i[k:]
        m = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
        m.fit(X[tr], np.log(lat[tr]))
        r = np.abs(np.exp(m.predict(X[te])) - lat[te]) / lat[te]
        msk = np.array([cands[j].op == op for j in te])
        if msk.any():
            v.append(float(np.median(r[msk])) * 100)
    return float(np.median(v)) if v else float('nan')


if __name__ == '__main__':
    main()
