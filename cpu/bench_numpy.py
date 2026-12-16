import _env  # noqa: F401
"""Compiler-free benchmark harness (pure NumPy).

Exists so the pool can be labelled on a machine with no gcc and no XNNPACK
shim, which is what the analysis box is. It is NOT a drop-in replacement for
benchmark.py: the C kernels and XNNPACK produce different absolute latencies
on a different microarchitecture.

Its purpose here is replication, not replacement. If the Path A conclusion
("analytical cache features do not help") only holds on one label set from
one machine, it is an anecdote. Running the same controlled A/B on a second,
independently produced label set from a different microarchitecture tests
whether the conclusion is a property of the problem or of that one run.

Variants implemented:
    direct  im2col  fft  winograd  basic
Not implemented: xnnpack (needs the ARM64 shim; those candidates are skipped).
"""
import time

import numpy as np
from scipy import signal

from schema import Candidate


def _out(n, k, s, d, p):
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def _im2col_nd(x, k, s, d, p, dims):
    """Patch matrix in (offset..., channel) order, matching w.reshape(-1, O)
    for a weight tensor laid out as (k,)*dims + (C, O)."""
    out_shape = tuple(
        (x.shape[i] + 2 * p - d * (k - 1) - 1) // s + 1 for i in range(dims))
    if p:
        x = np.pad(x, [(p, p)] * dims + [(0, 0)], mode='constant')
    cols = []
    for off in np.ndindex(*([k] * dims)):
        sl = tuple(slice(off[i] * d, off[i] * d + out_shape[i] * s, s)
                   for i in range(dims))
        cols.append(x[sl].reshape(-1, x.shape[-1]))
    return np.concatenate(cols, axis=1), out_shape


def _conv_direct(c, x, w):
    k = c.kernel
    O = w.shape[-1]
    cols, oshape = _im2col_nd(x, k, c.stride, c.dilation, c.padding, c.dims)
    wm = w.reshape(-1, O)
    return (cols @ wm).reshape(*oshape, O)


def _conv_im2col(c, x, w):
    # Explicit materialisation of the patch matrix, which is what the real
    # im2col variant does and what its 32-370 KB intermediate buffer costs.
    k = c.kernel
    if c.dims != 2:
        return _conv_direct(c, x, w)
    H, W, C = x.shape
    O = w.shape[-1]
    cols, oshape = _im2col_nd(x, k, c.stride, c.dilation, c.padding, 2)
    cols = np.ascontiguousarray(cols)
    wm = w.reshape(-1, O)
    return (cols @ wm).reshape(oshape[0], oshape[1], O)


def _conv_fft(c, x, w):
    if c.dims != 2:
        return _conv_direct(c, x, w)
    H, W, C = x.shape
    O = w.shape[-1]
    k = c.kernel
    oh, ow = H - k + 1, W - k + 1
    y = np.zeros((oh, ow, O), np.float32)
    for co in range(O):
        for ci in range(C):
            y[..., co] += signal.correlate(x[..., ci], w[..., ci, co],
                                           mode='valid', method='fft')
    return y


def _conv_winograd(c, x, w):
    """F(2,3) winograd, written as explicit matmuls (the einsum version was
    silently mis-indexed). Only 2D conv with k=3, stride=1, dilation=1,
    padding=0 is real; everything else falls back to direct, matching
    benchmark.py."""
    if (c.dims != 2 or c.kernel != 3 or c.stride != 1
            or c.dilation != 1 or c.padding != 0):
        return _conv_direct(c, x, w)
    H, W, C = x.shape
    O = w.shape[-1]
    G = np.array([[1, 0, 0], [.5, .5, .5], [.5, -.5, .5], [0, 0, 1]], np.float32)
    Bt = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.float32)
    At = np.array([[1, 1, 1, 0], [0, 1, -1, -1]], np.float32)
    nh, nw = (H - 2) // 2, (W - 2) // 2
    U = np.einsum('ab,bdco,ed->caeo', G, w, G)              # (C,4,4,O)

    t = np.lib.stride_tricks.sliding_window_view(x, (4, 4), axis=(0, 1))
    # sliding_window_view appends the window axes: (oh,ow,C,4,4)
    tiles = np.ascontiguousarray(np.moveaxis(t[::2, ::2], 2, -1))  # (nh,nw,4,4,C)
    V = np.einsum('ab,ijbdc,de->ijcae', Bt, tiles, Bt.T)    # (nh,nw,C,4,4)
    M = V[:, :, :, None, :, :] * U.transpose(0, 3, 1, 2)[None, None]
    # output transform, as plain batched matmul: (N,4,4) -> (N,2,2)
    N = nh * nw * C * O
    Mflat = M.reshape(N, 4, 4)
    Y = np.matmul(np.matmul(At, Mflat), At.T).reshape(nh, nw, C, O, 2, 2)
    S = Y.sum(axis=2)                                       # (nh,nw,O,2,2)
    y = S.transpose(0, 3, 1, 4, 2).reshape(nh * 2, nw * 2, O)
    return np.ascontiguousarray(y, dtype=np.float32)
    return y


def _pool(c, x):
    from scipy import ndimage
    if c.dims == 1:
        out = ndimage.maximum_filter(x, size=(c.kernel, 1), mode='nearest')
        return out[::c.stride]
    if c.dims == 2:
        out = ndimage.maximum_filter(x, size=(c.kernel, c.kernel, 1), mode='nearest')
        return out[::c.stride, ::c.stride]
    return ndimage.maximum_filter(x, size=c.kernel, mode='nearest')


def _inputs(c, seed=0):
    rng = np.random.default_rng(seed)
    if c.op == 'conv':
        x = rng.standard_normal(tuple(c.in_shape) + (c.channels_in,)).astype(np.float32)
        w = rng.standard_normal((c.kernel,) * c.dims
                                + (c.channels_in, c.channels_out)).astype(np.float32)
        return x, w
    if c.op == 'matmul':
        return (rng.standard_normal((c.M, c.K)).astype(np.float32),
                rng.standard_normal((c.K, c.N)).astype(np.float32))
    if c.op in ('pool', 'reduce'):
        return (rng.standard_normal(tuple(c.in_shape) + (c.channels_in,)).astype(np.float32),)
    raise ValueError(c.op)


def fn(c: Candidate):
    if c.op == 'conv':
        x, w = _inputs(c)
        x = np.ascontiguousarray(x, np.float32)
        w = np.ascontiguousarray(w, np.float32)
        table = {'direct': _conv_direct, 'im2col': _conv_im2col,
                 'fft': _conv_fft, 'winograd': _conv_winograd}
        f = table[c.variant]
        return lambda: f(c, x, w)
    if c.op == 'matmul':
        A, B = _inputs(c)
        return lambda: A @ B
    if c.op == 'pool':
        (x,) = _inputs(c)
        return lambda: _pool(c, x)
    if c.op == 'reduce':
        (x,) = _inputs(c)
        return lambda: x.sum(axis=tuple(range(x.ndim - 1)))
    raise ValueError(c.op)


def run(c: Candidate, repeat=7, warmup=3):
    """(min latency in seconds, synthetic flag). min-of-N, matching benchmark.py."""
    if c.variant == 'xnnpack':
        raise RuntimeError('xnnpack needs the ARM64 shim; not available here')
    f = fn(c)
    real_winograd = (c.op == 'conv' and c.dims == 2 and c.variant == 'winograd'
                     and c.kernel == 3 and c.stride == 1
                     and c.dilation == 1 and c.padding == 0)
    synthetic = int(c.variant == 'winograd' and not real_winograd)
    for _ in range(warmup):
        f()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(min(ts)), synthetic


if __name__ == '__main__':
    import sys
    from generate_candidates import generate
    from model import to_dataframe

    out = sys.argv[1] if len(sys.argv) > 1 else 'data/bench_numpy.csv'
    pool = [c for c in generate() if c.variant != 'xnnpack']
    print(f'labelling {len(pool)} candidates (xnnpack skipped) -> {out}')
    cands, lats, syns = [], [], []
    t0 = time.perf_counter()
    for i, c in enumerate(pool):
        try:
            t, s = run(c)
        except Exception as e:
            print(f'  skip {c.key()}: {e}')
            continue
        cands.append(c); lats.append(t); syns.append(s)
        if (i + 1) % 50 == 0:
            print(f'  {i+1}/{len(pool)}  {time.perf_counter()-t0:.0f}s', flush=True)
    to_dataframe(cands, lats, syns).to_csv(out, index=False)
    print(f'[saved] {out}  ({len(cands)} rows, {time.perf_counter()-t0:.0f}s)')
