import _env  # noqa: F401  (must precede numpy: pins BLAS threads)
import time
import numpy as np
from scipy import signal, ndimage

from schema import Candidate
from ckernels import lib as ck_lib, fp as ck_fp


import ctypes, pathlib as _pl
_XNN_PATH = _pl.Path(__file__).parent / "ckernels" / "libxnnpack_conv.so"
_XNN = None

def _xnn():
    global _XNN
    if _XNN is not None:
        return _XNN
    if not _XNN_PATH.exists():
        raise RuntimeError(
            f"XNNPACK shim not built: {_XNN_PATH}. "
            "Build ckernels/xnnpack_conv.c -> ckernels/libxnnpack_conv.so."
        )
    try:
        L = ctypes.CDLL(str(_XNN_PATH))
    except OSError as e:
        raise RuntimeError(
            f'XNNPACK shim exists at {_XNN_PATH} but the loader cannot open '
            f'it: {e}\n'
            f'This almost always means libXNNPACK.so is not on the loader path. '
            f'The shim links it by absolute path at build time but the runtime '
            f'linker still searches LD_LIBRARY_PATH. Fix with:\n'
            f'  export LD_LIBRARY_PATH=<dir containing libXNNPACK.so>'
            f':$LD_LIBRARY_PATH') from e
    FP = ctypes.POINTER(ctypes.c_float)
    L.xnn_shim_conv2d_f32.argtypes = [FP, FP, FP, FP] + [ctypes.c_int] * 9
    L.xnn_shim_conv2d_f32.restype = ctypes.c_int
    L.xnn_shim_set_threads.argtypes = [ctypes.c_int]
    L.xnn_shim_set_threads.restype = None
    _XNN = L
    return L


# ---------------------------------------------------------------------------
# Inputs (generated ONCE per candidate, outside the timed loop)
# ---------------------------------------------------------------------------
def _inputs(c: Candidate, seed: int = 0):
    rng = np.random.default_rng(seed)
    if c.op == 'conv':
        x = rng.standard_normal(tuple(c.in_shape) + (c.channels_in,)).astype(np.float32)
        w = rng.standard_normal((c.kernel,) * c.dims + (c.channels_in, c.channels_out)).astype(np.float32)
        return x, w
    if c.op == 'matmul':
        A = rng.standard_normal((c.M, c.K)).astype(np.float32)
        B = rng.standard_normal((c.K, c.N)).astype(np.float32)
        return A, B
    if c.op in ('pool', 'reduce'):
        return (rng.standard_normal(tuple(c.in_shape) + (c.channels_in,)).astype(np.float32),)
    raise ValueError(c.op)


# ---------------------------------------------------------------------------
# C direct conv
# ---------------------------------------------------------------------------
def _conv_direct_c(c: Candidate, x, w):
    L = ck_lib()
    # x, w pre-contiguous from _fn; no ascontiguousarray here (measured clean)

    if c.dims == 1:
        C, O, k = x.shape[1], c.channels_out, c.kernel
        ol = (x.shape[0] + 2 * c.padding - c.dilation * (k - 1) - 1) // c.stride + 1
        y = np.empty((ol, O), np.float32)
        L.conv1d_f32(ck_fp(x), ck_fp(w), ck_fp(y),
                     x.shape[0], C, O, k, c.stride, c.padding, c.dilation)
        return y

    if c.dims == 2:
        H, W, C, O, k = x.shape[0], x.shape[1], x.shape[2], c.channels_out, c.kernel
        oh = (H + 2 * c.padding - c.dilation * (k - 1) - 1) // c.stride + 1
        ow = (W + 2 * c.padding - c.dilation * (k - 1) - 1) // c.stride + 1
        y = np.empty((oh, ow, O), np.float32)
        L.conv2d_f32(ck_fp(x), ck_fp(w), ck_fp(y),
                     H, W, C, O, k, k, c.stride, c.stride,
                     c.padding, c.padding, c.dilation, c.dilation)
        return y

    # 3D
    D, H, W, C, O, k = x.shape[0], x.shape[1], x.shape[2], x.shape[3], c.channels_out, c.kernel
    od = (D + 2 * c.padding - c.dilation * (k - 1) - 1) // c.stride + 1
    oh = (H + 2 * c.padding - c.dilation * (k - 1) - 1) // c.stride + 1
    ow = (W + 2 * c.padding - c.dilation * (k - 1) - 1) // c.stride + 1
    y = np.empty((od, oh, ow, O), np.float32)
    L.conv3d_f32(ck_fp(x), ck_fp(w), ck_fp(y),
                 D, H, W, C, O, k, k, k, c.stride, c.stride, c.stride,
                 c.padding, c.padding, c.padding, c.dilation, c.dilation, c.dilation)
    return y


def _conv_winograd_c(c: Candidate, x, w):
    """F(2,3) winograd. Only valid for 2D conv with kernel==3, stride==1,
    dilation==1, padding==0. Anything else falls back to direct."""
    if (c.dims != 2 or c.kernel != 3 or c.stride != 1
            or c.dilation != 1 or c.padding != 0):
        return _conv_direct_c(c, x, w)
    L = ck_lib()
    x = np.ascontiguousarray(x, np.float32)
    w = np.ascontiguousarray(w, np.float32)
    H, W, C, O = x.shape[0], x.shape[1], x.shape[2], c.channels_out
    oh, ow = H - 2, W - 2
    y = np.empty((oh, ow, O), np.float32)
    L.winograd_2d_f32(ck_fp(x), ck_fp(w), ck_fp(y), H, W, C, O)
    return y


def _conv_tiled_c(c, x, w, tile_h, tile_w, unroll):
    if c.dims != 2 or c.stride != 1 or c.dilation != 1 or c.padding != 0:
        return _conv_direct_c(c, x, w)
    L = ck_lib()
    x = np.ascontiguousarray(x, np.float32)
    w = np.ascontiguousarray(w, np.float32)
    H, W, C, O = x.shape[0], x.shape[1], x.shape[2], c.channels_out
    oh, ow = H - c.kernel + 1, W - c.kernel + 1
    y = np.empty((oh, ow, O), np.float32)
    L.conv2d_tiled_f32(ck_fp(x), ck_fp(w), ck_fp(y),
                       H, W, C, O, c.kernel, c.kernel,
                       int(tile_h), int(tile_w), int(unroll))
    return y


# ---------------------------------------------------------------------------
# Multi-channel im2col
# ---------------------------------------------------------------------------
def _conv_im2col_np(c: Candidate, x, w):
    k = c.kernel
    if c.dims == 1:
        L, C = x.shape
        O = w.shape[-1]
        ol = (L - k) // c.stride + 1
        cols = np.stack([x[i * c.stride:i * c.stride + ol, :] for i in range(k)], axis=-1)
        cols = cols.reshape(ol, C * k)
        wmat = w.transpose(1, 0, 2).reshape(C * k, O)
        return cols @ wmat
    if c.dims == 2:
        H, W, C = x.shape
        O = w.shape[-1]
        oh = (H - k) // c.stride + 1
        ow = (W - k) // c.stride + 1
        patches = np.stack([x[i * c.stride:i * c.stride + oh,
                              j * c.stride:j * c.stride + ow, :]
                            for i in range(k) for j in range(k)], axis=-1)
        cols = patches.reshape(oh * ow, C * k * k)
        wmat = w.transpose(2, 0, 1, 3).reshape(C * k * k, O)
        return (cols @ wmat).reshape(oh, ow, O)
    return _conv_direct_c(c, x, w)


# ---------------------------------------------------------------------------
# FFT (2D only; other dims fall back to C direct)
# ---------------------------------------------------------------------------
def _conv_fft_np(c: Candidate, x, w):
    # Must use cross-correlation + 'valid' so output shape and semantics
    # match the C direct path. Otherwise features (computed for valid-shape
    # output) desync from labels (actual 'same'-shape work).
    if c.dims != 2:
        return _conv_direct_c(c, x, w)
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


# ---------------------------------------------------------------------------
# Pool / reduce / matmul (unchanged behavior, pre-passed inputs)
# ---------------------------------------------------------------------------
def _pool_np(c: Candidate, x):
    if c.dims == 1:
        out = ndimage.maximum_filter(x, size=(c.kernel, 1), mode='nearest')
        return out[::c.stride]
    if c.dims == 2:
        out = ndimage.maximum_filter(x, size=(c.kernel, c.kernel, 1), mode='nearest')
        return out[::c.stride, ::c.stride]
    return ndimage.maximum_filter(x, size=c.kernel, mode='nearest')


def _reduce_np(c: Candidate, x):
    return x.sum(axis=tuple(range(x.ndim - 1)))


# ---------------------------------------------------------------------------
# Op dispatch: generate inputs once, return a zero-arg callable
# ---------------------------------------------------------------------------
def _fn(c: Candidate, axes=None):
    if c.op == 'conv':
        x, w = _inputs(c)
        # Precompute contiguity for ALL variants so measurement is compute-only
        x = np.ascontiguousarray(x, np.float32)
        w = np.ascontiguousarray(w, np.float32)
        if c.variant == 'xnnpack':
            L = _xnn()
            threads = axes.threads if axes is not None else 1
            L.xnn_shim_set_threads(int(threads))
            x_nhwc = np.ascontiguousarray(x, np.float32)
            w_ohwi = np.ascontiguousarray(w.transpose(3, 0, 1, 2), np.float32)
            H, W, C = x_nhwc.shape[0], x_nhwc.shape[1], x_nhwc.shape[2]
            O, K = c.channels_out, c.kernel
            y = np.empty((H - K + 1, W - K + 1, O), np.float32)
            bias = np.zeros(O, np.float32)
            FP = ctypes.POINTER(ctypes.c_float)
            xp = x_nhwc.ctypes.data_as(FP)
            wp = w_ohwi.ctypes.data_as(FP)
            bp = bias.ctypes.data_as(FP)
            yp = y.ctypes.data_as(FP)
            def run_xnn(xp=xp, wp=wp, bp=bp, yp=yp, H=H, W=W, C=C, K=K, O=O, L=L):
                rc = L.xnn_shim_conv2d_f32(xp, wp, bp, yp, 1, H, W, C, K, O, 0, 0, 0)
                if rc != 0:
                    raise RuntimeError(f'XNNPACK conv2d failed: rc={rc}')
                return y
            return run_xnn
        if c.variant == 'fft':
            return lambda: _conv_fft_np(c, x, w)
        if c.variant == 'im2col':
            return lambda: _conv_im2col_np(c, x, w)
        if c.variant == 'winograd':
            return lambda: _conv_winograd_c(c, x, w)
        if axes is not None and c.dims == 2 and c.stride == 1 \
           and c.dilation == 1 and c.padding == 0:
            th, tw, un = axes.tile_h, axes.tile_w, axes.unroll
            return lambda: _conv_tiled_c(c, x, w, th, tw, un)
        return lambda: _conv_direct_c(c, x, w)
    if c.op == 'matmul':
        A, B = _inputs(c)
        return lambda: A @ B
    if c.op == 'pool':
        (x,) = _inputs(c)
        return lambda: _pool_np(c, x)
    if c.op == 'reduce':
        (x,) = _inputs(c)
        return lambda: _reduce_np(c, x)
    raise ValueError(c.op)


def run(c: Candidate, axes=None, repeat: int = 7, warmup: int = 3,
        use_min: bool = True):
    """Exact CPU run. axes optionally selects tile/unroll for 2D conv."""
    fn = _fn(c, axes)
    # winograd is real now, but only for 2D conv, kernel=3, stride=1,
    # dilation=1, padding=0. Other winograd candidates fall back to direct.
    real_winograd = (c.op == 'conv' and c.dims == 2 and c.variant == 'winograd'
                     and c.kernel == 3 and c.stride == 1
                     and c.dilation == 1 and c.padding == 0)
    synthetic = int(c.variant == 'winograd' and not real_winograd)
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return (float(min(ts)) if use_min else float(np.median(ts))), synthetic


# ---------------------------------------------------------------------------
# Counter-instrumented run (Path B label capture)
# ---------------------------------------------------------------------------
def run_with_counters(c: Candidate, axes=None, repeat: int = 7,
                      warmup: int = 3, group=None):
    """Like run(), but also returns the hardware counters for the repetition
    that produced the reported latency.

    The counter sample must come from the SAME repetition as the label: with
    min-of-N the reported time is the best case, and counters taken from an
    average repetition describe a different execution. Mismatching the two is
    exactly the label-hygiene bug this project already fixed once.

    Returns (latency_s, synthetic, counters_dict).
    """
    from perf_counters import CounterGroup
    fn = _fn(c, axes)
    real_winograd = (c.op == 'conv' and c.dims == 2 and c.variant == 'winograd'
                     and c.kernel == 3 and c.stride == 1
                     and c.dilation == 1 and c.padding == 0)
    synthetic = int(c.variant == 'winograd' and not real_winograd)

    for _ in range(warmup):
        fn()

    g = group or CounterGroup()
    own = group is None
    best_t, best_c = float('inf'), {}
    try:
        for _ in range(repeat):
            g.reset(); g.enable()
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            g.disable()
            if dt < best_t:
                best_t, best_c = dt, g.read()
    finally:
        if own:
            g.close()
    return float(best_t), synthetic, best_c
