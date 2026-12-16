import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from schema import Candidate, MACHINE, DTYPE_BYTES


def _out_size(in_sz, k, s, d, p):
    return (in_sz + 2 * p - d * (k - 1) - 1) // s + 1


def _conv_flops_bytes(c: Candidate):
    d, k = c.dims, c.kernel
    if d == 1:
        ol = _out_size(c.in_shape[0], k, c.stride, c.dilation, c.padding)
        flops = 2 * ol * c.channels_in * c.channels_out * k
        out_shape = (ol,)
    elif d == 2:
        oh = _out_size(c.in_shape[0], k, c.stride, c.dilation, c.padding)
        ow = _out_size(c.in_shape[1], k, c.stride, c.dilation, c.padding)
        flops = 2 * oh * ow * c.channels_in * c.channels_out * k * k
        out_shape = (oh, ow)
    else:
        od = _out_size(c.in_shape[0], k, c.stride, c.dilation, c.padding)
        oh = _out_size(c.in_shape[1], k, c.stride, c.dilation, c.padding)
        ow = _out_size(c.in_shape[2], k, c.stride, c.dilation, c.padding)
        flops = 2 * od * oh * ow * c.channels_in * c.channels_out * k ** 3
        out_shape = (od, oh, ow)
    sz = DTYPE_BYTES[c.dtype]
    ib = int(np.prod(c.in_shape)) * c.channels_in * sz
    wb = (k ** d) * c.channels_in * c.channels_out * sz
    ob = int(np.prod(out_shape)) * c.channels_out * sz
    return flops, ib, wb, ob, out_shape


def _pool_flops_bytes(c: Candidate):
    d, k = c.dims, c.kernel
    if d == 1:
        ol = _out_size(c.in_shape[0], k, c.stride, c.dilation, c.padding)
        flops = ol * c.channels_in * k
        out_shape = (ol,)
    elif d == 2:
        oh = _out_size(c.in_shape[0], k, c.stride, c.dilation, c.padding)
        ow = _out_size(c.in_shape[1], k, c.stride, c.dilation, c.padding)
        flops = oh * ow * c.channels_in * k * k
        out_shape = (oh, ow)
    else:
        od = _out_size(c.in_shape[0], k, c.stride, c.dilation, c.padding)
        oh = _out_size(c.in_shape[1], k, c.stride, c.dilation, c.padding)
        ow = _out_size(c.in_shape[2], k, c.stride, c.dilation, c.padding)
        flops = od * oh * ow * c.channels_in * k ** 3
        out_shape = (od, oh, ow)
    sz = DTYPE_BYTES[c.dtype]
    ib = int(np.prod(c.in_shape)) * c.channels_in * sz
    ob = int(np.prod(out_shape)) * c.channels_in * sz
    return flops, ib, 0, ob, out_shape


def _matmul_flops_bytes(c: Candidate):
    sz = DTYPE_BYTES[c.dtype]
    flops = 2 * c.M * c.N * c.K
    ib = (c.M * c.K + c.K * c.N) * sz
    ob = c.M * c.N * sz
    return flops, ib, 0, ob, (c.M, c.N)


def _reduce_flops_bytes(c: Candidate):
    sz = DTYPE_BYTES[c.dtype]
    n = int(np.prod(c.in_shape)) * c.channels_in
    return n, n * sz, 0, n * sz, c.in_shape


def extract(c: Candidate) -> dict:
    if c.op == 'conv':
        flops, ib, wb, ob, out_shape = _conv_flops_bytes(c)
    elif c.op == 'pool':
        flops, ib, wb, ob, out_shape = _pool_flops_bytes(c)
    elif c.op == 'matmul':
        flops, ib, wb, ob, out_shape = _matmul_flops_bytes(c)
    elif c.op == 'reduce':
        flops, ib, wb, ob, out_shape = _reduce_flops_bytes(c)
    else:
        raise ValueError(c.op)

    bytes_rw = ib + wb + ob
    ai = flops / max(bytes_rw, 1)
    balance = (MACHINE['peak_gflops_fp32'] * 1e9) / (MACHINE['peak_gbps'] * 1e9)
    is_compute_bound = float(ai > balance)

    l1_fit = float(bytes_rw <= MACHINE['l1_bytes'])
    l2_fit = float(bytes_rw <= MACHINE['l2_bytes'])
    l3_fit = float(bytes_rw <= MACHINE['l3_bytes'])

    if c.tile > 0:
        out_elems = int(np.prod(out_shape)) * max(c.channels_out, 1)
        padded = ((out_elems + c.tile - 1) // c.tile) * c.tile
        tile_waste = (padded - out_elems) / max(padded, 1)
    else:
        tile_waste = 0.0

    simd = MACHINE['simd_fp32'] if c.dtype == 'fp32' else MACHINE['simd_fp16']
    inner = c.channels_out if c.layout == 'NCHW' else (out_shape[-1] if out_shape else c.channels_in)
    vec_align = 0.0 if (inner % simd == 0) else 1.0

    variant_factor = {
        'direct': 1.0, 'im2col': 1.3, 'winograd': 1.0, 'fft': 0.6, 'basic': 1.0, 'xnnpack': 0.5,
    }.get(c.variant, 1.0)

    return {
        'dims': c.dims,
        'op_conv': int(c.op == 'conv'),
        'op_pool': int(c.op == 'pool'),
        'op_matmul': int(c.op == 'matmul'),
        'op_reduce': int(c.op == 'reduce'),
        'flops_log': float(np.log1p(flops)),
        'bytes_rw_log': float(np.log1p(bytes_rw)),
        'arith_intensity': float(ai),
        'is_compute_bound': is_compute_bound,
        'l1_fit': l1_fit, 'l2_fit': l2_fit, 'l3_fit': l3_fit,
        'tile_waste': float(tile_waste),
        'vec_align': vec_align,
        'variant_direct': int(c.variant == 'direct'),
        'variant_fft': int(c.variant == 'fft'),
        'variant_im2col': int(c.variant == 'im2col'),
        'variant_winograd': int(c.variant == 'winograd'),
        'variant_xnnpack': int(c.variant == 'xnnpack'),
        'dtype_fp32': int(c.dtype == 'fp32'),
        'dtype_fp16': int(c.dtype == 'fp16'),
        'dtype_int8': int(c.dtype == 'int8'),
        'channels_in_log': float(np.log1p(c.channels_in)),
        'channels_out_log': float(np.log1p(c.channels_out)),
        'kernel_log': float(np.log1p(c.kernel)),
        'stride': c.stride,
        'dilation': c.dilation,
        'padding': c.padding,
        'variant_factor': variant_factor,
        # ---- analytical cache + SIMD features ----
        **(lambda cf: cf)(_cache_features(c, out_shape)),
        # im2col intermediate buffer: H_out * W_out * C * K^dims * sizeof(dtype)
        # This is 32-370 KB for the outlier shapes, dwarfing input/output bytes.
        'im2col_buffer_bytes_log': (
            float(np.log1p(
                np.prod(out_shape) * c.channels_in * (c.kernel ** c.dims)
                * DTYPE_BYTES[c.dtype]
            )) if c.variant == 'im2col' else 0.0
        ),
        # 3D conv individual spatial dims (log-scaled) so model can distinguish
        # (8,8,8) from (8,12,8) even when flops_log is similar
        'conv3d_D_log': float(np.log1p(c.in_shape[0])) if (c.op=='conv' and c.dims==3) else 0.0,
        'conv3d_H_log': float(np.log1p(c.in_shape[1])) if (c.op=='conv' and c.dims==3) else 0.0,
        'conv3d_W_log': float(np.log1p(c.in_shape[2])) if (c.op=='conv' and c.dims==3) else 0.0,
        # Matmul-specific individual dimensions (needed because M*N*K and
        # M*K+K*N+M*N don't disambiguate M vs N vs K)
        'matmul_M_log': float(np.log1p(c.M)) if c.op == 'matmul' else 0.0,
        'matmul_N_log': float(np.log1p(c.N)) if c.op == 'matmul' else 0.0,
        'matmul_K_log': float(np.log1p(c.K)) if c.op == 'matmul' else 0.0,
        'matmul_aspect_MN': (
            float(c.M / max(c.N, 1)) if c.op == 'matmul' else 1.0
        ),
        # Efficiency penalty for small shapes: per-call overhead amortization
        'shape_efficiency_penalty': (
            1.0 / (1.0 + np.log1p(np.prod(c.in_shape) * c.channels_in) / 10.0)
        ),
        'xnnpack_overhead_us': 15.0 if c.variant == 'xnnpack' else 0.0,
        'py_calls': _py_calls(c),
        'winograd_effective': float(
            c.variant == 'winograd'
            and c.op == 'conv' and c.dims == 2
            and c.kernel == 3 and c.stride == 1
            and c.dilation == 1 and c.padding == 0
        ),

        'bytes_per_call_log': float(np.log1p(bytes_rw / _py_calls(c))),
        'fft_plan_amortized': float(c.variant == 'fft') * min(1.0, np.log1p(c.kernel * c.kernel) / 4.0),

        'elems_in_log': float(np.log1p(int(np.prod(c.in_shape)) * c.channels_in)),
        'elems_out_log': float(np.log1p(int(np.prod(out_shape)) * max(c.channels_out, 1))),

    }


# Static per-implementation "number of Python-level calls" proxy.
# Cheap features that distinguish a single C pass (reduce -> sum) from
# a multi-call path (pool -> filter + slice) that is dominated by wrapper
# overhead for small inputs.
_PY_CALLS = {
    ('conv', 'direct'): 1.0,   # single ctypes call into C
    ('conv', 'im2col'): 4.0,   # stack + reshape + transpose + matmul
    ('conv', 'fft'):    2.0,   # signal.correlate wrapper + FFT
    ('conv', 'winograd'): 3.0, # placeholder (synthetic)
    ('matmul', 'basic'): 1.0,  # one A @ B
    ('pool', 'basic'):   2.0,  # maximum_filter + slice
    ('reduce', 'basic'): 1.0,  # one x.sum()
}
def _py_calls(c):
    return _PY_CALLS.get((c.op, c.variant), 2.0)


# ---- analytical cache + SIMD features (added 2026-12) ----
def _cache_features(c, out_shape):
    """Analytical cache hit rate (fully-associative approximation) + SIMD util.
    All computable from shape alone — no perf counters, no runtime."""
    import numpy as np
    sz = DTYPE_BYTES[c.dtype]

    # Working-set sizes at 3 levels
    in_bytes = int(np.prod(c.in_shape)) * c.channels_in * sz
    out_bytes = int(np.prod(out_shape)) * max(c.channels_out, 1) * sz
    w_bytes = (c.kernel ** c.dims) * c.channels_in * max(c.channels_out, 1) * sz
    ws_bytes = in_bytes + out_bytes + w_bytes

    # L1/L2/L3 hit rate (rough): min(1, cache_size / ws_size)
    l1_rate = min(1.0, MACHINE['l1_bytes'] / max(ws_bytes, 1))
    l2_rate = min(1.0, MACHINE['l2_bytes'] / max(ws_bytes, 1))
    l3_rate = min(1.0, MACHINE['l3_bytes'] / max(ws_bytes, 1))

    # im2col intermediate buffer (if applicable)
    im2col_bytes = (
        int(np.prod(out_shape)) * c.channels_in * (c.kernel ** c.dims) * sz
        if c.variant == 'im2col' else 0
    )
    im2col_hit_rate = min(1.0, MACHINE['l2_bytes'] / max(im2col_bytes, 1)) if im2col_bytes else 1.0

    # SIMD utilization: fraction of vector lanes used
    simd_w = MACHINE['simd_fp32'] if c.dtype == 'fp32' else MACHINE['simd_fp16']
    co = max(c.channels_out, 1)
    # round up to full vector; waste = (ceil(co/simd_w)*simd_w - co) / (ceil*simd_w)
    padded = ((co + simd_w - 1) // simd_w) * simd_w
    simd_util = co / max(padded, 1)

    # v2: the intermediate im2col buffer is 32-370 KB against a 32-64 KB L1,
    # so L1 -- not L2 -- is the level that actually binds. The v1 feature
    # divided by L2 and was therefore 1.0 for every candidate in the pool.
    im2col_l1_rate = min(1.0, MACHINE['l1_bytes'] / max(im2col_bytes, 1)) if im2col_bytes else 1.0
    # Fraction of the working set that misses L1 and must be refetched from
    # L2/DRAM. Continuous where the *_fit flags were binary.
    l1_miss_frac = max(0.0, 1.0 - MACHINE['l1_bytes'] / max(ws_bytes, 1))

    return {
        'ws_bytes_log': float(np.log1p(ws_bytes)),
        'l1_hit_rate': float(l1_rate),
        'l2_hit_rate': float(l2_rate),
        'l3_hit_rate': float(l3_rate),
        'im2col_l2_hit_rate': float(im2col_hit_rate),
        'simd_util': float(simd_util),
        'simd_waste': float(1.0 - simd_util),
        # ---- v2 additions (2026-12) ----
        'im2col_l1_hit_rate': float(im2col_l1_rate),
        'l1_miss_frac': float(l1_miss_frac),
    }


# ---- feature-set registry (defined after _cache_features so import works) ----
_PROBE = Candidate(op='conv', dims=1, variant='direct', in_shape=(64,))
FEATURE_NAMES = list(extract(_PROBE).keys())

# The 7 Path A features added 2026-12. Kept as a named subset so the
# pre-Path-A (36-feature) model can be reproduced for controlled A/B.
CACHE_FEATURE_NAMES = [
    'ws_bytes_log', 'l1_hit_rate', 'l2_hit_rate', 'l3_hit_rate',
    'im2col_l2_hit_rate', 'simd_util', 'simd_waste',
]
# v2: the two features that use the level that actually binds.
CACHE_V2_FEATURE_NAMES = ['im2col_l1_hit_rate', 'l1_miss_frac']
_CACHE_ALL = set(CACHE_FEATURE_NAMES) | set(CACHE_V2_FEATURE_NAMES)
OLD_FEATURE_NAMES = [k for k in FEATURE_NAMES if k not in _CACHE_ALL]
assert len(CACHE_FEATURE_NAMES) == 7
V1_NAMES = OLD_FEATURE_NAMES + CACHE_FEATURE_NAMES          # 52
V2_NAMES = FEATURE_NAMES                                     # 54


# ---------------------------------------------------------------------------
# Interaction features (v3) -- added to fix a diagnosed defect, not to guess
# ---------------------------------------------------------------------------
# Reading the Huber weights (wsp.py) showed bytes_rw_log at -29.6 cancelled by
# bytes_per_call_log at +30.7, i.e. the model represents total bytes as a
# difference of two features and neither weight is physical on its own.
#
# Cause: bytes_per_call_log = bytes_rw_log - log(py_calls), and the model has
# op_* and variant_* dummies but no op x variant span, so the log(py_calls)
# variation is not representable and gets absorbed into a cancelling pair.
#
# Fix: make that variation explicit. Measured on the 400 ARM64 labels, 10
# splits, Huber:
#
#   v2 (54 feats)  p90 36.6%  p95 55.4%  w[bytes_rw_log] = -29.62
#   v3 (+13)       p90 35.6%  p95 52.9%  w[bytes_rw_log] =  +0.24
#
# Same or slightly better accuracy, and the weights become physically
# interpretable. Opt in with feature_set='v3'.
POOL_CLASSES = [
    ('conv', 1, 'direct'), ('conv', 1, 'fft'),
    ('conv', 2, 'direct'), ('conv', 2, 'fft'), ('conv', 2, 'im2col'),
    ('conv', 2, 'winograd'), ('conv', 2, 'xnnpack'),
    ('conv', 3, 'direct'),
    ('matmul', 2, 'basic'),
    ('pool', 1, 'basic'), ('pool', 2, 'basic'),
    ('reduce', 1, 'basic'), ('reduce', 2, 'basic'),
]

INTERACTION_FEATURE_NAMES = ['py_calls_log'] + [
    f'cls_{o}_d{d}_{v}' for (o, d, v) in POOL_CLASSES]


def interaction_features(c) -> dict:
    """The v3 additions: explicit wrapper-call cost and op x variant identity."""
    out = {'py_calls_log': float(np.log1p(_py_calls(c)))}
    key = (c.op, c.dims, c.variant)
    for cls in POOL_CLASSES:
        out[f'cls_{cls[0]}_d{cls[1]}_{cls[2]}'] = float(key == cls)
    return out


def get(c, name):
    """Fetch any feature by name, whichever group it belongs to."""
    if name in INTERACTION_FEATURE_NAMES:
        return interaction_features(c)[name]
    return extract(c)[name]


V3_NAMES = list(FEATURE_NAMES) + list(INTERACTION_FEATURE_NAMES)
