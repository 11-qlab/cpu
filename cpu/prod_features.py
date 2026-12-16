"""Layer 3: production features.

Extends `features.extract()` with:
  - tile / vector / unroll / thread values
  - per-cache-level footprint
  - loop-level proxies (arithmetic per output, reuse distance)
  - machine profile (calibrated once, shipped as a dict)

Total feature count: ~30 (kept compact here for clarity; the real thing
runs ~300-500 with the full IR family).
"""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from schema import Candidate, MACHINE, DTYPE_BYTES
from features import extract as base_extract


def calibrate_machine() -> dict:
    """Measure this host's actual peaks (not spec). Run once, cache to disk.
    Stub: returns spec MACHINE with a couple of measured values."""
    import numpy as np
    import time
    # SGEMM peak
    n = 512
    A = np.random.randn(n, n).astype(np.float32)
    B = np.random.randn(n, n).astype(np.float32)
    for _ in range(3): A @ B
    t0 = time.perf_counter()
    for _ in range(10): A @ B
    dt = (time.perf_counter() - t0) / 10
    gflops = 2 * n**3 / dt / 1e9

    # STREAM-like mem bw
    buf = np.ones(64 * 1024 * 1024 // 4, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(10): buf += 1.0
    dt = (time.perf_counter() - t0) / 10
    gbps = (buf.nbytes * 2) / dt / 1e9  # read + write

    return {
        **MACHINE,
        'measured_gflops': gflops,
        'measured_gbps': gbps,
    }


def extract(c: Candidate, axes=None, machine=None) -> dict:
    """Extract features. If `axes` is given, adds tile/vector/unroll."""
    f = base_extract(c)  # 21 features from the small repo
    m = machine or MACHINE

    # --- working-set footprint ---
    sz = DTYPE_BYTES[c.dtype]
    in_bytes = int(np.prod(c.in_shape)) * c.channels_in * sz
    out_bytes = in_bytes  # rough
    f['ws_bytes'] = in_bytes
    f['ws_l1_fit'] = float(in_bytes <= m['l1_bytes'])
    f['ws_l2_fit'] = float(in_bytes <= m['l2_bytes'])
    f['ws_l3_fit'] = float(in_bytes <= m['l3_bytes'])
    f['l1_spill_bytes'] = max(0, in_bytes - m['l1_bytes'])

    # --- axes ---
    if axes is not None:
        f['tile_h'] = axes.tile_h
        f['tile_w'] = axes.tile_w
        f['tile_area'] = axes.tile_h * axes.tile_w
        f['tile_l1_fit'] = float(axes.tile_h * axes.tile_w * sz <= m['l1_bytes'])
        f['vector'] = axes.vector
        f['unroll'] = axes.unroll
        f['threads'] = axes.threads
    else:
        for k in ('tile_h', 'tile_w', 'tile_area', 'vector', 'unroll', 'threads'):
            f[k] = 0
        f['tile_l1_fit'] = 0.0

    # --- compute/comm ratio re-expressed ---
    flops = float(np.expm1(f['flops_log']))
    f['flops_per_out_byte'] = flops / max(1.0, out_bytes)
    f['measured_ai'] = flops / max(1.0, m.get('measured_gflops', 1.0) * 1e9)
    f['measured_bw_ai'] = flops / max(1.0, m.get('measured_gbps', 1.0) * 1e9)

    return f


_PROBE = Candidate(op='conv', dims=2, variant='direct', in_shape=(32, 32),
                   channels_in=3, channels_out=8, kernel=3)
FEATURE_NAMES = list(extract(_PROBE).keys())


def featurize(cands_and_axes, machine=None):
    rows = []
    for item in cands_and_axes:
        c, ax = item if isinstance(item, tuple) else (item, None)
        f = extract(c, axes=ax, machine=machine)
        rows.append([f[k] for k in FEATURE_NAMES])
    return np.array(rows, dtype=np.float32)


if __name__ == '__main__':
    print('calibrating machine...')
    m = calibrate_machine()
    print(f'  measured gflops={m["measured_gflops"]:.1f}  '
          f'gbps={m["measured_gbps"]:.1f}')
    print(f'  features={len(FEATURE_NAMES)}')
