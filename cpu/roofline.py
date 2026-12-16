"""Analytical roofline model — the analytical component of the residual model.

Given a candidate's flops and bytes (from features.extract), computes the
best achievable latency on this machine:
    roofline(c) = max(flops / peak_gflops, bytes / peak_gbps)

Uses calibrated per-machine peaks (from calibrate_machine).
This is exact for the roofline bound — no training needed.
"""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from schema import Candidate, MACHINE
from features import extract


def calibrate_roofline():
    """Measure this machine's actual peaks (not spec)."""
    import time
    # SGEMM peak
    n = 512
    A = np.random.randn(n, n).astype(np.float32)
    B = np.random.randn(n, n).astype(np.float32)
    for _ in range(3):
        A @ B
    t0 = time.perf_counter()
    for _ in range(10):
        A @ B
    dt = (time.perf_counter() - t0) / 10
    gflops = 2 * n**3 / dt / 1e9

    # STREAM-like mem bw
    buf = np.ones(64 * 1024 * 1024 // 4, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(10):
        buf += 1.0
    dt = (time.perf_counter() - t0) / 10
    gbps = (buf.nbytes * 2) / dt / 1e9

    return {
        'peak_gflops': float(gflops),
        'peak_gbps': float(gbps),
    }


def roofline_us(c: Candidate, peaks=None) -> float:
    """Best-case latency in microseconds = max(compute, memory bound)."""
    if peaks is None:
        peaks = calibrate_roofline()
    f = extract(c)
    flops = float(np.expm1(f['flops_log']))
    bytes_rw = float(np.expm1(f['bytes_rw_log']))
    compute_us = flops / (peaks['peak_gflops'] * 1e9) * 1e6
    memory_us = bytes_rw / (peaks['peak_gbps'] * 1e9) * 1e6
    return max(compute_us, memory_us, 1e-3)


if __name__ == '__main__':
    peaks = calibrate_roofline()
    print(f'peaks: {peaks["peak_gflops"]:.1f} GFLOPS, {peaks["peak_gbps"]:.1f} GB/s')
    from generate_candidates import generate
    for c in generate()[:5]:
        r = roofline_us(c, peaks)
        print(f'  roofline({c.op:6s} d={c.dims} {c.variant:8s}) = {r:8.2f} us')
