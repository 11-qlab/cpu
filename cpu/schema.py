from dataclasses import dataclass, asdict
from typing import Tuple
import hashlib, json


@dataclass
class Candidate:
    op: str                               # 'conv' | 'pool' | 'matmul' | 'reduce'
    dims: int                             # 1, 2, 3
    variant: str                          # 'direct' | 'im2col' | 'winograd' | 'fft' | 'basic'
    in_shape: Tuple[int, ...]             # spatial shape per channel
    channels_in: int = 1
    channels_out: int = 1
    kernel: int = 1
    stride: int = 1
    dilation: int = 1
    padding: int = 0
    tile: int = 0
    dtype: str = 'fp32'
    layout: str = 'NCHW'
    # matmul-only
    M: int = 0
    N: int = 0
    K: int = 0

    def key(self) -> str:
        s = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha1(s.encode()).hexdigest()[:16]


# Generic x86 / AVX2-ish profile. Edit for your CPU.
MACHINE = {
    'simd_fp32': 8,
    'simd_fp16': 16,
    'simd_int8': 32,
    'peak_gflops_fp32': 100.0,
    'peak_gbps': 50.0,
    'l1_bytes': 32 * 1024,
    'l2_bytes': 512 * 1024,
    'l3_bytes': 8 * 1024 * 1024,
}

DTYPE_BYTES = {'fp32': 4, 'fp16': 2, 'bf16': 2, 'int8': 1}


# ---------------------------------------------------------------------------
# Machine profiles (2026-12). The analytical cache/SIMD features are only
# meaningful relative to a concrete microarchitecture, so the profile must
# match the machine that produced the latency labels.
#
# Values are published-spec approximations, NOT measured on the target boxes.
# Treat simd_* as architectural vector widths; peak_* and cache sizes are the
# round numbers you would find in a vendor datasheet or a uarch writeup.
# ---------------------------------------------------------------------------
MACHINE_PROFILES = {
    # generic AVX2 desktop/server, the historical default in this repo
    'x86_avx2': dict(
        simd_fp32=8, simd_fp16=16, simd_int8=32,
        peak_gflops_fp32=100.0, peak_gbps=50.0,
        l1_bytes=32 * 1024, l2_bytes=512 * 1024, l3_bytes=8 * 1024 * 1024),
    # AWS Graviton2 / Neoverse N1, 128-bit NEON
    'neoverse_n1': dict(
        simd_fp32=4, simd_fp16=8, simd_int8=16,
        peak_gflops_fp32=30.0, peak_gbps=20.0,
        l1_bytes=64 * 1024, l2_bytes=1024 * 1024, l3_bytes=32 * 1024 * 1024),
    # AWS Graviton3 / Neoverse V1 (SVE 256-bit, but NEON fp32 stays 4 lanes)
    'neoverse_v1': dict(
        simd_fp32=4, simd_fp16=8, simd_int8=16,
        peak_gflops_fp32=40.0, peak_gbps=25.0,
        l1_bytes=64 * 1024, l2_bytes=1024 * 1024, l3_bytes=32 * 1024 * 1024),
    # AWS Graviton4 / Neoverse V2
    'neoverse_v2': dict(
        simd_fp32=4, simd_fp16=8, simd_int8=16,
        peak_gflops_fp32=55.0, peak_gbps=30.0,
        l1_bytes=64 * 1024, l2_bytes=1024 * 1024, l3_bytes=32 * 1024 * 1024),
    # Apple M1 / Firestorm
    'apple_m1': dict(
        simd_fp32=4, simd_fp16=8, simd_int8=16,
        peak_gflops_fp32=200.0, peak_gbps=60.0,
        l1_bytes=128 * 1024, l2_bytes=12 * 1024 * 1024, l3_bytes=16 * 1024 * 1024),
    # Apple M3
    'apple_m3': dict(
        simd_fp32=4, simd_fp16=8, simd_int8=16,
        peak_gflops_fp32=300.0, peak_gbps=100.0,
        l1_bytes=128 * 1024, l2_bytes=16 * 1024 * 1024, l3_bytes=24 * 1024 * 1024),
}

DEFAULT_MACHINE = 'x86_avx2'
_ACTIVE_MACHINE = DEFAULT_MACHINE



def detect_profile() -> str:
    """Best-fit machine profile from /proc/cpuinfo. Falls back to DEFAULT_MACHINE."""
    try:
        with open('/proc/cpuinfo') as f:
            info = f.read()
    except OSError:
        return DEFAULT_MACHINE
    # Arm CPU part codes -> profile
    arm_parts = {
        '0xd0c': 'neoverse_n1',   # N1 / Graviton2
        '0xd40': 'neoverse_v1',   # V1 / Graviton3
        '0xd49': 'neoverse_v2',   # V2 / Graviton4
        '0xd46': 'neoverse_n1',   # Cortex-A510 -- closest analytical match
    }
    for part, name in arm_parts.items():
        if part in info and name in MACHINE_PROFILES:
            return name
    return DEFAULT_MACHINE


def set_machine(name: str) -> dict:
    """Switch the active machine profile in place.

    features.py does `from schema import MACHINE`, so the dict identity must
    be preserved: mutate, never rebind.
    """
    global _ACTIVE_MACHINE
    if name not in MACHINE_PROFILES:
        raise KeyError(f'unknown machine profile {name!r}; '
                       f'have {sorted(MACHINE_PROFILES)}')
    MACHINE.clear()
    MACHINE.update(MACHINE_PROFILES[name])
    _ACTIVE_MACHINE = name
    return dict(MACHINE)


def active_machine() -> str:
    return _ACTIVE_MACHINE
