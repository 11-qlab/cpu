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
