"""Lazy C-kernel build + ctypes wrapper.

First call to `lib()` compiles `conv.c` -> `conv.so` (needs gcc on PATH).
Subsequent calls reuse the cached handle.
"""
import ctypes
import pathlib
import subprocess

import numpy as np

_HERE = pathlib.Path(__file__).parent
_SRC = _HERE / "conv.c"
_SO = _HERE / "conv.so"
_FP = ctypes.POINTER(ctypes.c_float)

_LIB = None


def _build():
    stale = (not _SO.exists()) or (_SO.stat().st_mtime < _SRC.stat().st_mtime)
    if stale:
        subprocess.check_call([
            "gcc", "-O3", "-ffast-math", "-shared", "-fPIC",
            "-o", str(_SO), str(_SRC),
        ])
    return _SO


def lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    so = _build()
    L = ctypes.CDLL(str(so))

    L.conv1d_f32.argtypes = [_FP, _FP, _FP] + [ctypes.c_int] * 7
    L.conv1d_f32.restype = None

    L.conv2d_f32.argtypes = [_FP, _FP, _FP] + [ctypes.c_int] * 12
    L.conv2d_f32.restype = None

    L.conv3d_f32.argtypes = [_FP, _FP, _FP] + [ctypes.c_int] * 17
    L.conv3d_f32.restype = None

    L.winograd_2d_f32.argtypes = [_FP, _FP, _FP] + [ctypes.c_int] * 4
    L.winograd_2d_f32.restype = None

    L.conv2d_tiled_f32.argtypes = [_FP, _FP, _FP] + [ctypes.c_int] * 9
    L.conv2d_tiled_f32.restype = None

    _LIB = L
    return L


def fp(arr):
    return arr.ctypes.data_as(_FP)
