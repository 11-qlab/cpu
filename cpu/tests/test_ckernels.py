import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
from scipy import signal

from schema import Candidate
from benchmark import _inputs, _conv_direct_c, _conv_im2col_np


# C kernel = cross-correlation, valid mode (padding=0, stride=1, dilation=1):
#   y[o] = sum_{ki,ci} x[o+ki, ci] * w[ki, ci, co]
# scipy.signal.correlate(..., 'valid') matches this exactly.
# scipy.signal.convolve would flip the kernel -> different values.
def _ref_conv1d_valid(x, w):
    L, C = x.shape
    O = w.shape[-1]
    k = w.shape[0]
    ol = L - k + 1
    y = np.zeros((ol, O), np.float32)
    for co in range(O):
        for ci in range(C):
            y[:, co] += signal.correlate(x[:, ci], w[:, ci, co], mode='valid')
    return y


def _ref_conv2d_valid(x, w):
    H, W, C = x.shape
    k = w.shape[0]
    O = w.shape[-1]
    oh, ow = H - k + 1, W - k + 1
    y = np.zeros((oh, ow, O), np.float32)
    for co in range(O):
        for ci in range(C):
            y[..., co] += signal.correlate(x[..., ci], w[..., ci, co], mode='valid')
    return y


def test_conv1d_c_matches_ref():
    c = Candidate(op='conv', dims=1, variant='direct', in_shape=(32,),
                  channels_in=2, channels_out=3, kernel=5)
    x, w = _inputs(c)
    np.testing.assert_allclose(_conv_direct_c(c, x, w),
                               _ref_conv1d_valid(x, w),
                               rtol=1e-5, atol=1e-5)


def test_conv2d_c_matches_ref():
    c = Candidate(op='conv', dims=2, variant='direct', in_shape=(16, 16),
                  channels_in=2, channels_out=3, kernel=3)
    x, w = _inputs(c)
    np.testing.assert_allclose(_conv_direct_c(c, x, w),
                               _ref_conv2d_valid(x, w),
                               rtol=1e-5, atol=1e-5)


def test_conv2d_im2col_matches_direct():
    # im2col path shares the same cross-correlation semantics as C direct.
    c = Candidate(op='conv', dims=2, variant='im2col', in_shape=(16, 16),
                  channels_in=2, channels_out=3, kernel=3)
    x, w = _inputs(c)
    np.testing.assert_allclose(_conv_im2col_np(c, x, w),
                               _conv_direct_c(c, x, w),
                               rtol=1e-5, atol=1e-5)


def test_conv2d_c_with_padding():
    # padding=1 + kernel=3 on 16x16 -> 16x16 output ('same'-size)
    c = Candidate(op='conv', dims=2, variant='direct', in_shape=(16, 16),
                  channels_in=2, channels_out=3, kernel=3, padding=1)
    x, w = _inputs(c)
    y = _conv_direct_c(c, x, w)
    assert y.shape == (16, 16, 3)


def test_winograd_2d_matches_direct():
    # F(2,3) winograd is only valid for kernel=3, stride=1, pad=0, 2D.
    from benchmark import _conv_winograd_c
    c = Candidate(op='conv', dims=2, variant='winograd', in_shape=(16, 16),
                  channels_in=2, channels_out=3, kernel=3)
    x, w = _inputs(c)
    y_direct = _conv_direct_c(c, x, w)
    y_wino = _conv_winograd_c(c, x, w)
    assert y_wino.shape == y_direct.shape
    # winograd has more numerical error than direct; 1e-3 is generous but fine
    np.testing.assert_allclose(y_wino, y_direct, rtol=1e-3, atol=1e-3)


def test_winograd_falls_back_for_kernel5():
    from benchmark import _conv_winograd_c
    c = Candidate(op='conv', dims=2, variant='winograd', in_shape=(16, 16),
                  channels_in=2, channels_out=3, kernel=5)
    x, w = _inputs(c)
    y_direct = _conv_direct_c(c, x, w)
    y_wino = _conv_winograd_c(c, x, w)
    np.testing.assert_allclose(y_wino, y_direct, rtol=1e-5, atol=1e-5)
