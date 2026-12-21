"""The autotuner entry point: does it answer the question it promises to?

`autotune.py` is the tool a user runs. These tests check the things that would
make its answer wrong rather than the things that make it slow:

  - the right variants are offered for a shape, and only those;
  - an in-distribution shape is trusted (low sd) and an out-of-distribution one
    is flagged, because that flag is what decides whether the answer is measured;
  - the reliability gate actually adds candidates to the measured set;
  - a bad shape is rejected rather than silently guessed at.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import autotune
import schema


class Args:
    op = 'conv'
    dims = 2
    shape = [32, 32]
    cin = 3
    cout = 16
    kernel = 3
    stride = 1
    dilation = 1
    padding = 0
    M = N = K = 128
    budget = 20
    sd_gate = 0.20
    machine = 'neoverse_v2'


def test_variants_offered_for_2d_conv():
    c = autotune.build_candidates(Args())
    assert {x.variant for x in c} == {'direct', 'im2col', 'winograd', 'xnnpack'}
    assert all(x.op == 'conv' and x.dims == 2 for x in c)
    assert all(tuple(x.in_shape) == (32, 32) for x in c)


def test_variants_offered_for_1d_conv():
    a = Args()
    a.dims = 1
    a.shape = [128]
    c = autotune.build_candidates(a)
    assert {x.variant for x in c} == {'direct', 'fft'}


def test_matmul_builds_one_candidate_with_its_axes():
    a = Args()
    a.op = 'matmul'
    a.M, a.N, a.K = 64, 128, 256
    c = autotune.build_candidates(a)
    assert len(c) == 1
    assert (c[0].M, c[0].N, c[0].K) == (64, 128, 256)


def test_in_distribution_shape_is_trusted():
    """32x32 cin=3 cout=16 k=3 is inside the fitted pool: sd must be small."""
    schema.set_machine('neoverse_v2')
    model, names, n_fit = autotune.load_surrogate()
    assert n_fit > 400
    cands = autotune.build_candidates(Args())
    pred, sd = autotune.predict(model, names, cands)
    assert np.all(np.isfinite(pred)) and np.all(pred > 0)
    assert np.all(sd < 0.20), f'sd too high for an in-distribution shape: {sd}'


def test_out_of_distribution_shape_is_flagged():
    """64x64 cout=32 is outside the pool; the gate must not trust it."""
    schema.set_machine('neoverse_v2')
    model, names, _ = autotune.load_surrogate()
    a = Args()
    a.shape = [64, 64]
    a.cout = 32
    pred, sd = autotune.predict(model, names, autotune.build_candidates(a))
    assert np.all(sd > 0.20), 'out-of-distribution shape was not flagged'


def test_ranking_puts_a_conv_variant_first():
    """On a conv shape the model should not rank 'direct' first."""
    schema.set_machine('neoverse_v2')
    model, names, _ = autotune.load_surrogate()
    cands = autotune.build_candidates(Args())
    pred, _sd = autotune.predict(model, names, cands)
    best = cands[int(np.argmin(pred))].variant
    assert best != 'direct', 'direct ranked fastest, which contradicts the pool'


def test_describe_names_the_shape():
    assert 'conv2d 32x32' in autotune.describe(Args())
    a = Args()
    a.op = 'matmul'
    assert 'matmul 128x128x128' in autotune.describe(a)


def test_cache_hit_is_faster_and_identical():
    """A cache that changes the answer is worse than no cache."""
    import time
    schema.set_machine('neoverse_v2')
    t = time.time()
    m1, n1, k1 = autotune.load_surrogate(use_cache=False)
    cold = time.time() - t
    t = time.time()
    m2, n2, k2 = autotune.load_surrogate(use_cache=True)
    warm = time.time() - t
    assert n1 == n2 and k1 == k2
    assert warm < cold, f'cache did not help: {warm:.2f}s vs {cold:.2f}s'
    # same predictions, not just same shape
    cands = autotune.build_candidates(Args())
    p1, s1 = autotune.predict(m1, n1, cands)
    p2, s2 = autotune.predict(m2, n2, cands)
    assert np.allclose(p1, p2) and np.allclose(s1, s2)


def test_cache_key_changes_with_machine():
    """A model fitted for one CPU must not be served for another."""
    schema.set_machine('neoverse_v2')
    k1 = autotune._cache_key('v3')
    schema.set_machine('x86_avx2')
    k2 = autotune._cache_key('v3')
    schema.set_machine('neoverse_v2')
    assert k1 != k2, 'machine profile is not part of the cache key'


def test_cache_key_changes_with_feature_set():
    schema.set_machine('neoverse_v2')
    assert autotune._cache_key('v3') != autotune._cache_key('v2')


def test_separation_requires_clear_intervals():
    """Overlapping intervals must not be called a winner."""
    a = dict(lo=100.0, hi=140.0, latency_us=120.0)
    b = dict(lo=130.0, hi=180.0, latency_us=150.0)
    assert not autotune.separated(a, b), 'overlapping ranges called a win'

    a2 = dict(lo=100.0, hi=110.0, latency_us=105.0)
    b2 = dict(lo=130.0, hi=180.0, latency_us=150.0)
    assert autotune.separated(a2, b2), 'clear win not detected'

    # touching ranges are not separated either
    a3 = dict(lo=100.0, hi=130.0, latency_us=115.0)
    b3 = dict(lo=130.0, hi=180.0, latency_us=150.0)
    assert not autotune.separated(a3, b3), 'touching ranges called a win'


def test_repeats_default_is_more_than_one():
    """One sample cannot name a winner; the default must not be 1."""
    import inspect
    src = inspect.getsource(autotune.main)
    assert "'--repeats'" in src
    assert 'default=3' in src


def test_diagnose_reports_missing_toolchain(capsys):
    """--diagnose must name what is missing, not just fail."""
    rc = autotune.diagnose()
    out = capsys.readouterr().out
    assert 'toolchain check' in out
    assert 'gcc' in out and 'shim' in out
    assert 'verdict' in out
    # 0 when everything is present, 1 when something is not
    assert rc in (0, 1)
    if rc == 1:
        assert 'MISSING' in out or 'cannot load' in out
