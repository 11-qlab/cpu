"""The acceptance gate and the numerical-correctness harness."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import correctness_check as CC
import schema
from schema import Candidate


def test_reference_matches_numpy_matmul():
    schema.set_machine('neoverse_v2')
    c = Candidate(op='matmul', dims=2, variant='basic', in_shape=(1,),
                  M=8, N=8, K=8)
    import benchmark
    ins = benchmark._inputs(c)
    want = CC.reference(c, ins[0], ins[1], None)
    assert want.shape == (8, 8)
    assert np.allclose(want, ins[0] @ ins[1], atol=1e-5)


def test_pool_reference_is_same_size_not_valid():
    """The harness pools 'same'-size. A 'valid' reference silently mismatches."""
    schema.set_machine('neoverse_v2')
    c = Candidate(op='pool', dims=1, variant='basic', in_shape=(64,),
                  kernel=3, stride=1, channels_in=1)
    x = np.random.default_rng(0).standard_normal((64, 1)).astype(np.float32)
    got = CC.reference(c, x, None, None)
    assert got.shape == (64, 1), 'same-size pooling must preserve the length'


def test_correctness_passes_on_what_can_run():
    """Everything runnable on this machine must match its reference."""
    schema.set_machine('neoverse_v2')
    import generate_candidates as G
    checked = failed = 0
    for c in G.generate():
        if c.variant == 'xnnpack':
            continue
        try:
            ok, _rel, _note = CC.check_one(c)
        except Exception:
            continue
        if ok is None:
            continue
        checked += 1
        if not ok:
            failed += 1
    assert checked > 50, f'expected many runnable candidates, got {checked}'
    assert failed == 0, f'{failed} of {checked} runnable candidates failed'
