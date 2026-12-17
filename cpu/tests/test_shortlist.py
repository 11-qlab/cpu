"""The distribution guard: interpolation is fine, extrapolation is flagged.

A model that silently extrapolates returns a confident number for a shape it
has never seen. This is the only thing standing between the shortlist tool and
that failure, so its discrimination is tested directly.
"""
import sys
import os
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import features
import schema
from model import from_dataframe
from schema import Candidate
from shortlist import DistributionGuard, load_pool


@pytest.fixture(scope='module')
def ref():
    schema.set_machine('neoverse_v2')
    cands, _, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    return cands


def _c(**kw):
    base = dict(op='conv', dims=2, variant='direct', in_shape=(16, 16),
                channels_in=1, channels_out=8, kernel=3)
    base.update(kw)
    return Candidate(**base)


def test_held_out_reference_is_mostly_in_distribution(ref):
    g = DistributionGuard(ref[100:], features.V2_NAMES)
    _, flag = g.score(ref[:100])
    assert flag.mean() < 0.25, f'{flag.mean():.0%} false-positive rate'


def test_interpolated_shapes_are_not_flagged(ref):
    g = DistributionGuard(ref, features.V2_NAMES)
    interp = [_c(in_shape=(24, 24)), _c(in_shape=(40, 40), channels_in=3)]
    _, flag = g.score(interp)
    assert not flag.any(), 'interpolation between known shapes must be allowed'


def test_extrapolated_shapes_are_flagged(ref):
    g = DistributionGuard(ref, features.V2_NAMES)
    far = [_c(in_shape=(128, 128), channels_out=32, kernel=5),
           _c(dims=3, in_shape=(32, 32, 32)),
           Candidate(op='matmul', dims=2, variant='basic',
                     in_shape=(512, 512), M=512, N=512, K=512)]
    _, flag = g.score(far)
    assert flag.all(), 'extrapolation must be caught'


def test_load_pool_reads_json(tmp_path):
    p = tmp_path / 'pool.json'
    p.write_text(json.dumps([dict(op='conv', dims=2, variant='direct',
                                  in_shape=[16, 16], channels_in=1,
                                  channels_out=8, kernel=3)]))
    pool = load_pool(str(p))
    assert len(pool) == 1 and pool[0].op == 'conv'
    assert len(load_pool(None)) == 513


def test_dispatch_floor_flags_the_fast_end():
    """Candidates at the NumPy call-overhead floor cannot be ranked.

    The pool's fastest candidate is 1.54 us against a published NumPy call
    overhead of 0.6-1.5 us, so its latency is the call machinery rather than
    the kernel. Excluding the sub-3us candidates leaves median top-20 regret
    unchanged and cuts its sd 3x.
    """
    import numpy as np
    import shortlist as SL

    lat = np.array([1.5e-6, 2.0e-6, 2.9e-6, 3.5e-6, 50e-6])
    mask, note = SL.at_floor(None, lat)
    assert mask.tolist() == [True, True, True, False, False]
    assert '3 candidate(s)' in note
    assert 'tie group' in note

    # nothing at the floor
    mask2, note2 = SL.at_floor(None, np.array([10e-6, 20e-6]))
    assert not mask2.any()
    assert 'no candidates' in note2


def test_floor_is_documented_not_magic():
    import shortlist as SL
    assert SL.DISPATCH_FLOOR_US == 3.0
    doc = (SL.at_floor.__doc__ or '') + (SL.__doc__ or '')
    assert 'overhead' in (SL.at_floor.__doc__ or '').lower()
