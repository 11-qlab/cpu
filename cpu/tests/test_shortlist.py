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
