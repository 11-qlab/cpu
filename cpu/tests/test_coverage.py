"""Coverage is not a bounds check, and the checks must fail for the right reasons."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest

import coverage as CV
import schema
from schema import Candidate


@pytest.fixture(autouse=True)
def _machine():
    schema.set_machine('neoverse_v2')


def _c(**kw):
    d = dict(op='conv', dims=2, variant='im2col', in_shape=(32, 32),
             channels_in=3, channels_out=16, kernel=3)
    d.update(kw)
    return Candidate(**d)


def test_unknown_variant_is_refused():
    r = CV.check(_c(variant='newbackend'))
    assert r['status'] == 'UNKNOWN_VARIANT'
    assert not r['prediction_authorized']
    assert r['action'] == 'register_and_benchmark'


def test_out_of_bounds_is_refused():
    r = CV.check(_c(channels_out=32), sd=0.03)
    assert r['status'] == 'OUT_OF_DOMAIN'
    assert not r['prediction_authorized']
    assert any('cout=32' in x for x in r['reasons'])


def test_confident_prediction_inside_bounds_is_authorized():
    r = CV.check(_c(), sd=0.03)
    assert r['prediction_authorized'], r['reasons']


def test_high_sd_is_refused():
    r = CV.check(_c(), sd=0.9)
    assert r['status'] == 'HIGH_UNCERTAINTY'
    assert not r['prediction_authorized']


def test_bounds_alone_do_not_authorize():
    """A sparse region with no sd must not slip through on bounds alone."""
    # reduce/basic spans 1024-65536 with six candidates: inside bounds, far apart
    c = Candidate(op='reduce', dims=1, variant='basic', in_shape=(8192,),
                  channels_in=2)
    r = CV.check(c, sd=None)
    assert not r['prediction_authorized'], (
        'a sparse region was authorized on bounds alone')
    assert 'sd' in ' '.join(r['reasons']).lower()


def test_pool_is_sparse_so_density_is_not_an_absolute_test():
    """The pool's own median neighbour count is small; a fixed threshold would
    reject shapes the model predicts to 1.5%."""
    st = CV.pool_stats()
    assert st['nbr_p50'] < 30, 'pool statistics look wrong'
    assert st['nn_p95'] > 1.0
