"""Cross-machine weight transfer.

The practical question is whether a model labelled on one machine can be reused
on another. It cannot here, and these tests pin the reasons so the conclusion
does not quietly rot.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import features
import schema
from model import from_dataframe
import wsp_transfer as T


@pytest.fixture(scope='module')
def models():
    return T.fit('data/bench_arm64_400.csv'), T.fit('data/bench_numpy.csv')


def test_weight_vectors_are_only_partly_aligned(models):
    a, b = models
    cos = float(a['w'] @ b['w'] / (np.linalg.norm(a['w']) * np.linalg.norm(b['w'])))
    # not the same program: if this ever rises near 1.0, transfer becomes viable
    assert -1.0 <= cos <= 1.0
    assert cos < 0.9, 'weights unexpectedly aligned; revisit the transfer conclusion'


def test_in_domain_beats_transfer(models):
    a, b = models
    indom = T.score(b['model'], b['X'], b['lat'])
    transfer = T.score(a['model'], b['X'], b['lat'])
    assert indom['p50'] < transfer['p50']


def test_intercept_shift_fixes_level_not_ranking(models):
    a, b = models
    raw = T.score(a['model'], b['X'], b['lat'])
    p = np.exp(a['model'].predict(b['X']))
    shift = float(np.median(np.log(b['lat']) - np.log(p)))
    cal = T.score(a['model'], b['X'], b['lat'], shift=shift)
    # level improves sharply, ranking is unchanged by a constant
    assert abs(cal['median_ratio'] - 1.0) < 0.01
    assert abs(cal['spearman'] - raw['spearman']) < 1e-6
