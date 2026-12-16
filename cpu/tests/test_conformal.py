"""Conformal intervals: the coverage guarantee is the whole point.

These assert calibration, because an interval that claims 90% and delivers 75%
is worse than no interval -- it invites a wrong decision.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import schema
from conformal import ConformalRanker, evaluate
from generate_candidates import generate
from model import from_dataframe


@pytest.fixture(scope='module')
def labels():
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    return cands, np.asarray(lat, dtype=float)


def test_interval_contains_point_prediction(labels):
    cands, lat = labels
    cr = ConformalRanker(alpha=0.1).fit(cands[:200], lat[:200])
    lo, hi = cr.predict_interval(cands[200:250])
    p = cr.predict(cands[200:250])
    assert np.all(lo <= p) and np.all(p <= hi)
    assert np.all(lo > 0)


def test_coverage_is_close_to_nominal(labels):
    cands, lat = labels
    cov, width, sd = evaluate(cands, lat, alpha=0.10, seeds=5)
    assert 0.80 <= cov <= 0.98, f'90% interval covered {cov:.3f}'


def test_wider_alpha_gives_wider_interval(labels):
    cands, lat = labels
    tight = ConformalRanker(alpha=0.30).fit(cands[:300], lat[:300])
    loose = ConformalRanker(alpha=0.05).fit(cands[:300], lat[:300])
    assert loose.scale_ > tight.scale_


def test_rejects_tiny_calibration_set(labels):
    cands, lat = labels
    with pytest.raises(ValueError):
        ConformalRanker().fit(cands[:10], lat[:10])


def test_rejects_bad_alpha(labels):
    with pytest.raises(ValueError):
        ConformalRanker(alpha=1.5)
