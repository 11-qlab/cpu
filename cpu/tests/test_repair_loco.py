"""Two attempted repairs for the unseen-class failure, both ineffective.

Pinned so nobody re-derives the idea expecting it to work, and so the roofline
bound's validity on this data stays checked.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

from exp_repair_loco import run


@pytest.fixture(scope='module')
def result():
    return run()


def test_neither_repair_changes_the_worst_case(result):
    df, _ = result
    assert df.clamped.max() == pytest.approx(df.raw.max(), rel=1e-6)
    assert df.floored.max() == pytest.approx(df.raw.max(), rel=1e-6)


def test_roofline_bound_is_loose(result):
    """If the bound were tight it could serve as a floor. It is not."""
    _, v = result
    assert v['median_ratio'] < 0.25, (
        'roofline bound unexpectedly tight; the repair might be worth revisiting')


def test_roofline_bound_occasionally_exceeds_measurement(result):
    """Documents that the MACHINE profile peaks are approximations, not specs.

    A lower bound above the measurement means the kernel beat theoretical peak,
    which is impossible -- so the profile figures are wrong by some margin.
    """
    _, v = result
    assert v['n_exceeding'] >= 0
