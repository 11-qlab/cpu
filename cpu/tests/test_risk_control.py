"""The risk-controlled gate must satisfy its own guarantee on synthetic data."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import risk_control as RC


def test_binomial_upper_is_above_the_empirical_rate():
    for k, n in ((0, 10), (5, 100), (50, 100), (99, 100)):
        u = RC.binomial_upper(k, n, 0.05)
        assert u >= k / n - 1e-12, (k, n, u)
        assert u <= 1.0


def test_binomial_upper_handles_the_extremes():
    assert RC.binomial_upper(0, 0, 0.05) == 1.0
    assert RC.binomial_upper(10, 10, 0.05) == 1.0


def test_sgr_finds_a_threshold_when_one_exists():
    rng = np.random.default_rng(0)
    n = 400
    score = rng.normal(size=n)          # higher = more trusted
    risk = np.where(score > 0, 0.01, 0.90)   # a clean separation
    tau, cov, bound = RC.sgr_threshold(risk, score, target_risk=0.30,
                                       delta=0.05)
    assert tau is not None
    assert 0.0 < cov <= 1.0
    assert bound <= 0.30


def test_sgr_returns_none_when_the_target_is_unreachable():
    """No threshold can help if every point is bad."""
    rng = np.random.default_rng(0)
    n = 200
    score = rng.normal(size=n)
    risk = np.full(n, 0.95)
    tau, cov, bound = RC.sgr_threshold(risk, score, target_risk=0.30,
                                       delta=0.05)
    assert tau is None and cov is None


def test_aurc_oracle_is_the_lower_bound():
    """relAURC must lie in [0, 1]: the oracle curve is the best possible."""
    rng = np.random.default_rng(0)
    n = 300
    risk = rng.exponential(size=n)
    score = -risk + rng.normal(scale=0.3, size=n)   # a good but imperfect ranking
    a, rel = RC.aurc(risk, score)
    assert 0.0 <= rel <= 1.0, f'relAURC out of range: {rel}'


def test_aurc_perfect_ranking_is_near_zero():
    risk = np.arange(1, 201, dtype=float)
    a, rel = RC.aurc(risk, -risk)      # perfectly sorted
    assert rel < 0.05
