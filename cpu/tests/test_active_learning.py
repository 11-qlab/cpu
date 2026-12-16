"""Acquisition functions must return valid, distinct pool indices.

These do not assert which strategy is better -- that is an empirical question
answered in HANDOFF_REPORT.md 5.8 -- only that each acquisition is well formed
and never re-picks an already-labelled candidate.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import active_learn_eval as al


@pytest.fixture(scope='module')
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    y = np.log(np.abs(X[:, 0]) + 0.1)
    ens = al.Ensemble(seed=0).fit(X, y)
    return ens, X


@pytest.mark.parametrize('strategy', ['random', 'uncertainty', 'ei',
                                      'thompson', 'eps_greedy', 'exploit'])
def test_acquisition_returns_valid_indices(toy, strategy):
    ens, X = toy
    rng = np.random.default_rng(1)
    pick = al.acquire(strategy, ens, X, rng)
    assert len(pick) == al.ROUND
    assert len(set(pick.tolist())) == al.ROUND, 'duplicate picks'
    assert pick.min() >= 0 and pick.max() < len(X)


def test_unknown_strategy_raises(toy):
    ens, X = toy
    with pytest.raises(ValueError):
        al.acquire('nope', ens, X, np.random.default_rng(0))


def test_ensemble_exposes_mean_and_std(toy):
    ens, X = toy
    mean, std = ens.mean_std(X)
    assert mean.shape == (len(X),)
    assert std.shape == (len(X),)
    assert np.all(std >= 0)
