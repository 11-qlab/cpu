"""Qubit and coupler selection from device calibration.

The claim: published calibration is a poor guide to which elements perform
well, a live probe is a good one, and fitting a model over all features is
worse than using the single strong feature.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import exp_qubit_selection as S


@pytest.fixture(scope='module')
def data():
    return S.load_qubits(), S.load_couplers()


def test_element_counts(data):
    qu, co = data
    assert len(qu) == 156
    assert len(co) == 176
    assert (qu.err > 0).all() and (co.err > 0).all()


def test_live_witness_beats_published_calibration(data):
    qu, co = data
    assert abs(S._spearman(qu.witness, qu.err)) > 0.6
    assert abs(S._spearman(qu.t1, qu.err)) < 0.4
    assert abs(S._spearman(co.witness, co.err)) > 0.6
    assert abs(S._spearman(co.cz_err, co.err)) < 0.4


def test_witness_wins_the_top5_selection(data):
    qu, _ = data
    preds = {'witness': -qu.witness, 't1': -qu.t1}
    res = S.select(qu, preds, ks=(5,)).set_index('predictor')
    assert res.loc['witness', 'hit'] > res.loc['t1', 'hit'] + 30
    assert res.loc['witness', 'regret'] < res.loc['t1', 'regret']


def test_combining_features_does_not_help(data):
    """One near-sufficient feature: fitting a model over all of them adds noise.

    Deliberately numpy-only. sklearn pulls in libgomp, which failed to map into
    memory on the 1.6 GB sandbox and turned this into a flaky test -- the
    property under test does not need a gradient-boosted model, only a linear
    fit on standardised features.
    """
    qu, _ = data
    feats = ['t1', 'p1_zero', 'p1_one', 'ramsey', 'degree', 'witness']
    X, y = qu[feats].to_numpy(float), qu.err.to_numpy(float)
    Xs = (X - X.mean(0)) / np.where(X.std(0) == 0, 1, X.std(0))
    A = np.hstack([Xs, np.ones((len(Xs), 1))])
    lam = 1.0
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
    model_rho = abs(S._spearman(A @ w, y))
    witness_rho = abs(S._spearman(qu.witness, y))
    assert model_rho <= witness_rho + 0.05, (
        f'linear model rho {model_rho:.3f} vs witness {witness_rho:.3f}: '
        'if a model starts beating the witness, revisit the conclusion')
