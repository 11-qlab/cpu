"""The framework applied to quantum hardware kernels.

Data: Kingston-156Q (CC-BY-4.0), 216 circuits on IBM Heron r2. These tests pin
the claims made in the paper's quantum section, including the one that was
wrong first time round: conformal coverage collapses if calibration scores are
computed in-sample.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import exp_quantum as Q


@pytest.fixture(scope='module')
def data():
    return Q.load()


def test_data_loads_with_expected_shape(data):
    assert len(data) == 216
    assert data.family.nunique() == 3
    assert data.mean_abs_z_err.between(0.01, 1.01).all()


def test_model_beats_calibrated_single_feature_baselines(data):
    c = Q.cv(data)
    b = Q.baselines(data)
    assert c['rho'] > 0.95
    for col, v in b.items():
        assert c['rho'] > v['rho'] + 0.2, f'{col} baseline unexpectedly strong'


def test_generalises_forward_in_time(data):
    t = Q.temporal(data)
    assert t['test_temporal']['rho'] > 0.9
    assert t['test_temporal']['p50'] < 15


def test_new_physics_regime_degrades_but_still_ranks(data):
    t = Q.temporal(data)
    ood = t['test_ood_physics']
    assert ood['p50'] > t['test_temporal']['p50'] * 5
    assert ood['rho'] > 0.5, 'ranking should survive even where the level does not'


def test_topk_beats_the_gate_count_baseline(data):
    tk = Q.topk(data, ks=(10,)).iloc[0]
    assert tk.hit > tk.base_hit
    assert tk.regret < tk.base_regret


def test_labels_are_more_repeatable_than_cpu_timings(data):
    lv = Q.label_variance(data)
    assert lv['n_repeated'] > 5
    # CPU timings moved >20% for one candidate in ten; shot-averaged fidelity
    # does not (error scale here is 0.03-1.0)
    assert lv['median_sd'] < 0.02


def test_conformal_needs_out_of_fold_scores(data):
    c = Q.conformal(data)
    for _, r in c.iterrows():
        assert r.coverage > r.nominal - 10, (
            'coverage far below nominal suggests in-sample calibration scores')


def test_onboarding_recipe_transfers_to_a_new_regime(data):
    """The CPU five-label shift also fixes a new physics regime."""
    cal, guard, thr = Q.calibrate_ood(data, ks=(5,), seeds=8)
    zero = cal[cal.calib == 0].p50.iloc[0]
    five = cal[cal.calib == 5].p50.iloc[0]
    assert five < zero / 1.5, 'the shift should substantially reduce error'
    assert five > 5, 'but not to in-distribution levels: ranking is broken'


def test_shift_does_not_repair_ranking(data):
    cal, _, _ = Q.calibrate_ood(data, ks=(10,), seeds=8)
    zero = cal[cal.calib == 0].rho.iloc[0]
    after = cal[cal.calib == 10].rho.iloc[0]
    assert abs(after - zero) < 0.05, 'a constant shift cannot reorder anything'


def test_guard_separates_regimes(data):
    _, guard, _ = Q.calibrate_ood(data, ks=(5,), seeds=4)
    assert guard['test_ood_physics']['flagged'] == 100.0
    assert guard['val']['flagged'] == 0.0
    assert guard['test_temporal']['flagged'] == 0.0
