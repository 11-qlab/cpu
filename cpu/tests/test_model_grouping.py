"""Grouped Ranker behaviour.

The grouped path is only a win when groups are large enough, and it must
degrade safely (fall back to the global model) when they are not. These tests
pin the routing and the fallback, not the accuracy.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import schema
from model import Ranker, MODELS, AUTO_CANDIDATES
from generate_candidates import generate
from model import Ranker, group_key


@pytest.fixture(scope='module')
def labels():
    schema.set_machine('x86_avx2')
    df = pd.read_csv('data/bench.csv')
    pool = {c.key(): c for c in generate()}
    cands = [pool[k] for k in df.key]
    return cands, df.latency_s.to_numpy(float)


def test_group_key_schemes():
    c = generate()[0]
    assert group_key(c, 'op') == (c.op,)
    assert group_key(c, 'op_dims') == (c.op, c.dims)
    with pytest.raises(ValueError):
        group_key(c, 'nonsense')


def test_grouped_ranker_fits_and_predicts(labels):
    cands, lat = labels
    r = Ranker('huber', group='op_dims').fit(cands[:150], lat[:150])
    pred = r.predict(cands[150:])
    assert pred.shape == (50,)
    assert np.all(np.isfinite(pred))
    assert np.all(pred > 0)


def test_group_models_respect_min_group(labels):
    cands, lat = labels
    r = Ranker('huber', group='op_dims', min_group=30).fit(cands, lat)
    # every group it built must have at least min_group members
    keys = [group_key(c, 'op_dims') for c in cands]
    for g in r.group_models:
        assert keys.count(g) >= 30


def test_large_min_group_falls_back_to_global(labels):
    cands, lat = labels
    r = Ranker('huber', group='op_dims', min_group=10_000).fit(cands, lat)
    assert r.group_models == {}
    # and prediction still works via the global model
    assert np.all(np.isfinite(r.predict(cands[:10])))


def test_unknown_group_at_predict_time_uses_global(labels):
    cands, lat = labels
    r = Ranker('huber', group='op_dims', min_group=30).fit(cands[:150], lat[:150])
    unseen = [c for c in cands if group_key(c, 'op_dims') not in r.group_models]
    assert unseen, 'expected some group to be absent from the fit'
    assert np.all(np.isfinite(r.predict(unseen[:5])))


def test_predictions_are_clipped_to_training_range(labels):
    cands, lat = labels
    r = Ranker('huber').fit(cands[:150], lat[:150])
    pred = r.predict(cands)
    assert pred.max() <= np.exp(r.log_max_) * (1 + 1e-9)


def test_auto_selects_a_model(labels):
    cands, lat = labels
    r = Ranker('auto').fit(cands[:150], lat[:150])
    assert r.selected_model in ('huber', 'gbm', 'ridge')
    assert np.all(np.isfinite(r.predict(cands[150:160])))


def test_explicit_model_is_not_overridden(labels):
    cands, lat = labels
    r = Ranker('ridge').fit(cands[:150], lat[:150])
    assert r.selected_model == 'ridge'


def test_unfitted_ranker_raises():
    with pytest.raises(RuntimeError):
        Ranker('huber').predict(generate()[:2])


def test_old_pickles_still_load(labels, tmp_path):
    """A model pickled before the grouped-Ranker change must still predict."""
    import pickle
    cands, lat = labels
    r = Ranker('huber').fit(cands[:120], lat[:120])
    # simulate a legacy pickle: strip the attributes added later
    for attr in ('group', 'min_group', 'group_models', 'selected_model', 'cv'):
        r.__dict__.pop(attr, None)
    p = tmp_path / 'legacy.pkl'
    with open(p, 'wb') as f:
        pickle.dump({'ranker': r}, f)
    with open(p, 'rb') as f:
        loaded = pickle.load(f)['ranker']
    pred = loaded.predict(cands[120:130])
    assert pred.shape == (10,)
    assert np.all(np.isfinite(pred))


def test_fit_records_the_machine_profile(labels):
    import schema
    cands, lat = labels
    schema.set_machine('neoverse_v2')
    r = Ranker('huber').fit(cands[:150], lat[:150])
    assert r.machine == 'neoverse_v2'
    schema.set_machine('x86_avx2')


def test_predictions_do_not_depend_on_ambient_profile(labels):
    """A loaded model must give the same answer whatever the process is set to.

    The machine profile is global mutable state that changes the features, so
    without recording it a pickle silently returns different numbers depending
    on load order.
    """
    import pickle, tempfile
    import schema
    cands, lat = labels
    schema.set_machine('neoverse_v2')
    r = Ranker('huber').fit(cands[:150], lat[:150])
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        pickle.dump({'ranker': r}, f)
        path = f.name
    base = r.predict(cands[150:])

    for prof in ('x86_avx2', 'apple_m1', 'neoverse_n1'):
        schema.set_machine(prof)
        with open(path, 'rb') as f:
            r2 = pickle.load(f)['ranker']
        assert np.allclose(base, r2.predict(cands[150:])), prof
        # and the caller's profile is left alone
        assert schema.active_machine() == prof
    schema.set_machine('x86_avx2')


def test_legacy_pickle_without_machine_still_predicts(labels):
    cands, lat = labels
    r = Ranker('huber').fit(cands[:120], lat[:120])
    r.__dict__.pop('machine', None)
    assert np.all(np.isfinite(r.predict(cands[120:130])))


def test_gp_is_available_but_not_auto_selected(labels):
    """GP is far more accurate but worse for ranking at low label counts.

    Auto-selection scores on cross-validated log-error, where GP always wins, so
    including it would trade ranking (what the product uses) for absolute error
    (what it does not). It stays an explicit choice.
    """
    cands, lat = labels
    assert "gp" in MODELS
    assert "gp" not in AUTO_CANDIDATES
    r = Ranker("gp").fit(cands[:150], lat[:150])
    assert r.selected_model == 'gp'
