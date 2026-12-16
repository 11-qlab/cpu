"""Weight-space programming operations.

The point of these tests is that WSP edits must be *checked*, not assumed:
an edit that silently changes the function is worse than no edit.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import schema
from model import from_dataframe, Ranker
import wsp


@pytest.fixture
def view():
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    r = Ranker('huber').fit(cands, np.asarray(lat, float))
    return wsp.WeightView(r, cands, np.asarray(lat, float))


def test_refuses_gbm(view):
    cands, lat = view.cands, view.lat
    r = Ranker('gbm').fit(cands[:200], lat[:200])
    with pytest.raises(TypeError, match='linear'):
        wsp.WeightView(r, cands, lat)


def test_read_flags_unphysical_weights(view):
    df = view.read()
    assert len(df) == len(view.names)
    bad = set(df[df.violates_physics].feature)
    assert 'bytes_rw_log' in bad, 'more bytes cannot mean less latency'


def test_weights_are_in_raw_units(view):
    """A raw-unit weight is d(log latency)/d(raw feature).

    Raising the weight by 1 must raise the log prediction by exactly the raw
    feature's value for that candidate -- not by 1.0, which is what a
    standardised coefficient would do. This is the test that tells the two
    apart.
    """
    import features
    cands = view.cands[:1]
    x_val = features.extract(cands[0])['flops_log']
    base = np.log(view.predict(cands)[0])
    i = view.names.index('flops_log')
    original = view.w[i]
    view.set_weight('flops_log', original + 1.0, recentre=False)
    moved = np.log(view.predict(cands)[0])
    assert abs((moved - base) - x_val) < 1e-6
    view.set_weight('flops_log', original, recentre=False)


def test_set_weight_recentres_and_preserves_level(view):
    """Zeroing a weight must change the slope, not shift the whole model."""
    mean_before = np.log(view.predict()).mean()
    view.set_weight('kernel_log', 0.0)
    mean_after = np.log(view.predict()).mean()
    assert abs(mean_after - mean_before) < 1e-6


def test_cancelling_pairs_found_by_weight_not_correlation(view):
    pairs = view.cancelling_weight_pairs()
    names = {frozenset((a, b)) for a, b, *_ in pairs}
    assert frozenset(('bytes_rw_log', 'bytes_per_call_log')) in names


def test_merge_pair_reports_drift_when_not_redundant(view):
    before, after, wsum, drift = wsp.fix_merge_pair(
        view, 'bytes_rw_log', 'bytes_per_call_log')
    # this pair is genuinely load-bearing, so the edit must be seen to fail
    assert drift > 0.5


def test_program_uses_no_data(view):
    view.program({'flops_log': 1.0}, -20.0)
    assert view.w[view.names.index('flops_log')] == 1.0
    assert view.b == -20.0
    assert np.sum(np.abs(view.w)) == 1.0


def test_v3_fixes_the_unphysical_weight():
    """The interaction features exist to make bytes_rw_log physical.

    If this regresses, the v3 feature set has stopped doing its job and the
    weight-reading claim in the report no longer holds.
    """
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    lat = np.asarray(lat, float)
    w = {}
    for fs in ('v2', 'v3'):
        r = Ranker('huber', feature_set=fs).fit(cands, lat)
        sc, est = r.model[0], r.model[1]
        coef = est.coef_ / sc.scale_
        w[fs] = coef[r.feature_names.index('bytes_rw_log')]
    assert w['v2'] < 0, 'v2 is expected to carry the unphysical weight'
    assert w['v3'] > 0, 'v3 must make bytes_rw_log physical'


def test_feature_sets_have_expected_sizes():
    import features
    assert len(features.V2_NAMES) == 54
    assert len(features.V3_NAMES) == 54 + len(features.INTERACTION_FEATURE_NAMES)
    assert set(features.V2_NAMES) <= set(features.V3_NAMES)


def test_direction_removal_runs_and_restores(view):
    """The projection is applied then reverted; the model must be unchanged."""
    before = view.predict().copy()
    b0, b1, s0, s1, nrm = wsp.remove_direction(view, lambda c: c.op == 'pool')
    assert nrm > 0
    assert np.allclose(before, view.predict()), 'weights not restored'


def test_direction_removal_rejects_degenerate_group(view):
    with pytest.raises(ValueError):
        wsp.remove_direction(view, lambda c: c.op == 'nonexistent')


def test_shortcut_raises_clearly_when_threshold_unreachable(view):
    with pytest.raises(RuntimeError, match='no usable splits'):
        wsp.shortcut_circuit(view.cands, view.lat, threshold=50.0, seeds=1)


def test_label_variance_helpers_are_sane():
    """The repeat-count study must produce a stratified, deterministic sample."""
    from label_variance import pick
    a, b = pick(n=8, seed=0), pick(n=8, seed=0)
    assert [c.key() for c in a] == [c.key() for c in b], 'not deterministic'
    assert len({c.key() for c in a}) == 8
    assert all(c.variant != 'xnnpack' for c in a)
