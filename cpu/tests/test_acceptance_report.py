"""The acceptance report: stable metric as pass/fail, max as diagnostic."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import acceptance_report as AR
import schema


@pytest.fixture(scope='module')
def data():
    schema.set_machine('neoverse_v2')
    return AR.SF.load()


def test_wilson_interval_is_sane():
    assert AR.wilson(20, 20)[0] < 100.0     # upper bound clamps
    lo, hi = AR.wilson(10, 20)
    assert lo < 50 < hi
    lo, hi = AR.wilson(0, 20)
    assert lo == 0.0 and hi < 25


def test_report_metrics_are_computable(data):
    cands, S = data
    df, diag = AR.evaluate(cands, S, 'v2', 'gbm', seeds=3)
    for c in ('band40', 'median', 'p90', 'mre_slow', 'regret'):
        assert c in df.columns
        assert np.isfinite(df[c]).all()
    assert 0 <= df.band40.min() and df.band40.max() <= 100
    assert len(diag) > 0


def test_band40_clears_the_bar_and_max_does_not(data):
    """The whole point: one metric passes its bar, the other cannot.

    The two are different units (a fraction of candidates vs a relative error),
    so they are compared against their own bars, not against each other.
    """
    cands, S = data
    df, _ = AR.evaluate(cands, S, 'v2', 'gbm', seeds=5)
    assert df.band40.median() > AR.BAR_BAND40     # passes its bar
    assert df.mre_slow.median() > 40.0            # cannot meet the historical 40%


def test_diagnostic_names_the_small_groups(data):
    """The worst kernels are the groups with the fewest candidates."""
    cands, S = data
    _, diag = AR.evaluate(cands, S, 'v2', 'gbm', seeds=5)
    worst_ops = set(diag.head(8).op)
    assert 'reduce' in worst_ops or 'pool' in worst_ops


def test_model_factory_rejects_unknown_names():
    """A silent fallthrough once made a 'gp' comparison score as 'gbm'.

    The claims run comparing the Gaussian process against GBM returned identical
    MRE_slow for both, because this factory returned GBM for any name it did not
    recognise. It raises now.
    """
    import pytest as _pytest
    assert AR.model('huber') is not None
    assert AR.model('gbm') is not None
    with _pytest.raises(ValueError):
        AR.model('gp')
    with _pytest.raises(ValueError):
        AR.model('typo')
