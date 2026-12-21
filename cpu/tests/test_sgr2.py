"""SGR-2's partition guards and bounds must hold by construction."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import sgr2


def test_partition_is_disjoint_by_candidate_and_signature():
    X, y, sig, op = sgr2.load()
    ia, ib, ic = sgr2.partition(sig, 0)
    sgr2.assert_disjoint(ia, ib, ic, sig)   # raises if it fails
    assert len(ia) and len(ib) and len(ic)


def test_disjointness_assertion_actually_fires():
    """The guard must reject an overlapping partition, or it is decoration."""
    X, y, sig, op = sgr2.load()
    ia, ib, ic = sgr2.partition(sig, 0)
    with pytest.raises(AssertionError):
        sgr2.assert_disjoint(ia, ib, np.concatenate([ic, ia[:1]]), sig)


def test_clopper_pearson_zero_failures_matches_the_closed_form():
    """U = 1 - alpha^(1/n) for k=0."""
    n, conf = 50, 0.95
    expected = 1 - (1 - conf) ** (1 / n)
    assert abs(sgr2.clopper_pearson_upper(0, n, conf) - expected) < 1e-9


def test_clopper_pearson_is_monotone_in_failures():
    u = [sgr2.clopper_pearson_upper(k, 100, 0.95) for k in range(0, 20)]
    assert all(u[i] <= u[i + 1] for i in range(len(u) - 1))


def test_clopper_pearson_handles_extremes():
    assert sgr2.clopper_pearson_upper(0, 0, 0.95) == 1.0
    assert sgr2.clopper_pearson_upper(10, 10, 0.95) == 1.0


def test_threshold_selection_never_sees_the_evaluation_set():
    """choose_threshold takes only B's risk and sd -- no C argument exists."""
    import inspect
    params = set(inspect.signature(sgr2.choose_threshold).parameters)
    assert params == {'risk_b', 'sd_b', 'target', 'delta', 'min_coverage'}


def test_bound_uses_accepted_samples_only():
    """A failure among rejected points must not enter the rate."""
    y = np.array([1.0, 1.0, 1.0, 1.0])
    pred = np.array([1.0, 1.0, 1.0, 5.0])     # the 5x error is last
    sd = np.array([0.01, 0.01, 0.01, 9.0])    # ... and is rejected
    r = sgr2.evaluate(pred, sd, y, np.array(['conv'] * 4), tau=0.5,
                      target=0.30)
    assert r['accepted'] == 3
    assert r['failures'] == 0
    assert r['failure_rate'] == 0.0
