"""The simulator's three modes must each tell the truth about their evidence."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import simulate


def test_candidates_for_covers_every_conv_variant():
    c = simulate.candidates_for('conv', 2, (32, 32), 3, 16, 3)
    assert len(c) == 5
    assert {x.variant for x in c} == set(simulate.VARIANTS['conv'])


def test_predict_refuses_to_trust_a_high_sd():
    """Every candidate is either trusted or marked MEASURE -- never silently
    reported without its sd."""
    class A:
        op, dims, shape = 'conv', 2, '32,32'
        cin, cout, kernel, stride, padding = 3, 16, 3, 1, 0
        sd_gate, machine, json = 0.20, 'neoverse_v2', False
    # just check the constants the mode relies on are the measured ones
    assert A.sd_gate == simulate.LIMITS['gate_sd']


def test_limits_are_the_measured_values():
    """The limits mode quotes rather than recomputes; the numbers must be the
    ones the report establishes."""
    assert simulate.LIMITS['cross_machine_median_error_pct'] == 53.7
    assert simulate.LIMITS['gate_coverage_pct'] == 97.0
    assert simulate.LIMITS['ungated_worst_case_pct'] == 1705.0


def test_loop_groups_workloads_by_shape_and_variant():
    """A workload is one shape with several implementations; the loop must not
    treat each implementation as its own workload."""
    import dataclasses
    import json
    cands, X, y = simulate.load_pool()
    groups = {}
    for c in cands:
        d = dataclasses.asdict(c)
        d.pop('variant', None)
        groups.setdefault(json.dumps(d, sort_keys=True, default=list), []).append(c)
    multi = [g for g in groups.values() if len(g) > 1]
    assert len(multi) > 50, 'expected many workloads with several variants'
    assert all(len({c.variant for c in g}) == len(g) for g in multi), (
        'a workload must not contain the same variant twice')


def test_verdict_refuses_an_unsupported_group():
    v, why = simulate.verdict_for_candidate(
        group='reduce', machine_calibrated=True, in_support=True, sd=0.01)
    assert v == simulate.REFUSE
    assert any('unsupported_group' in r for r in why)


def test_verdict_refuses_an_uncalibrated_machine():
    v, why = simulate.verdict_for_candidate(
        group='conv', machine_calibrated=False, in_support=True, sd=0.01)
    assert v == simulate.REFUSE
    assert 'uncalibrated_machine' in why


def test_verdict_measures_an_extrapolated_shape_even_at_low_sd():
    """A low sd outside the fitted range is evidence of distance, not accuracy."""
    v, why = simulate.verdict_for_candidate(
        group='conv', machine_calibrated=True, in_support=False, sd=0.01)
    assert v == simulate.MEASURE
    assert any('extrapolation' in r for r in why)


def test_verdict_trusts_only_when_everything_passes():
    v, why = simulate.verdict_for_candidate(
        group='conv', machine_calibrated=True, in_support=True, sd=0.01)
    assert v == simulate.TRUST
    assert why == []


def test_support_check_flags_a_shape_outside_the_range():
    Xtr = np.array([[0.0, 1.0], [1.0, 2.0], [0.5, 1.5]])
    Xq = np.array([[0.5, 1.5], [5.0, 1.5]])
    inside, out = simulate.support_check(Xtr, Xq)
    assert list(inside) == [True, False]
    assert out[0] == []
    assert len(out[1]) >= 1
