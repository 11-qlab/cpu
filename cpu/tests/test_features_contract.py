"""Contract tests for the feature module and machine profiles.

The regression this guards: features.py once defined _cache_features *below*
the module-level FEATURE_NAMES = list(extract(_PROBE).keys()), so importing
the module raised NameError and every entry point in the repo died on import.
Anything that touches module-level evaluation order belongs here.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import schema
from schema import Candidate
from features import (FEATURE_NAMES, OLD_FEATURE_NAMES, V1_NAMES, V2_NAMES,
                      CACHE_FEATURE_NAMES, CACHE_V2_FEATURE_NAMES, extract)
from generate_candidates import generate


@pytest.fixture(autouse=True)
def _restore_machine():
    before = schema.active_machine()
    yield
    schema.set_machine(before)


def test_module_imports_and_feature_names_populated():
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    assert len(FEATURE_NAMES) > 0


def test_feature_set_sizes_are_consistent():
    assert len(CACHE_FEATURE_NAMES) == 7
    assert len(CACHE_V2_FEATURE_NAMES) == 2
    assert len(V1_NAMES) == len(OLD_FEATURE_NAMES) + 7
    assert len(V2_NAMES) == len(V1_NAMES) + 2
    assert set(OLD_FEATURE_NAMES) <= set(V1_NAMES) <= set(V2_NAMES)


def test_every_candidate_extracts_all_features():
    for c in generate():
        f = extract(c)
        assert set(f.keys()) == set(FEATURE_NAMES), c.key()
        assert all(np.isfinite(v) for v in f.values()), c.key()


def test_machine_profiles_switch_features():
    c = Candidate(op='conv', dims=2, variant='im2col', in_shape=(48, 32),
                  channels_in=3, channels_out=8, kernel=5)
    schema.set_machine('x86_avx2')
    a = extract(c)
    schema.set_machine('apple_m1')
    b = extract(c)
    # a larger L1 must not lower the modelled hit rate
    assert b['l1_hit_rate'] >= a['l1_hit_rate']
    assert b['ws_bytes_log'] == a['ws_bytes_log']   # shape-only, profile-free


def test_unknown_machine_profile_raises():
    with pytest.raises(KeyError):
        schema.set_machine('pentium4')


def test_v2_im2col_l1_actually_binds():
    """The v1 im2col feature divided by L2 and was 1.0 for the whole pool.
    The v2 version must produce real variation at large im2col shapes."""
    schema.set_machine('x86_avx2')
    big = Candidate(op='conv', dims=2, variant='im2col', in_shape=(48, 32),
                    channels_in=3, channels_out=8, kernel=5)
    small = Candidate(op='conv', dims=2, variant='im2col', in_shape=(16, 16),
                      channels_in=1, channels_out=8, kernel=3)
    assert extract(big)['im2col_l1_hit_rate'] < 1.0
    assert (extract(big)['im2col_l1_hit_rate']
            < extract(small)['im2col_l1_hit_rate'])


def test_perf_preflight_reports_a_state():
    from perf_counters import available
    state, why = available()
    assert state in ('full', 'software_only', 'blocked')
    assert isinstance(why, str) and why
