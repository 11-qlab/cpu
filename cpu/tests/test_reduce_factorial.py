"""The four-timing mechanism test for the reduce channel penalty."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import reduce_factorial as RF


def test_constant_penalty_is_detected():
    """Same ratio at both sizes -> size-independent."""
    r = RF.analyse(4096, 2.0, 9.5, 16384, 8.0, 38.0)
    assert r['verdict'] == 'SIZE-INDEPENDENT'
    assert abs(r['penalty_ratio_n1'] - r['penalty_ratio_n2']) < 0.2


def test_growing_penalty_recovers_g():
    """Ratio 4x at N1 and 4*4^g at N2 -> g recovered."""
    g = 0.5
    t1c1, t1c4 = 2.0, 8.0                       # 4x at N1
    ratio2 = 4.0 * (16384 / 4096) ** g          # grows with size
    r = RF.analyse(4096, t1c1, t1c4, 16384, 8.0, 8.0 * ratio2)
    assert r['verdict'] == 'EXPONENT SHIFT'
    assert abs(r['g'] - g) < 1e-9


def test_shrinking_penalty_is_neither():
    r = RF.analyse(4096, 2.0, 8.0, 16384, 8.0, 9.0)
    assert r['verdict'] == 'NEITHER'


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        RF.analyse(4096, 0.0, 8.0, 16384, 8.0, 32.0)
    with pytest.raises(ValueError):
        RF.analyse(16384, 2.0, 8.0, 4096, 8.0, 32.0)


def test_the_one_real_pair_reproduces_the_measured_ratio():
    """N=4096: C=1 is 2.08us, C=4 is 9.85us -- the measured 4.7x."""
    r = RF.analyse(4096, 2.08, 9.85, 16384, 12.0, 120.0)
    assert abs(r['penalty_ratio_n1'] - 4.74) < 0.05


def test_refit_refuses_a_bad_g():
    """A g outside the safe band must raise, not return a confident number.

    LOO on the six points: 31% median at g=0.20, 245% at g=0.50, 3692% at g=1.0.
    """
    import schema
    import simulate_full as SF
    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    lat = np.median(S, axis=1)
    red = [c for c in cands if c.op == 'reduce']
    lat_red = np.array([lat[i] for i, c in enumerate(cands) if c.op == 'reduce'])

    with pytest.raises(ValueError, match='outside the safe band'):
        RF.refit_2param(red, lat_red, 0.50)
    with pytest.raises(ValueError):
        RF.refit_2param(red, lat_red, 0.0)


def test_refit_in_range_reproduces_the_reduce_labels():
    """At the optimum g the refit should be close on the six points."""
    import schema
    import simulate_full as SF
    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    lat = np.median(S, axis=1)
    red = [c for c in cands if c.op == 'reduce']
    lat_red = np.array([lat[i] for i, c in enumerate(cands) if c.op == 'reduce'])

    pred, g = RF.refit_2param(red, lat_red, 0.20)
    err = np.abs(pred - lat_red) / lat_red * 100
    assert g == 0.20
    assert np.median(err) < 25.0     # in-sample 20.5%; the LOO figure is 31.4%


def test_read_off_uses_the_three_known_cells():
    """One measurement decides it: three of the four (N,C) cells already exist."""
    # 7.41us -> g=0, size-independent
    r = RF.read_off(7.41)
    assert r['verdict'] == 'SIZE-INDEPENDENT'
    assert abs(r['g']) < 0.02
    # 5.61us -> g=0.20, inside the safe band
    r = RF.read_off(5.61)
    assert r['verdict'] == 'EXPONENT SHIFT'
    assert abs(r['g'] - 0.20) < 0.02
    assert RF.G_SAFE[0] <= r['g'] <= RF.G_SAFE[1]
    # 3.70us -> g=0.50, outside the safe band
    r = RF.read_off(3.70)
    assert abs(r['g'] - 0.50) < 0.02
    assert not (RF.G_SAFE[0] <= r['g'] <= RF.G_SAFE[1])


# The cell measured separately on the ARM64 box, after the label set was frozen.
# It is in KNOWN so the factorial is complete, but it is NOT in the label set --
# adding it there would change the pool from 513 to 514 and invalidate the report.
EXTERNAL = {(16384, 1): 4.231}


def test_known_cells_match_the_label_set():
    """Three cells come from the label set; one was measured separately.

    This test caught its own need for the distinction: when (16384, 1) was added
    to KNOWN the assertion failed with KeyError, because that cell is not in the
    data. That is the correct behaviour -- a value baked into the tool must be
    traceable to a measurement, and the two sources must not be confused.
    """
    import schema
    import simulate_full as SF
    schema.set_machine('neoverse_v2')
    cands, S = SF.load()
    lat = np.median(S, axis=1)
    got = {}
    for i, c in enumerate(cands):
        if c.op != 'reduce':
            continue
        N = int(np.prod(c.in_shape)) * c.channels_in
        if (N, c.channels_in) in RF.KNOWN:
            got[(N, c.channels_in)] = round(lat[i] * 1e6, 2)

    from_label_set = {k: v for k, v in RF.KNOWN.items() if k not in EXTERNAL}
    assert len(from_label_set) == 3, 'three cells should come from the label set'
    for k, v in from_label_set.items():
        assert got[k] == v, f'{k}: table says {v}, data says {got[k]}'

    for k, v in EXTERNAL.items():
        assert RF.KNOWN[k] == v
        assert k not in got, f'{k} must not be in the label set; it is external'


def test_the_external_cell_completes_the_factorial():
    """All four cells present, and the penalties differ -- the mechanism verdict."""
    assert set(RF.KNOWN) == {(4096, 1), (4096, 4), (16384, 1), (16384, 4)}
    r = RF.read_off(4.231)
    assert r['verdict'] == 'EXPONENT SHIFT'
    assert abs(r['g'] - 0.404) < 0.01
    assert r['penalty_ratio_n2'] > r['penalty_ratio_n1']
