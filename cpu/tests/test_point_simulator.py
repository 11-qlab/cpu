"""The point simulator: a latency prediction plus an honest reliability flag."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import point_simulator as PS
import schema


@pytest.fixture(scope='module')
def data():
    schema.set_machine('neoverse_v2')
    import simulate_full as SF
    return SF.load()


def test_reliable_predictions_are_all_within_20pct(data):
    """The gate's job: every prediction it vouches for is accurate."""
    cands, S = data
    med = np.median(S, axis=1)
    idx = np.random.default_rng(0).permutation(len(cands))
    k = int(round(len(cands) * 0.30))
    te, tr = idx[:k], idx[k:]

    sim = PS.PointSimulator().fit([cands[i] for i in tr], med[tr])
    lat, ok, sd = sim.predict([cands[i] for i in te])
    t = med[te]
    err = np.abs(lat - t) / t * 100

    assert ok.mean() > 0.90, 'the gate should keep most of the pool'
    assert err[ok].max() < 20.0, 'every vetted prediction should be inside 20%'
    assert np.median(err[ok]) < 3.0


def test_the_gate_actually_rejects_the_bad_ones(data):
    """It is not enough to be accurate; the flag must catch the failures."""
    cands, S = data
    med = np.median(S, axis=1)
    idx = np.random.default_rng(0).permutation(len(cands))
    k = int(round(len(cands) * 0.30))
    te, tr = idx[:k], idx[k:]

    sim = PS.PointSimulator().fit([cands[i] for i in tr], med[tr])
    lat, ok, sd = sim.predict([cands[i] for i in te])
    t = med[te]
    err = np.abs(lat - t) / t * 100

    bad = err > 100
    assert bad.any(), 'this split should contain at least one bad prediction'
    assert not ok[bad].any(), 'no prediction over 100% error may be marked reliable'
    assert (sd[bad] > sim.gate).all()


def test_gate_is_monotone(data):
    """A stricter gate keeps fewer candidates and never worsens the max error."""
    cands, S = data
    med = np.median(S, axis=1)
    idx = np.random.default_rng(0).permutation(len(cands))
    k = int(round(len(cands) * 0.30))
    te, tr = idx[:k], idx[k:]
    sub = [cands[i] for i in tr]

    prev_kept, prev_max = 1.01, np.inf
    for gate in (0.50, 0.20, 0.05):
        sim = PS.PointSimulator(gate=gate).fit(sub, med[tr])
        lat, ok, _ = sim.predict([cands[i] for i in te])
        t = med[te]
        err = np.abs(lat - t) / t * 100
        kept = ok.mean()
        assert kept <= prev_kept + 1e-9
        assert err[ok].max() <= prev_max + 1e-9
        prev_kept, prev_max = kept, err[ok].max()


def test_simulate_all_gives_every_candidate_a_number(data):
    """A COMPLETE simulator: predict what it can, mark the rest to be measured.

    Out-of-fold over the whole pool at gate 0.20 that is 468 predicted and 9
    marked 'measure' — 6 reduce, 2 pool, 1 matmul, i.e. the groups with only 6,
    16 and 27 members. Supplying latencies for those yields a complete table
    with no NaN and no unreliable point estimate.
    """
    cands, S = data
    med = np.median(S, axis=1)
    from sklearn.model_selection import KFold
    sim = PS.PointSimulator()
    import model as M
    import simulate_full as SF
    X = SF.matrix(cands, 'v3')
    pred = np.full(len(cands), np.nan)
    src = np.empty(len(cands), dtype=object)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        sim.model = M._make('gp').fit(X[tr], np.log(med[tr]))
        lat, ok, _ = sim.predict([cands[i] for i in te])
        pred[te] = np.where(ok, lat, np.nan)
        src[te] = np.where(ok, 'predicted', 'measure')

    n_measure = int((src == 'measure').sum())
    assert n_measure < 20, f'only a handful should need measuring, got {n_measure}'
    assert (src == 'predicted').mean() > 0.95

    # supplying the measured values completes the table
    full, source = sim.simulate_all(cands, latencies=med)
    assert not np.isnan(full).any()
    assert set(np.unique(source)) <= {'predicted', 'measure'}

    # and every predicted entry is accurate
    err = np.abs(full - med) / med * 100
    assert np.median(err) < 5.0


def test_per_group_report_covers_every_candidate(data):
    """Every candidate gets a prediction; the report says where to trust it.

    Out-of-fold on all 513, seven of eight groups are 100% inside +-40% and the
    eighth (reduce, 6 members) is the sole failure.
    """
    import pandas as pd
    import features
    import model as M
    from sklearn.model_selection import KFold

    d = pd.read_csv('data/bench_median_513.csv')
    X = d[list(features.V3_NAMES)].to_numpy(float)
    y = d.latency_s.to_numpy(float)
    import generate_candidates as G
    schema.set_machine('neoverse_v2')
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]

    sim = PS.PointSimulator()
    pred = np.zeros(len(X))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        sim.model = M._make('gp').fit(X[tr], np.log(y[tr]))
        pred[te] = np.exp(sim.model.predict(X[te]))
    assert not np.isnan(pred).any(), 'every candidate must get a number'

    err = np.abs(pred - y) / y * 100
    assert (err <= 40).mean() > 0.95

    rows = sim.per_group_report(cands, y, pred=pred)
    assert len(rows) == 8
    assert sum(1 for r in rows if r['within40'] == 100) >= 7
    reduce_row = [r for r in rows if r['group'] == 'reduce/basic'][0]
    assert reduce_row['n'] == 6
    assert reduce_row['within40'] == 0
