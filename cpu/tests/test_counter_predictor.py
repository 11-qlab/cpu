"""Path B code path, exercised on synthetic counters.

The counters here are fabricated, so nothing in this file is a result. It
checks the plumbing: that stage 1 and stage 2 train, that oracle mode runs,
and that timing-proxy counters are excluded -- a proxy like task_clock_ms is
elapsed time, so leaving it in would let the model read the answer off the
label.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import counter_predictor as cp
from generate_candidates import generate
from model import to_dataframe


@pytest.fixture(scope='module')
def synthetic(tmp_path_factory):
    df = pd.read_csv('data/bench.csv')
    pool = {c.key(): c for c in generate()}
    cands = [pool[k] for k in df.key]
    lat = df.latency_s.to_numpy(float)
    out = to_dataframe(cands, lat, df.synthetic.to_numpy())
    rng = np.random.default_rng(0)
    cyc = lat * 2.6e9
    out['cycles'] = cyc
    out['instructions'] = cyc * 1.4
    out['cache_references'] = rng.integers(1e5, 5e6, len(lat))
    out['cache_misses'] = out['cache_references'] * 0.2
    out['task_clock_ms'] = lat * 1000.0        # timing proxy, must be dropped
    p = tmp_path_factory.mktemp('ctr') / 'bench_counters.csv'
    out.to_csv(p, index=False)
    return str(p)


def test_load_finds_counter_columns(synthetic):
    df, cands, y, cols = cp.load(synthetic)
    assert 'cycles' in cols and 'cache_misses' in cols
    assert len(cands) == len(y) > 0


def test_derived_counters_are_computed(synthetic):
    df, _, _, cols = cp.load(synthetic)
    C = cp.add_derived(df[cols])
    for d in ('ipc', 'cpi'):
        assert d in C.columns
    assert np.all(np.isfinite(C['ipc'].to_numpy(float)))


def test_timing_proxies_are_dropped(synthetic):
    df, cands, y, cols = cp.load(synthetic)
    assert 'task_clock_ms' not in cols


def test_all_three_modes_run(synthetic):
    df, cands, y, cols = cp.load(synthetic)
    C = cp.add_derived(df[cols])
    for mode in ('direct', 'two_stage', 'oracle'):
        s = cp.run(cands, y, C, mode, seed=0)
        for k in ('p50', 'p90', 'within_2x', 'spearman'):
            assert np.isfinite(s[k]), f'{mode}.{k}'


def test_missing_counters_is_an_error(tmp_path):
    pd.read_csv('data/bench.csv').to_csv(tmp_path / 'x.csv', index=False)
    with pytest.raises(SystemExit):
        cp.load(str(tmp_path / 'x.csv'))
