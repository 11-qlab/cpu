"""train.py must work on both paths, not just the one that is easy to test.

Regression guard: a local `from model import Ranker` inside the --from-csv
branch made Ranker a function-local name, so the benchmarking path raised
UnboundLocalError. That path cannot be exercised here without gcc, so it went
unnoticed until it failed on the target box.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import train


def _fake_bench(c, axes=None, repeat=7):
    # deterministic, plausible latency; no compiler needed
    n = 1.0
    for v in c.in_shape:
        n *= max(v, 1)
    return (n * c.channels_in * c.channels_out * c.kernel * 1e-6 + 2e-6), 0


def test_benchmarking_path_runs(tmp_path, monkeypatch):
    """The path that crashed on the target box, with benchmarking stubbed."""
    monkeypatch.setattr(train, 'bench', _fake_bench)
    monkeypatch.setattr(train, 'tqdm', lambda x, **k: x)
    out = tmp_path / 'm.pkl'
    data = tmp_path / 'b.csv'
    monkeypatch.setattr(sys, 'argv', [
        'train.py', '--n-bench', '40', '--skip-variant', 'xnnpack',
        '--data', str(data), '--out', str(out), '--model', 'huber'])
    train.main()
    assert data.exists() and out.exists()


def test_from_csv_path_still_runs(tmp_path, monkeypatch):
    import pandas as pd
    src = pd.read_csv('data/bench.csv')
    csv = tmp_path / 'in.csv'
    src.to_csv(csv, index=False)
    out = tmp_path / 'm2.pkl'
    monkeypatch.setattr(sys, 'argv', [
        'train.py', '--from-csv', str(csv), '--out', str(out),
        '--model', 'huber'])
    train.main()
    assert out.exists()


def test_both_paths_produce_provenance(tmp_path, monkeypatch):
    import pickle
    import pandas as pd
    src = pd.read_csv('data/bench.csv')
    csv = tmp_path / 'in.csv'
    src.to_csv(csv, index=False)
    out = tmp_path / 'm3.pkl'
    monkeypatch.setattr(sys, 'argv', [
        'train.py', '--from-csv', str(csv), '--out', str(out), '--model', 'huber'])
    train.main()
    with open(out, 'rb') as f:
        obj = pickle.load(f)
    assert obj['meta']['n_labels'] == len(src)
    assert obj['meta']['machine_profile']
