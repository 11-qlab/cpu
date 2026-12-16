"""Model provenance.

We hit this for real: a model arrived whose training data could not be
identified, so there was no way to tell whether a measured score was in-sample
or out-of-sample. train.py now records provenance and model_info.py reads it.
"""
import sys
import os
import pickle

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import schema
from model import from_dataframe, Ranker


@pytest.fixture(scope='module')
def model_path(tmp_path_factory):
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench.csv'))
    r = Ranker('huber').fit(cands, np.asarray(lat, float))
    meta = {'created': 'test', 'source': 'data/bench.csv',
            'n_labels': len(cands), 'machine_profile': r.machine,
            'model': r.selected_model,
            'label_max_us': float(pd.read_csv('data/bench.csv').latency_s.max() * 1e6)}
    p = tmp_path_factory.mktemp('m') / 'model.pkl'
    with open(p, 'wb') as f:
        pickle.dump({'ranker': r, 'meta': meta}, f)
    return str(p)


def test_model_info_reads_provenance(model_path):
    from model_info import load
    ranker, meta = load(model_path)
    assert meta['n_labels'] == 200
    assert meta['machine_profile'] == 'neoverse_v2'
    assert ranker.machine == 'neoverse_v2'


def test_model_info_detects_matching_data(model_path, capsys):
    import model_info
    sys.argv = ['model_info.py', model_path, '--data', 'data/bench.csv']
    model_info.main()
    out = capsys.readouterr().out
    assert 'looks like the training data' in out


def test_model_info_detects_foreign_data(model_path, capsys):
    import model_info
    sys.argv = ['model_info.py', model_path, '--data', 'data/bench_arm64_400.csv']
    model_info.main()
    out = capsys.readouterr().out
    assert 'NOT the training data' in out
