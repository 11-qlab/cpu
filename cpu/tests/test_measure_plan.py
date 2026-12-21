"""The calibration plan must cover the space, and the ingest must refuse bad data."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import pytest

import measure_plan


def test_plan_covers_every_op_variant_group(tmp_path):
    out = tmp_path / 'plan.csv'
    measure_plan.emit(60, str(out))
    d = pd.read_csv(out)
    import generate_candidates as G
    groups = {(c.op, getattr(c, 'variant', '?')) for c in G.generate()}
    got = {(r.op, r.variant) for r in d.itertuples()}
    assert groups == got, f'missing groups: {groups - got}'


def test_plan_spans_the_shape_range(tmp_path):
    """A plan of near-identical shapes would calibrate a level and nothing else."""
    out = tmp_path / 'plan.csv'
    measure_plan.emit(60, str(out))
    d = pd.read_csv(out)
    sizes = d.in_shape.map(lambda s: len(str(s)))
    assert sizes.nunique() >= 2


def test_ingest_rejects_an_empty_latency_column(tmp_path):
    out = tmp_path / 'plan.csv'
    measure_plan.emit(60, str(out))
    assert measure_plan.ingest(str(out)) == 1


def test_ingest_rejects_too_few_labels(tmp_path):
    out = tmp_path / 'few.csv'
    measure_plan.emit(20, str(out))
    d = pd.read_csv(out).head(20)
    d['latency_s'] = 0.001
    p = tmp_path / 'few2.csv'
    d.to_csv(p, index=False)
    assert measure_plan.ingest(str(p)) == 1


def test_ingest_rejects_non_positive_latencies(tmp_path):
    out = tmp_path / 'neg.csv'
    measure_plan.emit(60, str(out))
    d = pd.read_csv(out)
    d['latency_s'] = -1.0
    p = tmp_path / 'neg2.csv'
    d.to_csv(p, index=False)
    assert measure_plan.ingest(str(p)) == 1
