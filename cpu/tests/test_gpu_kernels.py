"""GPU kernel transfer: problem cost is portable, solution ranking is not.

KernelBench-v3 (Apache-2.0): 2071 evaluations, 15 models x 60 problems x
{RTX 3090, H100, B200}. These pin the cross-GPU result that mirrors the CPU
cross-machine finding.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest

import exp_gpu_kernels as G


@pytest.fixture(scope='module')
def data():
    return G.load()


def test_shape(data):
    assert len(data) == 2071
    assert data.gpu.nunique() == 3
    assert data.problem.nunique() == 60


def test_problem_cost_is_portable(data):
    pt = G.problem_transfer(data)
    assert (pt.spearman > 0.95).all(), pt
    assert (pt.scale < 1).all(), 'faster GPUs should have a scale below 1'


def test_solution_ranking_is_not_portable(data):
    st = G.solution_transfer(data)
    assert (st.raw_ms < 0.6).all(), st
    assert (st.winner_agrees < 60).all(), st


def test_speedup_does_not_rescue_ranking(data):
    """Level normalisation never fixes ordering -- the CPU result, on GPUs."""
    st = G.solution_transfer(data)
    assert (st.speedup < 0.6).all(), st


def test_op_type_only_covers_successes(data):
    """A data trap worth pinning: failures carry no op_type, so grouping by it
    silently reports 100% success."""
    nulls = data[data.op_type.isna()]
    assert len(nulls) > 1000
    assert nulls.correct.mean() == 0.0
    assert data[data.op_type.notna()].correct.mean() == 1.0
