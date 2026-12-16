"""Leave-one-class-out: the model must not silently generalise to a new class.

Two things are pinned here: that it fails (so nobody assumes otherwise), and
that the distribution guard catches the failure (so the tool stays safe).
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

from leave_one_class_out import run


@pytest.fixture(scope='module')
def loco():
    return run(models=('huber',))


def test_every_class_is_tested(loco):
    assert len(loco) >= 6
    assert loco.n.min() >= 12


def test_unseen_class_is_worse_than_in_distribution(loco):
    # in-distribution p50 is ~11%; an unseen class must be clearly worse
    assert loco.huber_p50.median() > 25.0


def test_guard_fires_for_unseen_classes(loco):
    assert (loco.ood_flag > 50).all(), (
        'the guard must warn on every held-out class, or the shortlist tool '
        'would report a confident number for an operator it cannot predict')


def test_matmul_is_the_worst_case(loco):
    """Class-specific feature blocks (matmul_M/N/K are 0 for everything else)
    leave those weights unconstrained when the class is absent from training."""
    worst = loco.loc[loco.huber_p50.idxmax()]
    assert worst.cls.startswith('matmul')
