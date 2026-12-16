"""Few-label calibration for a new backend.

The claim: a new implementation of a known operator breaks the level, not the
ranking, so a single multiplicative shift estimated from a few labels restores
accuracy. Pinned because it is the deployment recipe for adding a backend.
"""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
import pytest

import schema
import calibrate as C
from model import Ranker, from_dataframe
from exp_new_backend import run as backend_run


@pytest.fixture(scope='module')
def split():
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_xnn.csv'))
    lat = np.asarray(lat, float)
    keys = np.array([f'{c.op}/d{c.dims}/{c.variant}' for c in cands])
    m = keys == 'conv/d2/xnnpack'
    tr = [cands[i] for i in np.where(~m)[0]]
    te = [cands[i] for i in np.where(m)[0]]
    r = Ranker('huber', feature_set='v2').fit(tr, lat[~m])
    return r, te, lat[m]


def test_zero_labels_ranks_but_miscalibrates(split):
    r, te, tl = split
    s = C.score(r, te, tl)
    assert s['spearman'] > 0.9, 'ranking should survive without labels'
    assert s['p50'] > 100, 'level should be badly wrong without labels'


def test_shift_recovers_the_level(split):
    r, te, tl = split
    shift = C.calibrate(r, te[:5], tl[:5])
    s = C.score(r, te[5:], tl[5:], shift=shift)
    assert s['p50'] < 40, f'p50 after calibration {s["p50"]:.1f}%'


def test_shift_does_not_change_ranking(split):
    r, te, tl = split
    a = C.score(r, te, tl)
    b = C.score(r, te, tl, shift=-1.0)
    assert abs(a['spearman'] - b['spearman']) < 1e-9


def test_experiment_reproduces_the_headline():
    df, n = backend_run()
    zero = df[df.calib == 0].iloc[0]
    five = df[df.calib == 5].iloc[0]
    assert zero.p50 > 500, zero.p50
    assert five.p50 < 30, five.p50
    assert zero.spearman > 0.9


def test_recipe_generalises_but_not_to_mixed_classes():
    """The shift helps single-implementation classes and fails on mixed ones.

    Winograd is the counter-example that defines the rule: 25 real F(2,3)
    candidates and 26 direct fallbacks in one class, a 6.6x spread that no
    single scale can fit.
    """
    from exp_new_backend import generalise
    g = generalise(seeds=6).set_index('cls')
    # a single-implementation class with a level offset must improve
    assert g.loc['conv/d2/xnnpack', 'gain'] > 5
    # the degenerate constant-prediction class must improve too
    assert g.loc['matmul/d2/basic', 'gain'] > 10
    # the mixed class must not
    assert g.loc['conv/d2/winograd', 'gain'] < 1.5


def test_winograd_really_is_two_implementations():
    import pandas as pd
    import numpy as np
    import schema
    from model import from_dataframe
    schema.set_machine('neoverse_v2')
    cands, lat, syn = from_dataframe(pd.read_csv('data/bench_arm64_xnn.csv'))
    lat = np.asarray(lat, float); syn = np.asarray(syn)
    keys = np.array([f'{c.op}/d{c.dims}/{c.variant}' for c in cands])
    m = keys == 'conv/d2/winograd'
    assert syn[m].sum() > 5 and (1 - syn[m]).sum() > 5, 'expected a mixed class'
    real = np.median(lat[m][syn[m] == 0])
    fallback = np.median(lat[m][syn[m] == 1])
    assert fallback / real > 3, 'the two implementations should differ a lot'
