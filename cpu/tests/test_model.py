

import numpy as np
import pytest


def test_gp_kernel_length_scale_is_bounded():
    """An unbounded length scale can collapse to zero, turning the GP into a
    constant predictor that reports the baseline's accuracy as its own. This
    happened on the GPU side (report 13.88); the guard belongs here too."""
    import model as M
    gp = M._make('gp').named_steps['gaussianprocessregressor']
    # `kernel` before fitting, `kernel_` after -- bounds are on the kernel itself
    lo, hi = gp.kernel.k1.k2.length_scale_bounds
    assert lo > 0, 'length_scale has no lower bound'
    assert hi > lo


def test_gp_does_not_collapse_on_the_pool():
    """The fitted model must vary its predictions, not return the training mean."""
    import pandas as pd
    import features
    import generate_candidates as G
    import schema
    import model as M
    schema.set_machine('neoverse_v2')
    d = pd.read_csv('data/bench_median_513.csv')
    by = {c.key(): c for c in G.generate()}
    X = np.array([[features.get(by[k], n) for n in features.V3_NAMES]
                  for k in d.key], float)
    y = d.latency_s.to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    m = M._make('gp').fit((X - mu) / sd, np.log(y))
    p = m.predict((X - mu) / sd)
    p = p[0] if isinstance(p, tuple) else p
    assert np.ptp(p) > 0.5, (
        f'predictions span only {np.ptp(p):.4f} in log space -- GP collapsed')


def test_check_fitted_detects_a_collapsed_model():
    """A constant predictor must be reported as not fitted.

    This is the check that would have caught the GPU GP collapse on day one
    (report 13.88): the model returned the training mean for every input and
    reported the baseline's accuracy as its own.
    """
    import numpy as np
    import model as M

    class Const:
        def predict(self, Z):
            return np.full(len(Z), 0.25)

    r = M.check_fitted(Const(), np.zeros((10, 3)))
    assert r['constant'] is True
    assert 'NOT FITTING' in r['message']
    assert r['span'] == 0.0


def test_check_fitted_accepts_a_real_fit():
    import numpy as np
    import model as M

    class Varying:
        def predict(self, Z):
            return np.linspace(-2.0, 2.0, len(Z))

    r = M.check_fitted(Varying(), np.zeros((10, 3)))
    assert r['constant'] is False
    assert r['message'] == ''
