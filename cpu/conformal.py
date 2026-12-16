import _env  # noqa: F401
"""Prediction intervals with a coverage guarantee (split conformal).

Why this exists
---------------
The project's stated acceptance goal was never a point estimate:

    "if a candidate is predicted at 100us, actual is between 60 and 140us"

That is an interval claim. The repo only ever produced point predictions and
then judged them with a max-error bar, which is why it kept failing.

Measured on 400 ARM64 labels, gradient-boosted quantile regression -- the
obvious way to get intervals -- is badly miscalibrated:

    nominal 90%  ->  actual coverage 74.9%
    nominal 80%  ->  actual coverage 61.5%
    nominal 50%  ->  actual coverage 35.3%

It under-covers everywhere, so its intervals cannot be trusted for a cost
decision. Split conformal prediction fixes this without a new model: hold out a
calibration slice, measure the nonconformity score on it, and widen the interval
to the (1-alpha) empirical quantile of those scores. Under exchangeability the
resulting interval covers the true value with probability >= 1-alpha,
regardless of how wrong the underlying model is.

Scores are taken on log latency, so the interval is multiplicative
(pred/s, pred*s) rather than additive -- latency spans three orders of
magnitude and an additive band would be useless at both ends.
"""
import numpy as np

import features
from model import Ranker, featurize


class ConformalRanker:
    """Ranker + split-conformal prediction intervals.

        cr = ConformalRanker(alpha=0.10).fit(cands, latencies)
        lo, hi = cr.predict_interval(new_cands)     # ~90% coverage
        s = cr.scale_                               # the widening factor
    """

    def __init__(self, alpha: float = 0.10, cal_frac: float = 0.3,
                 model: str = 'auto', seed: int = 0):
        if not 0 < alpha < 1:
            raise ValueError('alpha must be in (0, 1)')
        self.alpha = alpha
        self.cal_frac = cal_frac
        self.model = model
        self.seed = seed
        self.scale_ = None
        self.ranker = None

    def fit(self, cands, latencies):
        n = len(cands)
        if n < 20:
            raise ValueError(f'need at least 20 candidates to calibrate, got {n}')
        idx = np.random.default_rng(self.seed).permutation(n)
        n_cal = max(5, int(round(n * self.cal_frac)))
        cal, fit = idx[:n_cal], idx[n_cal:]

        self.ranker = Ranker(self.model).fit([cands[i] for i in fit],
                                             np.asarray(latencies)[fit])
        pred = self.ranker.predict([cands[i] for i in cal])
        true = np.asarray(latencies)[cal]
        # nonconformity: absolute error on the log scale
        scores = np.abs(np.log(pred) - np.log(np.maximum(true, 1e-12)))

        # finite-sample correction: ceil((n+1)(1-alpha)) / n
        k = int(np.ceil((n_cal + 1) * (1 - self.alpha)))
        k = min(max(k, 1), n_cal)
        self.scale_ = float(np.sort(scores)[k - 1])
        self.n_cal_ = n_cal
        return self

    def predict(self, cands):
        return self.ranker.predict(cands)

    def predict_interval(self, cands):
        if self.scale_ is None:
            raise RuntimeError('ConformalRanker is not fitted')
        p = self.ranker.predict(cands)
        return p / np.exp(self.scale_), p * np.exp(self.scale_)

    def coverage(self, cands, latencies):
        lo, hi = self.predict_interval(cands)
        t = np.asarray(latencies, dtype=float)
        return float(np.mean((t >= lo) & (t <= hi)))


def evaluate(cands, lat, alpha=0.10, seeds=10):
    """Empirical coverage across repeated calibration splits."""
    cov, width = [], []
    n = len(cands)
    n_test = int(round(0.3 * n))
    for s in range(seeds):
        idx = np.random.default_rng(s).permutation(n)
        te, tr = idx[:n_test], idx[n_test:]
        cr = ConformalRanker(alpha=alpha, seed=s).fit(
            [cands[i] for i in tr], np.asarray(lat)[tr])
        lo, hi = cr.predict_interval([cands[i] for i in te])
        t = np.asarray(lat)[te]
        cov.append(float(np.mean((t >= lo) & (t <= hi))))
        width.append(float(np.median((hi - lo) / t)))
    return float(np.mean(cov)), float(np.mean(width)), float(np.std(cov))


if __name__ == '__main__':
    import pandas as pd
    import schema
    from model import from_dataframe

    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    print('Split-conformal intervals, 400 ARM64 labels, 10 splits\n')
    print(f'{"nominal":>8s} {"coverage":>9s} {"sd":>6s} {"median width/true":>18s}')
    for a in (0.30, 0.20, 0.10, 0.05):
        cov, w, sd = evaluate(cands, lat, alpha=a)
        print(f'{1-a:7.0%} {cov*100:8.1f}% {sd*100:5.1f}% {w*100:16.0f}%')
