"""RooflineRanker: predict efficiency ratio (latency / roofline), multiply
back by roofline at predict time.

Why this closes the MRE_slow gap:
  - roofline(c) extrapolates perfectly across shapes (analytical, no learned)
  - efficiency_ratio = latency / roofline varies 0.05-0.9, mostly by variant
    (im2col ~0.15, xnnpack ~0.8, direct ~0.09) — much more stable than
    raw latency
  - the model learns a smaller function → better extrapolation to unseen shapes
"""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from scipy.stats import spearmanr

from features import FEATURE_NAMES, extract
from roofline import roofline_us, calibrate_roofline


def featurize(cands):
    return np.array([[extract(c)[k] for k in FEATURE_NAMES] for c in cands],
                    dtype=np.float64)


class RooflineRanker:
    def __init__(self, peaks=None):
        self.peaks = peaks or calibrate_roofline()
        self.model = GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=0)
        self.log_eff_max_ = 5.0

    def _roofline(self, cands):
        return np.array([roofline_us(c, self.peaks) for c in cands],
                        dtype=np.float64)

    def fit(self, cands, latencies):
        roofline = self._roofline(cands)
        efficiency = np.asarray(latencies) / np.maximum(roofline, 1e-9)
        y = np.log(np.maximum(efficiency, 1e-12))
        self.log_eff_max_ = float(y.max())
        self.model.fit(featurize(cands), y)
        return self

    def predict(self, cands):
        roofline = self._roofline(cands)
        log_eff = np.minimum(self.model.predict(featurize(cands)),
                             self.log_eff_max_)
        return roofline * np.exp(log_eff)


if __name__ == '__main__':
    import random
    from generate_candidates import generate
    from benchmark import run as bench
    from model import Ranker, evaluate

    peaks = calibrate_roofline()
    print(f'peaks: {peaks["peak_gflops"]:.1f} GFLOPS, {peaks["peak_gbps"]:.1f} GB/s')

    pool = generate()
    random.Random(0).shuffle(pool)
    train = pool[:250]
    hold = pool[250:350]

    print('bench train...')
    train_lats = np.array([bench(c)[0] for c in train], dtype=float)
    print('bench hold...')
    hold_lats = np.array([bench(c)[0] for c in hold], dtype=float)

    # Compare GBM vs Roofline+GBM on the same split
    for name, m in [
        ('GBM (baseline)', Ranker()),
        ('Roofline+GBM', RooflineRanker(peaks=peaks)),
    ]:
        m.fit(train, train_lats)
        pred = m.predict(hold)
        rel_err = np.abs(pred - hold_lats) / np.maximum(hold_lats, 1e-9)
        slow_mask = hold_lats > 20e-6
        rho, _ = spearmanr(pred, hold_lats)
        print(f'{name:18s}  spearman={rho:+.3f}  '
              f'MRE_slow={rel_err[slow_mask].max()*100:6.1f}%  '
              f'p95_slow={np.percentile(rel_err[slow_mask], 95)*100:5.1f}%  '
              f'MAPE={rel_err.mean()*100:5.1f}%')
