import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from scipy.stats import spearmanr

from features import FEATURE_NAMES, extract
from schema import Candidate


def featurize(cands):
    return np.array([[extract(c)[k] for k in FEATURE_NAMES] for c in cands], dtype=np.float64)


class Ranker:
    """
    Surrogate for CPU kernel latency.

    Target is log(latency) (latency > 0), so exp(pred) is strictly positive
    and fast candidates stay distinguishable (no floor-collapse tie).
    """

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=0)
        self.log_max_ = 0.0

    def fit(self, cands, latencies):
        X = featurize(cands)
        y = np.log(np.maximum(latencies, 1e-12))
        self.log_max_ = float(y.max())
        self.model.fit(X, y)
        return self

    def predict_log(self, cands):
        p = self.model.predict(featurize(cands))
        return np.minimum(p, self.log_max_)

    def predict(self, cands):
        return np.exp(self.predict_log(cands))


def regret_at_k(pred_latencies, true_latencies, k=10):
    """Extra latency (seconds) paid by running predicted-top-K instead of
    true-top-K. Perfect predictor -> 0.0."""
    pred = np.asarray(pred_latencies)
    true = np.asarray(true_latencies)
    k = min(k, len(true))
    pred_idx = np.argsort(pred)[:k]
    true_idx = np.argsort(true)[:k]
    return float(true[pred_idx].sum() - true[true_idx].sum())


def evaluate(ranker, cands, latencies, k=10):
    pred = ranker.predict(cands)
    rho, _ = spearmanr(pred, latencies)
    true_order = np.argsort(latencies)
    pred_order = np.argsort(pred)
    true_top = set(true_order[:k])
    pred_top = set(pred_order[:k])
    hit = len(true_top & pred_top) / k
    reg = regret_at_k(pred, latencies, k=k)
    denom = float(np.sum(np.sort(latencies)[:k])) + 1e-12
    return {
        'spearman': float(rho),
        'top_k_hit': float(hit),
        'k': k,
        'regret_s': reg,
        'regret_frac': reg / denom,
    }


def to_dataframe(cands, latencies, synthetic_flags):
    rows = []
    for c, t, s in zip(cands, latencies, synthetic_flags):
        row = {'key': c.key(), 'op': c.op, 'dims': c.dims, 'variant': c.variant,
               'latency_s': t, 'synthetic': s}
        row.update(extract(c))
        rows.append(row)
    return pd.DataFrame(rows)


def from_dataframe(df):
    cands, lats, syns = [], [], []
    for _, r in df.iterrows():
        c = Candidate(op=r['op'], dims=int(r['dims']), variant=r['variant'],
                      in_shape=(0,))
        lats.append(float(r['latency_s']))
        syns.append(int(r.get('synthetic', 0)))
        cands.append(c)
    return cands, lats, syns
