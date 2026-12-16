"""Layer 5: acquisition strategies.

  - thompson_sampling: sample one draw, pick n smallest (exploration + exploit)
  - expected_improvement: direct progress toward a new best
  - cost_aware_ucb: value / cost, best when label cost varies
"""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np
from scipy.stats import norm


def thompson_sampling(ranker, X_pool, n):
    draws = ranker.sample(X_pool, n_samples=1)[:, 0]
    return np.argsort(draws)[:n].tolist()


def expected_improvement(ranker, X_pool, n, best_so_far, xi=0.01):
    mean = ranker.predict(X_pool)
    q = ranker.quant.predict_quantiles(X_pool)
    sigma = np.maximum((q['q90'] - q['q10']) / 2 / 1.2816, 1e-3)
    z = (best_so_far - mean - xi) / sigma
    ei = sigma * (z * norm.cdf(z) + norm.pdf(z))
    return np.argsort(ei)[-n:].tolist()


def cost_aware_ucb(ranker, X_pool, n, costs, lambda_=1.0):
    """costs: array of predicted label costs (seconds). Higher cost -> penalized."""
    mean = ranker.predict(X_pool)
    q = ranker.quant.predict_quantiles(X_pool)
    std = np.maximum((q['q90'] - q['q10']) / 2 / 1.2816, 1e-6)
    score = (mean - lambda_ * std) / np.maximum(costs, 1e-3)
    return np.argsort(score)[:n].tolist()
