"""Layer 4: XGBoost ranker with quantile ensemble.

Tier 1: point prediction (log latency) via XGBRegressor
Tier 2: quantile ensemble (q10/q50/q90) for acquisition uncertainty

Requires xgboost>=2.0 (reg:quantileerror).
"""
import _env  # noqa: F401  MUST precede numpy: pins BLAS threads
import numpy as np


def _require_xgb():
    try:
        import xgboost as xgb
        return xgb
    except ImportError as e:
        raise ImportError(
            "prod_model requires xgboost. Install with:\n"
            "    pip install -r requirements-prod.txt"
        ) from e


class XGBRanker:
    def __init__(self, n_estimators=300, max_depth=4, lr=0.1):
        xgb = _require_xgb()
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.9,
            colsample_bytree=0.8,
            tree_method='hist',
            early_stopping_rounds=50,
            objective='reg:squarederror',
            n_jobs=1,
            random_state=0,
        )
        self.log_max_ = 0.0

    def fit(self, X, y, X_val=None, y_val=None):
        y_log = np.log(np.maximum(y, 1e-12))
        self.log_max_ = float(y_log.max())

        # Scale model capacity to n: fewer trees + shallower for small data.
        n = len(X)
        if n < 30:
            self.model.set_params(n_estimators=50, max_depth=3)
        elif n < 100:
            self.model.set_params(n_estimators=150, max_depth=4)
        else:
            self.model.set_params(n_estimators=300, max_depth=6)

        # XGBoost requires a validation set when early_stopping_rounds is set.
        # If the caller doesn't provide one, carve out 20% (min 5 samples) as val.
        if X_val is None and len(X) >= 8:
            rng = np.random.default_rng(0)
            n = len(X)
            n_val = max(5, int(0.2 * n))
            idx = rng.permutation(n)
            val_idx = idx[:n_val]
            tr_idx = idx[n_val:]
            if len(tr_idx) >= 4:
                X_val, y_val = X[val_idx], y[val_idx]
                X, y = X[tr_idx], y[tr_idx]
                y_log = np.log(np.maximum(y, 1e-12))

        if X_val is not None:
            eval_set = [(X, y_log), (X_val, np.log(np.maximum(y_val, 1e-12)))]
            self.model.fit(X, y_log, eval_set=eval_set, verbose=False)
        else:
            # Too few samples for val split -> disable early stopping
            self.model.set_params(early_stopping_rounds=None)
            self.model.fit(X, y_log, verbose=False)
        return self

    def predict(self, X):
        return np.exp(np.minimum(self.model.predict(X), self.log_max_))


class QuantileEnsemble:
    def __init__(self, n_estimators=200, max_depth=4, lr=0.1):
        xgb = _require_xgb()
        def mk(q):
            return xgb.XGBRegressor(
                n_estimators=n_estimators, max_depth=max_depth,
                learning_rate=lr, subsample=0.9, colsample_bytree=0.8,
                tree_method='hist',
                objective='reg:quantileerror', quantile_alpha=q,
                n_jobs=1, random_state=0,
            )
        self.q10 = mk(0.1)
        self.q50 = mk(0.5)
        self.q90 = mk(0.9)

    def fit(self, X, y):
        y_log = np.log(np.maximum(y, 1e-12))
        for m in (self.q10, self.q50, self.q90):
            m.fit(X, y_log, verbose=False)
        return self

    def predict_quantiles(self, X):
        return {
            'q10': np.exp(self.q10.predict(X)),
            'q50': np.exp(self.q50.predict(X)),
            'q90': np.exp(self.q90.predict(X)),
        }


class TwoTierRanker:
    """Point predictions for ranking + quantiles for acquisition."""
    def __init__(self):
        self.point = XGBRanker()
        self.quant = None

    def fit(self, X, y, fit_quantiles=True, X_val=None, y_val=None):
        self.point.fit(X, y, X_val=X_val, y_val=y_val)
        if fit_quantiles:
            self.quant = QuantileEnsemble().fit(X, y)
        return self

    def predict(self, X):
        return self.point.predict(X)

    def sample(self, X, n_samples=1):
        """Sample from the quantile-implied distribution for Thompson."""
        if self.quant is None:
            raise RuntimeError('quantile ensemble not fit')
        q = self.quant.predict_quantiles(X)
        # Use lognormal with median = q50, log-sigma implied by q90/q10
        sigma = (np.log(q['q90']) - np.log(q['q10'])) / (2 * 1.2816)  # 90/10 = ±1.2816 sigma
        sigma = np.maximum(sigma, 0.01)
        mu = np.log(q['q50'])
        return np.exp(np.random.randn(len(X), n_samples) * sigma[:, None] + mu[:, None])
