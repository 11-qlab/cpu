import _env  # noqa: F401
"""Surrogate for CPU kernel latency.

Target is log(latency), so exp(pred) is strictly positive and fast
candidates stay distinguishable (no floor-collapse tie).

Default model is Huber on standardised features. Rationale, measured on the
200 ARM64 XNNPACK labels (see results_final.csv):

    model        p50     p90     p95    <=2x    spearman
    Huber       10.5%   36.3%   47.9%   99.2%     0.982
    Ridge(100)  30.8%   80.7%   90.3%   96.0%     0.964
    GBM         14.1%   58.2%   86.1%   96.0%     0.964

Huber wins on every metric that is stable in sample size. GBM still fits
the training set best but generalises worst at this label volume.

Feature scaling is not cosmetic: with raw features (scales spanning ~8
orders of magnitude) L-BFGS does not converge even at max_iter=2000, which
is what produced the old "convergence warning" and the bad Huber numbers.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, extract, V2_NAMES, V3_NAMES
from features import get as features_get
from schema import Candidate

MODELS = ('huber', 'ridge', 'gbm', 'gp')

# 'auto' cross-validates these and keeps the best. Which one wins depends on
# the label count, so hardcoding a winner is wrong at some data sizes:
#
#   200 labels, 5-fold CV   Huber p90 31.0%   GBM p90 58.0%   -> Huber
#   400 labels, 5-fold CV   Huber p90 37.5%   GBM p90 33.5%   -> GBM
#
# The tree model has lower bias and higher variance, so it needs the data.
# 'gp' is deliberately NOT in this list. Auto-selection scores candidates on
# cross-validated log-error, and the GP wins that at every label count -- but at
# ~160 labels its top-20 ranking is slightly WORSE than gbm's (regret 11.2% vs
# 10.3%, GP winning 15 of 25 splits). Choosing it automatically would trade the
# thing the product uses (ranking) for the thing it does not (absolute error).
# Ask for it explicitly with --model gp once you have >=300 labels.
AUTO_CANDIDATES = ('huber', 'gbm', 'ridge')

# 'gp' was added after the pool was fully labelled. On 477 candidates x 5
# sessions it is far better than the tree model at predicting latency:
#
#   per-candidate mean |log error|   GBM 0.0832   GP 0.0147
#   median relative error            GBM 8.7%     GP 1.5%
#   paired t = -15.8, p = 1.6e-56, GP better on 426 of 477 candidates
#
# The reason is the pool is dense in shape space and the cost physics is smooth:
# an RBF kernel interpolates, while a tree ensemble is piecewise-constant and
# cannot. Ranking quality (top-20 regret) is also better at 320 labels
# (0.4% vs 2.4%, GP wins 24/25 splits) but a wash at 160, and band40 is a tie at
# 5-fold (98.9% vs 98.1%, p=0.22). Use gp when accuracy matters and there are
# >=300 labels; it also fits faster than gbm at this pool size.


def featurize(cands, names=None):
    names = names or FEATURE_NAMES
    return np.array([[features_get(c, k) for k in names] for c in cands],
                    dtype=np.float64)


def _make(model: str):
    if model == 'huber':
        return make_pipeline(StandardScaler(),
                             HuberRegressor(max_iter=5000, epsilon=1.35))
    if model == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    if model == 'gbm':
        return GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.9, random_state=0)
    if model == 'gp':
        # Exact GP. Cost is O(n^3) in fit and O(n^2) in predict, which is
        # nothing at 477 candidates but would need a sparse/inducing-point
        # approximation for a pool in the thousands.
        # Length scales are BOUNDED. Without bounds the optimiser can drive the
        # length scale to zero, which makes the kernel matrix diagonal: every
        # prediction becomes the training mean and the model silently reports the
        # baseline's accuracy as its own. That happened on the GPU side and went
        # unnoticed for several experiments (report 13.88). The CPU fits do not
        # collapse, but an unbounded kernel is one bad dataset away from it.
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (1e-3, 1e3))
                   * RBF(length_scale=10.0, length_scale_bounds=(1e-1, 1e2))
                   + WhiteKernel(1e-2, (1e-5, 1e1)),
            normalize_y=True, alpha=1e-6, random_state=0))
    raise ValueError(f'unknown model {model!r}; choose from {MODELS}')


def check_fitted(m, Z, min_span=0.5):
    """Did this model actually fit anything, or is it returning a constant?

    A model that degenerates to the training mean reports the accuracy of whatever
    baseline it is sitting on, and nothing in a metric can tell the difference. The
    GPU Gaussian process did exactly this for several experiments (report 13.88): its
    length scale went to zero, every prediction became the mean, and the reported
    error was the L2 baseline's.

    `min_span` is in the units of the target. For a log-latency or log-residual
    target, 0.5 corresponds to a factor of 1.65, which any real fit clears easily.

    Returns a dict with the span, whether it is constant, and a message suitable for
    printing when the check fails.
    """
    import numpy as np
    p = m.predict(Z)
    if isinstance(p, tuple):
        p = p[0]
    p = np.asarray(p, dtype=float).ravel()
    span = float(np.ptp(p)) if p.size else 0.0
    const = span < min_span
    msg = ''
    if const:
        msg = (f'MODEL NOT FITTING: predictions span only {span:.4f} '
               f'(threshold {min_span}). The model is returning a near-constant '
               f'and any error it reports belongs to the baseline underneath it.')
    return dict(span=span, constant=bool(const), message=msg,
                pred_min=float(p.min()) if p.size else 0.0,
                pred_max=float(p.max()) if p.size else 0.0)


def group_key(c: Candidate, scheme):
    if scheme == 'op':
        return (c.op,)
    if scheme == 'op_dims':
        return (c.op, c.dims)
    if scheme == 'op_dims_variant':
        return (c.op, c.dims, c.variant)
    raise ValueError(f'unknown grouping {scheme!r}')


class Ranker:
    """Surrogate ranker, optionally fit per candidate group.

    The pool mixes implementations of very different quality -- a naive C conv,
    BLAS matmul, a scipy filter -- so one global model has to fit several
    unrelated performance laws. Fitting one model per group helps, but only
    once each group has enough labels:

        labels   grouping        p50     p90
        200      global          9.9%   36.5%
        200      per (op,dims)   9.6%   37.6%   <- no gain, too few per group
        441      global          5.1%   27.2%
        441      per (op,dims)   3.5%   18.9%   <- 30% lower p90

    So `group` defaults to None. Set it when you have roughly 40+ labels per
    group; groups below `min_group` fall back to the global model rather than
    fitting on a handful of points.
    """

    def __init__(self, model: str = 'auto', group: str | None = None,
                 min_group: int = 30, cv: int = 5,
                 feature_set: str = 'v2'):
        if model != 'auto' and model not in MODELS:
            raise ValueError(f'unknown model {model!r}; '
                             f"choose from {MODELS} or 'auto'")
        self.model_name = model
        self.selected_model = None
        self.group = group
        self.min_group = min_group
        self.cv = cv
        # v2 = the 54 features every published number was measured on.
        # v3 = v2 + explicit py_calls and op x variant identity; same accuracy,
        # physically interpretable weights (see features.INTERACTION_FEATURE_NAMES).
        if feature_set not in ('v2', 'v3'):
            raise ValueError("feature_set must be 'v2' or 'v3'")
        self.feature_set = feature_set
        self.model = None
        self.group_models = {}
        self.log_max_ = 0.0
        # Which machine profile the features were built against. Predictions
        # depend on it, so it has to travel with the model -- otherwise the
        # same pickle answers differently depending on global state at load
        # time, which is not reproducible.
        self.machine = None

    def _select(self, X, y):
        """Cross-validate the candidates, keep the lowest mean p90 error."""
        if self.model_name != 'auto':
            return self.model_name
        from sklearn.model_selection import KFold
        best = None
        for name in AUTO_CANDIDATES:
            errs = []
            for tr, te in KFold(self.cv, shuffle=True,
                                random_state=0).split(X):
                m = _make(name).fit(X[tr], y[tr])
                pred = np.exp(m.predict(X[te]))
                true = np.exp(y[te])
                rel = np.abs(pred - true) / np.maximum(true, 1e-12)
                errs.append(float(np.percentile(rel, 90)))
            score = float(np.mean(errs))
            if best is None or score < best[1]:
                best = (name, score)
        return best[0]

    @property
    def feature_names(self):
        return V3_NAMES if getattr(self, 'feature_set', 'v2') == 'v3' else V2_NAMES

    def fit(self, cands, latencies):
        import schema
        self.machine = schema.active_machine()
        X = featurize(cands, self.feature_names)
        y = np.log(np.maximum(latencies, 1e-12))
        self.log_max_ = float(y.max())
        self.selected_model = self._select(X, y)
        self.model = _make(self.selected_model)
        self.model.fit(X, y)
        self.group_models = {}
        if self.group:
            keys = [group_key(c, self.group) for c in cands]
            for g in set(keys):
                mask = np.array([k == g for k in keys])
                if mask.sum() >= self.min_group:
                    m = _make(self.selected_model)
                    m.fit(X[mask], y[mask])
                    self.group_models[g] = m
        return self

    def __setstate__(self, state):
        """Unpickle models saved by older versions.

        The class gained group/min_group/group_models/selected_model after the
        first models were pickled. Without this, loading an old data/model.pkl
        raises AttributeError inside predict_log -- a silent-ish break for
        anyone with a saved model.
        """
        self.__dict__.update(state)
        self.__dict__.setdefault('model_name', 'legacy')
        self.__dict__.setdefault('selected_model', self.__dict__.get('model_name'))
        self.__dict__.setdefault('group', None)
        self.__dict__.setdefault('min_group', 30)
        self.__dict__.setdefault('group_models', {})
        self.__dict__.setdefault('cv', 5)
        self.__dict__.setdefault('machine', None)
        self.__dict__.setdefault('feature_set', 'v2')

    def predict_log(self, cands):
        if getattr(self, 'model', None) is None:
            raise RuntimeError('Ranker is not fitted')
        X = self._featurize_with_own_profile(cands)
        out = self.model.predict(X)
        if getattr(self, 'group_models', None):
            keys = [group_key(c, self.group) for c in cands]
            for i, g in enumerate(keys):
                m = self.group_models.get(g)
                if m is not None:
                    out[i] = m.predict(X[i:i + 1])[0]
        # Clip at the largest latency seen in training: a linear model
        # extrapolating past the data range is the main source of the
        # remaining multi-x over-predictions.
        return np.minimum(out, self.log_max_)

    def _featurize_with_own_profile(self, cands):
        """Build features under the profile this model was trained with.

        The active machine profile is global mutable state, so a model loaded
        in a process configured for a different machine would silently be fed
        different features. Restore the caller's profile afterwards.
        """
        import schema
        want = getattr(self, 'machine', None)
        current = schema.active_machine()
        if want is None or want == current:
            return featurize(cands, self.feature_names)
        schema.set_machine(want)
        try:
            return featurize(cands, self.feature_names)
        finally:
            schema.set_machine(current)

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


# Columns needed to rebuild a Candidate. Older bench.csv files do not have
# these; from_dataframe() then falls back to the legacy lossy behaviour.
_SPEC_COLS = ('in_shape', 'channels_in', 'channels_out', 'kernel',
              'stride', 'dilation', 'padding', 'tile', 'dtype', 'layout',
              'M', 'N', 'K')


def to_dataframe(cands, latencies, synthetic_flags):
    rows = []
    for c, t, s in zip(cands, latencies, synthetic_flags):
        row = {'key': c.key(), 'op': c.op, 'dims': c.dims, 'variant': c.variant,
               'latency_s': t, 'synthetic': s,
               'in_shape': '|'.join(str(v) for v in c.in_shape),
               'channels_in': c.channels_in, 'channels_out': c.channels_out,
               'kernel': c.kernel, 'stride': c.stride, 'dilation': c.dilation,
               'padding': c.padding, 'tile': c.tile, 'dtype': c.dtype,
               'layout': c.layout, 'M': c.M, 'N': c.N, 'K': c.K}
        row.update(extract(c))
        rows.append(row)
    return pd.DataFrame(rows)


def from_dataframe(df):
    """Rebuild candidates from a bench.csv.

    Only rows written by the current to_dataframe() carry the shape spec.
    For legacy files, rebuild from the generated pool by key instead -- the
    pool is deterministic, so every key resolves.
    """
    if 'in_shape' in df.columns:
        cands, lats, syns = [], [], []
        for _, r in df.iterrows():
            c = Candidate(
                op=r['op'], dims=int(r['dims']), variant=r['variant'],
                in_shape=tuple(int(v) for v in str(r['in_shape']).split('|')),
                channels_in=int(r['channels_in']),
                channels_out=int(r['channels_out']),
                kernel=int(r['kernel']), stride=int(r['stride']),
                dilation=int(r['dilation']), padding=int(r['padding']),
                tile=int(r['tile']), dtype=r['dtype'], layout=r['layout'],
                M=int(r['M']), N=int(r['N']), K=int(r['K']))
            cands.append(c)
            lats.append(float(r['latency_s']))
            syns.append(int(r.get('synthetic', 0)))
        return cands, lats, syns

    from generate_candidates import generate
    pool = {c.key(): c for c in generate()}
    missing = [k for k in df['key'] if k not in pool]
    if missing:
        raise ValueError(
            f'{len(missing)} row(s) in the CSV have keys that are not in the '
            f'generated pool, e.g. {missing[:3]}. The pool is deterministic, '
            f'so this means the CSV was produced by a different version of '
            f'generate_candidates.py. Regenerate the labels or restore that '
            f'version.')
    cands, lats, syns = [], [], []
    for _, r in df.iterrows():
        cands.append(pool[r['key']])
        lats.append(float(r['latency_s']))
        syns.append(int(r.get('synthetic', 0)))
    return cands, lats, syns
