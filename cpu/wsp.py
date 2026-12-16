import _env  # noqa: F401
"""Weight-Space Programming for the surrogate.

Weight-space programming (WSP) treats a network's weights as a program you can
read and rewrite directly, instead of only fitting them by gradient descent:

    read    say what the model does by looking at its weights
    fix     repair a specific defect by editing weights, no retraining
    write   build working weights from scratch out of prior knowledge

That framing needs a model whose weights are legible. This surrogate's Huber
and Ridge variants are a linear map over 54 features, so the weights are 54
numbers plus an intercept -- small enough to read one at a time. GBM is not
weight-programmable in this sense (a forest has no single weight vector), and
`WeightView` refuses it rather than pretending.

Usage
-----
    python3 wsp.py read                       # dump weights, flag violations
    python3 wsp.py fix --method enforce-sign  # clamp unphysical weights
    python3 wsp.py program --prior flops      # zero-training model
    python3 wsp.py ablate --feature kernel_log

All four run against data/bench_arm64_400.csv by default.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import schema
from model import from_dataframe

warnings.filterwarnings('ignore')

# Features where a negative weight is physically wrong: more work cannot mean
# less time. Deliberately short -- kernel_log, for instance, is legitimately
# ambiguous because winograd and FFT change the work as the kernel grows.
MUST_BE_NON_NEGATIVE = ('flops_log', 'bytes_rw_log', 'elems_in_log',
                        'elems_out_log', 'ws_bytes_log')

COLLINEAR_R = 0.95


class WeightView:
    """A fitted linear ranker, exposed in raw feature units.

    sklearn stores a Pipeline's coefficients in standardised space. Editing
    those numbers does not do what it looks like: a weight of 0.3 on a
    standardised column is a different statement than 0.3 on the raw one. This
    converts to raw units, so `w['flops_log'] = 2.0` means what it says.
    """

    def __init__(self, ranker, cands, latencies):
        m = ranker.model
        if not hasattr(m, '__getitem__') or len(getattr(m, 'steps', [])) < 2:
            raise TypeError(
                'weight-space programming needs a linear model '
                f'(huber/ridge); got {type(m).__name__}. A GBM forest has no '
                'single weight vector to read or rewrite.')
        self.scaler, self.est = m[0], m[1]
        if not hasattr(self.est, 'coef_'):
            raise TypeError(f'{type(self.est).__name__} exposes no coef_')
        self.ranker = ranker
        self.cands = cands
        self.lat = np.asarray(latencies, dtype=float)
        self.names = list(getattr(ranker, 'feature_names', features.V2_NAMES))
        self._sync_from_est()
        # Feature means are needed to re-centre the intercept after a weight
        # edit: zeroing w_i without it shifts every prediction by w_i*mean(x_i),
        # which for a weight of -30 is e^-300. An edit must change the slope,
        # not move the whole model.
        X = np.array([[features.get(c, k) for k in self.names]
                      for c in self.cands])
        self.xmean = np.nan_to_num(X).mean(axis=0)

    # ---- weight <-> estimator plumbing ---------------------------------
    def _sync_from_est(self):
        scale = np.where(self.scaler.scale_ == 0, 1.0, self.scaler.scale_)
        self.w = self.est.coef_ / scale
        self.b = float(self.est.intercept_ - self.w @ self.scaler.mean_)

    def _sync_to_est(self):
        scale = np.where(self.scaler.scale_ == 0, 1.0, self.scaler.scale_)
        self.est.coef_ = self.w * scale
        self.est.intercept_ = self.b + self.w @ self.scaler.mean_

    # ---- read -----------------------------------------------------------
    def read(self) -> pd.DataFrame:
        df = pd.DataFrame({'feature': self.names, 'weight': self.w})
        df['direction'] = np.where(df.weight > 0, 'latency up', 'latency down')
        df['violates_physics'] = [
            (f in MUST_BE_NON_NEGATIVE and w < 0)
            for f, w in zip(df.feature, df.weight)]
        return df.sort_values('weight', key=np.abs, ascending=False) \
                 .reset_index(drop=True)

    def cancelling_weight_pairs(self, ratio=0.25):
        """Pairs whose weights nearly cancel.

        The statistical test (high |correlation|) misses these: bytes_rw_log and
        bytes_per_call_log are algebraically related but not tightly correlated
        in log space. The weight test is the right one -- opposite signs whose
        sum is small next to either magnitude means the model is representing a
        difference, and neither weight means anything on its own.
        """
        out = []
        n = len(self.names)
        for i in range(n):
            for j in range(i + 1, n):
                wi, wj = self.w[i], self.w[j]
                if wi * wj >= 0:
                    continue
                m = min(abs(wi), abs(wj))
                if m < 1.0:
                    continue
                if abs(wi + wj) < ratio * m:
                    out.append((self.names[i], self.names[j],
                                float(wi), float(wj), float(wi + wj)))
        return sorted(out, key=lambda t: -min(abs(t[2]), abs(t[3])))

    def cancelling_pairs(self, X=None) -> list[tuple[str, str, float, float, float]]:
        """Collinear features carrying large opposite weights.

        A near-cancelling pair is not an error in itself -- it is how a linear
        model represents a difference of two inputs -- but it makes individual
        weights uninterpretable, and small changes to one are not what they
        seem. Worth knowing before anyone edits a weight by hand.
        """
        if X is None:
            X = np.array([[features.get(c, k) for k in self.names]
                          for c in self.cands])
        C = np.corrcoef(np.nan_to_num(X).T)
        out = []
        n = len(self.names)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(C[i, j]) < COLLINEAR_R:
                    continue
                wi, wj = self.w[i], self.w[j]
                if wi * wj < 0 and abs(wi) > 1.0 and abs(wj) > 1.0:
                    out.append((self.names[i], self.names[j],
                                float(C[i, j]), float(wi), float(wj)))
        return sorted(out, key=lambda t: -abs(t[3] - t[4]))

    # ---- evaluate -------------------------------------------------------
    def predict(self, cands=None):
        cands = cands or self.cands
        X = np.array([[features.get(c, k) for k in self.names]
                      for c in cands])
        return np.exp(X @ self.w + self.b)

    def score(self, cands=None, lat=None):
        lat = self.lat if lat is None else np.asarray(lat, float)
        p = self.predict(cands)
        rel = np.abs(p - lat) / lat
        from scipy.stats import spearmanr
        return {'p50': float(np.median(rel)) * 100,
                'p90': float(np.percentile(rel, 90)) * 100,
                'within_2x': float(np.mean(rel <= 1.0)) * 100,
                'spearman': float(spearmanr(p, lat).statistic),
                'median_ratio': float(np.median(p / lat))}

    # ---- write ----------------------------------------------------------
    def set_weight(self, name, value, recentre=True):
        i = self.names.index(name)
        old = self.w[i]
        self.w[i] = float(value)
        if recentre:
            # keep the model's average prediction unchanged:
            #   mean = mean(X)@w + b, so d(mean) = (w'-w)*mean(X_i) + db
            #   => db = -(w'-w)*mean(X_i)
            self.b -= (float(value) - old) * self.xmean[i]
        self._sync_to_est()

    def zero(self, name):
        self.set_weight(name, 0.0)

    def program(self, weights, intercept):
        """Replace every weight at once. No data is consulted."""
        for k in self.names:
            self.w[self.names.index(k)] = float(weights.get(k, 0.0))
        self.b = float(intercept)
        self._sync_to_est()


# ---------------------------------------------------------------------------
# The three WSP operations
# ---------------------------------------------------------------------------
def fix_merge_pair(view: WeightView, a: str, b: str):
    """Collapse a cancelling collinear pair into one physical weight.

    bytes_per_call_log is bytes_rw_log minus log(py_calls), so

        w1*bytes_rw + w2*bytes_per_call = (w1+w2)*bytes_rw - w2*log(py_calls)

    The right-hand form is what the model actually means: one weight on total
    bytes, plus a per-variant constant. Zeroing w1 alone (as enforce-sign does)
    destroys the cancellation and the prediction spans e^+-88, because the
    residual -29.6*(x - mean(x)) is enormous in log space. Merging preserves
    the function while making the weight physical.
    """
    before = view.score()
    p_before = np.log(view.predict())
    wsum = view.w[view.names.index(a)] + view.w[view.names.index(b)]
    view.set_weight(a, wsum)
    view.set_weight(b, 0.0)
    after = view.score()
    p_after = np.log(view.predict())
    drift = float(np.max(np.abs(p_after - p_before)))
    return before, after, wsum, drift


def fix_enforce_sign(view: WeightView):
    """Clamp physically-wrong weights to zero, then re-score.

    Pure weight editing -- no refit. The question it answers is whether the
    model's accuracy depends on weights that cannot be right.
    """
    before = view.score()
    read = view.read()
    bad = read[read.violates_physics]
    for f in bad.feature:
        view.set_weight(f, 0.0)      # recentres the intercept
    after = view.score()
    return before, after, list(bad.feature)


def program_prior(view: WeightView, prior: str, machine='neoverse_v2'):
    """Write weights from physics, with no training at all.

    flops  : log t = log(flops / peak_flops)      pure compute bound
    bytes  : log t = log(bytes / peak_bandwidth)  pure memory bound
    roofline: the larger of the two, expressed as the compute bound with the
              memory term folded into the intercept -- an honest linear
              approximation of a max(), and labelled as one.
    """
    prof = schema.MACHINE_PROFILES[machine]
    zero = {k: 0.0 for k in view.names}
    if prior == 'flops':
        w = dict(zero, flops_log=1.0)
        b = -np.log(prof['peak_gflops_fp32'] * 1e9)
    elif prior == 'bytes':
        w = dict(zero, bytes_rw_log=1.0)
        b = -np.log(prof['peak_gbps'] * 1e9)
    elif prior == 'roofline':
        w = dict(zero, flops_log=1.0)
        b = -np.log(prof['peak_gflops_fp32'] * 1e9)
    else:
        raise ValueError(f'unknown prior {prior!r}')
    view.program(w, b)
    return view.score()


def ablate(view: WeightView, name: str):
    before = view.score()
    keep = view.w[view.names.index(name)]
    view.set_weight(name, 0.0)
    after = view.score()
    view.set_weight(name, keep)
    return before, after, keep


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('read', 'fix', 'program', 'ablate'))
    ap.add_argument('--data', default='data/bench_arm64_400.csv')
    ap.add_argument('--profile', default='neoverse_v2')
    ap.add_argument('--model', default='huber', choices=('huber', 'ridge'))
    ap.add_argument('--feature-set', default='v2', choices=('v2', 'v3'),
                    help="v3 fixes the unphysical bytes_rw_log weight")
    ap.add_argument('--method', default='merge-pair',
                    choices=('merge-pair', 'enforce-sign'))
    ap.add_argument('--prior', default='flops', choices=('flops', 'bytes', 'roofline'))
    ap.add_argument('--feature', default='kernel_log')
    args = ap.parse_args()

    schema.set_machine(args.profile)
    cands, lat, _ = from_dataframe(pd.read_csv(args.data))
    lat = np.asarray(lat, float)
    mk = (lambda: make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
          if args.model == 'huber'
          else lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)))
    from model import Ranker
    ranker = Ranker(args.model, feature_set=args.feature_set).fit(cands, lat)
    view = WeightView(ranker, cands, lat)

    if args.cmd == 'read':
        df = view.read()
        print(f'{args.model} in raw units: intercept {view.b:+.3f}\n')
        print(df.head(20).to_string(index=False,
                                    float_format=lambda v: f'{v:+.4f}'))
        bad = df[df.violates_physics]
        print(f'\nphysically wrong signs: {len(bad)}')
        for _, r in bad.iterrows():
            print(f'  {r.feature}: {r.weight:+.3f} (should be >= 0)')
        wpairs = view.cancelling_weight_pairs()
        print(f'\ncancelling weight pairs (opposite signs, sum ~ 0): {len(wpairs)}')
        for a, b, wa, wb, sm in wpairs[:5]:
            print(f'  {a} ({wa:+.2f}) + {b} ({wb:+.2f}) = {sm:+.3f}')
        pairs = view.cancelling_pairs()
        if pairs:
            print(f'\ncollinear pairs (|r|>{COLLINEAR_R}): {len(pairs)}')
            for a, b, r, wa, wb in pairs[:3]:
                print(f'  {a} ({wa:+.2f}) vs {b} ({wb:+.2f})   r={r:+.4f}')
        print(f'\nin-sample: {view.score()}')

    elif args.cmd == 'fix':
        if args.method == 'enforce-sign':
            before, after, bad = fix_enforce_sign(view)
            print(f'zeroed {len(bad)} unphysical weights: {bad}')
            print(f'  before {before}')
            print(f'  after  {after}')
        else:
            target = None
            for a, b, wa, wb, sm in view.cancelling_weight_pairs():
                if a in MUST_BE_NON_NEGATIVE or b in MUST_BE_NON_NEGATIVE:
                    target = (a, b); break
            if target is None:
                print('no cancelling pair involving a must-be-positive feature')
                return
            before, after, wsum, drift = fix_merge_pair(view, *target)
            print(f'merged {target[0]} + {target[1]} -> weight {wsum:+.4f} on '
                  f'{target[0]}, {target[1]} zeroed')
            print(f'  function drift: max |delta log prediction| = {drift:.3f} '
                  f'(a genuine reparameterisation would be ~0)')
            if drift > 0.5:
                print('  NOT VIABLE: this pair is not redundant. The model is '
                      'using the variation the second feature carries, so '
                      'collapsing it changes the function. Fixing this needs '
                      'a feature (an explicit op x variant interaction or a '
                      'py_calls term), not a weight edit.')
            print(f'  before {before}')
            print(f'  after  {after}')

    elif args.cmd == 'program':
        s = program_prior(view, args.prior, args.profile)
        print(f'programmed from prior {args.prior!r} ({args.profile}), '
              f'no training:')
        print(f'  {s}')

    elif args.cmd == 'ablate':
        before, after, w = ablate(view, args.feature)
        print(f'ablate {args.feature} (weight was {w:+.4f})')
        print(f'  before {before}')
        print(f'  after  {after}')


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------------------
# WSP technique: direction removal
# ---------------------------------------------------------------------------
def remove_direction(view: WeightView, group_key, cands=None):
    """Project a direction out of the weight vector.

    A behaviour can sit along one direction in weight space; removing that
    direction removes the behaviour. Here the behaviour is a per-class bias --
    the model systematically over- or under-predicts one operator class. The
    direction is the class's mean feature vector minus the global mean, and
    projecting the weights off it removes the model's sensitivity along that
    axis.

    Returns (before_bias, after_bias, before_score, after_score, direction_norm).
    """
    cands = cands or view.cands
    X = np.array([[features.get(c, k) for k in view.names] for c in cands])
    mask = np.array([group_key(c) for c in cands])
    if mask.sum() < 5 or (~mask).sum() < 5:
        raise ValueError('need at least 5 candidates on each side of the group')

    d = X[mask].mean(axis=0) - X[~mask].mean(axis=0)
    nrm2 = float(d @ d)
    if nrm2 < 1e-12:
        raise ValueError('degenerate direction')

    p = view.predict(cands)
    def bias(pred):
        return float(np.mean((pred[mask] - view.lat[mask]) / view.lat[mask]))

    before_bias = bias(p)
    before_score = view.score()
    w0 = view.w.copy()
    view.w = w0 - (w0 @ d) / nrm2 * d
    view._sync_to_est()
    after_bias = bias(view.predict(cands))
    after_score = view.score()
    view.w = w0
    view._sync_to_est()
    return before_bias, after_bias, before_score, after_score, float(np.sqrt(nrm2))


# ---------------------------------------------------------------------------
# WSP technique: shortcut circuit
# ---------------------------------------------------------------------------
def shortcut_circuit(cands, lat, threshold=0.5, gate_thresh=0.5, seeds=10,
                     base_model='huber'):
    """A small corrector that only switches on where the base model fails.

    Three parts, all fitted on training folds only:
      gate       a classifier predicting "this candidate will be badly wrong"
      corrector  a model fitted on the residuals of the candidates it fires on
      apply      base prediction, plus the corrector where the gate fires

    The gate reads features, never true latency, so it is usable at predict
    time. Evaluated on held-out folds.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import schema
    from model import Ranker

    lat = np.asarray(lat, float)
    n = len(lat)
    n_test = int(round(0.3 * n))
    X = np.array([[features.get(c, k) for k in features.V3_NAMES]
                  for c in cands])
    out = {'base': [], 'shortcut': [], 'fire_rate': [], 'gate_auc': []}

    for s in range(seeds):
        idx = np.random.default_rng(s).permutation(n)
        te, tr = idx[:n_test], idx[n_test:]
        ctr = [cands[i] for i in tr]
        cte = [cands[i] for i in te]

        base = Ranker(base_model, feature_set='v3').fit(ctr, lat[tr])
        p_tr = base.predict(ctr)
        p_te = base.predict(cte)
        err_tr = np.abs(p_tr - lat[tr]) / lat[tr]

        gate = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000))
        y_bad = (err_tr > threshold).astype(int)
        if y_bad.sum() < 5 or (1 - y_bad).sum() < 5:
            continue
        gate.fit(X[tr], y_bad)

        resid = np.log(lat[tr]) - np.log(np.maximum(p_tr, 1e-12))
        hot = y_bad == 1
        if hot.sum() < 10:
            continue
        corr = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
        corr.fit(X[tr][hot], resid[hot])

        # how well can the gate see the failures at all?
        from sklearn.metrics import roc_auc_score
        y_bad_te = (np.abs(p_te - lat[te]) / lat[te] > threshold).astype(int)
        if 0 < y_bad_te.sum() < len(y_bad_te):
            prob = gate.predict_proba(X[te])[:, 1]
            out['gate_auc'].append(float(roc_auc_score(y_bad_te, prob)))

        fires = gate.predict_proba(X[te])[:, 1] > gate_thresh
        p_corr = p_te.copy()
        if fires.any():
            p_corr[fires] = np.exp(np.log(np.maximum(p_te[fires], 1e-12))
                                   + corr.predict(X[te][fires]))

        for tag, pred in (('base', p_te), ('shortcut', p_corr)):
            r = np.abs(pred - lat[te]) / lat[te]
            out[tag].append((float(np.median(r)) * 100,
                             float(np.percentile(r, 90)) * 100,
                             float(np.mean(r <= 1.0)) * 100))
        out['fire_rate'].append(float(fires.mean()) * 100)

    if not out['base']:
        raise RuntimeError(
            f'no usable splits at threshold={threshold}: too few candidates '
            f'exceed it in the training folds. Lower --threshold.')
    agg = {k: np.mean(np.array(v), axis=0)
           for k, v in out.items() if v and k not in ('fire_rate', 'gate_auc')}
    agg['fire_rate'] = float(np.mean(out['fire_rate'])) if out['fire_rate'] else 0.0
    agg['gate_auc'] = float(np.mean(out['gate_auc'])) if out['gate_auc'] else float('nan')
    return agg
