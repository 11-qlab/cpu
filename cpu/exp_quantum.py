import _env  # noqa: F401
"""Does the framework transfer to quantum hardware kernels?

The CPU work (HANDOFF_REPORT.md) concluded that a surrogate should be judged as
a ranker, that intervals beat point estimates, and that three floors bound
absolute accuracy. This tests those claims on real quantum-hardware data rather
than by analogy.

Data: Kingston-156Q (JzAfridi, HuggingFace, CC-BY-4.0), 216 non-probe circuits
run on IBM Heron r2 `ibm_kingston` across four batches in an 85-minute window.
Target: mean_abs_z_err, a per-circuit error measured from 1024 shots. Features
are circuit-level and free: depth, CZ count, SX count, transpiled depth, noise
folding factor r, twirl flag, and family.

    python3 exp_quantum.py            # expects data/quantum_circuits.parquet

What transfers and what does not is the point; see the printed summary.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATH = 'data/quantum_circuits.parquet'
FEAT = ['depth', 'cz_count', 'sx_count', 'transpiled_depth', 'noise_fold_r', 'twirled']


def load(path=PATH):
    d = pd.read_parquet(path)
    m = d[d.family != 'probe'].copy().reset_index(drop=True)
    return m


def build(df, fams):
    out = [df[FEAT].to_numpy(float)]
    for f in fams:
        out.append((df.family == f).to_numpy(float)[:, None])
    return np.hstack(out)


def _model():
    return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                     learning_rate=0.05, subsample=0.9,
                                     random_state=0)


def _logy(df):
    return np.log(np.maximum(df.mean_abs_z_err.to_numpy(float), 1e-4))


def cv(m):
    """5-fold cross-validated accuracy and ranking quality."""
    fams = sorted(m.family.unique())
    X, y = build(m, fams), _logy(m)
    oof = np.zeros(len(m))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        oof[te] = np.exp(_model().fit(X[tr], y[tr]).predict(X[te]))
    t = m.mean_abs_z_err.to_numpy(float)
    r = np.abs(oof - t) / t
    return dict(p50=float(np.median(r)) * 100, p90=float(np.percentile(r, 90)) * 100,
                rho=float(spearmanr(oof, t).statistic))


def temporal(m):
    """Train on the first split, test on later batches and on a new regime."""
    fams = sorted(m.family.unique())
    tr = m[m.split == 'train']
    mod = _model().fit(build(tr, fams), _logy(tr))
    out = {}
    for name in ('val', 'test_temporal', 'test_ood_physics'):
        te = m[m.split == name]
        if not len(te):
            continue
        p = np.exp(mod.predict(build(te, fams)))
        t = te.mean_abs_z_err.to_numpy(float)
        r = np.abs(p - t) / t
        out[name] = dict(n=len(te), p50=float(np.median(r)) * 100,
                         p90=float(np.percentile(r, 90)) * 100,
                         rho=float(spearmanr(p, t).statistic))
    return out


def baselines(m):
    """A calibrated single-feature model, so the comparison is about features
    rather than about units."""
    tr = m[m.split == 'train']
    te = m[m.split == 'test_temporal']
    t = te.mean_abs_z_err.to_numpy(float)
    out = {}
    for col in ('cz_count', 'transpiled_depth', 'noise_fold_r'):
        b = make_pipeline(StandardScaler(), Ridge()).fit(
            tr[[col]].to_numpy(float), _logy(tr))
        p = np.exp(b.predict(te[[col]].to_numpy(float)))
        r = np.abs(p - t) / t
        out[col] = dict(p50=float(np.median(r)) * 100,
                        rho=float(spearmanr(p, t).statistic))
    return out


def topk(m, ks=(5, 10, 20)):
    fams = sorted(m.family.unique())
    tr, te = m[m.split == 'train'], m[m.split == 'test_temporal']
    mod = _model().fit(build(tr, fams), _logy(tr))
    p = np.exp(mod.predict(build(te, fams)))
    t = te.mean_abs_z_err.to_numpy(float)
    cz = te.cz_count.to_numpy(float)

    def one(pred, K):
        pi, ti = np.argsort(pred)[:K], np.argsort(t)[:K]
        hit = len(set(pi) & set(ti)) / K
        reg = (t[pi].sum() - t[ti].sum()) / max(t[ti].sum(), 1e-12)
        return hit * 100, reg * 100

    rows = []
    for K in ks:
        h, r = one(p, K)
        hb, rb = one(cz, K)
        rows.append(dict(k=K, hit=h, regret=r, base_hit=hb, base_regret=rb))
    return pd.DataFrame(rows)


def label_variance(m):
    """Repeatability: equivalent circuit configs measured in different batches."""
    key = ['family', 'cz_count', 'sx_count', 'noise_fold_r']
    g = m.groupby(key).agg(nb=('batch_id', 'nunique'),
                           sd=('mean_abs_z_err', 'std'))
    multi = g[g.nb > 1]
    return dict(n_configs=int(len(g)), n_repeated=int(len(multi)),
                median_sd=float(multi.sd.median()) if len(multi) else float('nan'))


def conformal(m, nominal=(0.8, 0.9)):
    """Coverage with OUT-OF-FOLD calibration scores.

    In-sample calibration scores are near zero for a boosted model, which
    collapses the interval to nothing. That mistake produced a spurious
    'conformal fails on quantum data' result before it was caught.
    """
    fams = sorted(m.family.unique())
    tr, te = m[m.split == 'train'], m[m.split == 'test_temporal']
    Xc, yc = build(tr, fams), _logy(tr)
    s = np.zeros(len(tr))
    for a, b in KFold(5, shuffle=True, random_state=0).split(Xc):
        p = np.exp(_model().fit(Xc[a], yc[a]).predict(Xc[b]))
        s[b] = np.abs(p - np.exp(yc[b])) / np.exp(yc[b])
    mod = _model().fit(Xc, yc)
    p = np.exp(mod.predict(build(te, fams)))
    t = te.mean_abs_z_err.to_numpy(float)
    rows = []
    for nom in nominal:
        k = min(max(int(np.ceil((len(s) + 1) * nom)), 1), len(s))
        q = float(np.sort(s)[k - 1])
        lo, hi = p * (1 - q), p * (1 + q)
        rows.append(dict(nominal=nom * 100,
                         coverage=float(np.mean((t >= lo) & (t <= hi))) * 100,
                         width=float(np.median((hi - lo) / t)) * 100))
    return pd.DataFrame(rows)


def calibrate_ood(m, ks=(5, 10, 15), seeds=20):
    """Can the five-label shift recover a new physics regime, as it did for a
    new CPU backend? And does a distribution guard flag the regime first?

    The two are complementary: the guard says 'do not trust this yet', the
    shift says 'here is the one number you need to make it usable'.
    """
    from sklearn.neighbors import NearestNeighbors
    fams = sorted(m.family.unique())
    tr, ood = m[m.split == 'train'], m[m.split == 'test_ood_physics']
    mod = _model().fit(build(tr, fams), _logy(tr))
    p0 = np.exp(mod.predict(build(ood, fams)))
    t = ood.mean_abs_z_err.to_numpy(float)

    rows = [dict(calib=0, p50=float(np.median(np.abs(p0 - t) / t)) * 100,
                 rho=float(spearmanr(p0, t).statistic))]
    for k in ks:
        P, R = [], []
        for s in range(seeds):
            idx = np.random.default_rng(s).permutation(len(ood))
            cal, rest = idx[:k], idx[k:]
            if len(rest) < 3:
                continue
            shift = np.median(np.log(t[cal]) - np.log(p0[cal]))
            p = p0[rest] * np.exp(shift)
            P.append(np.median(np.abs(p - t[rest]) / t[rest]) * 100)
            R.append(spearmanr(p, t[rest]).statistic)
        rows.append(dict(calib=k, p50=float(np.mean(P)), rho=float(np.mean(R))))

    # guard: nearest-neighbour distance in standardised feature space
    Xtr = build(tr, fams)
    mu = Xtr.mean(0)
    sd = np.where(Xtr.std(0) == 0, 1.0, Xtr.std(0))
    Xs = (Xtr - mu) / sd
    nn = NearestNeighbors(n_neighbors=2).fit(Xs)
    d, _ = nn.kneighbors(Xs)
    thr = float(np.percentile(d[:, 1], 95))
    guard = {}
    for name in ('val', 'test_temporal', 'test_ood_physics'):
        df = m[m.split == name]
        if not len(df):
            continue
        do, _ = nn.kneighbors((build(df, fams) - mu) / sd, n_neighbors=1)
        guard[name] = dict(flagged=float(np.mean(do[:, 0] > thr)) * 100,
                           median_dist=float(np.median(do[:, 0])))
    return pd.DataFrame(rows), guard, thr


if __name__ == '__main__':
    m = load()
    print(f'{len(m)} circuits on ibm_kingston, target mean_abs_z_err '
          f'in [{m.mean_abs_z_err.min():.3f}, {m.mean_abs_z_err.max():.3f}]\n')

    c = cv(m)
    print('5-fold CV')
    print(f'  GBM   p50 {c["p50"]:.1f}%  p90 {c["p90"]:.1f}%  rho {c["rho"]:.3f}\n')

    print('Temporal and physics-regime generalisation')
    for k, v in temporal(m).items():
        print(f'  {k:18s} n={v["n"]:3d}  p50 {v["p50"]:6.1f}%  '
              f'p90 {v["p90"]:6.1f}%  rho {v["rho"]:.3f}')

    print('\nCalibrated single-feature baselines on the temporal split')
    for k, v in baselines(m).items():
        print(f'  {k:18s} p50 {v["p50"]:6.1f}%  rho {v["rho"]:.3f}')

    print('\nTop-K: identify the lowest-error circuits without running them')
    tk = topk(m)
    for _, r in tk.iterrows():
        print(f'  K={int(r.k):2d}  hit {r.hit:5.1f}%  regret {r.regret:5.1f}%   '
              f'(cz_count alone: hit {r.base_hit:5.1f}%, regret {r.base_regret:5.1f}%)')

    lv = label_variance(m)
    print(f'\nLabel repeatability: {lv["n_repeated"]}/{lv["n_configs"]} configs '
          f'measured in more than one batch, median sd {lv["median_sd"]:.4f}')

    print('\nConformal coverage (out-of-fold calibration)')
    for _, r in conformal(m).iterrows():
        print(f'  nominal {r.nominal:.0f}%  coverage {r.coverage:5.1f}%  '
              f'median width {r.width:4.0f}%')

    cal, guard, thr = calibrate_ood(m)
    print('\nNew physics regime: shift calibration (the CPU onboarding recipe)')
    for _, r in cal.iterrows():
        print(f'  {int(r.calib):2d} labels   p50 {r.p50:6.1f}%   rho {r.rho:.3f}')
    print('\nDistribution guard (nearest-neighbour distance, threshold '
          f'{thr:.2f})')
    for k, v in guard.items():
        print(f'  {k:18s} flagged {v["flagged"]:5.1f}%   '
              f'median dist {v["median_dist"]:5.2f}')

    tk.to_csv('results_quantum_topk.csv', index=False)
    print('\n[saved] results_quantum_topk.csv')
