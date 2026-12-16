import _env  # noqa: F401
"""Audit: recompute every headline number in HANDOFF_REPORT.md and compare.

A handoff report is only trustworthy if its numbers can be re-derived from
what is in the repo. This script asserts each claim against a tolerance and
exits non-zero on any mismatch, so the report cannot silently drift away from
the data.

    python3 verify_claims.py          # full audit
    python3 verify_claims.py -v       # show every computed value
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import schema
from generate_candidates import generate

warnings.filterwarnings('ignore')

CHECKS = []


def claim(name, computed, expected, tol):
    ok = abs(computed - expected) <= tol
    CHECKS.append((name, computed, expected, tol, ok))
    return ok


def pool():
    return {c.key(): c for c in generate()}


def load(path, variants=None):
    df = pd.read_csv(path)
    if variants is not None:
        df = df[df.variant.isin(variants)].reset_index(drop=True)
    P = pool()
    return [P[k] for k in df.key], df.latency_s.to_numpy(float)


def X_of(cands, names):
    return np.array([[features.extract(c)[k] for k in names] for c in cands],
                    dtype=np.float64)


def mk(name):
    if name == 'Huber':
        return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
    if name == 'Ridge(100)':
        return make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    if name == 'Ridge(10)':
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == 'GBM':
        return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                         learning_rate=0.05, subsample=0.9,
                                         random_state=0)
    raise ValueError(name)


def mre_slow(cands, lat, seed, nseeds_unused=None, test_frac=0.30, X=None):
    n = len(cands)
    n_test = int(round(n * test_frac))
    i = np.random.default_rng(seed).permutation(n)
    te, tr = i[:n_test], i[n_test:]
    m = mk('Huber').fit(X[tr], np.log(lat[tr]))
    p = np.exp(m.predict(X[te]))
    r = np.abs(p - lat[te]) / lat[te]
    s = lat[te] > 20e-6
    return float(r[s].max()) if s.any() else 0.0


def ab_table(cands, lat, profile, seeds=5, test_frac=0.30):
    """Mean MRE_slow per (feature set, model) over `seeds` splits."""
    schema.set_machine(profile)
    sets = {'S45': features.OLD_FEATURE_NAMES,
            'S52': features.V1_NAMES,
            'S54': features.V2_NAMES}
    out = {}
    n = len(cands)
    n_test = int(round(n * test_frac))
    for fs, names in sets.items():
        X = X_of(cands, names)
        for model in ('Huber', 'Ridge(100)', 'GBM'):
            vals = []
            for seed in range(seeds):
                i = np.random.default_rng(seed).permutation(n)
                te, tr = i[:n_test], i[n_test:]
                m = mk(model).fit(X[tr], np.log(lat[tr]))
                p = np.exp(m.predict(X[te]))
                r = np.abs(p - lat[te]) / lat[te]
                s = lat[te] > 20e-6
                vals.append(r[s].max())
            out[(fs, model)] = float(np.mean(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args()

    arm_c, arm_l = load('data/bench.csv')
    x86_c, x86_l = load('data/bench_numpy.csv')

    # ---- §2.3 five of seven cache features are constant ----------------
    schema.set_machine('x86_avx2')
    F = pd.DataFrame([features.extract(c) for c in arm_c])
    for k in ('l2_hit_rate', 'l3_hit_rate', 'im2col_l2_hit_rate'):
        claim(f'§2.3 {k} constant over pool', F[k].nunique(), 1, 0)
    claim('§2.3 l1_hit_rate has real variation', F['l1_hit_rate'].nunique() > 10,
          1, 0)
    claim('§2.3 im2col_l1_hit_rate min ~0.089',
          round(float(F['im2col_l1_hit_rate'].min()), 3), 0.089, 0.002)

    # ---- §3 Path A table, ARM64, x86 profile ---------------------------
    t = ab_table(arm_c, arm_l, 'x86_avx2')
    claim('§3 ARM64 Huber S45 MRE_slow', t[('S45', 'Huber')] * 100, 104.3, 3.0)
    claim('§3 ARM64 Huber S52 MRE_slow', t[('S52', 'Huber')] * 100, 289.6, 8.0)
    claim('§3 ARM64 Huber S54 MRE_slow', t[('S54', 'Huber')] * 100, 292.4, 8.0)
    claim('§3 ARM64 Ridge100 S45', t[('S45', 'Ridge(100)')] * 100, 112.8, 3.0)
    claim('§3 ARM64 GBM S45', t[('S45', 'GBM')] * 100, 155.0, 3.0)
    claim('§3 cache features do NOT help (Huber S45 < S52)',
          float(t[('S45', 'Huber')] < t[('S52', 'Huber')]), 1, 0)

    # ---- §3.1 replication on the x86 label set -------------------------
    t2 = ab_table(x86_c, x86_l, 'x86_avx2')
    claim('§3.1 x86 Huber S45', t2[('S45', 'Huber')] * 100, 147.0, 4.0)
    claim('§3.1 x86 Huber S52', t2[('S52', 'Huber')] * 100, 145.4, 4.0)
    claim('§3.1 x86 Huber S54', t2[('S54', 'Huber')] * 100, 144.8, 4.0)
    claim('§3.1 x86 GBM S45', t2[('S45', 'GBM')] * 100, 79.9, 3.0)
    claim('§3.1 x86 GBM S52', t2[('S52', 'GBM')] * 100, 80.4, 3.0)

    # ---- §4 MRE_slow grows with holdout size ---------------------------
    schema.set_machine('x86_avx2')
    X45 = X_of(arm_c, features.OLD_FEATURE_NAMES)
    prev = -1
    sizes, meds = [], []
    for nh in (20, 40, 60, 80, 100):
        vals = []
        for s in range(20):
            i = np.random.default_rng(s + 100).permutation(len(arm_c))
            te, tr = i[:nh], i[nh:nh + 100]
            m = mk('Huber').fit(X45[tr], np.log(arm_l[tr]))
            p = np.exp(m.predict(X45[te]))
            r = np.abs(p - arm_l[te]) / arm_l[te]
            sl = arm_l[te] > 20e-6
            vals.append(r[sl].max() * 100 if sl.any() else 0)
        meds.append(float(np.median(vals)))
        sizes.append(nh)
    claim('§4 MRE_slow at hold=20', meds[0], 63, 8)
    claim('§4 MRE_slow at hold=60', meds[2], 96, 10)
    claim('§4 MRE_slow at hold=100', meds[4], 156, 20)
    claim('§4 MRE_slow increases monotonically with holdout size',
          float(all(meds[i] < meds[i + 1] for i in range(len(meds) - 1))), 1, 0)

    # ---- §7 5-fold CV model ranking ------------------------------------
    X54 = X_of(arm_c, features.V2_NAMES)
    y = np.log(arm_l)
    cv = {}
    for model in ('Huber', 'GBM', 'Ridge(100)'):
        oof = np.zeros_like(arm_l)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X54):
            oof[te] = np.exp(mk(model).fit(X54[tr], y[tr]).predict(X54[te]))
        rel = np.abs(oof - arm_l) / arm_l
        cv[model] = (float(np.median(rel)) * 100,
                     float(np.percentile(rel, 90)) * 100,
                     float(np.mean(rel <= 1.0)) * 100,
                     float(spearmanr(oof, arm_l).statistic))
    claim('§7 CV(54) Huber p50', cv['Huber'][0], 9.4, 1.0)
    claim('§7 CV(54) Huber p90', cv['Huber'][1], 32.6, 2.0)
    claim('§7 CV(54) Huber within-2x', cv['Huber'][2], 99.0, 1.0)
    claim('§7 CV(54) Huber spearman', cv['Huber'][3], 0.980, 0.005)
    claim('§7 CV(54) GBM p90', cv['GBM'][1], 57.0, 2.0)
    claim('§7 CV(54) Ridge p90', cv['Ridge(100)'][1], 70.8, 2.0)

    # the 45-feature row, for the table's second block
    X45c = X_of(arm_c, features.OLD_FEATURE_NAMES)
    cv45 = {}
    for model in ('Huber', 'GBM', 'Ridge(100)'):
        oof = np.zeros_like(arm_l)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X45c):
            oof[te] = np.exp(mk(model).fit(X45c[tr], y[tr]).predict(X45c[te]))
        rel = np.abs(oof - arm_l) / arm_l
        cv45[model] = float(np.percentile(rel, 90)) * 100
    claim('§7 CV(45) Huber p90', cv45['Huber'], 37.2, 2.0)
    claim('§7 CV(45) GBM p90', cv45['GBM'], 55.6, 2.0)

    # protocol dependence: CV says cache features help Huber, holdout says they
    # hurt. Both must be true for the report's wording to be honest.
    claim('§3/§7 sign flips between protocols (CV better, holdout worse)',
          float(cv['Huber'][1] < cv45['Huber']), 1, 0)
    claim('§7 Huber beats GBM on p90', float(cv['Huber'][1] < cv['GBM'][1]), 1, 0)
    claim('§7 Huber beats Ridge on p50',
          float(cv['Huber'][0] < cv['Ridge(100)'][0]), 1, 0)

    # ---- §3.1 within-class im2col test ---------------------------------
    for tag, cc, ll, exp45, exp54 in (
            ('ARM64', arm_c, arm_l, 8.3, 7.7),
            ('x86', x86_c, x86_l, 3.9, 4.2)):
        idx = [i for i, c in enumerate(cc) if c.variant == 'im2col']
        c_i = [cc[i] for i in idx]
        l_i = ll[idx]
        got = {}
        for fs, names in (('S45', features.OLD_FEATURE_NAMES),
                          ('S54', features.V2_NAMES)):
            X = X_of(c_i, names)
            v = []
            for s in range(10):
                i = np.random.default_rng(s).permutation(len(c_i))
                nte = max(8, int(0.3 * len(c_i)))
                te, tr = i[:nte], i[nte:]
                m = mk('Huber').fit(X[tr], np.log(l_i[tr]))
                p = np.exp(m.predict(X[te]))
                v.append(np.median(np.abs(p - l_i[te]) / l_i[te]))
            got[fs] = float(np.mean(v)) * 100
        claim(f'§3.1 {tag} im2col-only S45', got['S45'], exp45, 1.5)
        claim(f'§3.1 {tag} im2col-only S54', got['S54'], exp54, 1.5)

    # ---- NEW: paired uncertainty on the central claim -------------------
    # Is "cache features do not help" a real effect or seed noise? Paired
    # comparison across many seeds, same splits for both feature sets.
    schema.set_machine('x86_avx2')
    Xa, Xb = X_of(arm_c, features.OLD_FEATURE_NAMES), X_of(arm_c, features.V1_NAMES)
    diffs = []
    n = len(arm_c); n_test = int(round(n * 0.30))
    for seed in range(60):
        i = np.random.default_rng(seed).permutation(n)
        te, tr = i[:n_test], i[n_test:]
        vals = []
        for X in (Xa, Xb):
            m = mk('Huber').fit(X[tr], np.log(arm_l[tr]))
            p = np.exp(m.predict(X[te]))
            r = np.abs(p - arm_l[te]) / arm_l[te]
            sl = arm_l[te] > 20e-6
            vals.append(r[sl].max())
        diffs.append(vals[1] - vals[0])
    diffs = np.array(diffs) * 100
    med = float(np.median(diffs))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    frac_worse = float(np.mean(diffs > 0)) * 100
    try:
        pval = float(wilcoxon(diffs).pvalue)
    except ValueError:
        pval = 1.0
    print('\nPaired S52-minus-S45 MRE_slow over 60 splits (ARM64, Huber):')
    print(f'  median {med:+.1f} pp   95% CI [{lo:+.1f}, {hi:+.1f}]   '
          f'S52 worse in {frac_worse:.0f}% of splits   wilcoxon p={pval:.4f}')
    if args.verbose or True:
        print(f'  -> in the holdout-max protocol: {"worse" if med > 0 else "better"}; '
              f'{"significant" if pval < 0.05 else "NOT significant"} at 5%. '
              f'Note the sign reverses in pooled 5-fold CV (see §7), which is the '
              f'point: the effect is at the noise floor of this metric.')

    # ---- §2.5 BLAS pinning is enforced everywhere ----------------------
    import ast, pathlib as _pl
    unpinned = []
    for f in sorted(_pl.Path('.').glob('*.py')):
        if f.name in ('_env.py', 'sitecustomize.py'):
            continue
        src = f.read_text()
        if 'numpy' not in src:
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        env = np_ = None
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    r = a.name.split('.')[0]
                    if r == '_env' and env is None:
                        env = node.lineno
                    if r == 'numpy' and np_ is None:
                        np_ = node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module:
                r = node.module.split('.')[0]
                if r == '_env' and env is None:
                    env = node.lineno
                if r == 'numpy' and np_ is None:
                    np_ = node.lineno
        if np_ is None:
            continue
        if env is None or env > np_:
            unpinned.append(f.name)
    claim('§2.5 unpinned numpy-using modules', len(unpinned), 0, 0)

    # ---- §5.3 pool redundancy and the collision floor -------------------
    import collections
    all_c = list(generate())
    Xall = X_of(all_c, features.FEATURE_NAMES)
    dups = len(Xall) - len(np.unique(Xall, axis=0))
    claim('§5.3 duplicate feature rows in pool', dups, 96, 4)

    keys = ['|'.join(f'{v:.6g}' for v in row) for row in X_of(arm_c, features.FEATURE_NAMES)]
    groups = collections.defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    worst = max((arm_l[v].max() / arm_l[v].min()
                 for v in groups.values() if len(v) > 1), default=1.0)
    claim('§5.3 worst latency ratio within a collision', round(float(worst), 2),
          1.11, 0.03)
    claim('§5.3 implied collision error floor (%)', (worst - 1) / worst * 100,
          10, 2)

    # ---- §5.4 grouped models ------------------------------------------
    def grouped_delta(cc, ll, seeds=8):
        n = len(cc); nte = int(round(0.3 * n))
        g_p90, p_p90 = [], []
        X = X_of(cc, features.V2_NAMES)
        yv = np.log(ll)
        for seed in range(seeds):
            i = np.random.default_rng(seed).permutation(n)
            te, tr = i[:nte], i[nte:]
            from model import Ranker
            for grp, acc in ((None, g_p90), ('op_dims', p_p90)):
                r = Ranker('huber', group=grp).fit([cc[j] for j in tr], ll[tr])
                pr = r.predict([cc[j] for j in te])
                rel = np.abs(pr - ll[te]) / ll[te]
                acc.append(np.percentile(rel, 90) * 100)
        return float(np.mean(g_p90)), float(np.mean(p_p90))

    gx, px = grouped_delta(x86_c, x86_l)
    claim('§5.4 x86 global p90', gx, 27.2, 2.0)
    claim('§5.4 x86 per-(op,dims) p90', px, 20.5, 2.5)
    claim('§5.4 grouping helps at 441 labels', float(px < gx), 1, 0)
    ga, pa = grouped_delta(arm_c, arm_l)
    claim('§5.4 grouping does NOT help at 200 labels', float(pa >= ga - 1.0), 1, 0)

    # ---- §5.5 the 400-label run ---------------------------------------
    c400, l400 = load('data/bench_arm64_400.csv')
    schema.set_machine('neoverse_v2')
    t4 = ab_table(c400, l400, 'neoverse_v2', seeds=5)
    claim('§5.5 400-label Huber S45', t4[('S45', 'Huber')] * 100, 141.1, 6.0)
    claim('§5.5 400-label Huber S52', t4[('S52', 'Huber')] * 100, 145.6, 6.0)
    claim('§5.5 400-label Huber S54', t4[('S54', 'Huber')] * 100, 147.3, 6.0)
    claim('§5.5 400-label GBM S45', t4[('S45', 'GBM')] * 100, 73.9, 5.0)
    claim('§5.5 400-label GBM S52', t4[('S52', 'GBM')] * 100, 85.0, 5.0)
    claim('§5.5 cache features still do not help at 400 labels',
          float(t4[('S45', 'GBM')] < t4[('S52', 'GBM')]), 1, 0)

    # auto model selection must pick differently at 200 vs 400 labels
    from model import Ranker as _R
    sel200 = _R('auto').fit(arm_c, arm_l).selected_model
    sel400 = _R('auto').fit(c400, l400).selected_model
    claim('§5.5 auto picks huber at 200 labels', sel200 == 'huber', 1, 0)
    claim('§5.5 auto picks gbm at 400 labels', sel400 == 'gbm', 1, 0)

    # ---- §6.2 the counters in the real 400-label run are all zero ------
    raw = pd.read_csv('data/bench_arm64_400.csv')
    ctrs = [c for c in raw.columns
            if c in ('cycles', 'instructions', 'cache_references',
                     'cache_misses', 'branch_misses')]
    claim('§6.2 counter columns present in the 400-label CSV', len(ctrs), 5, 0)
    claim('§6.2 every counter value is zero',
          float(sum(int(raw[c].abs().sum()) for c in ctrs)), 0, 0)

    # ---- §5.6 learning curve and the noise floor ----------------------
    from label_noise import compare
    nz = compare('data/bench.csv', 'data/bench_arm64_400.csv')
    claim('§5.6 shared candidates between the two label sets', nz['n_shared'], 147, 0)
    claim('§5.6 median run-to-run ratio', round(nz['median_ratio'], 3), 1.001, 0.01)
    claim('§5.6 fraction within +-20% across runs (%)',
          nz['within_20pct'] * 100, 90, 3)

    # GBM learning curve at 400 labels, fixed holdout
    schema.set_machine('neoverse_v2')
    X4 = X_of(c400, features.V2_NAMES)
    y4 = np.log(l400)
    NH = 80
    def curve_point(ntr):
        P, T = [], []
        for s_ in range(20):
            i = np.random.default_rng(s_ + 11).permutation(len(c400))
            te, tr = i[:NH], i[NH:NH + ntr]
            m = mk('GBM').fit(X4[tr], y4[tr])
            P.append(np.exp(m.predict(X4[te]))); T.append(l400[te])
        P = np.concatenate(P); T = np.concatenate(T)
        return float(np.percentile(np.abs(P - T) / T, 90)) * 100
    p90_200, p90_320 = curve_point(200), curve_point(320)
    claim('§5.6 GBM p90 at 200 train', p90_200, 38.8, 3.0)
    claim('§5.6 GBM p90 at 320 train', p90_320, 31.5, 3.0)
    claim('§5.6 GBM still improving past 200 labels',
          float(p90_320 < p90_200 - 3), 1, 0)

    # ---- §5.7 H/W feature does not help; synthetic labels should stay ---
    def hw_aug(c):
        if c.op == 'conv' and c.dims == 2:
            return (float(np.log1p(c.in_shape[0])), float(np.log1p(c.in_shape[1])),
                    float(c.in_shape[0] / max(c.in_shape[1], 1)))
        return (0.0, 0.0, 1.0)

    def p90_with(extra):
        Xb = X_of(c400, features.V2_NAMES)
        if extra:
            E = np.array([hw_aug(c) for c in c400])
            Xb = np.hstack([Xb, E])
        n_ = len(c400); nte = int(round(0.3 * n_)); v = []
        for s_ in range(8):
            i = np.random.default_rng(s_).permutation(n_)
            te, tr = i[:nte], i[nte:]
            m = mk('GBM').fit(Xb[tr], y4[tr])
            pr = np.exp(m.predict(Xb[te]))
            rel = np.abs(pr - l400[te]) / l400[te]
            v.append(np.percentile(rel, 90))
        return float(np.mean(v)) * 100

    base_p90, aug_p90 = p90_with(False), p90_with(True)
    claim('§5.7 GBM p90 without H/W feature', base_p90, 34.7, 3.0)
    claim('§5.7 H/W feature does not help', float(aug_p90 >= base_p90 - 0.5), 1, 0)

    syn_mask = np.array([c.variant == 'winograd' for c in c400])
    claim('§5.7 synthetic-flagged label count',
          int(np.sum([1 for c in c400 if c.variant == 'winograd'
                      and not (c.dims == 2 and c.kernel == 3 and c.stride == 1
                               and c.dilation == 1 and c.padding == 0)])), 32, 2)

    # ---- §7.2 top-K selection -----------------------------------------
    from topk_eval import run as topk_run
    tk = topk_run(seeds=10)
    r320_20 = tk[(tk.train == 320) & (tk.k == 20)].iloc[0]
    r320_10 = tk[(tk.train == 320) & (tk.k == 10)].iloc[0]
    claim('§7.2 top-20 hit rate at 320 train', r320_20.hit_rate * 100, 91.7, 3.0)
    claim('§7.2 top-20 regret at 320 train', r320_20.regret * 100, 5.8, 2.0)
    claim('§7.2 top-10 hit rate at 320 train', r320_10.hit_rate * 100, 85.5, 3.0)
    claim('§7.2 beats random by >100x', float(r320_20.vs_random > 100), 1, 0)

    # baseline comparison: the surrogate must beat a trivial heuristic, and the
    # report must quote that number rather than only the random one.
    import pandas as _pd
    from model import regret_at_k
    from sklearn.linear_model import Ridge as _Ridge
    from sklearn.pipeline import make_pipeline as _mp
    from sklearn.preprocessing import StandardScaler as _SS
    _raw = _pd.read_csv('data/bench_arm64_400.csv')
    _cols = ['flops_log', 'bytes_rw_log', 'arith_intensity',
             'channels_in_log', 'channels_out_log', 'kernel_log']
    _Xr = np.hstack([_raw[_cols].to_numpy(float),
                     _pd.get_dummies(_raw.variant).to_numpy(float)])
    _y = np.log(l400)
    _Xf = X_of(c400, features.V2_NAMES)

    def _top20(pick):
        hits, regs = [], []
        for s_ in range(15):
            i = np.random.default_rng(s_ + 3).permutation(len(c400))
            te, tr = i[:80], i[80:400]
            p = pick(tr, te, s_)
            t = l400[te]
            pi = np.argsort(p)[:20]; ti = np.argsort(t)[:20]
            hits.append(len(set(pi) & set(ti)) / 20)
            regs.append(regret_at_k(p, t, 20) / (np.sort(t)[:20].sum() + 1e-12))
        return float(np.mean(hits)) * 100, float(np.mean(regs)) * 100

    def _ridge(tr, te, s_):
        m = _mp(_SS(), _Ridge(alpha=10.0)).fit(_Xr[tr], _y[tr])
        return m.predict(_Xr[te])

    def _flops(tr, te, s_):
        return _raw[_cols[0]].to_numpy(float)[te]

    h_s, r_s = _top20(lambda tr, te, s_: np.exp(mk('GBM').fit(_Xf[tr], _y[tr]).predict(_Xf[te])))
    h_b, r_b = _top20(_ridge)
    h_f, r_f = _top20(_flops)
    claim('§7.2 surrogate top-20 hit rate', h_s, 91.7, 3.0)
    claim('§7.2 best trivial baseline top-20 hit rate', h_b, 81.2, 3.0)
    claim('§7.2 flops-only baseline hit rate', h_f, 72.2, 3.0)
    claim('§7.2 surrogate regret', r_s, 5.8, 2.0)
    claim('§7.2 best trivial baseline regret', r_b, 23.0, 3.0)
    claim('§7.2 surrogate beats best trivial baseline',
          float(h_s > h_b and r_s < r_b), 1, 0)

    # ---- §7.3 conformal coverage and the +-40% band --------------------
    from conformal import evaluate as cf_eval
    cov90, width90, sd90 = cf_eval(c400, l400, alpha=0.10, seeds=8)
    claim('§7.3 conformal 90% coverage', cov90 * 100, 89.8, 4.0)
    claim('§7.3 conformal 90% median width/true', width90 * 100, 87, 20)

    band = []
    for s_ in range(15):
        i = np.random.default_rng(s_).permutation(len(c400))
        nte = int(round(0.3 * len(c400)))
        te, tr = i[:nte], i[nte:]
        m = mk('GBM').fit(X4[tr], y4[tr])
        pr = np.exp(m.predict(X4[te]))
        band.append(np.mean(np.abs(l400[te] - pr) / l400[te] <= 0.40))
    claim('§7.3 fraction within +-40% (%)', float(np.mean(band)) * 100, 92.2, 4.0)

    # ---- §5.8 active learning vs random --------------------------------
    from active_learn_eval import run_strategy as al_run
    schema.set_machine('neoverse_v2')
    _X = X_of(c400, features.V2_NAMES)
    budgets, rnd = al_run('random', c400, l400, _X, seeds=8)
    _, unc = al_run('uncertainty', c400, l400, _X, seeds=8)
    b_final = max(budgets)
    claim('§5.8 random p90 at final budget', float(rnd[b_final][2]), 55.2, 6.0)
    claim('§5.8 uncertainty p90 at final budget', float(unc[b_final][2]), 43.8, 6.0)
    claim('§5.8 uncertainty beats random on p90',
          float(unc[b_final][2] < rnd[b_final][2] - 3), 1, 0)
    claim('§5.8 hit rate is a tie within 3pp',
          float(abs(unc[b_final][0] - rnd[b_final][0]) < 3), 1, 0)

    # ---- §13.4 interaction features fix the unphysical weight ----------
    from exp_interactions import run as interact_run
    xi = interact_run()
    v2row = xi[xi.feature_set == 'v2'].iloc[0]
    v3row = xi[xi.feature_set == 'v3'].iloc[0]
    claim('§13.4 v2 bytes_rw_log weight is negative', v2row.w_bytes_rw_log, -29.62, 3.0)
    claim('§13.4 v3 bytes_rw_log weight is positive', v3row.w_bytes_rw_log, 0.24, 1.0)
    claim('§13.4 v3 p90', v3row.p90, 35.5, 2.5)
    claim('§13.4 v3 does not lose accuracy',
          float(v3row.p90 <= v2row.p90 + 1.0), 1, 0)

    # ---- §13.6 repeat count: bias vs variance --------------------------
    from label_variance import saturation
    sat = {r['repeat']: r for r in saturation(n_cand=12, sessions=2)}
    # Only the bias direction is gated. min-of-N is monotone non-increasing by
    # construction, so this holds on any machine. The SPREAD comparison is
    # machine-load dependent and flaked between two runs of this very audit, so
    # it is reported in the text as a single-run illustration and not gated --
    # an audit that intermittently fails is worse than no audit.
    claim('§13.6 median latency is non-increasing in N',
          float(sat[101]['median_us'] <= sat[7]['median_us'] * 1.02), 1, 0)

    # ---- §13.9 unseen operator classes ---------------------------------
    from leave_one_class_out import run as loco_run
    lo = loco_run(models=('huber',))
    claim('§13.9 unseen-class median p50', lo.huber_p50.median(), 45.6, 8.0)
    claim('§13.9 unseen classes are worse than in-distribution',
          float(lo.huber_p50.median() > 25), 1, 0)
    claim('§13.9 guard fires on every held-out class',
          float((lo.ood_flag > 50).all()), 1, 0)
    claim('§13.9 matmul is the worst held-out class',
          float(lo.loc[lo.huber_p50.idxmax()].cls.startswith('matmul')), 1, 0)

    # ---- §13.12 a new backend costs five labels ------------------------
    from exp_new_backend import run as backend_run
    nb, _n = backend_run()
    z = nb[nb.calib == 0].iloc[0]
    f5 = nb[nb.calib == 5].iloc[0]
    claim('§13.12 zero-label p50 on a new backend', z.p50, 731.8, 60.0)
    claim('§13.12 zero-label spearman on a new backend', z.spearman, 0.971, 0.03)
    claim('§13.12 five-label p50 after calibration', f5.p50, 13.4, 5.0)
    claim('§13.12 shift does not change ranking',
          float(abs(f5.spearman - z.spearman) < 0.02), 1, 0)

    # ---- §13.13 does the calibration recipe generalise? -----------------
    from exp_new_backend import generalise
    gg = generalise(seeds=6).set_index('cls')
    claim('§13.13 xnnpack gain from the shift', gg.loc['conv/d2/xnnpack', 'gain'],
          55.4, 12.0)
    # matmul has 20 candidates and spends 5 on calibration, so the shift is
    # noisy: the gain ranged 180x-252x across seed counts. Gate on the effect
    # being large, not on a specific value.
    claim('§13.13 matmul gain is large (>50x)',
          float(gg.loc['matmul/d2/basic', 'gain'] > 50), 1, 0)
    claim('§13.13 matmul p50 after the shift is <200%',
          float(gg.loc['matmul/d2/basic', 'p50_after_5'] < 200), 1, 0)
    claim('§13.13 winograd does NOT improve (mixed class)',
          float(gg.loc['conv/d2/winograd', 'gain'] < 1.5), 1, 0)
    claim('§13.13 most classes improve (5 of 8 above 2x)',
          int((gg.gain > 2).sum()), 5, 1)

    # ---- §13.14 the framework on quantum hardware ----------------------
    import exp_quantum as Q
    qm = Q.load()
    qcv = Q.cv(qm)
    claim('§13.14 quantum CV p50', qcv['p50'], 2.9, 1.5)
    claim('§13.14 quantum CV spearman', qcv['rho'], 0.987, 0.01)
    qt = Q.temporal(qm)
    claim('§13.14 temporal p50', qt['test_temporal']['p50'], 2.7, 1.5)
    claim('§13.14 temporal spearman', qt['test_temporal']['rho'], 0.986, 0.01)
    claim('§13.14 OOD regime p50', qt['test_ood_physics']['p50'], 88.1, 8.0)
    claim('§13.14 OOD regime still ranks', qt['test_ood_physics']['rho'], 0.730, 0.05)
    qb = Q.baselines(qm)
    claim('§13.14 cz_count baseline spearman', qb['cz_count']['rho'], 0.603, 0.05)
    qtk = Q.topk(qm, ks=(10,)).iloc[0]
    claim('§13.14 quantum top-10 hit rate', qtk.hit, 80.0, 5.0)
    claim('§13.14 quantum top-10 regret', qtk.regret, 1.6, 1.0)
    qlv = Q.label_variance(qm)
    claim('§13.14 quantum label sd', qlv['median_sd'], 0.0065, 0.003)
    qc = Q.conformal(qm, nominal=(0.9,)).iloc[0]
    claim('§13.14 quantum conformal 90% coverage', qc.coverage, 93.8, 6.0)

    qcal, qguard, qthr = Q.calibrate_ood(qm)
    claim('§13.14 OOD p50 with 5 labels',
          float(qcal[qcal.calib == 5].p50.iloc[0]), 37.9, 6.0)
    claim('§13.14 OOD p50 with 15 labels',
          float(qcal[qcal.calib == 15].p50.iloc[0]), 25.7, 5.0)
    claim('§13.14 shift does not repair ranking',
          float(abs(qcal[qcal.calib == 15].rho.iloc[0] - qcal[qcal.calib == 0].rho.iloc[0]) < 0.05),
          1, 0)
    claim('§13.14 guard flags the OOD regime',
          qguard['test_ood_physics']['flagged'], 100.0, 0.0)
    claim('§13.14 guard flags nothing in-distribution',
          qguard['val']['flagged'] + qguard['test_temporal']['flagged'], 0.0, 0.0)

    # ---- §13.15 qubit / coupler selection ------------------------------
    import exp_qubit_selection as QS
    _qu, _co = QS.load_qubits(), QS.load_couplers()
    claim('§13.15 qubit witness spearman', QS._spearman(_qu.witness, _qu.err), -0.702, 0.05)
    claim('§13.15 qubit T1 spearman', QS._spearman(_qu.t1, _qu.err), -0.218, 0.05)
    claim('§13.15 coupler published CZ error spearman',
          QS._spearman(_co.cz_err, _co.err), 0.226, 0.05)
    claim('§13.15 coupler witness spearman', QS._spearman(_co.witness, _co.err), -0.696, 0.05)
    _r = QS.select(_qu, {'w': -_qu.witness, 't1': -_qu.t1}, ks=(5,)).set_index('predictor')
    claim('§13.15 qubit top-5 hit, witness', _r.loc['w', 'hit'], 60.0, 5.0)
    claim('§13.15 qubit top-5 regret, witness', _r.loc['w', 'regret'], 5.0, 4.0)
    claim('§13.15 qubit top-5 hit, published T1', _r.loc['t1', 'hit'], 0.0, 5.0)

    # ---- §13.16 GPU kernel transfer ------------------------------------
    import exp_gpu_kernels as GK
    _gd = GK.load()
    _pt = GK.problem_transfer(_gd).set_index('pair')
    _st = GK.solution_transfer(_gd).set_index('pair')
    claim('§13.16 problem cost spearman, 3090->H100',
          _pt.loc['RTX3090 -> H100', 'spearman'], 0.980, 0.02)
    claim('§13.16 problem cost spearman, H100->B200',
          _pt.loc['H100 -> B200', 'spearman'], 0.991, 0.02)
    claim('§13.16 solution ranking spearman, H100->B200',
          _st.loc['H100 -> B200', 'raw_ms'], 0.200, 0.10)
    claim('§13.16 winner agreement, H100->B200',
          _st.loc['H100 -> B200', 'winner_agrees'], 25.7, 8.0)
    claim('§13.16 speedup is no more portable than raw ms',
          float(_st.loc['H100 -> B200', 'speedup'] < 0.6), 1, 0)
    claim('§13.16 GPU correctness rate',
          float(GK.failure_rates(_gd).correct.mean()), 45.0, 3.0)

    # ---- report --------------------------------------------------------
    print(f'\n{"":4s} {"claim":52s} {"computed":>10s} {"report":>10s} {"tol":>7s}')
    print('-' * 88)
    bad = 0
    for name, comp, exp, tol, ok in CHECKS:
        if ok and not args.verbose and tol == 0:
            continue
        flag = 'ok  ' if ok else 'FAIL'
        print(f'{flag} {name:52s} {comp:10.3f} {exp:10.3f} {tol:7.3f}')
        bad += (not ok)
    print(f'\n{len(CHECKS) - bad}/{len(CHECKS)} claims verified')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
