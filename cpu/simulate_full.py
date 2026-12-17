import _env  # noqa: F401
"""Full acceptance simulation: every source of variation at once.

The earlier simulation varied only the train/test split. That understates the
uncertainty, because §13.18 showed the *label* moves the reported number by a
median of 7.5pp with the model held fixed.

This crosses all three axes:

    configuration   feature set (v2, v3) x model (huber, gbm)
    split seed      which candidates land in the holdout
    session         which of the 5 measurements you score against

and reports each acceptance metric with a confidence interval, plus the pass
rate for both bars. It also answers the operational question: how many sessions
are needed to resolve a given difference?

    python3 simulate_full.py
    python3 simulate_full.py --seeds 20
"""
import argparse
import json

import numpy as np
import pandas as pd

# Module level on purpose: importing sklearn after the parquet load fragments
# memory enough that scipy fails to map its shared objects (MemoryError /
# libgomp ImportError). Same class of bug as features.py and exp_counters_gpu.
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import HuberRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import features
import schema

RAW = 'data/repeated_labels_full_513.csv'
CLEAN = 'data/bench_median_full.csv'
BARS = {'target 40%': 40.0, 'fallback 120%': 120.0}


def load():
    """Candidates (in label-file order) plus the 477 x 5 session label matrix.

    Features are computed from the candidates rather than read from the CSV,
    because the CSV stores only the 54 v2 columns -- reading it made v3
    identical to v2 by silently selecting the same columns.
    """
    import generate_candidates as G
    r = pd.read_csv(RAW)
    r['syn'] = r.metadata_json.apply(lambda s: json.loads(s).get('synthetic', 0))
    live = set(r[r.syn == 0].key)
    d = pd.read_csv(CLEAN)
    piv = (r[r.key.isin(live)]
           .pivot_table(index='key', columns='session', values='latency_s')
           .loc[list(d.key)])
    by = {c.key(): c for c in G.generate()}
    cands = [by[k] for k in d.key]
    return cands, piv.to_numpy(float)


def matrix(cands, feature_set):
    names = features.V2_NAMES if feature_set == 'v2' else features.V3_NAMES
    return np.array([[features.get(c, n) for n in names] for c in cands], float)


def wilson(k, n, z=1.96):
    """Wilson score interval for a proportion -- stable at 0 and 1."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half) * 100, min(1.0, centre + half) * 100


def make_model(name):
    if name == 'huber':
        return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
    return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                     learning_rate=0.05, subsample=0.9,
                                     random_state=0)


def one_cell(X, S, seed, model_name, test_frac=0.30):
    """One split, scored against every session. Returns a list of dicts."""
    med = np.median(S, axis=1)
    n = len(X)
    i = np.random.default_rng(seed).permutation(n)
    k = int(round(n * test_frac))
    te, tr = i[:k], i[k:]
    m = make_model(model_name).fit(X[tr], np.log(med[tr]))
    p = np.exp(m.predict(X[te]))

    out = []
    for j in range(S.shape[1]):
        t = S[te, j]
        r = np.abs(p - t) / t
        slow = t > 20e-6
        if not slow.any():
            continue
        kk = min(10, len(te))
        pi, ti = np.argsort(p)[:kk], np.argsort(t)[:kk]
        out.append(dict(
            session=j,
            mre_slow=float(r[slow].max()) * 100,
            p95_slow=float(np.percentile(r[slow], 95)) * 100,
            median=float(np.median(r)) * 100,
            band40=float(np.mean(r <= 0.40)) * 100,
            regret=float((t[pi].sum() - t[ti].sum()) / max(t[ti].sum(), 1e-12)) * 100,
            rho=float(np.corrcoef(pd.Series(p).rank(), pd.Series(t).rank())[0, 1]),
        ))
    return out


def _unused_sessions_needed(diffs_pp, A):
    """How many sessions to resolve a difference, given observed per-session noise.

    Per-session sd is estimated from the within-split spread across sessions;
    the standard error of an n-session mean falls as sd/sqrt(n).
    """
    spread = (A.max(1) - A.min(1)) / 2.0     # half-range ~ sd for 5 draws
    sd = float(np.median(spread))
    rows = []
    for d in diffs_pp:
        n = int(np.ceil((1.96 * sd / d) ** 2)) if d > 0 else np.inf
        rows.append(dict(difference_pp=d, sessions_needed=n, per_session_sd_pp=sd))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=10)
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    cands, S = load()
    print(f'{len(cands)} live candidates x {S.shape[1]} sessions '
          f'(synthetic excluded)\n')

    rows = []
    for fs in ('v2', 'v3'):
        X = matrix(cands, fs)
        for mdl in ('huber', 'gbm'):
            cells = []
            for seed in range(args.seeds):
                cells.extend(one_cell(X, S, seed, mdl))
            df = pd.DataFrame(cells)
            for metric in ('mre_slow', 'p95_slow', 'median', 'band40', 'regret', 'rho'):
                rows.append(dict(config=f'{fs}/{mdl}', metric=metric,
                                 median=float(df[metric].median()),
                                 p25=float(df[metric].quantile(.25)),
                                 p75=float(df[metric].quantile(.75)),
                                 n=len(df)))
            for bar, thr in BARS.items():
                k = int((df.mre_slow < thr).sum())
                lo, hi = wilson(k, len(df))
                rows.append(dict(config=f'{fs}/{mdl}', metric=bar,
                                 median=k / len(df) * 100, p25=lo, p75=hi,
                                 n=len(df)))

    res = pd.DataFrame(rows)
    print('=' * 76)
    print('FULL SIMULATION -- configuration x split x session')
    print('=' * 76)
    hdr = f'{"config":12s} {"metric":14s} {"median":>8s} {"p25":>8s} {"p75":>8s} {"n":>5s}'
    print(hdr)
    print('-' * len(hdr))
    for _, r in res.iterrows():
        print(f'{r.config:12s} {r.metric:14s} {r["median"]:8.1f} {r.p25:8.1f} '
              f'{r.p75:8.1f} {int(r.n):5d}')

    print('\n' + '=' * 76)
    print('HOW MANY SESSIONS TO RESOLVE A DIFFERENCE?')
    print('=' * 76)
    # Variance decomposition: which axis dominates?
    print('  axis                  session sd   split sd   ratio')
    print('  ' + '-' * 58)
    decomp = []
    for fs in ('v2', 'v3'):
        for mdl in ('huber', 'gbm'):
            X = matrix(cands, fs)
            cells = []
            for seed in range(args.seeds):
                cells.extend(one_cell(X, S, seed, mdl))
            A = np.array([[c['mre_slow'] for c in cells if c['session'] == j]
                          for j in range(S.shape[1])]).T
            within = float(np.median((A.max(1) - A.min(1)) / 2))
            across = float(np.std(A.mean(1), ddof=1))
            decomp.append(dict(config=f'{fs}/{mdl}', session_sd=within,
                               split_sd=across, ratio=across / max(within, 1e-9)))
            print(f'  {fs}/{mdl:6s} {within:13.1f} {across:10.1f} '
                  f'{across / max(within, 1e-9):7.0f}x')

    dd = pd.DataFrame(decomp)
    print('\n  The split axis dominates everywhere: which candidates land in the')
    print('  holdout moves MRE_slow {:.0f}-{:.0f}x more than which session you'
          .format(dd.ratio.min(), dd.ratio.max()))
    print('  measure. MRE_slow is a max, so it is set by whichever few hard')
    print('  kernels happen to be in the holdout that time.')

    print('\n  runs needed to resolve a difference (1.96*sd/d)^2:')
    print(f'  {"config":10s} {"sd":>7s} {"20pp":>7s} {"10pp":>7s} {"5pp":>8s}')
    for _, r in dd.iterrows():
        need = [int(np.ceil((1.96 * r.split_sd / d) ** 2)) for d in (20, 10, 5)]
        print(f'  {r.config:10s} {r.split_sd:7.1f} {need[0]:7d} {need[1]:7d} {need[2]:8d}')

    res.to_csv('results_full_simulation.csv', index=False)
    dd.to_csv('results_variance_decomposition.csv', index=False)
    print('\n[saved] results_full_simulation.csv, results_variance_decomposition.csv')


if __name__ == '__main__':
    main()
