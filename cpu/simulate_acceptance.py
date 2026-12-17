import _env  # noqa: F401
"""Full simulation of the acceptance run.

Answers the question the acceptance bar actually poses: if you ran the
evaluation, what would you see, and how often would each bar pass?

MRE_slow is a maximum, so a single run tells you almost nothing -- it varies 8x
across splits that differ only in which candidates landed in the holdout. This
runs the whole procedure many times and reports the distribution, plus pass
rates for the two bars the project has used:

    40%   the original target
    120%  the Path C fallback

Every metric the acceptance report contains is computed on every split, so the
outcome is a joint picture rather than one number in isolation.

    python3 simulate_acceptance.py
    python3 simulate_acceptance.py --seeds 50 --budgets 200 300 400
"""
import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

import features
import schema

BARS = {'target 40%': 40.0, 'fallback 120%': 120.0}


def build_X(cands, feature_set):
    names = features.V2_NAMES if feature_set == 'v2' else features.V3_NAMES
    return np.array([[features.get(c, k) for k in names] for c in cands], float), len(names)


def make_model(name):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == 'huber':
        return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
    return GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                     learning_rate=0.05, subsample=0.9,
                                     random_state=0)


def one_run(X, lat, seed, model_name, test_frac=0.30):
    """A complete acceptance evaluation on one split."""
    n = len(lat)
    i = np.random.default_rng(seed).permutation(n)
    k = int(round(n * test_frac))
    te, tr = i[:k], i[k:]
    m = make_model(model_name).fit(X[tr], np.log(lat[tr]))
    p = np.exp(m.predict(X[te]))
    t = lat[te]
    r = np.abs(p - t) / t
    slow = t > 20e-6

    # top-10 selection quality
    kk = min(10, len(te))
    pi, ti = np.argsort(p)[:kk], np.argsort(t)[:kk]
    regret = (t[pi].sum() - t[ti].sum()) / max(t[ti].sum(), 1e-12)

    return dict(
        mre_slow=float(r[slow].max()) * 100 if slow.any() else np.nan,
        p95_slow=float(np.percentile(r[slow], 95)) * 100 if slow.any() else np.nan,
        median=float(np.median(r)) * 100,
        band40=float(np.mean(r <= 0.40)) * 100,
        spearman=float(np.corrcoef(pd.Series(p).rank(), pd.Series(t).rank())[0, 1]),
        regret=float(regret) * 100,
    )


def simulate(cands, lat, feature_set, model_name, budget, seeds):
    lat = np.asarray(lat, float)
    idx = np.random.default_rng(12345).permutation(len(cands))[:budget]
    cs = [cands[j] for j in idx]
    X, nfeat = build_X(cs, feature_set)
    rows = [one_run(X, lat[idx], s, model_name) for s in range(seeds)]
    return pd.DataFrame(rows), nfeat


def summarise(df, label):
    out = {'config': label, 'runs': len(df)}
    for c in ('mre_slow', 'p95_slow', 'median', 'band40', 'spearman', 'regret'):
        out[c] = float(df[c].median())
    out['mre_slow_min'] = float(df.mre_slow.min())
    out['mre_slow_max'] = float(df.mre_slow.max())
    for bar, thr in BARS.items():
        out[f'pass_{bar}'] = float((df.mre_slow < thr).mean()) * 100
    out['pass_band40'] = float((df.band40 >= 90).mean()) * 100
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=40)
    ap.add_argument('--budgets', type=int, nargs='+', default=[200, 400])
    ap.add_argument('--data', nargs='+',
                    default=['data/bench_arm64_400.csv', 'data/bench_arm64_xnn.csv'])
    args = ap.parse_args()

    schema.set_machine('neoverse_v2')
    from model import from_dataframe

    all_rows = []
    for path in args.data:
        cands, lat, syn = from_dataframe(pd.read_csv(path))
        lat = np.asarray(lat, float)
        print(f'\n=== {path}: {len(cands)} labels ===')
        for budget in args.budgets:
            if budget > len(cands):
                print(f'  budget {budget} > {len(cands)} labels, skipped')
                continue
            for fs in ('v2', 'v3'):
                for mdl in ('huber', 'gbm'):
                    df, nfeat = simulate(cands, lat, fs, mdl, budget, args.seeds)
                    row = summarise(df, f'{budget} {fs}/{mdl}')
                    row['features'] = nfeat
                    row['data'] = path.split('/')[-1]
                    all_rows.append(row)

    res = pd.DataFrame(all_rows)
    print('\n' + '=' * 78)
    print('ACCEPTANCE SIMULATION -- median over runs, and pass rates')
    print('=' * 78)
    hdr = (f'{"config":18s} {"feat":>4s} {"MRE_slow":>9s} {"min":>7s} '
           f'{"p95":>7s} {"med":>6s} {"band40":>7s} {"rho":>6s} '
           f'{"<40%":>6s} {"<120%":>7s}')
    print(hdr)
    print('-' * len(hdr))
    for _, r in res.iterrows():
        print(f'{r.config:18s} {int(r.features):4d} {r.mre_slow:9.1f} '
              f'{r.mre_slow_min:7.1f} {r.p95_slow:7.1f} {r["median"]:6.1f} '
              f'{r.band40:7.1f} {r.spearman:6.3f} {r["pass_target 40%"]:5.0f}% '
              f'{r["pass_fallback 120%"]:6.0f}%')

    print('\nReading:')
    print('  MRE_slow      max relative error over candidates >20us -- the bar')
    print('  min           the best single run; if this is above a bar, no')
    print('                feature set or seed can reach it')
    print('  band40        % of candidates inside +-40%, the original wording')
    print('  <40% / <120%  fraction of runs that would have passed each bar')

    res.to_csv('results_acceptance_simulation.csv', index=False)
    print('\n[saved] results_acceptance_simulation.csv')


if __name__ == '__main__':
    main()
