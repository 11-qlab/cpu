import _env  # noqa: F401
"""How much of the reported metric is measurement noise?

Five sessions measured the same 477 candidates. That allows a test the project
could not previously run: hold the MODEL fixed and vary only which session's
label you score against. Any movement in the reported number is measurement
noise, with no modelling change at all.

If that spread is comparable to the margin between configurations, then the
acceptance number cannot distinguish them.

    python3 exp_session_noise.py
"""
import json

import numpy as np
import pandas as pd

import features
import schema

RAW = 'data/repeated_labels_full_513.csv'
CLEAN = 'data/bench_median_full.csv'


def load():
    r = pd.read_csv(RAW)
    r['syn'] = r.metadata_json.apply(lambda s: json.loads(s).get('synthetic', 0))
    live = set(r[r.syn == 0].key)
    d = pd.read_csv(CLEAN)
    piv = (r[r.key.isin(live)]
           .pivot_table(index='key', columns='session', values='latency_s')
           .loc[list(d.key)])
    S = piv.to_numpy(float)
    X = d[[c for c in d.columns if c in features.V2_NAMES]].to_numpy(float)
    return X, S


def run(seeds=6, test_frac=0.30):
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    schema.set_machine('neoverse_v2')
    X, S = load()
    med = np.median(S, axis=1)
    rows = []
    for seed in range(seeds):
        i = np.random.default_rng(seed).permutation(len(X))
        k = int(round(len(X) * test_frac))
        te, tr = i[:k], i[k:]
        m = make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000))
        m.fit(X[tr], np.log(med[tr]))
        lp = np.log(np.exp(m.predict(X[te])))
        vals = []
        for j in range(S.shape[1]):
            t = S[te, j]
            r = np.abs(np.exp(lp) - t) / t
            slow = t > 20e-6
            vals.append(float(r[slow].max()) * 100 if slow.any() else np.nan)
        rows.append(vals)
    return np.array(rows)


def main():
    A = run()
    print('Same model, same split, scored against each session separately:')
    hdr = '  '.join(f'sess{j}' for j in range(A.shape[1]))
    print(f'{"seed":>5s}  {hdr}   spread')
    for i, v in enumerate(A):
        print(f'{i:5d}  ' + '  '.join(f'{x:5.1f}' for x in v) +
              f'   {v.max()-v.min():5.1f}')
    spread = A.max(1) - A.min(1)
    print(f'\nacross all seeds/sessions: min {A.min():.1f}  median '
          f'{np.median(A):.1f}  max {A.max():.1f}')
    print(f'median within-seed spread: {np.median(spread):.1f} pp  '
          f'(worst {spread.max():.1f} pp)')
    print(f'<40%: {int((A<40).sum())}/{A.size}    '
          f'<120%: {int((A<120).sum())}/{A.size}')
    print('\nReading: the model did not change between those columns. The')
    print('movement is the measurement, so a bar within ~15pp of the reported')
    print('value cannot be resolved with five sessions.')


if __name__ == '__main__':
    main()
