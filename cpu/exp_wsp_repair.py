import _env  # noqa: F401
"""Can weight-space repair fix MRE_slow? Bounded answer.

WSP's repair claim is that you can edit weights directly to change behaviour.
The acceptance bar (max relative error over slow candidates) is set by the single
worst kernel, so the question is whether an edit can move it.

Two edits are tested:

  per-op weight edit   shift each op one-hot weight by the median training
                       residual for that op. No retraining, no new features --
                       the WSP move.
  oracle shift         shift each op by the median HOLDOUT residual. This cheats,
                       and that is the point: it bounds the best any level edit
                       could ever achieve. If the oracle cannot reach the bar,
                       no honest edit can.

    python3 exp_wsp_repair.py
"""
import numpy as np
import pandas as pd

import features
import schema


def _setup(path='data/bench_arm64_400.csv'):
    schema.set_machine('neoverse_v2')
    from model import from_dataframe
    cands, lat, syn = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    names = list(features.V2_NAMES)
    X = np.array([[features.get(c, k) for k in names] for c in cands], float)
    return cands, lat, X, names, np.array([c.op for c in cands])


def _fit(Xtr, ytr):
    from sklearn.linear_model import HuberRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), HuberRegressor(max_iter=5000)).fit(Xtr, ytr)


def run(seed, mode, path='data/bench_arm64_400.csv'):
    cands, lat, X, names, ops = _setup(path)
    i = np.random.default_rng(seed).permutation(len(cands))
    k = int(round(len(cands) * 0.30))
    te, tr = i[:k], i[k:]
    m = _fit(X[tr], np.log(lat[tr]))
    lp = np.log(np.exp(m.predict(X[te])))
    t = lat[te]

    if mode == 'per_op_train':
        w = m[-1].coef_.copy()
        b = m[-1].intercept_
        sc = m[0]
        for op in set(ops):
            idx = names.index('op_' + op) if ('op_' + op) in names else None
            if idx is None:
                continue
            msk = ops[tr] == op
            if msk.sum() < 3:
                continue
            w[idx] += float(np.median(np.log(lat[tr][msk]) - m.predict(X[tr][msk])))
        lp = sc.transform(X[te]) @ w + b
    elif mode == 'oracle':
        for op in set(ops[te]):
            msk = np.array([cands[j].op == op for j in te])
            if msk.sum() >= 2:
                lp[msk] += float(np.median(np.log(t[msk]) - lp[msk]))

    r = np.abs(np.exp(lp) - t) / t
    slow = t > 20e-6
    return (float(r[slow].max()) * 100 if slow.any() else np.nan,
            float(np.median(r)) * 100)


def main():
    print(f'{"edit":18s} {"MRE_slow med":>13s} {"min":>7s} {"<40%":>7s} {"median err":>11s}')
    for mode in ('baseline', 'per_op_train', 'oracle'):
        v = [run(s, mode) for s in range(15)]
        mre = np.array([x[0] for x in v])
        med = np.array([x[1] for x in v])
        print(f'{mode:18s} {np.median(mre):13.1f} {mre.min():7.1f} '
              f'{int((mre < 40).sum()):3d}/15 {np.median(med):10.1f}%')
    print('\nThe oracle row is the ceiling for any level edit. If it does not')
    print('reach 40%, the bar is not reachable by editing weights.')


if __name__ == '__main__':
    main()
