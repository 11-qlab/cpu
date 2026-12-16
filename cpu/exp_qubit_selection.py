import _env  # noqa: F401
"""Qubit and coupler selection: a different kernel-selection problem.

The rest of this repository selects which *kernel implementation* to run. This
selects which *physical device element* to map a circuit onto -- the decision a
transpiler makes before any circuit executes, and one where the cost of a bad
choice is silent (you simply get worse results).

Two questions:

  1. Does the device's published calibration predict which elements actually
     perform well?
  2. Can a model do better than the best single calibration feature?

Data: Kingston-156Q (CC-BY-4.0), per-qubit and per-coupler observables for 240
circuits on IBM Heron r2 `ibm_kingston`. The measured quantity is the gap
between the noisy observable and its exact noiseless value; the predictors are
properties available from the device API before running anything.

    python3 exp_qubit_selection.py
"""
import numpy as np
import pandas as pd

QU = 'data/quantum_qubit_observables.parquet'
ED = 'data/quantum_edge_observables.parquet'


def _spearman(a, b):
    ra = pd.Series(np.asarray(a, float)).rank()
    rb = pd.Series(np.asarray(b, float)).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def load_qubits(path=QU):
    q = pd.read_parquet(path, columns=[
        'qubit_id', 'degree', 'z_ideal', 'z_noisy', 'live_t1_60us',
        'live_p1_zero', 'live_p1_one', 'live_ram30_p1', 'live_cluster_k'])
    q['err'] = (q.z_noisy - q.z_ideal).abs()
    g = q.groupby('qubit_id').agg(
        err=('err', 'mean'), t1=('live_t1_60us', 'mean'),
        p1_zero=('live_p1_zero', 'mean'), p1_one=('live_p1_one', 'mean'),
        ramsey=('live_ram30_p1', 'mean'), witness=('live_cluster_k', 'mean'),
        degree=('degree', 'mean'), n=('err', 'size'))
    return g.reset_index()


def load_couplers(path=ED):
    e = pd.read_parquet(path, columns=[
        'u', 'v', 'zz_ideal', 'zz_noisy', 'cal_cz_err', 'cal_cz_len_ns',
        'live_cluster_w_uv'])
    e['err'] = (e.zz_noisy - e.zz_ideal).abs()
    g = e.groupby(['u', 'v']).agg(
        err=('err', 'mean'), cz_err=('cal_cz_err', 'mean'),
        cz_len=('cal_cz_len_ns', 'mean'), witness=('live_cluster_w_uv', 'mean'),
        n=('err', 'size'))
    return g.reset_index()


def select(g, predictors, ks=(5, 10, 20)):
    """Top-K selection: how good are the K elements we pick?

    `hit` is the overlap with the true best K; `regret` is how much worse the
    picked set's mean error is than the true best K, as a fraction.
    """
    truth = g.err.to_numpy(float)
    order_true = np.argsort(truth)
    rows = []
    for name, pred in predictors.items():
        p = np.asarray(pred, float)
        for K in ks:
            pick = np.argsort(p)[:K]
            best = order_true[:K]
            hit = len(set(pick) & set(best)) / K * 100
            regret = (truth[pick].mean() - truth[best].mean()) / truth[best].mean() * 100
            rows.append(dict(predictor=name, k=K, hit=hit, regret=regret))
    return pd.DataFrame(rows)


def main():
    qu = load_qubits()
    co = load_couplers()
    print(f'Qubits:   {len(qu)} elements, measured error '
          f'{qu.err.min():.3f}-{qu.err.max():.3f}')
    print(f'Couplers: {len(co)} elements, measured error '
          f'{co.err.min():.3f}-{co.err.max():.3f}\n')

    print('Does published calibration predict measured error? (Spearman)')
    print('  qubits')
    for c in ('t1', 'p1_zero', 'p1_one', 'ramsey', 'degree', 'witness'):
        print(f'    {c:10s} {_spearman(qu[c], qu.err):+.3f}')
    print('  couplers')
    for c in ('cz_err', 'cz_len', 'witness'):
        print(f'    {c:10s} {_spearman(co[c], co.err):+.3f}')

    # lower is better everywhere, so negate the ones that correlate negatively
    qpred = {
        'random': np.random.default_rng(0).random(len(qu)),
        'published T1 (high=good)': -qu.t1,
        'readout error p1_zero': qu.p1_zero,
        'degree (high=good)': -qu.degree,
        'live witness': -qu.witness,
    }
    cpred = {
        'random': np.random.default_rng(0).random(len(co)),
        'published CZ error': co.cz_err,
        'published CZ length': co.cz_len,
        'live witness': -co.witness,
    }

    print('\nTop-K qubit selection')
    tq = select(qu, qpred)
    for K in (5, 10, 20):
        sub = tq[tq.k == K].sort_values('regret')
        print(f'  K={K:2d}  ' + '   '.join(
            f'{r.predictor}: hit {r.hit:.0f}% regret {r.regret:.0f}%'
            for _, r in sub.iterrows()))

    print('\nTop-K coupler selection')
    tc = select(co, cpred)
    for K in (5, 10, 20):
        sub = tc[tc.k == K].sort_values('regret')
        print(f'  K={K:2d}  ' + '   '.join(
            f'{r.predictor}: hit {r.hit:.0f}% regret {r.regret:.0f}%'
            for _, r in sub.iterrows()))

    tq.to_csv('results_qubit_selection.csv', index=False)
    tc.to_csv('results_coupler_selection.csv', index=False)
    print('\n[saved] results_qubit_selection.csv, results_coupler_selection.csv')


if __name__ == '__main__':
    main()
