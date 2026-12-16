import _env  # noqa: F401
"""GPU kernels: does a fast kernel on one GPU stay fast on another?

The CPU work (§13.8) found that model weights do not transfer across machines
because the *slopes* differ, while a new backend on the same machine needs only
a level correction (§13.12). GPUs let that question be asked directly, with the
same kernels measured on different hardware.

Data: KernelBench-v3 agent runs (Infatoshi/kernelbench-v3-runs, Apache-2.0),
2071 evaluations of generated GPU kernels — 15 frontier models x 60 problems x
{RTX 3090, H100, B200}. Fields used: gpu, problem, model, correct, compiled,
ref_ms (PyTorch baseline) and sol_ms (generated kernel).

Two questions:

  1. Is the *problem's* cost portable across GPUs? (ref_ms)
  2. Is the *solution's* ranking portable across GPUs? (sol_ms, and speedup)

The distinction matters: a cost model that predicts which problems are expensive
is useful on any GPU; one that predicts which kernel wins is not.

    python3 exp_gpu_kernels.py
"""
import numpy as np
import pandas as pd

PATH = 'data/gpu_kernelbench_v3.csv'
PAIRS = [('RTX3090', 'H100'), ('H100', 'B200'), ('RTX3090', 'B200')]


def _spearman(a, b):
    ra = pd.Series(np.asarray(a, float)).rank()
    rb = pd.Series(np.asarray(b, float)).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def load(path=PATH):
    d = pd.read_csv(path)
    d['speedup'] = d.ref_ms / d.sol_ms
    return d


def usable(d):
    """Rows with a measured, correct kernel."""
    return d[d.correct & d.compiled].copy()


def failure_rates(d):
    g = d.groupby('gpu').agg(n=('correct', 'size'),
                             compiled=('compiled', 'mean'),
                             correct=('correct', 'mean'))
    g['compiled'] *= 100
    g['correct'] *= 100
    return g.round(1)


def problem_transfer(d):
    """Is the PyTorch baseline cost per problem portable? One row per problem."""
    out = []
    for a, b in PAIRS:
        A = d[d.gpu == a].drop_duplicates('problem').set_index('problem').ref_ms
        B = d[d.gpu == b].drop_duplicates('problem').set_index('problem').ref_ms
        j = pd.concat([A, B], axis=1, keys=['a', 'b']).dropna()
        out.append(dict(pair=f'{a} -> {b}', n=len(j),
                        spearman=_spearman(j.a, j.b),
                        scale=float(np.median(j.b / j.a))))
    return pd.DataFrame(out)


def solution_transfer(d):
    """Is a solution's latency, and its speedup, portable? Per-problem ranking."""
    u = usable(d)
    out = []
    for a, b in PAIRS:
        A = u[u.gpu == a][['model', 'problem', 'sol_ms', 'speedup']]
        B = u[u.gpu == b][['model', 'problem', 'sol_ms', 'speedup']]
        m = A.merge(B, on=['model', 'problem'], suffixes=('_a', '_b'))
        raw, sup, agree = [], [], []
        for _, g in m.groupby('problem'):
            if len(g) < 4:
                continue
            raw.append(_spearman(g.sol_ms_a, g.sol_ms_b))
            sup.append(_spearman(g.speedup_a, g.speedup_b))
            # does the winner transfer?
            agree.append(float(g.loc[g.sol_ms_a.idxmin(), 'model'] ==
                               g.loc[g.sol_ms_b.idxmin(), 'model']))
        raw = [x for x in raw if not np.isnan(x)]
        sup = [x for x in sup if not np.isnan(x)]
        out.append(dict(pair=f'{a} -> {b}', n=len(raw),
                        raw_ms=float(np.median(raw)) if raw else float('nan'),
                        speedup=float(np.median(sup)) if sup else float('nan'),
                        winner_agrees=float(np.mean(agree)) * 100 if agree else float('nan')))
    return pd.DataFrame(out)


def main():
    d = load()
    print(f'{len(d)} evaluations, {d.model.nunique()} models, '
          f'{d.problem.nunique()} problems, {d.gpu.nunique()} GPUs\n')

    print('Failure rates')
    for gpu, r in failure_rates(d).iterrows():
        print(f'  {gpu:9s} n={int(r.n):4d}  compiled {r.compiled:5.1f}%  '
              f'correct {r.correct:5.1f}%')

    print('\nProblem cost (PyTorch baseline) across GPUs')
    pt = problem_transfer(d)
    for _, r in pt.iterrows():
        print(f'  {r.pair:18s} n={int(r.n):3d}  spearman {r.spearman:+.3f}  '
              f'scale {r.scale:.2f}x')

    print('\nSolution ranking across GPUs (same model+problem on both)')
    st = solution_transfer(d)
    for _, r in st.iterrows():
        print(f'  {r.pair:18s} n={int(r.n):3d}  raw ms {r.raw_ms:+.3f}  '
              f'speedup {r.speedup:+.3f}  winner agrees {r.winner_agrees:4.1f}%')

    print('\nReading: problem cost transfers almost perfectly with a constant scale;')
    print('solution ranking does not. Normalising by the baseline (speedup) does not')
    print('rescue the ranking -- the same conclusion as the CPU cross-machine test.')

    print('\nCaveat: op_type is populated only for successful submissions')
    print(f'  ({d.op_type.isna().sum()} of {len(d)} rows are null, and those are 100%')
    print('  incorrect), so failure rates cannot be broken down by kernel type.')

    pt.to_csv('results_gpu_problem_transfer.csv', index=False)
    st.to_csv('results_gpu_solution_transfer.csv', index=False)
    print('\n[saved] results_gpu_problem_transfer.csv, results_gpu_solution_transfer.csv')


if __name__ == '__main__':
    main()
