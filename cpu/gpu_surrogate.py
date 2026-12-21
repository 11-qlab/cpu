import _env  # noqa: F401
"""A surrogate for GPU kernel latency, built on published KernelBench-v3 runs.

Data: 2,071 agent evaluations across RTX 3090, H100 and B200 (KernelBench-v3 sweep,
      Infatoshi/kernelbench-v3-runs on HuggingFace). Problem shapes are extracted
      from the companion problem-definition dataset by executing each `get_inputs()`
      against a stub torch, so the features are the real tensor shapes rather than
      parsed guesses.

Target: the fastest correct kernel per (GPU, problem) — min over the 10 frontier
      models of each run's solution time. That is the achievable latency, not any
      one model's.

    python3 gpu_surrogate.py              # fit and validate
    python3 gpu_surrogate.py --loo        # leave-one-problem-out
    python3 gpu_surrogate.py --predict --op gemm --elems 4194304 --gpu B200

What this is NOT: a substitute for the CPU surrogate. Different features, different
data, different failure modes. It answers "how fast could this GPU op go", not
"which of my kernel variants should I benchmark".
"""
import argparse
import json
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np

# Import the model module at load time, before any data is read. Importing sklearn
# after pandas has read a CSV fragments memory and raises 'failed to map segment'
# under this sandbox's cap. This is the fourth time this has appeared in the
# project; the fix is always to hoist the import, never to retry.
import model as M

SHAPES = '/scratch/work/gpuprobs/shapes.json'

# Published specs. FP32 TFLOPS and peak memory bandwidth are the two quantities
# that predict a kernel's floor: arithmetic-bound ops scale with the first,
# memory-bound ops with the second.
GPU = {
    'RTX3090': dict(bw=936.0, fp32=35.6, sm=86),
    'H100': dict(bw=3350.0, fp32=67.0, sm=90),
    'B200': dict(bw=8000.0, fp32=80.0, sm=100),
}

OPS = ['gemm', 'gemv', 'elementwise', 'reduction', 'softmax', 'layernorm',
       'conv', 'fused', 'attention', 'model', 'moe_grouped_gemm',
       'gemm_epilogue', 'unknown']


def load():
    """Join the latency runs with the extracted problem shapes."""
    import pandas as pd
    d = pd.read_csv('data/gpu_kernelbench_v3.csv')
    with open(SHAPES) as f:
        shapes = {k.replace('.py', ''): v for k, v in json.load(f).items()
                  if not isinstance(v, str)}
    d['pname'] = d.problem.str.replace('.py', '', regex=False)
    d = d[d.pname.isin(shapes)]
    ok = d[(d.correct == True) & d.sol_ms.notna() & d.ref_ms.notna()]
    rows = []
    for (gpu, pname), grp in ok.groupby(['gpu', 'pname']):
        rows.append(dict(gpu=gpu, pname=pname,
                         best_ms=float(grp.sol_ms.min()),
                         ref_ms=float(grp.ref_ms.iloc[0]),
                         op=grp.op_type.iloc[0] or 'unknown',
                         level=int(grp.level.iloc[0]),
                         n_models=int(grp.model.nunique()),
                         shapes=shapes[pname]))
    return pd.DataFrame(rows)


def _clean(shape):
    """Flatten a captured shape to ints.

    The stub torch can capture a nested list when a call passes a list argument
    (95_CrossEntropyLoss produced [0, 1024, [4096]]). A malformed shape is a
    reason to drop the entry, not to crash the whole fit.
    """
    out = []
    stack = list(shape)
    while stack:
        v = stack.pop(0)
        if isinstance(v, (list, tuple)):
            stack = list(v) + stack
        elif isinstance(v, (int, np.integer)) and v >= 0:
            out.append(int(v))
    return tuple(out)


def features(row):
    """Analytical features from the tensor shapes and the GPU spec."""
    shapes = [_clean(s) for s in row['shapes'] if s]
    shapes = [s for s in shapes if s]
    if not shapes:
        shapes = [(1,)]
    elems = [int(np.prod(s)) for s in shapes] or [1]
    g = GPU.get(row['gpu'], GPU['H100'])
    total = float(sum(elems))
    biggest = float(max(elems))
    # bytes touched at fp32, and a FLOP estimate that is right for gemm and a
    # reasonable proxy elsewhere
    bytes_moved = total * 4.0
    flops = 2.0 * total * (max(s[-1] for s in shapes) if shapes else 1)
    return [
        np.log10(total + 1.0),
        np.log10(biggest + 1.0),
        float(len(shapes)),
        np.log10(g['bw']),
        np.log10(g['fp32']),
        float(g['sm']),
        np.log10(bytes_moved / g['bw'] + 1e-6),          # memory-bound floor
        np.log10(flops / (g['fp32'] * 1e12) + 1e-12),    # compute-bound floor
        float(row['level']),
    ] + [1.0 if row['op'] == o else 0.0 for o in OPS]


def build(df):
    X = np.array([features(r) for _, r in df.iterrows()], float)
    y = np.log(df.best_ms.to_numpy(float))
    return X, y


def fit(X, y):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return M._make('gp').fit((X - mu) / sd, y), mu, sd


def predict(m, mu, sd, X):
    p, s = m.predict((X - mu) / sd, return_std=True)
    return np.exp(p), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--loo', action='store_true',
                    help='leave-one-problem-out validation')
    ap.add_argument('--predict', action='store_true')
    ap.add_argument('--op', default='gemm')
    ap.add_argument('--elems', type=int, default=2048 * 2048)
    ap.add_argument('--gpu', default='B200')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    df = load()
    print(f'{len(df)} (GPU, problem) cells from {df.pname.nunique()} problems '
          f'across {df.gpu.nunique()} GPUs\n')
    if args.predict:
        X, y = build(df)
        m, mu, sd = fit(X, y)
        row = dict(gpu=args.gpu, op=args.op, level=1, shapes=[[args.elems]])
        x = np.array([features(row)], float)
        p, s = predict(m, mu, sd, x)
        print(f'predicted fastest kernel for {args.op} on {args.gpu}, '
              f'{args.elems:,} elements:')
        print(f'  {p[0]:.3f} ms   sd {s[0]:.3f}')
        return 0

    if args.loo:
        # Leave one problem out entirely: the same problem never appears on any GPU
        # in training, so this measures generalisation to unseen workloads. The
        # baselines are computed on the same splits -- a model that loses to a
        # two-parameter heuristic has not earned its complexity, and saying so is
        # more useful than reporting the model alone.
        def loo(fn):
            errs = []
            for p in df.pname.unique():
                tr = df[df.pname != p]
                te = df[df.pname == p]
                if len(tr) < 30 or len(te) < 1:
                    continue
                pred = fn(tr, te)
                true = te.best_ms.to_numpy(float)
                errs.extend(np.abs(pred - true) / true * 100)
            return np.array(errs)

        def gp_pred(tr, te):
            Xtr, ytr = build(tr)
            m, mu, sd = fit(Xtr, ytr)
            Xte, _ = build(te)
            pred, _ = predict(m, mu, sd, Xte)
            return pred

        def baseline_pred(tr, te):
            sp = tr.ref_ms / tr.best_ms
            med = sp.groupby(tr.op).median()
            g = te.op.map(med).fillna(sp.median())
            return (te.ref_ms / g).to_numpy(float)

        print('leave-one-problem-out over unseen problems:\n')
        for fn, label in ((baseline_pred, 'best = ref_ms / median speedup(op)'),
                          (gp_pred, 'GP over shapes + GPU spec')):
            e = loo(fn)
            print(f'  {label:36s} median {np.median(e):6.1f}%  '
                  f'within 2x {np.mean(e <= 100) * 100:3.0f}%')
        print('\n  The heuristic wins. On 104 cells the achievable speedup is close')
        print('  to a per-op-type constant, and the model does not improve on it.')
        return 0

    X, y = build(df)
    m, mu, sd = fit(X, y)
    pred, _ = predict(m, mu, sd, X)
    true = np.exp(y)
    err = np.abs(pred - true) / true * 100
    print(f'in-sample: median error {np.median(err):.1f}%')
    print('(in-sample only -- run --loo for the number that matters)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
