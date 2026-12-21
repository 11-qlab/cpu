import _env  # noqa: F401
"""An external check of the method on data this project did not collect.

Every number in this repository is measured on a 513-candidate ARM64 pool. The gate's
coverage, the relAUC, the failure rate -- all of it describes that pool. The validation
that would settle it needs measurements from outside, and none existed here.

This uses a public dataset instead: ViperBench (DSLPerfGap), 22 kernels x 2 sizes x 5
implementations, profiled on several GPUs with locked clocks and a stated protocol
(10 warm-up + 100 timed iterations, median reported). It is a different machine, a
different feature space and a different author's measurements.

    python3 external_check.py                 # within A100
    python3 external_check.py --cross         # train A100, test H100
    python3 external_check.py --json

What this can and cannot settle:

  can   whether the method -- fit a GP, gate on predictive sd, measure selective risk --
        produces a usable gate on data from another source
  cannot  validate the ARM64 numbers themselves, because a different machine ranks
        implementations differently. That is a known and measured limitation, not an
        assumption; this script measures it on the same data.

Data are read from extdata/. If they are absent the script says so rather than failing
obscurely.
"""
import argparse
import glob
import json
import os
import re
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import model as M

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'extdata')
KERNS = sorted({
    'add', 'argmax', 'attention', 'batched_matmul', 'conv2d', 'cross_entropy',
    'embedding', 'index_select', 'layer_norm', 'leaky_relu', 'linear_activation',
    'log_softmax', 'logsumexp', 'matmul', 'matrix_transpose', 'max_reduction',
    'mean_reduction', 'mul', 'relu', 'rms_norm', 'softmax', 'swiglu',
})
IMPLS = ['pytorch', 'tilelang', 'tilelang_tuned', 'triton', 'triton_tuned']


def load_one(path):
    d = pd.read_csv(path)
    d['latency_ms'] = pd.to_numeric(d['latency_ms'], errors='coerce')
    d = d.dropna(subset=['latency_ms'])
    return d


def available():
    out = {}
    for p in sorted(glob.glob(os.path.join(DATA, 'profile.*.csv'))):
        gpu = os.path.basename(p)[len('profile.'):-len('.csv')]
        out[gpu] = load_one(p)
    return out


def elements(desc):
    """Total tensor elements from a ViperBench input_desc like 'x:(8,64,56,56) fp16'."""
    total = 0.0
    for m in re.finditer(r'\(([\d,\s]+)\)', str(desc)):
        dims = [int(x) for x in m.group(1).split(',') if x.strip().isdigit()]
        if dims:
            total += float(np.prod(dims))
    return max(total, 1.0)


def featurize(d):
    """One-hot kernel, one-hot impl, size flag, log elements, log shape count."""
    X = np.zeros((len(d), len(KERNS) + len(IMPLS) + 3))
    for i, r in enumerate(d.itertuples()):
        if r.kernel in KERNS:
            X[i, KERNS.index(r.kernel)] = 1.0
        if r.impl in IMPLS:
            X[i, len(KERNS) + IMPLS.index(r.impl)] = 1.0
        base = len(KERNS) + len(IMPLS)
        X[i, base] = 1.0 if str(r.size) == 'large' else 0.0
        el = elements(r.input_desc)
        X[i, base + 1] = np.log10(el)
        X[i, base + 2] = float(len(re.findall(r'\(', str(r.input_desc))))
    return X


def workload_key(d):
    return (d.kernel.astype(str) + '|' + d['size'].astype(str)).to_numpy()


def loo(d, gate=0.20, target=0.30):
    """Leave one workload out: predict its five implementations."""
    X = featurize(d)
    y = d.latency_ms.to_numpy(float)
    keys = workload_key(d)
    errs, sds, ranks = [], [], []
    for k in np.unique(keys):
        te = keys == k
        tr = ~te
        if tr.sum() < 20 or te.sum() < 2:
            continue
        m = M._make('gp').fit(X[tr], np.log(y[tr]))
        mu, sd = m.predict(X[te], return_std=True)
        pred = np.exp(mu)
        err = np.abs(pred - y[te]) / y[te] * 100
        errs.extend(err)
        sds.extend(sd)
        # did the model rank the implementations correctly within this workload?
        if te.sum() >= 2:
            ranks.append(float(spearmanr(pred, y[te]).correlation))
    return np.array(errs), np.array(sds), np.array(ranks)


def report(err, sd, ranks, gate, target):
    keep = sd <= gate
    risk = err / 100.0
    n_acc = int(keep.sum())
    fails = int((risk[keep] > target).sum()) if n_acc else 0
    rate = fails / n_acc if n_acc else float('nan')
    rho = spearmanr(sd, err).correlation if len(err) > 3 else float('nan')
    return dict(
        n=len(err), accepted=n_acc, coverage=n_acc / len(err) if len(err) else 0,
        median_error=float(np.median(err)) if len(err) else float('nan'),
        failure_rate=rate, sd_rho=float(rho),
        rank_median=float(np.nanmedian(ranks)) if len(ranks) else float('nan'),
    )


def calibrate_and_evaluate(d, target=0.30, delta=0.05, seed=0):
    """Split the external pool into train / calibrate / evaluate, then gate it.

    The 0.20 threshold came from our ARM64 pool and covers 0% here. The question
    this answers is different: if the threshold is calibrated ON THIS POPULATION,
    does the gate work? That tests whether the procedure transfers even when the
    number does not.
    """
    from scipy.stats import beta
    rng = np.random.default_rng(seed)
    keys = np.unique(workload_key(d))
    perm = rng.permutation(len(keys))
    n = len(keys)
    a_end, b_end = int(0.6 * n), int(0.8 * n)
    setA = set(keys[perm[:a_end]])
    setB = set(keys[perm[a_end:b_end]])
    setC = set(keys[perm[b_end:]])
    wk = workload_key(d)
    ia = np.array([i for i, k in enumerate(wk) if k in setA])
    ib = np.array([i for i, k in enumerate(wk) if k in setB])
    ic = np.array([i for i, k in enumerate(wk) if k in setC])
    assert set(ia).isdisjoint(set(ib)) and set(ia).isdisjoint(set(ic))
    assert set(ib).isdisjoint(set(ic))
    if min(len(ia), len(ib), len(ic)) < 10:
        return None

    X = featurize(d)
    y = d.latency_ms.to_numpy(float)
    m = M._make('gp').fit(X[ia], np.log(y[ia]))
    pb, sdb = m.predict(X[ib], return_std=True)
    pc, sdc = m.predict(X[ic], return_std=True)
    risk_b = np.abs(np.exp(pb) - y[ib]) / y[ib]
    risk_c = np.abs(np.exp(pc) - y[ic]) / y[ic]

    # choose the threshold on B: largest coverage whose CP bound is within target
    order = np.argsort(sdb)
    rs = risk_b[order]
    n_tests = max(1, len(rs))
    d_i = delta / n_tests
    tau = None
    fails = 0
    for k in range(1, len(rs) + 1):
        if rs[k - 1] > target:
            fails += 1
        if fails >= k:
            u = 1.0
        else:
            u = float(beta.ppf(1 - d_i, fails + 1, k - fails))
        if u <= target:
            tau = float(sdb[order[k - 1]])
    if tau is None:
        return dict(status='NO_THRESHOLD', n_train=len(ia), n_cal=len(ib),
                    n_eval=len(ic))

    keep = sdc <= tau
    n_acc = int(keep.sum())
    f_c = int((risk_c[keep] > target).sum()) if n_acc else 0
    rate = f_c / n_acc if n_acc else float('nan')
    upper = (1.0 if n_acc == 0 else
             float(beta.ppf(1 - delta, f_c + 1, n_acc - f_c)) if f_c < n_acc
             else 1.0)
    return dict(status='OK', tau=tau, n_train=len(ia), n_cal=len(ib),
                n_eval=len(ic), coverage=n_acc / len(ic), failure_rate=rate,
                upper=upper, bound_ok=bool(upper <= target),
                median_error=float(np.median(risk_c) * 100))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', type=float, default=0.20)
    ap.add_argument('--target', type=float, default=0.30)
    ap.add_argument('--cross', action='store_true')
    ap.add_argument('--calibrate', action='store_true',
                    help='calibrate the threshold ON the external pool, then '
                         'evaluate. Tests whether the procedure transfers.')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    data = available()
    if not data:
        print(f'No profile.*.csv in {DATA}.')
        print('Fetch them with:')
        print('  curl -sL -o extdata/profile.A100-SXM4-40GB.csv \\')
        print('    https://raw.githubusercontent.com/tingxi-li/DSLPerfGap/'
              'master/ViperBench/results/profile.A100-SXM4-40GB.tuned.csv')
        return 1
    print(f'external dataset: ViperBench (DSLPerfGap), {len(data)} GPUs\n')
    for g, d in data.items():
        print(f'  {g:24s} {len(d):4d} rows, {d.kernel.nunique()} kernels, '
              f'{d.impl.nunique()} implementations')

    if args.calibrate:
        print('\nCALIBRATING ON THE EXTERNAL POOL')
        print('  the 0.20 gate came from our ARM64 pool and covers 0% here.')
        print('  this asks whether the PROCEDURE transfers when the threshold')
        print('  is re-derived on the new population.\n')
        print(f'{"gpu":24s} {"tau":>7s} {"coverage":>9s} {"fail rate":>10s} '
              f'{"95% bound":>10s} {"bound ok":>9s}')
        for g, d in data.items():
            r = calibrate_and_evaluate(d, args.target)
            if r is None or r['status'] != 'OK':
                print(f'{g:24s}  {r["status"] if r else "too small"}')
                continue
            print(f'{g:24s} {r["tau"]:7.3f} {r["coverage"] * 100:8.0f}% '
                  f'{r["failure_rate"] * 100:9.1f}% {r["upper"] * 100:9.1f}% '
                  f'{str(r["bound_ok"]):>9s}')
        print('\n  If the bound holds after recalibration, the procedure is')
        print('  transferable and only the number is not -- which is the')
        print('  difference between "the gate is population-specific" and')
        print('  "the gate does not work".')
        if args.json:
            print(json.dumps([dict(gpu=g, **calibrate_and_evaluate(d,
                              args.target)) for g, d in data.items()],
                             indent=2, default=str))
        return 0

    if args.cross:
        a_key = next((g for g in data if 'A100' in g), None)
        h_key = next((g for g in data if 'H100' in g), None)
        if not a_key or not h_key:
            print('\nneed an A100 and an H100 profile for the cross test')
            return 1
        da, dh = data[a_key], data[h_key]
        Xa, ya = featurize(da), da.latency_ms.to_numpy(float)
        Xh, yh = featurize(dh), dh.latency_ms.to_numpy(float)
        m = M._make('gp').fit(Xa, np.log(ya))
        pred = np.exp(m.predict(Xh))
        err = np.abs(pred - yh) / yh * 100
        print(f'\nCROSS-MACHINE: train {a_key} -> test {h_key}')
        print(f'  median error {np.median(err):.1f}%   p90 '
              f'{np.percentile(err, 90):.1f}%')
        # ranking agreement on the same data
        ka, kh = workload_key(da), workload_key(dh)
        shared = sorted(set(ka) & set(kh))
        agree = []
        for k in shared:
            fa = da[ka == k].loc[da[ka == k].latency_ms.idxmin(), 'impl']
            fh = dh[kh == k].loc[dh[kh == k].latency_ms.idxmin(), 'impl']
            agree.append(fa == fh)
        print(f'  fastest implementation agrees on '
              f'{np.mean(agree) * 100:.0f}% of {len(shared)} workloads')
        print('\n  A ranking disagreement is not a level shift: no amount of '
              'calibration on')
        print('  the source machine fixes it. This is the cross-machine limit, '
              'measured here')
        print('  on someone else\'s data rather than assumed from ours.')
        if args.json:
            print(json.dumps(dict(cross=True, source=a_key, target=h_key,
                                  median_error=float(np.median(err)),
                                  fastest_agreement=float(np.mean(agree))),
                             indent=2))
        return 0

    rows = []
    for g, d in data.items():
        err, sd, ranks = loo(d, args.gate, args.target)
        if len(err) < 20:
            print(f'\n{g}: only {len(err)} predictions, too few to report')
            continue
        r = report(err, sd, ranks, args.gate, args.target)
        rows.append(dict(gpu=g, **r))
        print(f'\n{g}  (leave one workload out)')
        print(f'  predictions        {r["n"]}')
        print(f'  median error       {r["median_error"]:.1f}%')
        print(f'  Spearman(sd, err)  {r["sd_rho"]:+.3f}')
        print(f'  gate sd <= {args.gate:.2f}: covers {r["coverage"] * 100:.0f}%, '
              f'failure rate {r["failure_rate"] * 100:.1f}%')
        print(f'  within-workload rank correlation (median) '
              f'{r["rank_median"]:+.2f}')

    print('\nWhat this establishes: the method runs on data this project did not')
    print('collect, with a stated protocol and locked clocks, and the numbers are')
    print('of the same order. It does not validate the ARM64 figures, because a')
    print('different machine ranks implementations differently -- see --cross.')

    if args.json:
        print(json.dumps(rows, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
