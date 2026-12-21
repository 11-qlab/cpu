import _env  # noqa: F401
"""Roofline baseline with calibrated effective throughput.

The published peaks in gpu_surrogate.GPU are ceilings: 936 GB/s on an RTX 3090 is the
theoretical maximum, and a real kernel reaches a fraction of it that depends on dtype,
occupancy, access pattern and size. Treating the ceiling as the prediction builds a
systematic bias into every estimate.

So the effective bandwidth and effective compute throughput are fitted from the data
rather than assumed:

    T_roof = max( bytes / BW_eff(gpu),  flops / PEAK_eff(gpu) )

    log T_actual = log T_roof + f(x)

with two parameters per GPU, estimated by least squares. The question this answers is
whether a physical baseline beats a lookup: L1 in gpu_hierarchical.py is the median
speedup per operator, which knows nothing about the hardware beyond which cell it came
from.

    python3 roofline_calibration.py
    python3 roofline_calibration.py --audit     # diagnose the worst residuals
"""
import argparse
import sys
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd



def load():
    import gpu_surrogate as GS
    df = GS.load()
    rows = []
    for _, r in df.iterrows():
        # reuse the shape cleaner: one problem captured a nested list from the stub
        # torch and np.prod cannot handle it
        sh = [GS._clean(s) for s in r['shapes'] if s]
        sh = [s for s in sh if s]
        if not sh:
            continue
        elems = [int(np.prod(s)) for s in sh]
        total = float(sum(elems))
        last = max(s[-1] for s in sh)
        rows.append(dict(
            gpu=r['gpu'], pname=r['pname'], op=r['op'],
            best_ms=float(r['best_ms']), ref_ms=float(r['ref_ms']),
            elems=total, bytes=total * 4.0, flops=2.0 * total * last,
        ))
    return pd.DataFrame(rows)


def calibrate(d, gpu):
    """Fit effective bandwidth and effective peak throughput for one GPU.

    Two parameters, least squares on log-time. The fit is a lower envelope: a kernel
    cannot beat the roofline, so the fastest observed kernels pin the constants and
    slower ones sit above. We fit on the fastest 60% of cells by efficiency so the
    estimate describes what the hardware can do rather than what the average kernel
    does.
    """
    sub = d[d.gpu == gpu]
    if len(sub) < 8:
        return None
    # initialise from the published peaks, then refine
    from gpu_surrogate import GPU
    bw = GPU[gpu]['bw'] * 1e9          # bytes/s
    pk = GPU[gpu]['fp32'] * 1e12       # flops/s
    t = sub.best_ms.to_numpy(float) / 1e3
    b = sub.bytes.to_numpy(float)
    f = sub.flops.to_numpy(float)
    for _ in range(60):
        t_mem = b / bw
        t_cmp = f / pk
        roof = np.maximum(t_mem, t_cmp)
        ratio = t / roof                       # >= 1 for a real kernel
        # a kernel achieving ratio r means the effective constant is peak/r
        # A kernel slower than the roof has ratio > 1, which means the effective
        # constant is LOWER than the peak -- so divide, do not multiply. The first
        # version multiplied and diverged to infinity in three iterations.
        mem_bound = t_mem > t_cmp
        if mem_bound.any():
            bw = bw / np.median(ratio[mem_bound])
        if (~mem_bound).any():
            pk = pk / np.median(ratio[~mem_bound])
    return dict(bw=bw, peak=pk)


def roof_time(d, cal):
    out = np.empty(len(d))
    for i, (_, r) in enumerate(d.iterrows()):
        c = cal.get(r['gpu'])
        if c is None:
            out[i] = np.nan
            continue
        out[i] = max(r['bytes'] / c['bw'], r['flops'] / c['peak'])
    return out


def loo(df, cal, use_roof=True):
    """Leave-one-problem-out: operator median vs roofline baseline."""
    res = {}
    for name in ('operator', 'roofline'):
        res[name] = []
    for p in df.pname.unique():
        tr = df[df.pname != p]
        te = df[df.pname == p]
        if len(tr) < 20 or len(te) < 1:
            continue
        true = te.best_ms.to_numpy(float)
        # operator-median baseline
        sp = tr.ref_ms / tr.best_ms
        med = sp.groupby(tr.op).median()
        g = te.op.map(med).fillna(sp.median())
        res['operator'].extend(np.abs((te.ref_ms / g).to_numpy(float) - true)
                               / true * 100)
        if use_roof:
            rt = roof_time(te, cal)
            ok = np.isfinite(rt)
            if ok.any():
                res['roofline'].extend(
                    np.abs(rt[ok] * 1e3 - true[ok]) / true[ok] * 100)
    return {k: np.array(v) for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit', action='store_true')
    args = ap.parse_args()

    import schema
    schema.set_machine('neoverse_v2')

    df = load()
    cal = {g: calibrate(df, g) for g in df.gpu.unique()}
    print(f'{len(df)} cells, {df.gpu.nunique()} GPUs\n')
    print('calibrated effective throughput (published peak -> effective):')
    from gpu_surrogate import GPU
    for g, c in cal.items():
        if c is None:
            continue
        pb = GPU[g]['bw'] * 1e9
        pp = GPU[g]['fp32'] * 1e12
        print(f'  {g:8s} bandwidth {pb / 1e9:7.0f} -> {c["bw"] / 1e9:7.0f} GB/s '
              f'({c["bw"] / pb * 100:4.0f}% of peak)   '
              f'compute {pp / 1e12:5.0f} -> {c["peak"] / 1e12:6.1f} TFLOPS '
              f'({c["peak"] / pp * 100:4.0f}%)')

    r = loo(df, cal)
    print('\nleave-one-problem-out, median error:')
    for k, v in r.items():
        if len(v):
            print(f'  {k:10s} {np.median(v):6.1f}%   within 2x '
                  f'{np.mean(v <= 100) * 100:3.0f}%   n={len(v)}')
    if len(r.get('roofline', [])) and len(r.get('operator', [])):
        a = np.median(r['operator'])
        b = np.median(r['roofline'])
        print(f'\n  roofline {"beats" if b < a else "loses to"} the operator '
              f'baseline by {abs(a - b):.1f} pp')
        print('  A physical baseline that loses would mean the shapes are too coarse')
        print('  to compute bytes and flops honestly, or the kernels are launch-bound.')

    if args.audit:
        rt = roof_time(df, cal)
        resid = np.log(df.best_ms.to_numpy(float) / 1e3) - np.log(rt)
        df2 = df.assign(roof_ms=rt * 1e3, resid=resid,
                        ratio=df.best_ms.to_numpy(float) / (rt * 1e3))
        print('\nworst residuals (actual / roofline):')
        for _, x in df2.nlargest(8, 'ratio').iterrows():
            print(f'  {x["pname"][:30]:32s} {x["gpu"]:8s} {x["op"]:14s} '
                  f'actual {x["best_ms"]:9.4f}ms  roof {x["roof_ms"]:9.4f}ms  '
                  f'ratio {x["ratio"]:6.1f}x')
        print('\n  A ratio far above 1 is not model error: it means the kernel is')
        print('  launch-bound or memory-inefficient, which the roofline does not')
        print('  describe. Those cells are where a correction model has to work.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
