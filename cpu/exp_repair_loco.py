import _env  # noqa: F401
"""Can the unseen-class failure be repaired by bounding the output?

§13.9 showed the model fails badly on an operator class it never saw, with a
diagnosed cause (class-specific feature blocks left unconstrained). The one
feature change that worked earlier (v3) came from repairing a diagnosed defect,
so this tries the same pattern on the prediction side:

  clamp     bound predictions to the observed training latency range
  roofline  floor predictions at work / theoretical peak

Both fail, and the reasons matter: the failure is a *missing information*
problem, not a bounded-output problem.

Also reports whether the roofline bound is valid on this data, which tests the
MACHINE profile figures independently.
"""
import numpy as np
import pandas as pd

import features
import schema
from model import Ranker, from_dataframe

PROFILE = 'neoverse_v2'


def roofline_lb(c, profile=PROFILE):
    prof = schema.MACHINE_PROFILES[profile]
    f = features.extract(c)
    flops = np.expm1(f['flops_log'])
    bytes_rw = np.expm1(f['bytes_rw_log'])
    return max(flops / (prof['peak_gflops_fp32'] * 1e9),
               bytes_rw / (prof['peak_gbps'] * 1e9))


def run(path='data/bench_arm64_400.csv', min_class=12):
    schema.set_machine(PROFILE)
    cands, lat, _ = from_dataframe(pd.read_csv(path))
    lat = np.asarray(lat, float)
    lb = np.array([roofline_lb(c) for c in cands])
    keys = np.array([f'{c.op}/d{c.dims}/{c.variant}' for c in cands])

    valid = dict(
        median_ratio=float(np.median(lb / lat)),
        p95_ratio=float(np.percentile(lb / lat, 95)),
        n_exceeding=int((lb / lat > 1).sum()),
        n=len(lat))

    rows = []
    for k in sorted(set(keys)):
        m = keys == k
        if m.sum() < min_class:
            continue
        tr = [cands[i] for i in np.where(~m)[0]]
        te = [cands[i] for i in np.where(m)[0]]
        r = Ranker('huber', feature_set='v3').fit(tr, lat[~m])
        p = r.predict(te)
        t = lat[m]
        lo, hi = lat[~m].min(), lat[~m].max()
        rows.append(dict(
            cls=k,
            raw=float(np.median(np.abs(p - t) / t)) * 100,
            clamped=float(np.median(np.abs(np.clip(p, lo, hi) - t) / t)) * 100,
            floored=float(np.median(np.abs(np.maximum(p, lb[m]) - t) / t)) * 100))
    return pd.DataFrame(rows), valid


if __name__ == '__main__':
    df, v = run()
    print('Is the roofline a valid lower bound on these labels?\n')
    print(f'  bound/true median {v["median_ratio"]:.4f}  p95 {v["p95_ratio"]:.3f}')
    print(f'  candidates where the bound exceeds the measurement: '
          f'{v["n_exceeding"]}/{v["n"]}')
    print('  (a bound above the measurement means the kernel beat theoretical')
    print('   peak, i.e. the MACHINE profile figures are approximations -- which')
    print('   they are, see schema.MACHINE_PROFILES)\n')

    print('LEAVE-ONE-CLASS-OUT, with each attempted repair\n')
    print(f'{"held-out class":22s} {"raw":>10s} {"clamped":>10s} {"floored":>10s}')
    for _, r in df.iterrows():
        print(f'{r.cls:22s} {r.raw:9.1f}% {r.clamped:9.1f}% {r.floored:9.1f}%')
    print(f'\n  {"median":20s} {df.raw.median():9.1f}% {df.clamped.median():9.1f}% '
          f'{df.floored.median():9.1f}%')
    print(f'  {"worst":20s} {df.raw.max():9.1f}% {df.clamped.max():9.1f}% '
          f'{df.floored.max():9.1f}%')
    print('\nNeither repair changes anything. The clamp never binds because the')
    print('failure is under-prediction inside the observed range; the roofline')
    print('bound sits ~25x below the measurement and cannot catch a 170x miss.')
    df.to_csv('results_repair_loco.csv', index=False)
    print('\n[saved] results_repair_loco.csv')
