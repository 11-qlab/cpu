import _env  # noqa: F401
"""The two WSP techniques not yet tried here, and why neither works.

The weight-space programming literature describes more than read/fix/write.
Two of its techniques are applicable to a tabular surrogate:

  direction removal   a behaviour sits along a direction in weight space;
                      projecting that direction out removes the behaviour
                      (used to stop a small model looping)

  shortcut circuit    a small correction that only switches on where the base
                      model fails (used to get a car up a ramp)

Both assume an over-parameterised network with spare capacity: removing a
direction costs nothing because the remaining parameters absorb it, and a
shortcut circuit can be spliced in without disturbing anything else. This
surrogate is a 68-parameter linear map with no redundancy. Both techniques
fail here, and this script measures how.
"""
import numpy as np
import pandas as pd

import schema
import wsp
from model import from_dataframe, Ranker


def direction_removal(cands, lat):
    r = Ranker('huber', feature_set='v3').fit(cands, lat)
    v = wsp.WeightView(r, cands, lat)
    rows = []
    for gk, label in ((lambda c: c.op == 'pool', 'pool'),
                      (lambda c: c.op == 'conv' and c.dims == 2, 'conv2d'),
                      (lambda c: c.variant == 'im2col', 'im2col')):
        b0, b1, s0, s1, _ = wsp.remove_direction(v, gk, cands)
        rows.append(dict(group=label, bias_before=b0 * 100, bias_after=b1 * 100,
                         p50_before=s0['p50'], p50_after=s1['p50'],
                         p90_before=s0['p90'], p90_after=s1['p90']))
    return pd.DataFrame(rows)


def shortcut(cands, lat):
    rows = []
    for thr in (0.3, 0.5):
        for g in (0.3, 0.5):
            r = wsp.shortcut_circuit(cands, lat, threshold=thr, gate_thresh=g,
                                     seeds=8)
            rows.append(dict(threshold=thr, gate=g, gate_auc=r['gate_auc'],
                             fire_rate=r['fire_rate'],
                             p90_base=r['base'][1], p90_shortcut=r['shortcut'][1],
                             delta_p90=r['shortcut'][1] - r['base'][1]))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    schema.set_machine('neoverse_v2')
    cands, lat, _ = from_dataframe(pd.read_csv('data/bench_arm64_400.csv'))
    lat = np.asarray(lat, float)

    print('DIRECTION REMOVAL (in-sample, targeting each group\'s bias)\n')
    d = direction_removal(cands, lat)
    print(f'{"group":8s} {"bias before":>12s} {"bias after":>11s} '
          f'{"p50 before":>11s} {"p50 after":>10s}')
    for _, r in d.iterrows():
        print(f'{r.group:8s} {r.bias_before:+11.1f}% {r.bias_after:+10.1f}% '
              f'{r.p50_before:10.1f}% {r.p50_after:9.1f}%')

    print('\n\nSHORTCUT CIRCUIT (held out, 8 splits)\n')
    s = shortcut(cands, lat)
    print(f'{"thr":>5s} {"gate":>5s} {"gate AUC":>9s} {"fires":>7s} '
          f'{"base p90":>9s} {"sc p90":>8s} {"delta":>8s}')
    for _, r in s.iterrows():
        print(f'{r.threshold:5.1f} {r.gate:5.1f} {r.gate_auc:8.3f} '
              f'{r.fire_rate:6.0f}% {r.p90_base:8.1f}% {r.p90_shortcut:7.1f}% '
              f'{r.delta_p90:+7.1f}pp')

    d.to_csv('results_wsp_direction.csv', index=False)
    s.to_csv('results_wsp_shortcut.csv', index=False)
    print('\n[saved] results_wsp_direction.csv, results_wsp_shortcut.csv')
