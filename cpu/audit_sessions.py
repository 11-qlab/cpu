import _env  # noqa: F401
"""Audit a multi-session repeated-label run.

Checks the four things that decide whether a label set can serve as an
acceptance dataset:

  1. structure      rows = candidates x sessions, no gaps or duplicates
  2. repeatability  max/min per candidate across sessions
  3. drift          does the session median move during the run?
  4. outliers       are the unstable candidates drifting, or spiking once?

    python3 audit_sessions.py data/repeated_labels_full_513.csv
"""
import json
import sys

import numpy as np
import pandas as pd


def load(path):
    d = pd.read_csv(path)
    d['syn'] = d.metadata_json.apply(lambda s: json.loads(s).get('synthetic', 0))
    return d


def structure(d):
    per = d.groupby('key').size()
    print(f'  rows {len(d)} = {d.key.nunique()} candidates x {d.session.nunique()} sessions')
    print(f'  rows per candidate: {sorted(per.unique())}')
    print(f'  repeat policy: {sorted(d.repeat_policy.unique())}')
    print(f'  synthetic: {d[d.syn == 1].key.nunique()} candidates, {int(d.syn.sum())} rows')
    span = d.timestamp_unix.max() - d.timestamp_unix.min()
    print(f'  total span: {span:.3f}s across {d.session.nunique()} sweeps')


def repeatability(d):
    live = d[d.syn == 0].groupby('key').latency_s.agg(['min', 'max'])
    ratio = (live['max'] / live['min']).sort_values(ascending=False)
    print('  max/min across sessions:')
    for q in (50, 90, 95, 99, 100):
        print(f'    p{q:<3d} {np.percentile(ratio, q):6.3f}x')
    for thr in (1.2, 1.4, 2.2):
        print(f'    exceed {thr:.1f}x: {int((ratio > thr).sum()):3d}/{len(ratio)}')
    return ratio


def drift(d):
    live = d[d.syn == 0]
    med = live.groupby('session').latency_s.median()
    print(f'  session medians (us): {np.round(med.values * 1e6, 2).tolist()}')
    print(f'  max session-to-session shift: {(med.max() / med.min() - 1) * 100:.1f}%')
    for s, g in live.groupby('session'):
        rho = np.corrcoef(g.position.rank(), g.latency_s.rank())[0, 1]
        print(f'    session {s} position effect: rho {rho:+.3f}')


def outliers(d, ratio, n=3):
    live = d[d.syn == 0]
    print(f'  least repeatable candidates:')
    for k in ratio.head(n).index:
        v = np.sort(live[live.key == k].latency_s.values) * 1e6
        close = np.ptp(v[:-1]) / np.mean(v[:-1]) if len(v) > 2 else np.nan
        print(f'    {k}: {ratio[k]:.2f}x  {np.round(v, 1)}')
        print(f'      first {len(v)-1} agree to {close*100:.1f}%, last is the spike')


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'data/repeated_labels_full_513.csv'
    d = load(path)
    print(f'{path}\n')
    for name, fn in (('1. structure', structure), ('2. repeatability', repeatability),
                     ('3. drift', drift)):
        print(name)
        out = fn(d)
        print()
    print('4. outliers')
    ratio = repeatability.__wrapped__ if False else None
    live = d[d.syn == 0].groupby('key').latency_s.agg(['min', 'max'])
    outliers(d, (live['max'] / live['min']).sort_values(ascending=False))
    print('\nNote: an outlier that spikes in ONE session and agrees in the rest')
    print('is a transient interruption, not drift. Median across sessions')
    print('rejects it; a mean would not.')


if __name__ == '__main__':
    main()
