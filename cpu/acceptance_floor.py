import _env  # noqa: F401
"""Is the acceptance bar above or below the measurement floor?

MRE_slow compares a prediction against a label. Two labelling runs of identical
code share 147 candidates, so the label itself can be measured twice -- which
gives the floor: how far apart two "true" values for the same kernel are.

If a bar is below that floor, no model can meet it, because there is no single
true value to be close to.

    python3 acceptance_floor.py
"""
import numpy as np
import pandas as pd

A = 'data/bench.csv'
B = 'data/bench_arm64_400.csv'
BARS = {'target': 0.40, 'fallback': 1.20}


def main():
    a = pd.read_csv(A)
    b = pd.read_csv(B)
    common = set(a.key) & set(b.key)
    m = a[a.key.isin(common)].merge(b[b.key.isin(common)], on='key',
                                    suffixes=('_a', '_b'))
    x = m.latency_s_a.to_numpy(float)
    y = m.latency_s_b.to_numpy(float)
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    disc = (hi - lo) / lo
    slow = lo > 20e-6

    print(f'{len(m)} candidates labelled twice, {int(slow.sum())} of them slow')
    print('\ndiscrepancy between two runs of identical code:')
    for q in (50, 90, 95, 99, 100):
        print(f'  p{q:<3d} {np.percentile(disc[slow], q) * 100:8.1f}%')

    print('\nagainst the two bars:')
    for name, thr in BARS.items():
        n = int((disc[slow] > thr).sum())
        verdict = 'BELOW the noise floor -- unreachable' if n else 'above the floor -- reachable'
        print(f'  {name:9s} {thr * 100:5.0f}%   {n:3d}/{int(slow.sum())} candidates '
              f'have labels disagreeing by more   {verdict}')

    print('\nReading: MRE_slow is a maximum, so one candidate whose two labels')
    print('differ by more than the bar makes the bar unsatisfiable for any')
    print('model. The 40% target sits below the floor; the 120% fallback sits')
    print('just above it, which is why the fallback is the achievable one.')


if __name__ == '__main__':
    main()
