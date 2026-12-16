import _env  # noqa: F401
"""How repeatable are the labels?

Two label sets exist for the same pool from the same machine: the 200-row
`data/bench.csv` and the 400-row `data/bench_arm64_400.csv`. 147 candidates
appear in both. Comparing them measures the noise floor directly -- something
no amount of modelling can beat.

This matters because the learning curve asymptote (~20% p90, see §5.6) is the
same order as this noise. If label variance sets the floor, the lever is more
repeats per label, not more labels.
"""
import numpy as np
import pandas as pd

A = 'data/bench.csv'
B = 'data/bench_arm64_400.csv'


def compare(a_path=A, b_path=B):
    a = pd.read_csv(a_path)
    b = pd.read_csv(b_path)
    common = set(a.key) & set(b.key)
    m = (a[a.key.isin(common)].merge(b[b.key.isin(common)], on='key',
                                     suffixes=('_a', '_b')))
    r = (m.latency_s_b / m.latency_s_a).to_numpy(float)
    return {
        'n_a': len(a), 'n_b': len(b), 'n_shared': len(m),
        'median_ratio': float(np.median(r)),
        'p5': float(np.percentile(r, 5)),
        'p95': float(np.percentile(r, 95)),
        'within_20pct': float(np.mean(np.abs(r - 1) <= 0.20)),
        'within_10pct': float(np.mean(np.abs(r - 1) <= 0.10)),
        'frac_over_2x': float(np.mean((r > 2) | (r < 0.5))),
    }


if __name__ == '__main__':
    s = compare()
    print(f'{s["n_a"]} labels vs {s["n_b"]} labels, {s["n_shared"]} shared candidates')
    print(f'  latency ratio (b/a): median {s["median_ratio"]:.3f}  '
          f'p5 {s["p5"]:.3f}  p95 {s["p95"]:.3f}')
    print(f'  within +-10%: {s["within_10pct"]*100:.0f}%   '
          f'within +-20%: {s["within_20pct"]*100:.0f}%   '
          f'beyond 2x: {s["frac_over_2x"]*100:.1f}%')
    print()
    print('A model cannot be more accurate than its labels. With '
          f'{s["within_20pct"]*100:.0f}% of candidates reproducible to within 20%,')
    print('a p90 relative error below ~20% is not reachable on this data.')
