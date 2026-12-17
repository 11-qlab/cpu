"""Determine whether a relative-error acceptance bar is compatible with
paired label uncertainty.

Important: a pairwise discrepancy > e does NOT prove that no prediction can
be within e of both labels. For the project's relative absolute error
|prediction - label| / label <= e, the two admissible prediction intervals
[ L1(1-e), L1(1+e) ] and [ L2(1-e), L2(1+e) ] overlap iff
max(L1,L2)/min(L1,L2) <= (1+e)/(1-e), for 0 <= e < 1.
For e >= 1 the lower bound is zero and the intervals always overlap for
positive labels. This script reports both the conservative discrepancy
comparison and the exact interval-compatibility test.
"""
import _env  # noqa: F401
import argparse
import numpy as np
import pandas as pd
from measurement_audit import audit_pair

DEFAULT_BARS = {"target_40pct": 0.40, "fallback_120pct": 1.20}


def intervals_overlap(a, b, relative_error):
    """Whether any positive prediction meets relative error <= e for both.

    The project metric uses label-relative error, not symmetric error.
    A zero prediction is not considered a valid latency prediction.
    """
    if relative_error < 0:
        raise ValueError("relative_error must be non-negative")
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape:
        raise ValueError("arrays must have equal shape")
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    result = np.zeros(x.shape, dtype=bool)
    if relative_error >= 1:
        result[valid] = True
        return result
    lo1, hi1 = x[valid] * (1 - relative_error), x[valid] * (1 + relative_error)
    lo2, hi2 = y[valid] * (1 - relative_error), y[valid] * (1 + relative_error)
    result[valid] = np.maximum(lo1, lo2) <= np.minimum(hi1, hi2)
    return result


def analyze(frame, key="key", a_col="latency_a", b_col="latency_b", slow_s=20e-6, bars=None):
    bars = bars or DEFAULT_BARS
    a = pd.to_numeric(frame[a_col], errors="coerce").to_numpy(float)
    b = pd.to_numeric(frame[b_col], errors="coerce").to_numpy(float)
    valid = np.isfinite(a) & np.isfinite(b) & (a > slow_s) & (b > slow_s)
    if not valid.any():
        raise ValueError("no valid slow paired labels")
    rows = []
    ratio = np.maximum(a[valid], b[valid]) / np.minimum(a[valid], b[valid])
    disc = ratio - 1.0
    for name, e in bars.items():
        overlap = intervals_overlap(a, b, e)[valid]
        rows.append({"bar": name, "relative_error_bar": e,
                     "n_candidates": int(valid.sum()),
                     "n_intervals_disjoint": int((~overlap).sum()),
                     "fraction_disjoint": float(np.mean(~overlap)),
                     "n_pair_discrepancy_gt_bar": int(np.sum(disc > e)),
                     "interpretation": "some paired labels have no common admissible prediction" if (~overlap).any()
                     else "all paired label intervals overlap; this does not prove model attainability"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", default="data/bench.csv")
    ap.add_argument("--b", default="data/bench_arm64_400.csv")
    ap.add_argument("--key", default="key")
    ap.add_argument("--latency", default="latency_s")
    ap.add_argument("--slow-us", type=float, default=20.0)
    ap.add_argument("--out", default="acceptance_floor.csv")
    args = ap.parse_args()
    pa, _, _ = audit_pair(pd.read_csv(args.a), pd.read_csv(args.b), args.key,
                          args.latency, args.slow_us * 1e-6)
    result = analyze(pa, slow_s=args.slow_us * 1e-6)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
