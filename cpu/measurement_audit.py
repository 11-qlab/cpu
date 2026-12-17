"""Audit repeated benchmark labels and quantify run-to-run disagreement.

This is intentionally separate from model evaluation: it tests whether the
measurement protocol can reproduce the target it supplies to the model.
"""
import _env  # noqa: F401
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

BARS = {"target": 0.40, "fallback": 1.20}


def symmetric_discrepancy(a, b):
    """Symmetric relative discrepancy, scaled by the smaller positive label."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape:
        raise ValueError("paired latency arrays must have identical shapes")
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    out = np.full(x.shape, np.nan, dtype=float)
    lo, hi = np.minimum(x[valid], y[valid]), np.maximum(x[valid], y[valid])
    out[valid] = hi / lo - 1.0
    return out


def audit_pair(frame_a, frame_b, key="key", latency="latency_s", slow_s=20e-6):
    for name, df in (("A", frame_a), ("B", frame_b)):
        missing = {key, latency} - set(df.columns)
        if missing:
            raise ValueError(f"run {name} missing columns: {sorted(missing)}")
        if df[key].duplicated().any():
            raise ValueError(f"run {name} has duplicate keys")
    a = frame_a[[key, latency]].rename(columns={latency: "latency_a"})
    b = frame_b[[key, latency]].rename(columns={latency: "latency_b"})
    m = a.merge(b, on=key, how="inner", validate="one_to_one")
    if m.empty:
        raise ValueError("runs have no shared candidate keys")
    x = pd.to_numeric(m.latency_a, errors="coerce").to_numpy(float)
    y = pd.to_numeric(m.latency_b, errors="coerce").to_numpy(float)
    d = symmetric_discrepancy(x, y)
    slow = np.isfinite(x) & np.isfinite(y) & (np.minimum(x, y) > slow_s)
    valid = slow & np.isfinite(d)
    if not valid.any():
        raise ValueError("no common valid slow candidates after filtering")
    m["symmetric_discrepancy"] = d
    m["slow"] = slow
    rows = []
    vals = d[valid]
    for q in (50, 90, 95, 99, 100):
        rows.append({"metric": f"p{q}", "discrepancy": float(np.percentile(vals, q))})
    summary = pd.DataFrame(rows)
    bars = []
    for name, threshold in BARS.items():
        count = int(np.sum(vals > threshold))
        bars.append({"bar": name, "threshold": threshold, "n_above": count,
                     "n_slow": int(valid.sum()), "fraction_above": count / int(valid.sum())})
    return m, summary, pd.DataFrame(bars)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", default="data/bench.csv")
    ap.add_argument("--b", default="data/bench_arm64_400.csv")
    ap.add_argument("--key", default="key")
    ap.add_argument("--latency", default="latency_s")
    ap.add_argument("--slow-us", type=float, default=20.0)
    ap.add_argument("--out", default="measurement_audit")
    args = ap.parse_args()
    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    paired, summary, bars = audit_pair(a, b, args.key, args.latency, args.slow_us * 1e-6)
    # --out is a filename stem; with_suffix("_paired.csv") is invalid.
    root = Path(args.out)
    stem = root.with_suffix("") if root.suffix else root
    paired_path = stem.parent / f"{stem.name}_paired.csv"
    summary_path = stem.parent / f"{stem.name}_summary.csv"
    bars_path = stem.parent / f"{stem.name}_bars.csv"
    paired.to_csv(paired_path, index=False)
    summary.to_csv(summary_path, index=False)
    bars.to_csv(bars_path, index=False)
    print(f"shared candidates={len(paired)}; slow paired={int(paired.slow.sum())}")
    for row in summary.itertuples(index=False):
        print(f"{row.metric:>4}: {row.discrepancy*100:7.1f}%")
    print(bars.to_string(index=False))
    print(f"wrote {paired_path}, {summary_path}, {bars_path}")


if __name__ == "__main__":
    main()
