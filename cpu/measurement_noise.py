"""Robust summaries and repeatability estimates for repeated latency labels.

Input CSV format: one row per candidate/session, with columns `key`,
`latency_s` and optional `session`, `repeat`, `machine`, `profile`.
"""
import _env  # noqa: F401

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def _positive(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if not x.size:
        raise ValueError("latencies must contain at least one finite positive value")
    return x


def summarize(values):
    x = _positive(values)
    q = np.percentile(x, [10, 25, 50, 75, 90, 95, 99])
    return {
        "n": int(x.size), "min_s": float(x.min()), "p10_s": float(q[0]),
        "p25_s": float(q[1]), "median_s": float(q[2]), "p75_s": float(q[3]),
        "p90_s": float(q[4]), "p95_s": float(q[5]), "p99_s": float(q[6]),
        "max_s": float(x.max()),
        "iqr_over_median": float((q[3] - q[1]) / q[2]),
        "max_over_min": float(x.max() / x.min()),
        "mad_over_median": float(np.median(np.abs(x - np.median(x))) / np.median(x)),
    }


def paired_session_noise(frame, key="key", latency="latency_s", session="session"):
    """Per-candidate spread across session labels; returns one row per key."""
    required = {key, latency, session}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    f = frame[[key, latency, session]].copy()
    f[latency] = pd.to_numeric(f[latency], errors="coerce")
    f = f[np.isfinite(f[latency]) & (f[latency] > 0)]
    rows = []
    for candidate, g in f.groupby(key, sort=False):
        vals = g[latency].to_numpy(float)
        if len(vals) < 2:
            continue
        med = float(np.median(vals))
        rows.append({key: candidate, "sessions": len(vals), "median_s": med,
                     "p95_over_p5": float(np.percentile(vals, 95) / np.percentile(vals, 5)),
                     "max_over_min": float(vals.max() / vals.min()),
                     "cv": float(np.std(vals, ddof=1) / np.mean(vals)) if len(vals) > 1 else 0.0,
                     "mad_over_median": float(np.median(np.abs(vals - med)) / med)})
    return pd.DataFrame(rows)


def compare_repeat_files(paths, key_col="key", latency_col="latency_s"):
    """Compare repeated CSV label sets. Ratios are symmetric and order-safe."""
    if len(paths) < 2:
        raise ValueError("provide at least two label CSV files")
    frames = []
    for i, path in enumerate(paths):
        df = pd.read_csv(path)
        for col in (key_col, latency_col):
            if col not in df:
                raise ValueError(f"{path}: missing column {col!r}")
        part = df[[key_col, latency_col]].copy()
        part[latency_col] = pd.to_numeric(part[latency_col], errors="coerce")
        part = part[np.isfinite(part[latency_col]) & (part[latency_col] > 0)]
        if part[key_col].duplicated().any():
            raise ValueError(f"{path}: duplicate candidate keys; aggregate explicitly first")
        part = part.rename(columns={latency_col: f"latency_{i}"})
        frames.append(part)
    merged = frames[0]
    for part in frames[1:]:
        merged = merged.merge(part, on=key_col, how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("label files have no common candidate keys")
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", help="CSV label runs to compare")
    ap.add_argument("--key", default="key")
    ap.add_argument("--latency", default="latency_s")
    ap.add_argument("--out", default="measurement_noise.csv")
    args = ap.parse_args()
    m = compare_repeat_files(args.files, args.key, args.latency)
    cols = [c for c in m.columns if c.startswith("latency_")]
    mat = m[cols].to_numpy(float)
    med = np.median(mat, axis=1)
    m["run_median_s"] = med
    m["run_spread_max_over_min"] = mat.max(axis=1) / mat.min(axis=1)
    m["run_spread_p95_over_p5"] = np.percentile(mat, 95, axis=1) / np.percentile(mat, 5, axis=1)
    m.to_csv(args.out, index=False)
    spread = m["run_spread_max_over_min"].to_numpy(float)
    print(f"common candidates: {len(m)}; runs: {len(cols)}")
    print(f"max/min spread p50={np.median(spread):.3f}x p90={np.percentile(spread,90):.3f}x max={spread.max():.3f}x")
    if mat.shape[1] == 2:
        ratio = mat[:, 1] / mat[:, 0]
        print(f"run2/run1 ratio p50={np.median(ratio):.3f}x "
              f"p5={np.percentile(ratio,5):.3f}x p95={np.percentile(ratio,95):.3f}x")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
