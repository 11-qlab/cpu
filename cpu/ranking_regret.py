"""Evaluate rank-and-benchmark-top-K as the product objective.

The regret metric is evaluated against exact labels for the same fixed pool:
regret@K = (sum of selected true latencies - optimal top-K sum) / optimal sum.
Lower is better. The module is independent of the model implementation;
pass predictions and measured latencies as aligned arrays.
"""
import _env  # noqa: F401
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def evaluate_ranking(true_latency, predicted_latency, ks=(1, 5, 10, 20), keys=None):
    y = np.asarray(true_latency, dtype=float)
    p = np.asarray(predicted_latency, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape:
        raise ValueError("true and predicted latency must be aligned 1-D arrays")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)) or np.any(y <= 0) or np.any(p <= 0):
        raise ValueError("latencies and predictions must be finite and positive")
    n = len(y)
    if n == 0:
        raise ValueError("empty evaluation set")
    labels = list(keys) if keys is not None else list(range(n))
    if len(labels) != n:
        raise ValueError("keys length does not match latency arrays")
    true_order = np.argsort(y, kind="stable")
    pred_order = np.argsort(p, kind="stable")
    rows = []
    for k in ks:
        if int(k) != k or k < 1:
            raise ValueError(f"invalid K: {k}")
        kk = min(int(k), n)
        selected = pred_order[:kk]
        optimal = true_order[:kk]
        opt_sum = float(y[optimal].sum())
        selected_sum = float(y[selected].sum())
        rows.append({"k": kk, "n": n, "regret_s": selected_sum - opt_sum,
                     "regret_fraction": (selected_sum - opt_sum) / opt_sum,
                     "hit_rate": len(set(selected) & set(optimal)) / kk,
                     "optimal_latency_sum_s": opt_sum,
                     "selected_latency_sum_s": selected_sum,
                     "selected_keys": ";".join(str(labels[i]) for i in selected),
                     "optimal_keys": ";".join(str(labels[i]) for i in optimal)})
    return pd.DataFrame(rows)


def evaluate_from_csv(path, prediction_col="prediction_s", latency_col="latency_s",
                       key_col="key", ks=(1, 5, 10, 20)):
    df = pd.read_csv(path)
    missing = {prediction_col, latency_col} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return evaluate_ranking(df[latency_col], df[prediction_col], ks,
                            df[key_col] if key_col in df else None)


def evaluate_ranker_cv(path, ks=(1, 5, 10, 20), seeds=10,
                       test_frac=0.25, profile=None):
    """Fit on training rows and evaluate only held-out rows."""
    from model import Ranker, from_dataframe
    from schema import set_machine, detect_profile
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    set_machine(profile or detect_profile())
    df = pd.read_csv(path)
    candidates, latency, _ = from_dataframe(df)
    y = np.asarray(latency, dtype=float)
    n = len(y)
    n_test = max(max(ks), int(round(n * test_frac)))
    if n_test >= n:
        raise ValueError(f"need more than {n_test} rows; dataset has {n}")
    rows = []
    for seed in range(seeds):
        order = np.random.default_rng(seed).permutation(n)
        test_idx, train_idx = order[:n_test], order[n_test:]
        ranker = Ranker("auto").fit([candidates[i] for i in train_idx], y[train_idx])
        pred = ranker.predict([candidates[i] for i in test_idx])
        result = evaluate_ranking(y[test_idx], pred, ks)
        result["seed"] = seed
        rows.append(result)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="CSV with prediction_s, or label CSV when --fit-cv is used")
    ap.add_argument("--prediction", default="prediction_s")
    ap.add_argument("--latency", default="latency_s")
    ap.add_argument("--key", default="key")
    ap.add_argument("--ks", default="1,5,10,20")
    ap.add_argument("--out", default="ranking_regret.csv")
    ap.add_argument("--fit-cv", action="store_true",
                    help="fit the project Ranker and score held-out splits")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--profile", default=None)
    args = ap.parse_args()
    ks = tuple(int(x) for x in args.ks.split(",") if x.strip())
    if not ks or any(k < 1 for k in ks):
        ap.error("--ks must contain positive integers")
    if not Path(args.csv).exists():
        ap.error(f"input CSV not found: {args.csv}; use an existing label CSV such as "
                 "data/bench_arm64_400.csv (predictions.csv is not created automatically)")
    if args.fit_cv:
        result = evaluate_ranker_cv(args.csv, ks, args.seeds, args.test_frac, args.profile)
        summary = result.groupby("k").agg(
            seeds=("seed", "nunique"), hit_rate_mean=("hit_rate", "mean"),
            hit_rate_sd=("hit_rate", "std"), regret_mean=("regret_fraction", "mean"),
            regret_sd=("regret_fraction", "std")).reset_index()
        summary.to_csv(args.out, index=False)
        print(summary.to_string(index=False))
    else:
        result = evaluate_from_csv(args.csv, args.prediction, args.latency, args.key, ks)
        result.to_csv(args.out, index=False)
        print(result.to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
