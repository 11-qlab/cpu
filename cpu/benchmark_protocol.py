"""Reproducible repeated-labelling protocol for this CPU project.

Runs each selected candidate in randomized order each session, writes one
row per candidate/session and stores environment metadata. The benchmark
callable must return either latency seconds or (latency_seconds, metadata).
Use a fixed repeat policy for an entire label set: min-of-N and median-of-N
are different estimands and must not be mixed.
"""
import _env  # noqa: F401
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd


def capture_environment():
    d = {"platform": platform.platform(), "processor": platform.processor(),
         "python": platform.python_version(), "cpu_count": os.cpu_count(),
         "pid": os.getpid()}
    try:
        d["affinity"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        d["affinity"] = None
    try:
        d["loadavg"] = list(os.getloadavg())
    except (AttributeError, OSError):
        d["loadavg"] = None
    return d


def run_protocol(candidates, benchmark_fn, sessions=5, seed=0, out_csv="repeated_labels.csv",
                 repeat_policy="median", environment_path="benchmark_environment.json"):
    if sessions < 2:
        raise ValueError("sessions must be >=2 to estimate between-session variability")
    if repeat_policy not in {"median", "min"}:
        raise ValueError("repeat_policy must be 'median' or 'min'")
    keyed = []
    for c in candidates:
        key = c.key() if callable(getattr(c, "key", None)) else str(c)
        keyed.append((key, c))
    if len({k for k, _ in keyed}) != len(keyed):
        raise ValueError("candidate keys must be unique")
    rng = random.Random(seed)
    rows = []
    for session in range(sessions):
        order = keyed.copy()
        rng.shuffle(order)
        for position, (key, candidate) in enumerate(order):
            started = time.time()
            result = benchmark_fn(candidate)
            metadata = {}
            if isinstance(result, tuple):
                latency = float(result[0])
                if len(result) > 1 and isinstance(result[1], dict):
                    metadata = result[1]
            else:
                latency = float(result)
            if not np.isfinite(latency) or latency <= 0:
                raise RuntimeError(f"invalid latency for {key}: {latency}")
            rows.append({"key": key, "session": session, "position": position,
                         "latency_s": latency, "repeat_policy": repeat_policy,
                         "timestamp_unix": started, "metadata_json": json.dumps(metadata, sort_keys=True)})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    env = capture_environment()
    env.update({"sessions": sessions, "candidates": len(keyed), "seed": seed,
                "repeat_policy": repeat_policy,
                "warning": "Do not merge min-of-N with median-of-N label sets."})
    Path(environment_path).write_text(json.dumps(env, indent=2) + "\n")
    return df, env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=20,
                    help="generated candidates (default 20; use 0 for all)")
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeat-policy", choices=("median", "min"), default="median")
    ap.add_argument("--out", default="repeated_labels.csv")
    ap.add_argument("--environment", default="benchmark_environment.json")
    args = ap.parse_args()
    if args.sessions < 2 or args.repeat < 2 or args.warmup < 0:
        ap.error("sessions/repeat must be >=2 and warmup >=0")
    from generate_candidates import generate
    from benchmark import run as benchmark_run
    candidates = generate()
    if args.limit:
        candidates = candidates[:args.limit]
    if not candidates:
        ap.error("candidate pool is empty")
    def benchmark_fn(candidate):
        latency, synthetic = benchmark_run(
            candidate, repeat=args.repeat, warmup=args.warmup,
            use_min=(args.repeat_policy == "min"))
        return latency, {"synthetic": int(synthetic)}
    df, env = run_protocol(
        candidates, benchmark_fn, sessions=args.sessions, seed=args.seed,
        out_csv=args.out, repeat_policy=args.repeat_policy,
        environment_path=args.environment)
    print(f"measured {df.key.nunique()} candidates x {args.sessions} sessions")
    print(f"wrote {args.out} and {args.environment}")
    print("IMPORTANT: keep repeat policy identical across label sets.")


if __name__ == "__main__":
    main()
