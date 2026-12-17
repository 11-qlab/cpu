"""Controlled repeated timing diagnostics for the CPU benchmark harness.

Measures session-to-session variation and records environment metadata.
Does not silently change CPU affinity, governor, or cache policy; such changes
must be explicit experimental factors and compared in separate runs.
"""
import _env  # noqa: F401
import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path
import numpy as np
import pandas as pd


def environment():
    info = {"platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "pid": os.getpid(),
            "cpu_count": os.cpu_count(), "affinity": None}
    try:
        info["affinity"] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:
        info["loadavg"] = list(os.getloadavg())
    except (AttributeError, OSError):
        info["loadavg"] = None
    return info


def time_callable(fn, repeat=21, warmup=5, clock=time.perf_counter):
    if repeat < 2 or warmup < 0:
        raise ValueError("repeat must be >=2 and warmup >=0")
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeat):
        start = clock()
        fn()
        elapsed = clock() - start
        if not np.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f"invalid elapsed time: {elapsed}")
        samples.append(elapsed)
    x = np.asarray(samples, dtype=float)
    med = float(np.median(x))
    return {"samples_s": samples, "median_s": med, "min_s": float(x.min()),
            "p90_s": float(np.percentile(x, 90)), "p95_s": float(np.percentile(x, 95)),
            "max_s": float(x.max()), "mad_over_median": float(np.median(np.abs(x-med))/med),
            "max_over_min": float(x.max()/x.min())}


def benchmark_sessions(candidate, build_fn, sessions=5, repeat=21, warmup=5):
    """Run independently built callables per session to expose setup drift."""
    if sessions < 2:
        raise ValueError("sessions must be >=2")
    rows = []
    for session in range(sessions):
        fn = build_fn(candidate)
        result = time_callable(fn, repeat=repeat, warmup=warmup)
        rows.append({"session": session, **{k: v for k, v in result.items() if k != "samples_s"},
                     "samples_s": json.dumps(result["samples_s"])})
    df = pd.DataFrame(rows)
    med = df.median_s.to_numpy(float)
    df.attrs["summary"] = {"session_median_max_min": float(med.max()/med.min()),
                            "session_median_cv": float(np.std(med, ddof=1)/np.mean(med))}
    return df


def run_pool(candidates, build_fn, sessions=5, repeat=21, warmup=5,
             limit=None, seed=0, out="kernel_stability.csv"):
    """Benchmark a deterministic candidate subset in randomized session order."""
    import random
    if sessions < 2:
        raise ValueError("sessions must be >=2")
    items = list(candidates)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >=1")
        items = items[:limit]
    if not items:
        raise ValueError("candidate pool is empty")
    rng = random.Random(seed)
    rows = []
    for session in range(sessions):
        order = items.copy()
        rng.shuffle(order)
        for position, candidate in enumerate(order):
            fn = build_fn(candidate)
            result = time_callable(fn, repeat=repeat, warmup=warmup)
            key_fn = getattr(candidate, "key", None)
            rows.append({
                "key": key_fn() if callable(key_fn) else str(candidate),
                "session": session, "position": position,
                **{k: v for k, v in result.items() if k != "samples_s"},
                "samples_s": json.dumps(result["samples_s"]),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"benchmarked {len(items)} candidates x {sessions} sessions; wrote {out}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=5)
    ap.add_argument("--repeat", type=int, default=21)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--limit", type=int, default=20,
                    help="generated candidates (default 20; use 0 for all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="kernel_stability.csv")
    args = ap.parse_args()
    if args.sessions < 2 or args.repeat < 2 or args.warmup < 0:
        ap.error("sessions/repeat must be >=2 and warmup >=0")
    from generate_candidates import generate
    from benchmark import _fn
    limit = None if args.limit == 0 else args.limit
    df = run_pool(generate(), _fn, args.sessions, args.repeat, args.warmup,
                  limit, args.seed, args.out)
    env = environment()
    env.update({"sessions": args.sessions, "repeat": args.repeat,
                "warmup": args.warmup, "rows": len(df), "seed": args.seed})
    Path(args.out).with_suffix(".json").write_text(json.dumps(env, indent=2) + "\\n")
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
