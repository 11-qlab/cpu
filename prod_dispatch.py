"""Layer 7: deployment.

  - build_dispatch_table(): offline — autotune every workload, save ranked configs
  - KernelDispatcher:        online — hash workload, return pre-ranked configs (<100us)
  - ci_gate:                 CI — reject regressions above p90 threshold
"""
import _env  # noqa: F401
import hashlib
import json
from pathlib import Path

import numpy as np


def _as_dict(workload):
    """Accept a dict, dataclass, or Candidate -> JSON-serializable dict."""
    if isinstance(workload, dict):
        return workload
    if hasattr(workload, '__dict__'):
        d = dict(vars(workload))
        # tuple fields (in_shape) -> list for JSON
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d
    return workload


def workload_hash(workload) -> str:
    d = _as_dict(workload)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


class KernelDispatcher:
    def __init__(self, table_path='data/dispatch.json'):
        self.path = Path(table_path)
        self.table = json.loads(self.path.read_text()) if self.path.exists() else {}

    def dispatch(self, workload: dict) -> list:
        key = workload_hash(workload)
        return self.table.get(key, [])

    def dispatch_one(self, workload: dict):
        cfgs = self.dispatch(workload)
        return cfgs[0] if cfgs else None


def build_dispatch_table(workloads, tune_fn, out_path='data/dispatch.json'):
    """tune_fn(workload) -> list of (config_dict, predicted_latency_ns), sorted.
    Called offline; here we just wire the loop.
    """
    table = {}
    for w in workloads:
        try:
            ranked = tune_fn(w)
        except Exception as e:
            ranked = []
            print(f'  [warn] tune failed for {workload_hash(w)}: {e}')
        table[workload_hash(w)] = ranked
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(table, indent=2))
    return table


def ci_gate(dispatcher, test_workloads, true_latency_fn, p90_threshold=1.10):
    """Pass if p90(true_dispatch / optimal) < threshold on a fixed suite."""
    ratios = []
    for w in test_workloads:
        best = dispatcher.dispatch_one(w)
        if best is None:
            ratios.append(float('inf'))
            continue
        dispatched_lat = true_latency_fn(w, best)
        optimal_lat = true_latency_fn(w, 'optimal')
        ratios.append(dispatched_lat / max(optimal_lat, 1e-12))
    ratios = np.array(ratios)
    p90 = float(np.percentile(ratios, 90))
    passed = p90 < p90_threshold
    return {
        'p50': float(np.percentile(ratios, 50)),
        'p90': p90,
        'max': float(ratios.max()),
        'n': len(ratios),
        'threshold': p90_threshold,
        'passed': passed,
    }
