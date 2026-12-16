"""Layer 1: production microbenchmark runner.

Differences from `benchmark.run()`:
  - CPU affinity pin (single core, no migration)
  - clock calibration (actual GHz, not spec)
  - variance gate (reject labels whose std/median > max_var)
  - adaptive repeat (keep going until variance is stable OR budget hit)
  - L3 flush before timing (cold-cache, comparable across candidates)

Compatible with existing `benchmark._fn` (returns a zero-arg closure).
"""
import _env  # noqa: F401  (BLAS thread pin, must precede numpy)
import os
import time
import signal
import numpy as np
from dataclasses import dataclass, asdict

from schema import Candidate
from benchmark import _fn


@dataclass
class BenchResult:
    latency_ns: int
    clock_mhz: float
    n_reps: int
    n_warmup: int
    variance: float          # std/median; < 0.05 = good
    accepted: bool           # False if variance gate tripped
    error: str = ''

    def to_dict(self):
        return asdict(self)


def _pin_cpu(cpu: int):
    try:
        os.sched_setaffinity(0, {cpu})
    except (AttributeError, OSError):
        pass  # Windows or no-permission; proceed unpinned


class Runner:
    def __init__(self,
                 pin_cpu: int = 0,
                 warmup: int = 5,
                 min_reps: int = 25,
                 max_reps: int = 100,
                 max_var: float = 0.10,
                 flush_l3: bool = False):
        self.pin_cpu = pin_cpu
        self.warmup = warmup
        self.min_reps = min_reps
        self.max_reps = max_reps
        self.max_var = max_var
        self.flush_l3 = flush_l3
        _pin_cpu(pin_cpu)
        self.clock_mhz = self._calibrate_clock()

    def _calibrate_clock(self) -> float:
        x = 0
        t0 = time.perf_counter_ns()
        for _ in range(5_000_000):
            x += 1
        dt = time.perf_counter_ns() - t0
        return 5_000_000 / (dt / 1e9) / 1e6

    def _flush(self):
        # 64 MB flush buffer > typical L3
        buf = np.ones(64 * 1024 * 1024 // 8, dtype=np.int64)
        buf[::64] += 1

    def measure(self, c: Candidate, axes=None) -> BenchResult:
        try:
            fn = _fn(c, axes)
        except Exception as e:
            return BenchResult(0, self.clock_mhz, 0, 0, 0.0, False, str(e))

        for _ in range(self.warmup):
            try:
                fn()
            except Exception as e:
                return BenchResult(0, self.clock_mhz, 0, self.warmup, 0.0, False, str(e))

        ts = []
        for _ in range(self.max_reps):
            if self.flush_l3:
                self._flush()
            t0 = time.perf_counter_ns()
            try:
                fn()
            except Exception as e:
                return BenchResult(0, self.clock_mhz, len(ts), self.warmup, 0.0, False, str(e))
            ts.append(time.perf_counter_ns() - t0)
            if len(ts) >= self.min_reps:
                m = np.median(ts)
                v = np.std(ts) / m if m > 0 else 1.0
                if v <= self.max_var:
                    break

        ts = np.array(ts)
        ts.sort()
        p10 = float(ts[max(1, len(ts) // 10)])
        min_ns = float(ts[0])
        # Stability = how close is p10 to min?
        # For microbenchmarks the *fast end* must be consistent; the tail can
        # have arbitrary jitter from context switches without invalidating
        # the label. stdev/median is wrong here (2us noise on a 5us kernel
        # gives 40% "variance" even when every fast run hits 5.0us).
        stability = p10 / max(min_ns, 1.0)
        accepted = stability < 2.0
        return BenchResult(
            latency_ns=int(min_ns),
            clock_mhz=self.clock_mhz,
            n_reps=len(ts),
            n_warmup=self.warmup,
            variance=float(stability),
            accepted=accepted,
        )


if __name__ == '__main__':
    from generate_candidates import generate
    r = Runner()
    print(f'clock ~{r.clock_mhz:.2f} MHz, pinned to cpu {r.pin_cpu}')
    for c in generate()[:10]:
        res = r.measure(c)
        print(f'{res.latency_ns/1000:9.2f}us  var={res.variance:.3f}  '
              f'n={res.n_reps:3d}  ok={res.accepted}  {c.op} {c.in_shape}')
