# Measurement-aware CPU benchmarking utilities

These six Python modules were authored after inspecting `11-qlab/cpu` (main)
and its existing benchmark, acceptance, ranking, conformal and label-noise
code. They are an additive package: copy the six `.py` files into the existing
`cpu/` directory. They do not replace `benchmark.py`, `model.py`, or
`acceptance_test.py`.

## Files

- `measurement_audit.py`: pair two label CSVs by candidate key and report
  symmetric disagreement, including p50/p90/p95/p99/max.
- `measurement_noise.py`: compare multiple label sessions; summarize
  per-candidate and across-run variation.
- `kernel_stability.py`: collect timing summaries and host diagnostics. It
  deliberately does not silently change affinity, frequency governor or cache.
- `acceptance_floor.py`: exact compatibility check for the project's
  label-relative error criterion, alongside the simpler pairwise-discrepancy
  comparison.
- `ranking_regret.py`: standalone hit-rate and regret@K calculation.
- `benchmark_protocol.py`: randomized-order repeated labels with timestamps,
  environment metadata and explicit repeat-policy provenance.

## Dependencies

Uses existing project dependencies: NumPy and pandas. `_env.py` must be in the
same directory and is imported first in each module to preserve the project's
BLAS thread pinning convention.

## Run from `cpu/`

```bash
python measurement_audit.py --a data/bench.csv --b data/bench_arm64_400.csv
python acceptance_floor.py --a data/bench.csv --b data/bench_arm64_400.csv
python measurement_noise.py data/bench.csv data/bench_arm64_400.csv
python kernel_stability.py
python ranking_regret.py predictions.csv --ks 1,5,10,20
python benchmark_protocol.py --sessions 5
```

`measurement_audit.py` expects the default project's label fields `key` and
`latency_s`. For `measurement_noise.py`, each file is a distinct label run and
must contain one row per key. To analyse multiple sessions already in one file,
use `paired_session_noise()` from Python with a `session` column.

To run a real repeated benchmark on the generated candidate pool:

```python
from generate_candidates import generate
from benchmark import run
from benchmark_protocol import run_protocol

candidates = generate()
# Use the same repeat/warmup policy inside every session. benchmark.run's
# returned scalar is the repo's min-of-N label by default; set use_min=False
# only when deliberately defining a median-of-N label set.
def measure(candidate):
    latency_s, synthetic = run(candidate, repeat=21, warmup=5, use_min=False)
    return latency_s, {"synthetic": synthetic, "repeat": 21, "warmup": 5,
                       "statistic": "median"}

run_protocol(candidates, measure, sessions=5, seed=17,
             out_csv="data/bench_repeated.csv")
```

Do not mix labels made with different `repeat`, `warmup`, `use_min`, hardware,
profile, or kernel implementation. In particular, the repo's current
`benchmark.run()` defaults to `use_min=True`; more repeats change the expected
minimum and therefore change the label scale. The code records the declared
policy but cannot infer whether two independently supplied datasets truly
used the same protocol.

## Critical statistical correction

For `MRE = abs(pred - label) / label`, a label `L` allows predictions in
`[L(1-e), L(1+e)]`. Two labels `L1,L2` can share a prediction only when these
intervals intersect. For `0 <= e < 1`, disjointness occurs when

`max(L1,L2) / min(L1,L2) > (1+e)/(1-e)`.

Therefore, the earlier rule “pairwise discrepancy > 40% means no model can
meet 40% against both labels” is too strong. For e=0.40, two labels may differ
by up to 133.3% (relative to the smaller label) and still admit a common
prediction within 40% of both. The exact compatibility test is in
`acceptance_floor.py`.

Even when each pair's admissible intervals overlap, that does not prove the
model can hit the bar across the full candidate set: one prediction function
must simultaneously fit all candidates and generalize to holdout data.
Likewise, repeated labels are not necessarily independent or a gold-standard
truth; the audit measures repeatability under the captured protocol.

## Scope and validation

The modules use the repository's actual CSV naming (`key`, `latency_s`),
import order (`import _env` first), and benchmark return convention
`(latency_seconds, synthetic_flag)`. The helper functions are unit-smoke-tested
with synthetic in-memory data. The real benchmark/labels still need to be run
on the target CPU; this package does not claim to reproduce the reported
147-candidate measurements without those CSVs.
