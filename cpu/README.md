# cpu-op-candidates

Predict which CPU kernel op candidates (1D/2D/3D conv, pool, matmul, reduce,
across variants like direct / im2col / fft / winograd and dtypes / layouts)
are worth running exactly.

Idea (matches the "prediction replaces expensive run" table):
  - Generate a big candidate set (thousands).
  - Extract cheap analytical features per candidate (FLOPs, bytes, AI,
    cache-fit, tile waste, vector alignment, variant factor).
  - Benchmark a small subset exactly on CPU (this is the expensive step).
  - Train a surrogate (gradient boosting on log-latency) -> **ranker**.
  - Rank remaining candidates; only run the top-K exactly.
  - Active loop: predict -> run top-K -> retrain -> repeat.

Prediction is used as a *filter/ranker*, not ground truth. Final reported
numbers still come from exact CPU runs.

## Files
  schema.py               Candidate dataclass + machine profile
  features.py             Analytical features (cheap, no run)
  generate_candidates.py  Candidate grid across 1D/2D/3D
  benchmark.py            Exact CPU run -> median latency (the expensive step)
  model.py                Surrogate (GBM on log latency) + ranking metrics
  train.py                Generate + benchmark subset + fit + save model
  rank.py                 Load model, rank a candidate pool, emit top-K
  active_loop.py          Predict -> run top-K -> retrain -> repeat
  demo.py                 End-to-end quick demo
  perf_counters.py        perf_event_open via ctypes (Path B capture)
  diagnose_ceiling.py     in-sample vs CV, sample-size-stable metrics
  exp_path_a2.py          Controlled A/B for feature changes
  counter_predictor.py    Path B: features -> counters -> latency, + oracle bound
  bench_numpy.py          Compiler-free NumPy harness (validated vs scipy)
  conformal.py            Prediction intervals with a coverage guarantee
  topk_eval.py            Top-K regret / hit-rate evaluation
  shortlist.py            Rank unseen workloads + intervals + OOD guard
  leave_one_class_out.py  Can it predict an operator class it never saw? (no)
  exp_quantum.py          The same framework on IBM quantum-hardware data
  exp_qubit_selection.py  Which qubits/couplers to use: calibration vs live probe
  exp_gpu_kernels.py      GPU kernels: problem cost transfers, ranking does not
  calibrate.py            Few-label level calibration for a new backend
  exp_new_backend.py      What a new backend costs (5 labels, not a relabel)
  exp_repair_loco.py      Two attempted repairs for that, both ineffective
  wsp.py                  Weight-space programming: read / fix / write weights
  wsp_research.py         The WSP techniques that don't apply here, measured
  wsp_transfer.py         Weight-space transfer across machines (it fails)
  active_learn_eval.py    Active sampling vs random, equal label budget
  label_noise.py          Run-to-run label reproducibility (the error floor)
  label_variance.py       Repeat-count bias vs variance tradeoff
  build_xnnpack_shim.sh   Builds ckernels/libxnnpack_conv.so + verifies it
  verify_claims.py        Re-derives every number in HANDOFF_REPORT.md
  tests/test_smoke.py     Sanity checks

## Quickstart
    pip install -r requirements.txt
    python demo.py
    python train.py --n-bench 200 --out data/model.pkl --data data/bench.csv
    python rank.py --model data/model.pkl --topk 20 --out data/ranked.csv
    python active_loop.py --rounds 4 --init 40 --per-round 30
    python acceptance_test.py          # offline, from data/bench.csv
    python acceptance_test.py --live   # benchmark the pool (needs gcc)
    python verify_claims.py            # audit the report's numbers (35 checks)

## Status (2026-12-16)

See `HANDOFF_REPORT.md` for the full state. Short version:

  - The surrogate is a good **ranker** and, used correctly, good enough for the
    task. Selecting the top-20 from 320 labels: 91.7% hit rate, 5.8% regret.
    That is 4x better than the best trivial baseline (Ridge on 6 CSV columns,
    23.0% regret) and ~187x better than random -- quote the former. Stated as an interval problem -- which is what the
    original acceptance criterion actually was -- 92.2% of candidates fall
    within +-40% of their prediction, and `conformal.py` delivers 89.8%
    empirical coverage at a nominal 90%.
  - It is a poor **absolute-latency point predictor** (p90 ~33%). The earlier
    "cannot predict latency" verdict came from judging a ranker by a
    maximum-error bar; the capability was there and the metric was wrong.
  - Seven analytical cache/SIMD features were evaluated and **falsified**:
    five are constant over the pool, and the set moves the metric by a few
    points with a protocol-dependent sign, against a predicted 30-40% gain.
    Do not add features without a controlled A/B (`exp_path_a2.py`).
  - `MRE_slow` (max relative error) is not comparable across runs because it
    scales with evaluation-set size. `acceptance_test.py` now gates on
    quantiles and coverage instead.
  - The one feature change that *does* work: `feature_set='v3'` adds an explicit
    `py_calls_log` and op x variant indicators, which turns the unphysical
    `bytes_rw_log` weight from -29.6 to +0.24 at equal-or-better accuracy. It
    repairs a representational defect found by reading the weights, which is
    why it succeeds where physics-guessing features failed.
  - That null result **replicates** on an independent 441-candidate label set
    produced by `bench_numpy.py` on a different (x86) machine, and again at 400
    labels on the ARM64 box. An explicit H/W-asymmetry feature was also tried
    and refuted -- do not add features without a controlled A/B.
  - Keep the 32 `synthetic` winograd labels: dropping them costs more in sample
    size than it gains in purity. But they measure the *direct* kernel, so any
    claim about winograd performance must exclude them.
  - The inherited claim that active learning loses to random below ~10^3 configs
    is **half wrong** (`active_learn_eval.py`): it ties on top-K ranking, but
    uncertainty sampling beats random on p90 by 21% relative at equal budget,
    and the crossover claim is unsupported at a pool of 320.
  - Path B (perf-counter predictor) is implemented in `perf_counters.py` and
    `counter_predictor.py`, but **not viable on the target box as configured**:
    perf_event_open succeeds and every counter reads 0 (PMU not exposed to the
    guest). The preflight now verifies the counter increments and reports
    `opens_but_zero` rather than trusting a successful open.
  - The best model depends on the label count: Huber wins at 200 labels, GBM at
    400. `Ranker(model='auto')` cross-validates and picks, which is the default.
  - The learning curve does not flatten: GBM reaches p90 31.5% at 320 training
    points and extrapolates to ~29% on the full pool. The asymptote (~20%) is
    the same size as label noise -- 10% of candidates move >20% between two runs
    of identical code -- so label variance, not label count, is the next lever.

## Ranking a new workload

    python3 shortlist.py --model data/model.pkl \
                         --reference data/bench_arm64_400.csv --topk 10

Ranks a pool, attaches 90% conformal intervals, and flags candidates outside the
reference distribution — interpolation is allowed, extrapolation is marked OOD.
The interval does not widen for OOD candidates, so treat the flag as the warning.

## Feature sets: v2 and v3

Both are supported and both are first-class; `v2` is the default so every number
in `HANDOFF_REPORT.md` stays reproducible.

    python3 train.py --from-csv data/bench.csv --feature-set v2   # 54 features
    python3 train.py --from-csv data/bench.csv --feature-set v3   # 68 features

`v3` adds an explicit `py_calls` term and op x variant indicators. Same or
slightly better accuracy, and it fixes the unphysical `bytes_rw_log` weight
(−29.6 → +0.24). The choice is recorded in the model's provenance.

## Machine profiles

The analytical cache/SIMD features are only meaningful relative to a concrete
microarchitecture, so the profile must match the box that produced the labels:

    import schema
    schema.set_machine('neoverse_v2')   # x86_avx2, neoverse_n1/v1/v2,
                                        # apple_m1, apple_m3

## Notes
  - No GPU needed. Shapes are small so benchmarks finish in seconds.
  - To swap in real C/OpenMP kernels: only edit `benchmark.run()`.
  - "winograd" candidates are marked but synthetic; the surrogate can still
    rank them from the analytical `variant_factor` feature.
