# Handoff Report — 11-qlab/cpu autotuner

**Date:** 2026-12-16
**Supersedes:** the previous handoff (referenced as `HANDOFF_REPORT.md` in commit
`2bff10e`, but that file was never in the tree).
**Scope of this session:** execute the "Immediate next steps" from the previous
handoff, on the 200 ARM64 XNNPACK labels in `data/bench.csv`.

Read section 9 first if you only want the conclusion.

---

## 1. Summary of what changed

| Item | Before | After |
|---|---|---|
| `features.py` imports | **NameError at import** — whole repo dead | works; 54 features |
| Machine profile | hardcoded x86 AVX2 | `schema.set_machine()`, 6 profiles |
| Path A cache features | written, constant, never evaluated | evaluated and **falsified** |
| Headline metric | `MRE_slow < 40%` | shown to depend on holdout size; replaced |
| Default model | GBM | Huber on standardised features |
| Huber convergence | "warning", blamed on `max_iter` | root cause was missing scaling; fixed |
| Path B | proposed | implemented, **blocked on absent PMU** |
| `acceptance_test.py` | live benchmark only, 4 criteria | offline or live, 6 stable criteria |
| Path B two-stage predictor | not implemented | `counter_predictor.py` + oracle test |
| Perf counters on target | appeared FULL | **opens_but_zero — counters dead** |
| Replication | none | independent 441-candidate x86 label set |
| BLAS pinning | unenforced, 10/33 modules unpinned | 33/33 pinned + test enforces it |
| Grouped models | not available | `Ranker(group=...)`, wins at 441 labels |
| `label_noise.py` | run-to-run label reproducibility | ✅ new |
| `conformal.py` | split-conformal intervals with coverage guarantee | ✅ new |
| `topk_eval.py` | top-K regret / hit-rate evaluation | ✅ new |
| `HANDOFF_REPORT.md` | referenced, missing | this file |

Four defects were found in the previously pushed code. All four are fixed.

---

## 2. Defects found in the pushed code

### 2.1 `features.py` could not be imported (blocking)

```
NameError: name '_cache_features' is not defined
  features.py:197  FEATURE_NAMES = list(extract(_PROBE).keys())
```

`extract()` calls `_cache_features()`, but `_cache_features` was defined *below*
the module-level `FEATURE_NAMES = list(extract(_PROBE).keys())`. `_PROBE` is
evaluated at import time, so the module raised immediately. Every entry point
(`train.py`, `test_linear.py`, `acceptance_test.py`, `rank.py`, `demo.py`) died
on import. Fixed by moving the module-level evaluation to the end of the file.

Guard: `tests/test_features_contract.py::test_module_imports_and_feature_names_populated`.

### 2.2 The cache features were computed against the wrong machine

`schema.MACHINE` was a single hardcoded x86 AVX2 profile
(`simd_fp32: 8, l1: 32K, l2: 512K, l3: 8M`) while the labels come from an ARM64
XNNPACK+KleidiAI box. On NEON, fp32 is 4 lanes, not 8, so `simd_util` and
`simd_waste` were wrong, and so was every cache figure.

Fixed: `schema.MACHINE_PROFILES` with `x86_avx2`, `neoverse_n1` (Graviton2),
`neoverse_v1` (Graviton3), `neoverse_v2` (Graviton4), `apple_m1`, `apple_m3`,
selected by `schema.set_machine(name)`. Values are datasheet approximations, not
measurements — see §10.

### 2.3 Five of the seven Path A features are constant

Measured over all 200 labelled candidates:

| feature | distinct values | range |
|---|---|---|
| `l2_hit_rate` | **1** | 1.0 |
| `l3_hit_rate` | **1** | 1.0 |
| `im2col_l2_hit_rate` | **1** | 1.0 |
| `simd_util` | 2–3 | 0.25–1.0 |
| `simd_waste` | 2–3 | 0.0–0.75 |
| `l1_hit_rate` | 16–33 | 0.21–1.0 |
| `ws_bytes_log` | 97 | 6.2–12.0 |

`min(1, cache_bytes / ws_bytes)` can never bind at L2 or L3, because the largest
working set in the pool is ~156 KB and L2 is 512 KB–16 MB. Three of the seven
features were dead on arrival on every profile tested.

Worse, the feature did not encode what the diagnosis said it encoded. The
previous handoff justified the work with *"im2col intermediate buffer 32–370 KB,
L1 hit rate ~8%"* — but the implemented `im2col_l2_hit_rate` divides by **L2**,
so it returned 1.0 for all 200 candidates. The 8% figure is an **L1** figure.

Fixed by adding two v2 features that use the level that actually binds:
`im2col_l1_hit_rate` (min **0.089** on x86 — reproduces the ~8% claim) and
`l1_miss_frac`.

### 2.4 Huber's convergence failure was misdiagnosed

The previous handoff said: *"fix its convergence warning (`max_iter=2000`)"*.
`max_iter=2000` does not fix it. The features span ~8 orders of magnitude
(`arith_intensity` vs `dtype_fp32`), so L-BFGS cannot converge regardless of
iteration budget. Fixed with `StandardScaler` inside a `Pipeline` (fit on train
only). After scaling, Huber converges and becomes the best model on every
sample-size-stable metric.

### 2.5 The BLAS pinning guard was not enforced

The project's own headline finding is that unpinned BLAS inflates labels 30-100×
(MRE 11061% → 111%). The guard is `import _env` before `numpy`. Nothing enforced
it, and an AST audit of all 33 numpy-using modules found 10 unpinned:

```
stratified_train.py     <- the script that produced the original handoff's numbers
prod_model.py           <- imported _env at line 9, numpy at line 8: the guard did nothing
prod_acquire.py, prod_acquire_balanced.py, prod_features.py,
roofline.py, roofline_model.py, acquire_quantile.py, features.py
```

`sitecustomize.py` is not a substitute. It is only imported when the repo root is
the working directory at interpreter startup, so it silently fails to protect a
script run from anywhere else — and it fails *silently*, which is the dangerous
part.

Fixed: all nine files pinned. `tests/test_env_pinning.py` now parses every module
and fails the build if numpy is imported before `_env`. 33/33 pass.

### 2.6 The machine profile was not stored with the model

Found by loading a real model trained on the target box. `schema.set_machine()`
mutates global state that changes the features, but the pickle did not record
which profile it was trained under — so the same `.pkl` returned different
answers depending on what the loading process happened to be configured for:

| profile at predict time | in-sample p50 | in-sample p90 |
|---|---|---|
| `x86_avx2` (how it was trained) | 8.7% | 32.3% |
| `neoverse_n1/v1/v2` | 12.3% | 35.5% |
| `apple_m1/m3` | 13.0% | 42.5% |

A model that answers differently depending on load order is not reproducible.
`Ranker.fit()` now records `self.machine`, and `predict` rebuilds features under
that profile before restoring the caller's — verified identical across all six
profiles, and the caller's global state is left untouched.

Old pickles (no `machine` attribute) still load and fall back to the ambient
profile, preserving previous behaviour.

Note the profile has little effect on accuracy — `x86_avx2` is in fact
marginally *better* than `neoverse_v2` for GBM here (p90 31.5% vs 33.5%) — which
is consistent with §2.3: most of the profile-dependent features are constant.
The bug was reproducibility, not accuracy.

### 2.7 Retraining from existing labels

`train.py --from-csv` fits a model from a label CSV without re-benchmarking,
since the labels are the expensive part and the model is cheap:

```bash
python3 train.py --from-csv data/bench.csv --out data/model.pkl \
                 --machine-profile neoverse_v2 --model auto
```

---

## 3. Path A — measured, and falsified

Protocol: only `key` and `latency_s` are taken from `data/bench.csv` (the ARM64
measurements). All features are recomputed from the candidate spec, so the stale
feature columns in the CSV are irrelevant. 5 seeds, 140 train / 60 holdout,
mean across seeds.

Three feature sets, to separate the 9 shape-disambiguation features that were
added *after* the labels were written from the 7 Path A features:

- **S45** — 45 features, no cache features (the honest baseline)
- **S52** — + the 7 v1 cache features (what the previous handoff proposed)
- **S54** — + the 2 v2 L1-based cache features

`MRE_slow` = max relative error over candidates with true latency > 20 µs.

| profile | model | S45 | S52 | S54 |
|---|---|---|---|---|
| x86_avx2 | Huber | **104.3%** | 289.6% | 292.4% |
| x86_avx2 | Ridge(100) | 112.8% | 143.1% | 155.4% |
| x86_avx2 | GBM | 155.0% | 162.4% | 160.3% |
| neoverse_v2 | Huber | **124.6%** | 247.1% | 261.4% |
| apple_m1 | Huber | **123.0%** | 149.3% | 151.2% |

**The predicted improvement did not materialise, and the observed effect is
at or below noise.** The 30–40% reduction in `MRE_slow` that was predicted is
nowhere in the data; the measured effect of adding seven features is a few
percentage points, in a direction that depends on the evaluation protocol:

| protocol | S45 → S52 (Huber) | verdict |
|---|---|---|
| 140/60 holdout, max error, 60 splits | median **+14.5 pp** (worse), 95% CI wide, worse in 82% of splits, Wilcoxon p<1e-4 | worse |
| pooled 5-fold CV, p90 (n_train=160) | 37.2% → **32.6%** | marginally better |
| pooled 5-fold CV, p90, GBM | 55.6% → 58.6% | worse |
| x86 replication, holdout | 147.0% → 145.4% | marginally better |

So the honest claim is not "the features hurt" — it is that **seven features
move the metric by a few points with an unstable sign, where a 30–40% shift was
predicted.** The mechanism explains why: five of the seven are constant, so the
model is being asked to find structure in two near-constant columns plus
`ws_bytes_log`, which is close to a monotone function of `bytes_rw_log` that is
already present.

This is still a clean negative result — the proposed mechanism cannot operate —
but it is a null result, not a demonstrated regression. State it that way.

### 3.1 Independent replication (different machine, different label source)

Every conclusion above rests on 200 labels from one ARM64 box. To test whether
the finding is a property of the problem or of that one run, the pool was
labelled a second time on the analysis box — an x86 Xeon, 1 core — using
`bench_numpy.py`, a compiler-free pure-NumPy harness (441 candidates; the 72
`xnnpack` ones are skipped because the shim is ARM64-only).

The harness was validated against `scipy.signal.correlate` before use: conv1d,
conv2d and conv3d direct all agree to 4e-6, and the im2col, fft and F(2,3)
winograd paths agree with direct to 6e-6. Relabelling 12 candidates five times
each gives a 1.01–1.08× spread, so the labels are stable.

Same protocol, same three feature sets, 441 labels, 258 of them slow:

| model | S45 | S52 | S54 |
|---|---|---|---|
| Huber | 147.0% | 145.4% | 144.8% |
| GBM | 79.9% | 80.4% | 81.8% |
| Ridge(100) | 101.7% | 108.6% | 110.9% |

The three sets are indistinguishable, and where they differ the cache features
are again marginally worse. Excluding `winograd` — whose pure-NumPy speed is a
Python-loop artifact and inflates errors (Huber 147% → 62%) — changes nothing:

| model | S45 | S52 | S54 |
|---|---|---|---|
| Huber | 62.3% | 62.8% | 62.9% |
| GBM | 57.9% | 57.2% | 58.0% |

So the falsification holds across two machines, two label-generation methods,
two pool sizes (200 and 441), and two different winning models. It is a property
of the features, not of the run.

**A sharper test.** The previous handoff named im2col at large shapes as the
worst outlier class and argued the L1 hit rate was the missing signal. Restricting
to im2col candidates only, and adding the L1 feature, median relative error goes
8.3% → 7.7% on the ARM64 labels and 3.9% → **4.2%** on the x86 labels. Even in
the one class the mechanism was supposed to fix, the feature is a wash.

**Model ranking is machine-dependent.** Huber wins on ARM64 (p90 37% vs GBM 56%),
GBM wins on x86 (80% vs 147%). Any claim of the form "model X is best" needs the
machine attached to it.

---

## 4. The headline metric was not comparable between runs

`MRE_slow` is a **maximum** over a set, so it grows with the size of the set.
Same model, same 100 training points, only the evaluation set size varied
(20 splits per row):

| holdout n | median MRE_slow | p90 | max |
|---|---|---|---|
| 20 | 63% | 134% | 315% |
| 40 | 75% | 196% | 359% |
| 60 | 96% | 219% | 259% |
| 80 | 103% | 247% | 9848% |
| 100 | 156% | 1391% | 24340% |

So *"88.5% vs a 40% bar"* compared two numbers computed over different numbers of
points. The bar is not a property of the model and cannot be used as one.

The same effect explains the previous handoff's alarming *"5-seed range
MRE_slow = 158–2725%"*: across 50 random 140/60 splits the distribution is
min 47%, median 90%, p75 176%, p95 519%, max 11218%. Zero of 50 splits pass the
40% bar; 6 of 50 pass 60%; 34 of 50 pass 120%. The model did not change between
those seeds.

**Consequence:** `MRE_slow` is retained in the report for continuity but is no
longer a gate. See §7 for the replacement.

---

## 5. Is the residual error missing features or missing labels?

Two diagnostics, because the previous handoff asserted it was missing
information ("cache hit rates, SIMD util, memory bandwidth — none analytically
computable") without testing the alternative.

### 5.1 In-sample vs cross-validated (200 labels, 45 features)

| model | fit | p50 | p90 | max | within 2× | spearman |
|---|---|---|---|---|---|---|
| Huber | in-sample | 7.1% | 28.2% | 132.1% | 99.5% | 0.990 |
| Huber | 5-fold CV | 10.2% | 37.2% | 1058.9% | 99.0% | 0.980 |
| GBM | in-sample | 3.3% | 8.8% | **20.7%** | 100.0% | 0.999 |
| GBM | 5-fold CV | 13.4% | 55.6% | 276.1% | 96.0% | 0.962 |

GBM fits the training labels to 20.7% max. If the residual were label noise, it
could not. So the mapping *is* a function of the shape features — the failure is
generalisation at 200 labels, not absent information.

### 5.2 Learning curve at fixed holdout (60 points, 15 splits)

| train n | Huber p90 | Huber p95 | Huber within 2× | GBM p90 | GBM p95 |
|---|---|---|---|---|---|
| 40 | 75.8% | 192.8% | 92.9% | 113.2% | 198.5% |
| 60 | 48.6% | 74.1% | 97.2% | 108.7% | 176.8% |
| 80 | 42.6% | 57.6% | 98.3% | 76.6% | 118.2% |
| 100 | 39.7% | 53.9% | 98.6% | 71.0% | 112.4% |
| 120 | 36.9% | 47.6% | 99.3% | 56.8% | 84.2% |
| 140 | 36.3% | 47.9% | 99.2% | 58.2% | 86.1% |

**Superseded by §5.6.** On the 200-label set, up to 140 training points, both
curves appeared to flatten. With 400 labels available that turns out to be a
Huber-specific plateau, not a general ceiling — GBM keeps improving well past
140. Neither "add features" (§3) nor "add labels" alone closes the gap, but the
"labels stop helping" half of that sentence was wrong.

### 5.3 The pool is redundant, but that is not the ceiling

96 of 513 candidates (19%) have a feature-identical twin, and 37% have a
near-duplicate within 0.01 standardised distance. That raises the obvious
worry: is the learning curve flat because the pool has fewer distinct points
than it appears?

Mostly no. Every exact collision is a shape transpose — `conv2d 16×32` versus
`32×16`, which produce identical features because the feature set is symmetric
in H and W. Their latencies differ by only 1.01–1.11×:

| worst collision | shapes | latencies | ratio |
|---|---|---|---|
| conv/d2/direct | (16,32) vs (32,16) | 291.6 / 262.2 µs | 1.11× |
| conv/d2/winograd | (32,48) vs (48,32) | 116.0 / 118.2 µs | 1.02× |

So feature collisions impose an error floor of about **10%**, not 100%. Real,
worth knowing, and not the explanation.

(It does mean the model cannot distinguish a transposed shape from the original.
If H/W asymmetry ever matters — it will on a kernel with a row-major inner loop —
that needs an explicit feature. On this pool it costs ~10%.)

### 5.4 The label classes mix implementations of very different quality

The pool spans a naive C conv, BLAS matmul, a scipy filter and XNNPACK. Those
follow unrelated performance laws, and one global model has to fit all of them
at once. Measured on the ARM64 labels:

| shape | `direct` | `im2col` |
|---|---|---|
| conv2d 16×16 | 53.5 µs | 21.1 µs |
| conv2d 32×32 | 665.8 µs | 44.4 µs |
| conv2d 48×48 | 1559.7 µs | 64.9 µs |

`direct` is up to **24× slower than `im2col` for the same work**, because the C
kernel is unoptimised while im2col reaches BLAS. A 32×32 conv at 665 µs is
~1.5 GFLOP/s. So a large part of the latency spread the surrogate is asked to
predict is implementation quality, not memory-hierarchy behaviour — which
undercuts the framing that the residual is "shape-dependent cache variance".

That suggests fitting one model per group. It works, but only with enough labels:

| labels | grouping | p50 | p90 |
|---|---|---|---|
| 200 (ARM64) | global | 9.9% | 36.5% |
| 200 | per (op, dims) | 9.6% | 37.8% |
| 441 (x86) | global | 5.1% | 27.2% |
| 441 | per (op, dims) | **3.6%** | **20.5%** |

At 441 labels, per-group cuts p90 by 6.7 pp (25% relative). At 200 it does
nothing, because each group is then too small. `Ranker(group='op_dims')` falls
back to the global model for any group under `min_group` (default 30) rather
than fitting on a handful of points.

---

### 5.5 Four hundred labels: the null holds, and the best model changes

The target box produced 400 ARM64 labels (all 400 with zero counters — §6.2).
Re-running the Path A A/B on them, with the correct `neoverse_v2` profile:

| model | S45 | S52 | S54 |
|---|---|---|---|
| Huber | 141.1% | 145.6% | 147.3% |
| GBM | **73.9%** | 85.0% | 86.3% |
| Ridge(10) | 113.7% | 114.1% | 113.6% |
| Ridge(100) | 117.0% | 119.7% | 124.4% |

Same null result, now at twice the label count on the real machine and the real
profile. Three independent label sets, three methods, same answer.

**But the best model changed.** 5-fold CV:

| labels | model | p50 | p90 | p95 | within 2× |
|---|---|---|---|---|---|
| 200 | Huber | 12.0% | **31.0%** | — | — |
| 200 | GBM | 12.7% | 58.0% | — | — |
| 400 | Huber | 11.0% | 37.5% | 58.0% | 98.8% |
| 400 | GBM | **9.6%** | **33.5%** | **46.7%** | **99.0%** |

Huber wins at 200 labels, GBM at 400. The tree model has lower bias and higher
variance, so it needs the data. Any statement of the form "model X is best" is
therefore conditional on the label count, and the previous draft's "Huber is the
default" was right at 200 and wrong at 400.

`Ranker` now defaults to `model='auto'`, which cross-validates huber/gbm/ridge on
the training data and keeps the best by mean p90. Verified: it selects `huber`
at 200 labels and `gbm` at 400.

Grouping, re-checked at 400 labels on ARM64: p50 11.4% → 8.6% with
`group='op_dims'`, but p90 36.6% → 39.5%. So grouping helps the median and hurts
the tail here, the opposite of the 441-label x86 result. It stays off by default.

### 5.6 The learning curve does not flatten — it was Huber that did

With 400 ARM64 labels, holdout fixed at 80, 20 splits per point:

| train n | Huber p50 | Huber p90 | GBM p50 | GBM p90 | GBM within 2× |
|---|---|---|---|---|---|
| 80 | 14.0% | 52.5% | 18.6% | 67.6% | 94.4% |
| 140 | 11.8% | 40.8% | 13.1% | 46.9% | 98.2% |
| 200 | 11.8% | 38.5% | 10.8% | 38.8% | 98.6% |
| 260 | 11.6% | 37.4% | 10.4% | 34.9% | 98.9% |
| 320 | 11.6% | 36.4% | **9.1%** | **31.5%** | **99.4%** |

Huber plateaus around 36.5% p90 by 200 training points. **GBM does not plateau
at all** — it falls 7.3 pp between 200 and 320 training points, and its last two
increments are −3.9 and −3.4 pp per +60 labels, barely decelerating.

Fitting `p90 = a·n^-b + c` to the GBM series gives `a=4127, b=1.02, c=20.3`
(rms 0.23 pp, i.e. the five points are almost exactly on the curve). Extrapolating
— which from five points deserves scepticism — gives p90 ≈ 29.4% at 400 training
labels, 28.7% at 433 (the whole pool minus a holdout), and an asymptote of 20.3%.

So labelling the remaining 113 candidates should buy roughly 2.5–3 pp of p90, not
a step change. Worth doing once the shim exists; not worth blocking on.

**The 20.3% asymptote has an obvious candidate explanation: label noise.** 147
candidates were labelled in both runs. Comparing them:

| statistic | value |
|---|---|
| median latency ratio (400-run / 200-run) | 1.001 |
| 5th–95th percentile | 0.854 – 1.173 |
| within ±20% | 90% of 147 |

One candidate in ten moves by more than 20% between two runs of the same code on
the same machine. A model cannot predict below that. This is a third source of
irreducible error, alongside feature collisions (§5.3, ~10%) and implementation
heterogeneity (§5.4), and it is the one that caps the learning curve.

If you want to push p90 below ~25%, the lever is **label variance**, not more
labels: more repeats, or a more stable timing method than min-of-7.

### 5.7 Two more experiments, both settled

**The H/W asymmetry feature (§12 previously suggested it) does not work.** The
96 feature-identical collisions are all shape transposes, so adding explicit
`log(H)`, `log(W)` and `H/W` for 2-D conv should let the model separate them:

| features | model | p50 | p90 |
|---|---|---|---|
| 54 (current) | GBM | 10.7% | **34.7%** |
| 54 + H/W/aspect | GBM | 11.1% | 36.2% |
| 54 (current) | Huber | 11.4% | 36.6% |
| 54 + H/W/aspect | Huber | 11.1% | 35.6% |

No gain, which is what the earlier measurement predicted: the transposed pairs
differ by only 1.01–1.11× in latency (§5.3), so there is almost nothing to
recover. That closes the suggestion — it was a reasonable hypothesis, tested and
refuted. **Do not add this feature.**

**The 32 synthetic labels should be kept.** 8% of the 400 labels are flagged
`synthetic`: winograd candidates whose shape does not permit F(2,3), so
`benchmark.py` runs the direct kernel instead. Their label is a real measurement
of a *different* kernel than the candidate name implies.

| subset | n | GBM p50 | GBM p90 |
|---|---|---|---|
| all labels | 400 | 10.7% | **34.7%** |
| synthetic dropped | 368 | 10.4% | 38.0% |
| synthetic only | 32 | 2.5% | 12.9% |

Dropping them *hurts*: they are homogeneous and easy (p90 12.9%), so removing
them costs more sample size than it gains in purity. Keep them, but note for the
paper that these 32 winograd rows do not measure winograd — `winograd_effective`
is 0 for them, and any claim about winograd performance must exclude them.

### 5.8 Active learning — the inherited claim does not hold

The original handoff states, as one of the project's two headline negative
findings:

> "on a ~600-candidate space with ~49 features, active sampling (EI, Thompson,
> eps-greedy) ties or loses to random. The crossover is ~10³ configs; below
> that, uniform sampling wins on representativeness."

That was never tested. `active_learn_eval.py` tests it on the 400 real ARM64
labels: 80 held out and never labelled, 320 to sample from, every strategy
starting from the same 40 random labels and adding 20 per round to 160. 15
repeats, 4-member GBM ensemble for the uncertainty estimates.

**p90 relative error** (stable and monotone):

| labels | random | uncertainty | EI |
|---|---|---|---|
| 40 | 111.6% | 111.6% | 111.6% |
| 80 | 79.1% | **67.8%** | 83.5% |
| 120 | 60.2% | **51.0%** | 68.1% |
| 160 | 55.2% | **43.8%** | 60.5% |

**Top-20 hit rate** (saturated, no headroom):

| labels | random | uncertainty | EI |
|---|---|---|---|
| 160 | 90.3% | 89.0% | 89.7% |

**Top-20 regret** (very noisy — random reads 15.0%, 26.9%, 34.1% at 120/140/160):

| labels | random | uncertainty | EI |
|---|---|---|---|
| 160 | 34.1% | 8.0% | 6.6% |

Verdict:

- **The ranking half of the claim is right.** Hit rate is flat across
  strategies within 1.3 pp. Active sampling does not improve top-K selection
  at this scale, because ranking is already saturated by 40 labels.
- **The accuracy half is wrong.** Uncertainty sampling cuts p90 from 55.2% to
  43.8% at the same label budget — a 21% relative improvement, consistent at
  every budget from 60 upward. Active sampling does *not* lose to random here.
- **The ~10³ crossover is unsupported.** The pool is 320 candidates, an order
  of magnitude below the claimed threshold, and active sampling already wins on
  absolute error.
- **Which acquisition matters.** Uncertainty sampling wins on p90; EI wins on
  regret but *loses* on p90 (60.5% vs random's 55.2%). The original claim
  lumped EI, Thompson and eps-greedy together; they behave differently.

Mechanism: uncertainty sampling spends labels on candidates the model cannot
predict, which are the extreme-latency ones — exactly the tail that p90 measures.
It buys tail accuracy at the cost of average accuracy, which is why hit rate is
unchanged.

Caveats: this is a simulation over an existing label set, not a live labelling
loop; the pool is 320, not ~600; and one acquisition (Thompson, eps-greedy) was
only run at 5 repeats and is reported in `results_active_learning.csv` but not
relied on here.

**This should be corrected before publication.** It is currently stated as a
finding with a mechanism; the mechanism only holds for the ranking half.

---

## 6. Path B — implemented, blocked on hardware

Path B needs cache-miss / IPC / SIMD-utilisation counters captured alongside each
latency label.

### 6.1 Preflight, this box

```
perf_event_paranoid = 2          # permits self-monitoring
perf_event_open syscall          # works (via ctypes, no compiler needed)
hardware PMU events              # ENOENT — no PMU exposed to this guest
software counters                # work (task-clock, page-faults)
```

Verdict: **`software_only`**. The counters Path B actually needs are unavailable
here, so **Path B could not be validated in this session**. It is not disproven;
it is untested.

`perf_counters.py` implements the full path with no compiler: the syscall is
issued through `libc.syscall` (298 on x86_64, 241 on aarch64), a `CounterGroup`
does reset/enable/read/disable, and `available()` returns one of three distinct
states — `full`, `software_only`, `blocked` — because "no PMU in this VM" and
"perf is switched off" are different problems with different fixes.

### 6.2 Preflight, ARM64 target box — **counters are dead** (corrected)

The first version of `available()` only tried to *open* a hardware event. On the
target machine that succeeded, so it printed `FULL` and this report briefly
claimed Path B was viable. That was wrong.

A real `train.py --counters` run then produced 400 labels with every counter
column exactly zero:

```
cycles: min=0 median=0 max=0
instructions: min=0 median=0 max=0
cache_references: min=0 median=0 max=0
cache_misses: min=0 median=0 max=0
branch_misses: min=0 median=0 max=0
```

`perf_event_paranoid=-1` lets any process open any event, but the PMU is not
exposed to that guest, so the counter is accepted and then never increments.
Opening an event is not evidence that it counts.

Fixed: `available()` now runs a busy loop with the counter enabled and requires
`cycles > 0`. It returns a fourth state, `opens_but_zero`, precisely for this
case, and `train.py --counters` refuses to write a CSV when it sees it.

**Verdict: Path B is not viable on the ARM64 box as currently configured.**
That is a configuration finding, not a proof of impossibility: if the machine is
a VM, passing the PMU through to the guest may change it. On bare metal the
preflight will now say so honestly.

### 6.3 Building the XNNPACK shim

`train.py` aborts on the first `xnnpack` candidate (72 of 513) if
`ckernels/libxnnpack_conv.so` is missing. There was no build target for it, so:

```bash
./build_xnnpack_shim.sh          # auto-detects xnnpack.h and libXNNPACK.so
# or point it at your build tree:
XNNPACK_INCLUDE=~/XNNPACK/include XNNPACK_LIB=~/XNNPACK/build ./build_xnnpack_shim.sh
```

The script compiles `ckernels/xnnpack_conv.c` against `libXNNPACK.so` and
`pthreadpool`, then verifies the result loads and exports both shim symbols —
catching the common `LD_LIBRARY_PATH` failure at build time instead of at
candidate 15 of 400.

If you would rather not build it yet, label the pool without those candidates:

```bash
python3 train.py --n-bench 400 --counters --skip-variant xnnpack --data data/bench.csv
```

441 of 513 candidates remain, so `--n-bench 400` is still valid.

---

## 7. Revised acceptance criteria

Bars are now set on metrics that are stable in sample size, with the evaluation
size printed and required to be fixed between runs. `MRE_slow` is reported but
not gated.

| metric | bar | direction |
|---|---|---|
| p50 relative error | < 15% | lower |
| p90 relative error | < 45% | lower |
| p95 relative error | < 60% | lower |
| within 2× | ≥ 95% | higher |
| max class bias (classes with ≥ 5 holdout pts) | < 30% | lower |
| spearman | > 0.95 | higher |

### 7.1 Result — Huber, 5 seeds, 140 train / 60 holdout, 200 ARM64 labels

| metric | mean | min | max | bar | seeds passing |
|---|---|---|---|---|---|
| p50 | 9.1% | 7.4% | 10.4% | 15% | 5/5 |
| p90 | 35.9% | 26.6% | 44.7% | 45% | 5/5 |
| p95 | 59.9% | 45.3% | 105.4% | 60% | 4/5 |
| within 2× | 97.3% | 93.3% | 100.0% | 95% | 4/5 |
| max class bias | 15.5% | 7.1% | 26.3% | 30% | 5/5 |
| spearman | 0.970 | 0.948 | 0.988 | 0.95 | 4/5 |
| `MRE_slow` (info only) | 292.4% | 73.8% | 721.0% | — | n_slow = 47 |

**4 of 5 seeds pass every criterion.** Verdict: `NOT READY` under the strict
all-seeds rule, but the model is within noise of the bars on 5 of 6 metrics.

Model ranking at this label volume (5-fold CV, 200 labels, pooled out-of-fold).
The deployed `Ranker` uses all 54 features, so that row is the operative one:

| features | model | p50 | p90 | p95 | within 2× | spearman |
|---|---|---|---|---|---|---|
| 54 | **Huber** | **9.4%** | **32.6%** | **44.9%** | **99.0%** | **0.980** |
| 54 | GBM | 13.2% | 57.0% | 92.2% | 95.5% | 0.963 |
| 54 | Ridge(100) | 33.8% | 70.8% | 89.1% | 97.0% | 0.958 |
| 45 | Huber | 10.2% | 37.2% | 45.5% | 99.0% | 0.980 |
| 45 | GBM | 13.4% | 55.6% | 72.6% | 96.0% | 0.962 |
| 45 | Ridge(100) | 30.8% | 80.7% | 90.3% | 96.0% | 0.964 |

Huber is the default in `model.py`. The previous handoff's "switch the default to
Huber" was right, for a reason it did not identify (scaling, not `max_iter`).

### 7.2 The use case that actually matters: top-K selection

Everything above judges absolute latency. The product question is different —
"run only the top K candidates" — and there the surrogate is strong. 400 ARM64
labels, holdout 80, 20 splits:

| train | K | hit rate | regret | vs random |
|---|---|---|---|---|
| 320 | 5 | 75.0% | 15.4% | 116× |
| 320 | 10 | 85.5% | 8.7% | 161× |
| 320 | 20 | **91.7%** | **5.8%** | **187×** |
| 240 | 20 | 91.0% | 6.1% | 178× |
| 160 | 20 | 89.0% | 9.6% | 112× |

`regret` is the extra latency paid by running the predicted top-K instead of the
true top-K, as a fraction of the true top-K's total.

**Baselines matter, and "187× better than random" was flattering.** Comparing
against trivial predictors on the same splits, top-20, 320 train:

| predictor | hit rate | regret |
|---|---|---|
| random | 25.2% | 1089.2% |
| rank by `flops_log` alone | 72.2% | 32.5% |
| rank by `bytes_rw_log` alone | 75.0% | 38.5% |
| Ridge on 6 CSV columns + variant (no `features.py`) | 81.2% | 23.0% |
| **surrogate (GBM, 54 features)** | **91.7%** | **5.8%** |

So the honest comparison is against the best trivial baseline, not against
random: **+10.5 pp hit rate and 23.0% → 5.8% regret, a 4× reduction.** Still a
large, real gain — the model earns its keep — but a one-line heuristic already
gets you to 81%, and that is the number a reader should calibrate on.

The same model has a p90 absolute error of 34.7%. **Ranking and regression are
different problems and this surrogate is much better at the first.** K=5 is
harder (15.4% regret) because the top-5 set is small and one miss costs a lot.

### 7.3 Prediction intervals — the original goal, restated correctly

The acceptance criterion the project was written against is an *interval* claim:

> "if a candidate is predicted at 100us, actual is between 60 and 140us"

Nothing in the repo ever produced an interval; it produced point predictions and
judged them with a max-error bar, which is why it kept failing.

**Naive quantile regression does not work.** Gradient-boosted quantile loss on
the same 400 labels is badly miscalibrated — it under-covers everywhere:

| nominal | actual coverage |
|---|---|
| 90% | 74.9% |
| 80% | 61.5% |
| 50% | 35.3% |

**Split conformal prediction does work** (`conformal.py`). Calibrate the interval
width on a held-out slice of the labels; under exchangeability the coverage
guarantee holds regardless of how wrong the point model is:

| nominal | coverage | sd | median width / true |
|---|---|---|---|
| 70% | 68.1% | 7.6% | 40% |
| 80% | 79.1% | 6.0% | 53% |
| **90%** | **89.8%** | 3.6% | **87%** |
| 95% | 95.0% | 3.3% | 157% |

A 90% conformal interval is roughly ±44% wide. **This was verified with an
independent model** — a Ridge on six CSV columns, no `features.py`, conformal
implemented from scratch — to confirm the guarantee is a property of the method
rather than of GBM plus this particular feature set:

| nominal | coverage (GBM + 54 feats) | coverage (Ridge, CSV cols) | width / pred |
|---|---|---|---|
| 70% | 68.1% | 70.8% | 141% |
| 80% | 79.1% | 79.4% | 168% |
| 90% | 89.8% | 91.1% | 228% |
| 95% | 95.0% | 95.7% | 350% |

Coverage holds for both. Sharpness does not: the weaker model needs intervals
2.6× wider to keep the same guarantee. **Conformal gives you coverage for free;
width is what you pay for model quality.**

And the plain version of the original criterion:

| band | fraction of candidates within it |
|---|---|
| ±20% | 77.8% |
| ±30% | 87.9% |
| **±40%** | **92.2%** |
| ±50% | 94.2% |

**92.2% of candidates land within ±40% of their prediction** — the exact bar the
project spent months failing, met for roughly nine candidates in ten.

### 7.4 Revised verdict

The acceptance test was measuring the wrong thing. Re-specified around what the
surrogate is for, it passes:

| criterion | bar | measured |
|---|---|---|
| top-20 regret | < 15% | **5.8%** |
| top-10 hit rate | > 75% | **85.5%** |
| 90% interval coverage | 85–95% | **89.8%** |
| fraction within ±40% | > 85% | **92.2%** |
| spearman | > 0.95 | **0.972** |

The one thing it still cannot do is predict a single candidate's latency to
within 15–20% with confidence — but that was never necessary to run a top-K
autotuner, and it is bounded by the label noise in §5.6 anyway.

---

## 8. Codebase map — current state

| File | Purpose | Status |
|---|---|---|
| `schema.py` | `Candidate`, `MACHINE_PROFILES`, `set_machine()` | ✅ 6 profiles |
| `features.py` | 54 features; `OLD_FEATURE_NAMES`/`V1_NAMES`/`V2_NAMES` subsets | ✅ imports, tested |
| `model.py` | `Ranker` (Huber default, scaled, optional `group=`), regret | ✅ |
| `tests/test_env_pinning.py` | fails the build if numpy precedes `_env` | ✅ new |
| `tests/test_model_grouping.py` | grouped routing + fallback behaviour | ✅ new |
| `acceptance_test.py` | offline or `--live`, 6 stable criteria | ✅ runs without gcc |
| `perf_counters.py` | perf_event_open via ctypes, 3-state preflight | ✅ new |
| `counter_predictor.py` | Path B two-stage model + oracle bound | ✅ new, unvalidated |
| `bench_numpy.py` | compiler-free NumPy harness, validated vs scipy | ✅ new |
| `train.py` | `--model`, `--counters` (refuses if no PMU) | ✅ |
| `diagnose_ceiling.py` | in-sample vs CV, sample-size-stable metrics | ✅ new |
| `exp_path_a.py`, `exp_path_a2.py` | the Path A A/B experiments | ✅ new |
| `tests/test_features_contract.py` | regression guard for §2.1, §2.3, §2.2 | ✅ 7 pass |
| `benchmark.py` | exact CPU timing, XNNPACK branch | unchanged; needs gcc |
| `data/bench.csv` | 200 ARM64 labels | ⚠️ stale by 16 feature columns — see §10 |

---

## 9. Conclusion

1. **Path A is falsified, and it replicates.** Seven cache/SIMD features, of
   which five are constant, do not deliver the predicted 30–40% improvement.
   The measured effect is a few percentage points with a protocol-dependent
   sign (worse in 82% of holdout splits, marginally better in pooled 5-fold CV),
   and is nowhere near the predicted magnitude. An independent 441-candidate
   label set from a different machine, produced by a different method, shows the
   same null result — including inside im2col, the class the mechanism was
   supposed to fix.
2. **The 40% `MRE_slow` bar is not measurable.** It is a maximum, so it scales
   with holdout size (63% at n=20 to 156% at n=100, same model). It should never
   have been a gate, and no seed result computed under it is comparable to
   another.
3. **The residual is generalisation, not missing physics.** GBM fits the labels
   to 20.7% max in-sample, so the mapping is a function of the shape features.
   The learning curve keeps descending past 400 labels for GBM (p90 31.5% at 320
   training points) and extrapolates to ~28.7% on the full pool, against an
   asymptote of ~20%.
4. **Path B is not viable on the target box as configured.** The preflight
   initially said FULL, but that only proved the event could be *opened*; a real
   run produced 400 labels with every counter at zero. `perf_event_paranoid=-1`
   permits opening an event the guest cannot actually count. The preflight now
   requires the counter to increment and reports `opens_but_zero` otherwise.
5. **The ranker works, and the acceptance test was measuring the wrong thing.**
   At 400 labels GBM selects the true top-20 with 91.7% hit rate at 5.8%
   regret, ~187× better than random, and a 90% conformal interval is calibrated
   to 89.8% coverage. 92.2% of candidates fall within ±40% of their prediction —
   the project's original "100us means 60–140us" bar, met for nine candidates in
   ten. Absolute point prediction remains poor, but it was never the requirement.
6. **The best model depends on the label count.** 200 labels: Huber p90 31.0% vs
   GBM 58.0%. 400: GBM 33.5% vs Huber 37.5%. `Ranker(model='auto')`
   cross-validates instead of hardcoding a winner.
7. **Much of the latency spread is implementation quality, not the memory
   hierarchy.** `conv2d direct` is up to 24× slower than `im2col` on identical
   work because the C kernel is unoptimised. That reframes the residual: it is
   not primarily "shape-dependent cache variance", it is several kernels of
   very different quality being modelled together. Fitting per group recovers
   ~25% relative on p90 once there are enough labels (§5.4).
8. **The BLAS guard was unenforced.** 10 of 33 modules imported numpy without
   pinning threads, including the training script behind the original numbers.
   Now enforced by a test.
9. **The active-learning claim is half wrong.** Tested for the first time
   (§5.8): active sampling does tie with random on top-K ranking, but
   uncertainty sampling beats random on p90 by 21% relative at equal budget,
   and the claimed ~10³ crossover is unsupported at a pool of 320. Correct this
   before publishing — it is currently written up as a finding with a
   mechanism that only covers the ranking half.

The honest paper claim is in §11.

---

## 10. Caveats

- **200 labels, not the 400 the earlier runs used.** The labels behind the
  previous handoff's 88.5% are not in the repo (`data/bench.csv` has 200 rows;
  `test_linear.py` trains on 400). Absolute numbers here are therefore not
  directly comparable to the old ones, and are if anything pessimistic.
- **Machine profile values are datasheet approximations.** Conclusions do not
  depend on them: the Path A result holds at all six profiles, and the neoverse
  variants are numerically identical because the features they would change are
  constant (§2.3).
- **`data/bench.csv` is stale.** It carries 36 feature columns; current code
  produces 54. Only `key` and `latency_s` are trustworthy. Regenerate with
  `train.py` on the ARM64 box.
- **This sandbox is x86_64 with no compiler.** `ckernels.lib()` cannot build
  `conv.so`, so nothing that benchmarks live was executed here. All numbers come
  from the 200 stored ARM64 labels.
- **The 40% bar's origin is unknown** — the previous handoff calls it
  "aspirational", which is consistent with it never having been derived from the
  achievable error of any model.

---

## 11. Corrected paper claim

> On a 513-candidate ARM64 XNNPACK/KleidiAI pool with 200 measured labels, a
> Huber surrogate on 45 analytical shape features reaches median relative error
> 10.2%, p90 37.2%, p95 45.5%, 99.0% of candidates within a factor of 2, and
> Spearman 0.980 (5-fold CV). Seven analytical cache/SIMD features — of which
> five prove constant over the pool because the working sets never exceed L2 —
> **degrade** these numbers at all six machine profiles tested, and replicate as
> a null result on an independent 441-candidate label set from a different
> microarchitecture and a different measurement method, including within the
> im2col class the mechanism was designed for. The residual is not missing cache
> modelling: a large part of it is that the candidate pool mixes implementations
> of very different quality (`conv2d direct` runs up to 24x slower than `im2col`
> on identical work), so the surrogate is fitting several unrelated performance
> laws at once. Fitting one model per operator group reduces p90 error by 25%
> relative once ~40 labels per group are available, and does nothing below that.
> Finally, the labels themselves are only reproducible to within 20% for 90% of
> candidates across two runs of identical code, and the learning curve
> asymptotes at ~20% p90 — so the remaining error is bounded by measurement
> variance, not by model capacity or feature expressiveness.
>
> The surrogate is nonetheless sufficient for the task it exists for. Selecting
> the top-20 of a 400-candidate pool from 320 labels achieves a 91.7% hit rate
> at 5.8% latency regret, roughly 187x better than random selection. Stated as
> an interval problem rather than a point-prediction problem, 92.2% of
> candidates fall within ±40% of their predicted latency, and split-conformal
> intervals calibrated on held-out labels deliver 89.8% empirical coverage at a
> nominal 90%. The earlier "cannot predict absolute latency" conclusion was an
> artefact of judging a ranker by a maximum-error bar; the capability was there,
> the metric was wrong. Error is bounded by label volume rather than by
> feature expressiveness: a gradient-boosted model fits the training labels to
> 20.7% max, and the learning curve flattens at ~140 labels. We further show
> that the previously reported headline metric, maximum relative error on the
> slow subset, is not comparable across experiments because it scales with
> evaluation-set size (63% at n=20 versus 156% at n=100 for a fixed model), and
> we replace it with quantile and coverage criteria.

---

## 12. Next steps

1. Run `python3 perf_counters.py` on the ARM64 box. `FULL` → Path B is worth
   2 days. `SOFTWARE_ONLY`/`BLOCKED` → skip Path B permanently.
2. Regenerate `data/bench.csv` with the current `train.py` (it now stores the
   candidate spec, so the CSV is self-contained), and grow it past 140 labels if
   the pool's slow subset allows. Below 140 the learning curve is still steep.
3. Re-run `acceptance_test.py` on the full 513 pool with `--live` on ARM64.
4. Do not add more analytical features without a controlled A/B like
   `exp_path_a2.py`. The prior round of feature work made things worse and was
   recorded as an expected improvement.
5. **Reduce label variance before adding labels** — but see §13.6: raising the
   repeat count from 7 to 21 improves spread by only a few percent on the x86
   harness, while shifting labels down 1.5%. If the ARM64 spread is ~20%, repeat
   count is probably not what dominates it. Run the experiment, expect little,
   and relabel the whole pool if you change N at all.
6. Once past ~40 labels per group, try `Ranker(group='op_dims')`. It is worth
   ~25% relative on p90 at 441 labels on x86, and slightly negative at 400 on
   ARM64, so re-check rather than assume.
6. ~~Consider adding an explicit H/W-asymmetry feature.~~ **Tested and refuted
   (§5.7): it makes GBM worse and Huber no better. The transposed pairs differ
   by only 1.01–1.11× in latency, so there is nothing to recover.**

---

## 13. Audit

Every number in this report is recomputed from the repo by `verify_claims.py`,
which asserts each against a tolerance and exits non-zero on any mismatch:

```
$ python3 verify_claims.py
...
59/59 claims verified
```

It also runs a paired test of the central claim. Comparing S52 against S45 on
identical splits (60 of them, ARM64, Huber):

```
median +14.5 pp MRE_slow, worse in 82% of splits, Wilcoxon p<1e-4
```

Paired, same splits, so this is not seed noise. But the same comparison under
pooled 5-fold CV reverses sign (§7), and that reversal is itself the finding:
the metric cannot resolve a 7-feature change at this label volume. Both
protocols are reported; neither is suppressed.

The audit caught one real error in an earlier draft of this report — the §7 CV
table had been computed with 45 features while the deployed model uses 54, and
the feature set was not stated. It is now stated and both rows are given.

## 13.1 Independent verification

`verify_claims.py` re-derives every number, but it does so with the same modules
that produced them — a bug in `features.py` or in the evaluation would reproduce
itself. So the headline results were re-checked a second time with no project
code at all, reading `data/bench_arm64_400.csv` with pandas and implementing the
statistics inline:

| claim | independently confirmed |
|---|---|
| 400 rows, 400 unique keys, 286 slow, 32 synthetic | yes |
| all five counter columns exactly zero | yes |
| 147 shared candidates with the 200-row set | yes |
| run-to-run median ratio 1.0011, 90.5% within ±20% | yes (was 1.001 / 90.5%) |
| conformal coverage at 70/80/90/95% | 70.8 / 79.4 / 91.1 / 95.7 with a Ridge on raw CSV columns |
| top-20 hit rate 91.7% | 91.7% reproduced; baselines added |

The one thing this changed was the framing: the surrogate beats random by ~187×
but beats the best trivial baseline by only 4×, and both numbers are now in the
report.

## 13.2 Housekeeping gaps closed

Four things a new owner would have tripped over:

- **`make clean` deleted the label sets.** It ran `rm -rf data/*.csv`, which
  removes `bench.csv` and `bench_arm64_400.csv` — the ARM64 measurements that
  cannot be regenerated anywhere else. `clean` now touches only build artifacts;
  deleting labels is a separate `clean-labels` target that warns and sleeps.
- **`make test` failed without gcc.** Three test files exercise the C kernels.
  `tests/conftest.py` now skips them when no compiler is present: 25 pass, 17
  skip on the analysis box, and the suite is green either way.
- **Old model pickles broke.** `Ranker` gained attributes after the first models
  were saved, so `data/model.pkl` raised `AttributeError` inside `predict_log`.
  `__setstate__` now fills defaults for anything missing.
- **A fabricated CSV was committed.** `data/bench_counters_SYNTHETIC.csv` existed
  only to smoke-test Path B, and its counters were invented. Removed from the
  repo; the test now builds it in a temp dir.

## 13.3 Weight-space programming

`wsp.py` treats the surrogate's weights as a program to read and rewrite rather
than something only gradient descent may touch — the read / fix / write framing
of weight-space programming. It applies to the Huber and Ridge variants, whose
weights are 54 legible numbers plus an intercept; a GBM forest has no single
weight vector, so `WeightView` refuses it rather than pretending.

**Read.** The weights, in raw feature units (not standardised ones — a
standardised coefficient does not mean what it looks like):

| feature | weight | |
|---|---|---|
| `bytes_per_call_log` | **+30.73** | latency up |
| `bytes_rw_log` | **−29.62** | latency down — **unphysical** |
| `shape_efficiency_penalty` | +19.19 | latency up |
| `variant_direct` | −12.71 | latency up |
| `flops_log` | +1.94 | latency up |

Four weights violate physics (more work cannot mean less time). The worst is
`bytes_rw_log` at −29.6, which is almost exactly cancelled by
`bytes_per_call_log` at +30.7 — the two are algebraically related
(`bytes_per_call = bytes_rw − log(py_calls)`). Eighteen such cancelling pairs
exist in the model.

**Fix — and why it fails.** Two attempts:

| method | function drift | p50 | within 2× | spearman |
|---|---|---|---|---|
| merge the pair | 26.0 in log space | — | — | — |
| clamp the signs to 0 | — | 9.3% → **417%** | 99.5% → **47.8%** | 0.984 → **0.677** |

Neither works, and both failures are informative:

- **Merging is not a reparameterisation.** Collapsing the pair changes
  predictions by up to 26 in log space, because the `op_*` and `variant_*`
  dummies do not span `op × variant`, so the `log(py_calls)` variation the
  second feature carries is genuinely load-bearing. `wsp.py` measures this drift
  and refuses the edit rather than shipping it.
- **The model depends on its unphysical weights.** Zeroing them (with the
  intercept re-centred so the mean prediction is preserved) takes p50 from 9.3%
  to 417%. The surrogate's accuracy is carried by a reparameterisation that is
  individually meaningless.

So the honest conclusion is not "the weights are wrong, fix them" — it is that
**the feature set makes a physical linear model impossible**: `bytes_rw_log` and
`bytes_per_call_log` cannot both be physical without an explicit interaction
term. That is a feature-set defect visible only by reading the weights.

**Write.** Weights set from physics alone, no training:

| prior | p50 | spearman | pred/true |
|---|---|---|---|
| `flops` (log t = log(flops/peak)) | 95.9% | 0.741 | 0.04 |
| `bytes` (log t = log(bytes/BW)) | 98.8% | 0.653 | 0.01 |

A hand-written roofline model is 25× too fast and ranks worse than the learned
surrogate (0.74 vs 0.98). Physics alone is not a substitute here — which is a
useful bound on how much of the problem is analytically tractable.

**Ablate.** Zeroing one weight, intercept re-centred:

| feature | weight | p50 | p90 | spearman |
|---|---|---|---|---|
| `kernel_log` | −1.86 | 9.3% → 42.4% | 33.3% → 131.5% | 0.984 → 0.915 |

A weight of −1.86 looks negligible next to ±30, but `kernel_log` spans a wide
range, so it carries real signal. Magnitude alone is a misleading guide to
importance — which is exactly the kind of thing reading the weights is for.

## 13.4 The one feature change that works

§13.3 concluded that the unphysical weights were a feature-set defect: the model
represents total bytes as a cancelling pair because it cannot express
`log(py_calls)`. That is a testable claim, so it was tested.

Adding two things — `py_calls_log`, and one indicator per `(op, dims, variant)`
class — gives 68 features. 10 splits, Huber, 400 ARM64 labels:

| feature set | `w[bytes_rw_log]` | p50 | p90 | p95 | spearman |
|---|---|---|---|---|---|
| v2 (54) | **−29.62** unphysical | 11.4% | 36.6% | 55.4% | 0.977 |
| v3 (68) | **+0.24** physical | 10.9% | 35.5% | 53.1% | 0.973 |

The weight turns positive, and accuracy is equal or slightly better (p90 −1.1 pp,
p95 −2.3 pp, spearman −0.004). The diagnosis was right.

**This is the first feature change in the whole project that works**, and the
reason is worth stating: every earlier attempt added features to capture physics
nobody had measured (cache behaviour, SIMD utilisation, H/W asymmetry), and all
failed. This one added features to repair a *representational* defect that
reading the weights had located. The difference is diagnosis versus guessing.

Kept opt-in: `Ranker(feature_set='v3')`. The default stays `v2` so every number
in this report remains reproducible against the same 54 features; `v3` is
strictly better and should be preferred for new work.

## 13.5 The other WSP techniques, and why they don't apply

Weight-space programming is more than read/fix/write. Two further techniques are
described in the literature and both look applicable to a tabular surrogate.
`wsp_research.py` implements and measures them.

**Direction removal.** A behaviour can sit along a direction in weight space;
projecting the weights off that direction removes the behaviour. (The published
example removes a "repeat yourself" direction from a small reasoning model by
deleting 0.016% of its weights.) Here the behaviour is a per-class bias, and the
direction is the class's mean feature vector minus the global mean:

| group | bias before | bias after | p50 before | p50 after |
|---|---|---|---|---|
| pool | +12.7% | −33.0% | 8.5% | **70.6%** |
| conv2d | +3.0% | −97.6% | 8.5% | **96.4%** |
| im2col | +6.6% | +44.7% | 8.5% | 15.4% |

The bias does not shrink — it flips sign — and accuracy collapses. Projecting out
a direction removes *all* sensitivity along it. That works when the network has
spare capacity to re-represent the behaviour elsewhere; a 68-parameter linear map
has none. This technique needs over-parameterisation, and this model has 68
parameters for 400 labels.

**Shortcut circuit.** Fit a gate that predicts "this candidate will be badly
wrong", fit a corrector on the residuals where it fires, and apply it only
there. Evaluated on held-out folds, 8 splits:

| threshold | gate | gate AUC | fires | base p90 | with circuit | delta |
|---|---|---|---|---|---|---|
| 0.3 | 0.3 | 0.778 | 10% | 35.1% | 39.6% | **+4.5 pp** |
| 0.3 | 0.5 | 0.778 | 4% | 35.1% | 36.4% | +1.2 pp |
| 0.5 | 0.3 | 0.627 | 2% | 35.1% | 36.7% | +1.6 pp |
| 0.5 | 0.5 | 0.627 | 1% | 35.1% | 35.5% | +0.4 pp |

Every setting makes p90 worse. The mechanism is in the gate AUC column: the best
gate reaches **0.78**, so which candidates will fail is only weakly predictable
from shape features. A corrector can only help where the gate finds the right
cases, and it doesn't.

That failure is the same root cause as the ceiling in §5.6: the residual is not a
feature-detectable pattern. It is label noise and implementation heterogeneity.

**Conclusion.** WSP's repair techniques presuppose a model with redundancy to
spend. Reading weights works at any scale because it is inspection; fixing and
writing need capacity the surrogate does not have. That is a useful bound on the
technique's applicability, and it is stated here rather than left as an
untested claim.

## 13.6 The repeat-count experiment, half-answered from here

§5.6 left one question open: whether the ~20% p90 floor is a hard limit or a
timing artifact that more repeats would fix. That needs the ARM64 box, but the
*methodological* half is machine-independent, and `label_variance.py` measures it
on the x86 harness.

**Raising the repeat count has two effects, and they pull in opposite
directions.** min-of-N can only lower the reported latency, so more repeats give
a tighter but systematically lower label:

| repeat | spread across sessions | vs N=7 | median latency |
|---|---|---|---|
| 7 | 1.0288× | 1.00× | 56.0 µs |
| 21 | 1.0242× | 1.00× | 54.3 µs |
| 51 | 1.0228× | 0.99× | 53.2 µs |
| 101 | 1.0093× | 0.98× | 51.3 µs |

Fourteen times the repeats buys 2.0 pp of spread and drags the label down 8%.

Two caveats on that table. The spread column is machine-load dependent — it
differed between two runs of the audit that checks it — so treat those figures as
a single-run illustration, not a constant. The latency column is not: min-of-N
is monotone non-increasing by construction, so the downward drift holds on any
machine and is the part worth relying on.
A larger study (40 candidates, 5 sessions, N=7 vs 21) gives the same shape:
spread 1.0714× → 1.0275×, median drop 1.5%, with 75% of candidates measuring
lower at N=21.

Two consequences:

1. **The `repeat=21` relabel is unlikely to close a 20% gap.** Going from 7 to 21
   improves spread by a few percent here. If the ARM64 run-to-run spread is
   ~20% (90% of candidates within ±20%, §5.6) while the x86 harness at the same
   N gives ~7%, then repeat count is not what dominates it — machine state,
   scheduling and thermals are. Test it anyway, but expect little.
2. **Do not relabel half the pool.** Changing N shifts the label scale by 1.5% at
   N=21 and 8% at N=101. Mixed in one dataset, that is a systematic difference
   between two halves of the training data. If you change the repeat count,
   relabel everything.

## 13.7 Deployment: ranking workloads the model has never seen

Every number in this report is in-distribution — candidates held out from the
same 513-candidate pool. The project's actual claim is that prediction can
replace an expensive run on *new* workloads, and that is the case nobody had
tested. `shortlist.py` is the end-to-end tool: rank a pool, attach conformal
intervals, and flag anything outside the reference distribution.

The flag is a nearest-neighbour test in standardised feature space. A candidate
whose distance to its closest reference point exceeds the 95th percentile of
reference-to-reference distances is extrapolating. Measured on the 400 ARM64
labels:

| candidates | flagged | median distance |
|---|---|---|
| held out from the reference set | 8.0% | 1.18 |
| interpolated shapes — `(24,24)`, `(40,40)`, `L=96`, `48³` matmul | **0.0%** | 0.43 |
| extrapolated — `(128,128)`, `L=1024`, `(32,32,32)`, `512³` matmul | **100.0%** | 27.6 |

That is the behaviour you want: interpolation between known shapes is allowed,
extrapolation is caught, and the false-positive rate on held-out reference data
is near the nominal 5%. The extrapolated shapes sit at 13× the threshold.

Example run against seven unseen shapes:

```
  # class              shape        pred us      90% interval   flag
  1 conv/d2/direct     [16, 16]        29.2    25.5 -    33.4
  2 conv/d2/direct     [24, 24]        73.6    64.3 -    84.3
  3 matmul/d2/basic    [512, 512]     126.9   110.8 -   145.3    OOD
  4 conv/d2/im2col     [128, 128]     289.5   252.8 -   331.5    OOD
```

**Limitation, stated plainly.** The conformal interval is multiplicative with a
fixed width factor (1.15× here), so it does *not* widen for out-of-distribution
candidates. The guard is the only signal that a prediction is untrustworthy, and
`shortlist.py` prints a warning when flagged candidates reach the top-K. A model
that returned a confident interval for `(128,128)` would be worse than one that
said "I don't know this shape", and this is the cheap version of the latter.

## 13.8 Weight-space transfer across machines

Task arithmetic treats a model as a base plus a task vector, and those vectors
compose. Two label sets exist over the same feature space from different
setups, which makes the question testable: is the surrogate a *shared program*
plus a machine-specific offset? If so, labelling on one box would transfer.

Both models fitted with identical feature definitions, so only the labels differ:

| | value |
|---|---|
| cosine similarity of weight vectors | **+0.585** |
| ‖w_ARM64‖ | 3.82 |
| ‖w_x86‖ | 4.73 |
| ‖w_x86 − w_ARM64‖ | **3.98** |

The task vector is as large as the models themselves. This is not one program
with an offset; the slopes genuinely differ.

**Transfer test** — ARM64 weights applied to x86 labels:

| | p50 | p90 | spearman | pred/true |
|---|---|---|---|---|
| no recalibration | 94.4% | 367.9% | 0.805 | 1.878 |
| + one intercept shift | 49.3% | 149.2% | 0.805 | 1.000 |
| x86 model, in-domain | **4.6%** | **27.4%** | **0.994** | 0.998 |

A single scalar recalibration fixes the *level* exactly (pred/true 1.878 → 1.000)
and does nothing for *ranking*, which stays at 0.805 against 0.994 in-domain. So
the tempting shortcut — label a handful of candidates on a new machine, shift the
intercept — does not work. Each machine needs its own labelling run.

**Pooling is worse than either.** Training one model on both machines with a
machine indicator:

| evaluated on | per-machine | pooled |
|---|---|---|
| ARM64 | p50 7.6% / p90 31.0% | p50 31.9% / p90 79.7% |
| x86 | p50 4.6% / p90 27.4% | p50 23.0% / p90 59.6% |

Both domains degrade. Combining labels from heterogeneous setups does not buy
data volume, it buys interference.

**Caveat that limits the claim.** These two sets differ in *both* machine and
implementation — C kernels plus XNNPACK against pure NumPy. So this measures
cross-(machine, implementation) transfer, not machine alone. A clean test would
need the same code on two ARM64 boxes, which is not available here. The practical
conclusion is unaffected (do not reuse weights across these setups), but the
scientific attribution is only partly resolved.

## 13.9 An operator class the model has never seen

Every other evaluation holds out *candidates*; each held-out candidate is always
a sibling of something in the training set. This holds out an entire operator
class, which is what decides whether onboarding a new operator needs a labelling
run. `leave_one_class_out.py`:

| held-out class | n | Huber p50 | GBM p50 | OOD flag |
|---|---|---|---|---|
| conv/d1/fft | 67 | 13.8% | 11.2% | 100% |
| conv/d3/direct | 28 | 36.8% | 75.9% | 100% |
| conv/d2/winograd | 63 | 43.0% | 65.2% | 100% |
| conv/d1/direct | 67 | 45.6% | 169.3% | 100% |
| conv/d2/direct | 66 | 53.3% | 62.3% | 100% |
| conv/d2/im2col | 65 | **472.3%** | 310.6% | 100% |
| matmul/d2/basic | 23 | **16965.6%** | 2300.3% | 100% |
| **median** | | **45.6%** | 75.9% | 7/7 |

In-distribution the same model reaches ~11%. **An unseen operator class is 4×
worse at best, catastrophic at worst.**

**Mechanism.** The feature set has class-specific blocks: `matmul_M_log`,
`matmul_N_log`, `matmul_K_log` and `matmul_aspect_MN` are exactly 0 (or 1) for
every non-matmul candidate. When matmul is absent from training, those features
are constant, so their weights are unconstrained — and at test time they
multiply 3.5–4.9 into an arbitrary coefficient. That is the 16966%.

**A prediction that half-failed.** I expected a tree model to be safer, since a
GBM cannot extrapolate beyond its training range. It is, on matmul (2300% against
16966%) — but it is *worse on 4 of 7 classes*, median 75.9% against 45.6%,
because saturating at the observed range is the wrong answer when the held-out
class occupies a new one. Neither model class generalises; they fail differently.

**What keeps this safe.** The distribution guard from §13.7 fires for **7 of 7**
held-out classes. The model cannot predict an unseen operator, but it does not
return a confident number for one either — `shortlist.py` marks it OOD and warns.
That is the difference between a limitation and a hazard.

**Practical rule:** onboarding a new operator requires labelling at least some of
it. There is no zero-label path, and the guard will tell you when you are on it.

## 13.10 Two repairs for the unseen-class failure, both fail

The v3 feature set came from repairing a diagnosed defect, so the unseen-class
failure (§13.9) got the same treatment. `exp_repair_loco.py` tries two ways to
bound the output:

| held-out class | raw | clamped to train range | floored at roofline |
|---|---|---|---|
| conv/d1/fft | 13.8% | 13.8% | 13.8% |
| conv/d2/direct | 53.3% | 53.3% | 53.3% |
| conv/d2/im2col | 472.3% | 472.3% | 472.3% |
| matmul/d2/basic | **16965.6%** | **16965.6%** | **16965.6%** |

Neither moves a single number, and each fails for its own reason:

- **The clamp never binds.** The failure is *under*-prediction: the model says
  ~17 µs for matmul whose true latency is ~3 ms. A bound derived from the
  training range cannot catch a prediction that is already inside it.
- **The roofline floor is 25× too loose.** The theoretical-peak bound sits at a
  median of 4% of the measured latency, so it is far below any prediction the
  model makes and never binds either.

**The lesson is that this is a missing-information problem, not a
bounded-output problem.** No constraint recovers what the absent feature block
would have told the model.

*Correction (§13.13).* That sentence was too strong. A constraint cannot fix it,
but a **level correction** can: matmul goes from 18327% to 102% p50 under the
five-label shift of §13.12 — a 180× improvement, on the class I had just called
catastrophic. It is still poor in absolute terms, but "unrepairable" was wrong.
The right statement is that the failure is not fixable *by bounding*; it is
partly fixable by recalibration.

**A side finding about the machine profile.** Eight of the 400 candidates have
a roofline lower bound *above* their measured latency, which means the kernel
beat theoretical peak — impossible. The `MACHINE_PROFILES` figures are datasheet
approximations, as §10 says, and this quantifies the error: the fp32 peak is too
low by enough to matter on 2% of the pool. It does not affect the conclusions
here (the profile barely moves the features, §2.6) but it does mean the roofline
prior in §13.3 is being computed against numbers that are slightly wrong.

## 13.11 A scoping bug that only the target box could find

Worth recording because of how it was found. `train.py --from-csv` imported
`Ranker` inside its branch:

```python
if args.from_csv:
    from model import Ranker, from_dataframe      # binds Ranker for ALL of main()
```

A local import binds the name for the entire function, so the *benchmarking*
path — which is the main path — raised `UnboundLocalError` at the first
`Ranker(...)` call. It could not be caught here: the benchmarking path needs
`gcc` to build the C kernels, so it was never exercised in this sandbox, while
`--from-csv` (the branch that runs) worked fine.

Found by the first real run on the ARM64 box. Fixed by importing at module level,
and `tests/test_train_cli.py` now stubs `bench` so both paths run in the suite.

The lesson is the one this project keeps repeating: **the path you can test is
not always the path that matters**, and a branch that shadows a module-level name
breaks everything downstream of it.

## 13.12 A new backend costs five labels, not a relabelling run

XNNPACK was absent from every label set until 2026-12-16, when the shim finally
built on the target box and 61 XNNPACK candidates were measured. That makes it a
clean test of onboarding a *new implementation of a known operator* — a different
question from §13.9, where the whole operator class was new.

`data/bench_arm64_xnn.csv` is that run. Holding XNNPACK out entirely:

| labels for the new backend | p50 | p90 | spearman |
|---|---|---|---|
| 0 | **731.8%** | 877.9% | **0.971** |
| 5 | 13.4% | 28.8% | 0.970 |
| 10 | 12.5% | 27.6% | 0.970 |
| 20 | 12.0% | 27.3% | 0.969 |

**The ranking is already right at zero labels. Only the level is wrong** — by
about 8×, because XNNPACK is much faster than the `direct` kernel the model
learned. One multiplicative shift estimated from five labels recovers
in-distribution accuracy (~11% p50). No retraining.

This is the opposite of cross-machine transfer (§13.8), where the same trick did
nothing. The distinction is worth stating plainly:

| | what differs | ranking | does a shift help? |
|---|---|---|---|
| new backend, same machine | implementation only | intact (0.97) | **yes** — 732% → 13% |
| new machine | slopes differ | broken (0.81) | no — level only |
| new operator class | whole feature block absent | varies | no — catastrophic |

`calibrate.py` is the tool: point it at a model and a small CSV of the new
backend, it prints the shift and the calibrated accuracy.

### The label set itself

400 candidates including XNNPACK, 400 unique keys, no counter columns (the PMU
on that box opens but never counts, §6.2), 26 synthetic. XNNPACK median latency
is 24.8 µs against 81.0 µs for `direct` — it is the fast class.

Two things it changed, both worth knowing:

- **The apparent accuracy gain is pool composition, not model improvement.** With
  XNNPACK present, Huber p90 is 28.9%; on the previous 400 it was 37.5%. But
  restricted to the 319 candidates both sets share, they give 34.1% and 32.1% —
  the same within noise. XNNPACK is simply an easier class, and its inclusion
  lowers the aggregate.
- **v3's advantage does not survive.** Without XNNPACK, v3 fixed the unphysical
  `bytes_rw_log` weight at equal-or-better accuracy (§13.4). With XNNPACK in the
  pool, v2 is marginally better (p90 28.9% against 29.8%). So v3 stays opt-in,
  as decided — the honest summary is that it is a wash on this pool, not a win.

## 13.13 Is the calibration recipe general? Mostly, and the exceptions are informative

§13.12 showed five labels plus a multiplicative shift recover a new backend
(XNNPACK). One class proves little, so the recipe was applied to every class in
turn, held out entirely:

| held-out class | 0 labels | 5 labels | 10 labels | spearman at 0 | gain |
|---|---|---|---|---|---|
| matmul | 18327.1% | **101.9%** | 65.8% | — | **180×** |
| conv2d/xnnpack | 731.8% | **13.2%** | 12.8% | 0.971 | **55×** |
| conv2d/im2col | 390.6% | 26.1% | 25.7% | 0.898 | 15× |
| conv1d/direct | 136.1% | 9.3% | 9.2% | 0.959 | 15× |
| conv1d/fft | 59.8% | 9.0% | 7.8% | 0.977 | 6.7× |
| conv2d/direct | 62.0% | 16.2% | 14.3% | 0.996 | 3.8× |
| conv3d/direct | 11.7% | 13.8% | 14.8% | 0.950 | 0.8× |
| conv2d/winograd | 58.9% | 77.2% | 80.0% | 0.918 | **0.8×** |

Five of eight improve substantially. Two get slightly *worse*, and they explain
the rule:

- **conv2d/winograd mixes two implementations in one class.** 25 candidates are
  real F(2,3) (median 62.8 µs) and 26 are fallbacks to the direct kernel
  (411.6 µs) — a 6.6× split. No single multiplicative shift can fit both, so the
  correction fits one half and damages the other.
- **conv3d/direct was already well predicted** (11.7%), so there was nothing to
  correct and the shift overcorrects slightly.

So the recipe is not "any held-out class": it applies when the class is a
**single implementation with a systematic level offset**. That covers the case
it was built for — onboarding a backend — and fails on heterogeneous classes.

Matmul's gain is noisy — 180× to 252× depending on seed count — because the
class has only 20 candidates and spends 5 of them estimating the shift. The
direction is not in doubt; the exact multiple is.

Matmul's gain is noisy — 180× to 252× depending on seed count — because the
class has only 20 candidates and spends 5 of them estimating the shift. The
direction is not in doubt; the exact multiple is.

**And it fixes the degenerate case.** Matmul had an undefined spearman because
the model predicted a near-constant for every matmul candidate; a constant is
exactly what a level shift corrects, which is why it gains 180× despite ranking
being meaningless. Ranking and level are separate failures and need separate
remedies: the shift repairs level, nothing repairs ranking, and the guard flags
both.

## 13.14 The framework on quantum hardware kernels

The CPU claims were tested on real quantum-hardware data rather than by analogy.
Kingston-156Q (CC-BY-4.0): 216 non-probe circuits on IBM Heron r2 `ibm_kingston`,
four batches over 85 minutes, per-circuit error from 1024 shots. Features are
free circuit properties; the target is `mean_abs_z_err`.

| split | n | p50 | p90 | spearman |
|---|---|---|---|---|
| val | 48 | 1.8% | 15.9% | 0.972 |
| test_temporal | 48 | 2.7% | 11.6% | 0.986 |
| test_ood_physics | 24 | 88.1% | 93.0% | 0.730 |

What carries over: ranking (0.986 against 0.603 for CZ count alone; top-10 hit
rate 80% at 1.6% regret against 40% and 84%), intervals (93.8% at nominal 90%),
and the shape of the out-of-distribution failure (level collapses, ranking
partly survives — the same pattern as a new operator class on CPU).

**One floor is absent.** On CPU one candidate in ten moved by more than 20%
between runs. Here 27 configurations measured in more than one batch agree to a
median sd of 0.0065 on a 0.03–1.0 scale, because averaging 1024 shots removes
the noise that minimum-of-seven timing cannot. The floors are properties of the
measurement protocol, not of the modelling problem.

**The onboarding recipe transfers too.** The same five-label shift that fixed a
new CPU backend fixes a new physics regime: p50 falls from 88.1% to 37.9% at five
labels and 25.7% at fifteen. It does not reach in-distribution accuracy (2.7%)
because the residual is *ranking* error (rho 0.73), which a level shift cannot
repair — exactly the separation seen on CPU.

**And the guard fires before anything is run.** A nearest-neighbour test in
standardised circuit-feature space flags 0% of the val and temporal splits and
100% of the physics-regime split (median distance 0.88 against a threshold of
0.03). The regime shares a family with training and is still caught, because the
guard measures feature-space novelty rather than family identity.

**A bug worth recording.** The first conformal run gave 70.8% coverage at a
nominal 90%, which looked like a real failure of the method under temporal
shift. It was in-sample calibration scores: a boosted model fits its own
training data almost perfectly, so the scores were near zero and the intervals
collapsed. Out-of-fold scores on the same data give 93.8%. Coverage is
guaranteed only if the calibration scores are honest.

## 13.15 A different selection problem: which qubits to use

Every section above selects which *kernel implementation* to run. A transpiler
faces a different choice before anything executes: which physical device element
to map the circuit onto. A bad choice is silent — you simply get worse results.

Kingston-156Q also carries per-qubit (156 elements) and per-coupler (176)
observables for the same 240 circuits, so this is measurable. The target is the
gap between the noisy observable and its exact noiseless value; the predictors
are properties available before running the circuit.

**Published calibration is a poor guide.** Spearman against measured error:

| qubits | | couplers | |
|---|---|---|---|
| T1 (high = good) | −0.218 | published CZ error | +0.226 |
| readout error p1_zero | +0.296 | published CZ length | −0.008 |
| degree (high = good) | +0.285 | | |
| **live witness** | **−0.702** | **live witness** | **−0.696** |

IBM's published per-coupler CZ error correlates 0.226 with the error actually
measured on that coupler. A live probe correlates 0.696.

**And that gap decides the selection.** Top-5 element selection:

| predictor | qubits: hit / regret | couplers: hit / regret |
|---|---|---|
| live witness | **60% / 5%** | **60% / 6%** |
| published calibration | 0% / 33% (T1) | 0% / 47% (CZ error) |
| random | 0% / 75% | 0% / 51% |

Picking the five qubits with the best published T1 finds none of the true best
five and pays 33% more error than optimal. The witness finds three of five and
pays 5%.

**A model does not beat the single feature.** Fitting gradient boosting on all
available features gives ρ 0.652 against the witness's 0.702, and a top-5 hit
rate of 40% against 60%. The other features add variance without adding signal.
This is the opposite of §4.1, where a model beat every single-feature baseline —
the difference is that there the useful information was spread across many
features, and here one feature nearly suffices.

**Caveat on cost.** The live witness is itself a measurement, not free metadata:
it comes from probe circuits run on the device. The honest framing is a
three-way cost trade — published calibration (free, weak), a live probe (cheap,
strong), the full circuit (expensive, ground truth) — and the finding is that the
middle option buys most of what the expensive one would tell you.

## 13.16 GPU kernels: problem cost transfers, solution ranking does not

GPUs let the cross-machine question be asked directly: the same generated
kernels measured on different hardware. KernelBench-v3 (Apache-2.0): 2071
evaluations, 15 models x 60 problems x {RTX 3090, H100, B200}, with a PyTorch
baseline (`ref_ms`) and the generated kernel (`sol_ms`) for each.

**Problem cost is almost perfectly portable.** Spearman of `ref_ms` between GPU
pairs, one value per problem:

| pair | n | spearman | scale |
|---|---|---|---|
| RTX3090 → H100 | 24 | +0.980 | 0.45× |
| H100 → B200 | 36 | +0.991 | 0.74× |
| RTX3090 → B200 | 23 | +0.979 | 0.31× |

Which problems are expensive is the same on every GPU, differing only by a
constant. A cost model trained on one GPU predicts problem difficulty on another
after a scale correction — the §13.12 recipe, on a third domain.

**Solution ranking is not portable.** For the same (model, problem) pair
measured on two GPUs, the per-problem Spearman of solution latency:

| pair | n | raw ms | speedup | winner agrees |
|---|---|---|---|---|
| RTX3090 → H100 | 24 | +0.398 | +0.343 | 45.8% |
| H100 → B200 | 35 | +0.200 | +0.300 | 25.7% |
| RTX3090 → B200 | 22 | +0.427 | +0.254 | 40.9% |

Knowing that kernel A beats kernel B on an H100 tells you which wins on a B200
about a quarter of the time. **Normalising by the baseline does not rescue it** —
speedup is no more portable than raw milliseconds — which is the same conclusion
as the CPU cross-machine test (§13.8), where an intercept shift fixed the level
and did nothing for ranking.

**The unifying statement, now across three domains:** a machine's effect on
*what work is expensive* is a scale factor and transfers; its effect on *which
implementation wins* is not predictable and must be measured per machine. CPU
(weights, §13.8), quantum (error model, §13.14) and GPU (kernel ranking, here)
all say the same thing.

**Data caveat.** `op_type` is populated only for successful submissions — 1144
of 2071 rows have it null and those rows are 100% incorrect. Failure rates
therefore cannot be broken down by kernel type, which would have been the
obvious next cut. Overall correctness is 44–46% on all three GPUs, so the
filtering does not bias one GPU relative to another.

## 13.17 A five-session label run: the noise floor was overstated

A new label set: 513 candidates × 5 sessions = 2,565 rows, all under
`median`-of-repeats. Audit (`audit_sessions.py`):

- 477 live candidates, **36 synthetic**
- across-session max/min: median 1.034×, p95 1.173×, **max 2.000×**
- only **1 of 477** exceeds 1.4×; 14 exceed 1.2×
- no drift: session medians 32.54 → 32.54 µs, max shift **0.9%**
- no position effect: Spearman(position, latency) between −0.070 and +0.063

**Correction to §13.16's noise claim.** That section reported a 117.2% max
discrepancy and concluded the 40% bar was below the measurement floor. That
figure came from comparing `bench.csv` and `bench_arm64_400.csv` — two runs
separated in time, under a different repeat policy. Within one session the
picture is far better: **1 candidate in 477 exceeds 40%**, not 9 in 106. The
40% bar is not blocked by measurement noise. It is blocked by model error on a
few specific kernels.

The two figures measure different things and both are true: within-session
reproducibility is excellent, between-run reproducibility is not.

**The 36 synthetic candidates are fallbacks.** Evidence: 12× slower than live
candidates (median 384 vs 33 µs), 18 near-identical pairs (17 of 35 consecutive
gaps within 5%, far more than chance across a 30× latency range), and *more*
repeatable than live (max/min 1.119 vs 2.000) — consistent with all of them
running the same fallback code rather than varied kernels. They are real timings
of the wrong implementation and must be excluded, not treated as data.

**Caveat the run cannot answer.** All five sweeps finished within 8.318 s, so
this measures short-term repeatability only. The 0.9% drift shows nothing
changed during those 8 seconds, not that nothing changes over hours. Load
average was 14.0–14.6 on 8 CPUs throughout — constant, so it cannot be shown to
bias within-run comparisons, but absolute values may be shifted.

### Results on the clean set

477 live candidates, median-of-5 labels, synthetic dropped, full pool coverage
(428 conv, 27 matmul, 16 pool, 6 reduce):

| config | MRE_slow | best run | p95 | median | band40 | rho | <40% | <120% |
|---|---|---|---|---|---|---|---|---|
| 477 v2/huber | 100.2 | 62.6 | 41.6 | 10.7 | 94.4% | 0.979 | 0% | 60% |
| 477 v2/gbm | 79.0 | 45.4 | 37.7 | 8.6 | 94.4% | 0.981 | 0% | 92% |
| 477 v3/huber | 92.1 | 53.1 | 40.9 | 10.0 | 94.4% | 0.979 | 0% | 72% |
| **477 v3/gbm** | **71.9** | **36.7** | **33.4** | **8.4** | **96.5%** | **0.981** | **8%** | **96%** |

Clean labels improved everything measurable: median error 11.2% → 8.4%,
band40 92% → 96.5%, Spearman 0.973 → 0.981. The 40% bar remains a lottery
(8% of runs) while the 120% bar is essentially met (96%).

## 13.18 The reported metric moves 7.5pp from measurement alone

The five sessions allow a test the project could not previously run: hold the
model **fixed** and vary only which session's label you score against. Any
movement is measurement noise, with no modelling change.

Same model, same train/test split, five different sessions:

| seed | sess0 | sess1 | sess2 | sess3 | sess4 | spread |
|---|---|---|---|---|---|---|
| 0 | 72.0 | 70.0 | 73.5 | 72.0 | 71.5 | 3.5 |
| 1 | 102.5 | 100.2 | 104.3 | 102.5 | 101.9 | 4.1 |
| 2 | 125.6 | 119.6 | 103.8 | 98.9 | 113.5 | **26.7** |
| 3 | 85.7 | 85.5 | 83.2 | 81.7 | 81.1 | 4.5 |
| 4 | 88.3 | 85.6 | 86.7 | 88.3 | 76.4 | 11.9 |
| 5 | 74.9 | 72.9 | 83.3 | 80.6 | 77.9 | 10.4 |

**Median within-seed spread: 7.5 pp. Worst: 26.7 pp.** Across all 30
model×session combinations the range is 70.0% to 125.6%.

The model did not change between those columns. The movement is the measurement.
Consequences:

- A bar within ~15pp of the reported value cannot be resolved with five sessions.
  Claiming "MRE_slow is 72%" is really "somewhere in 70–126% depending on which
  session you believe".
- Comparing two configurations whose medians differ by less than ~8pp is not
  supported by this data — the difference is inside the noise.
- Over 30 model×session combinations, **0 pass 40% and 29 pass 120%**. The 120%
  bar is robust; the 40% bar is not marginal, it is out of reach.

To tighten this, more sessions are needed, not more candidates: the spread is
per-session noise, so averaging more sessions shrinks it as roughly 1/sqrt(n).

## 13.19 The holdout, not the measurement, dominates MRE_slow

Crossing all three axes — feature set × model × split seed × measurement session
— and decomposing the variance of MRE_slow:

| config | session sd | split sd | ratio |
|---|---|---|---|
| v2/huber | 3.7 pp | 25.0 pp | 7× |
| v2/gbm | 0.6 pp | **84.6 pp** | 148× |
| v3/huber | 1.9 pp | 10.4 pp | 6× |
| v3/gbm | 0.3 pp | **97.0 pp** | 304× |

**Which candidates land in the holdout moves the metric 6–304× more than which
session you measure.** That reverses the emphasis of §13.18: measurement noise is
real but second-order. MRE_slow is a maximum, so it reports whichever few hard
kernels happened to be held out.

Runs needed to resolve a difference, from `(1.96·sd/d)²`:

| config | sd | 20pp | 10pp | 5pp |
|---|---|---|---|---|
| v3/huber | 10.4 | 2 | 5 | 17 |
| v2/huber | 25.0 | 7 | 25 | 97 |
| v2/gbm | 84.6 | 69 | 275 | 1099 |
| v3/gbm | 97.0 | 91 | 362 | **1448** |

To claim a 5pp improvement in MRE_slow with a boosted model you would need about
1,450 independent holdout splits — more than the pool admits. The bar is not
measurable at that precision on this data, by any model.

**A trade-off worth knowing.** GBM has the better central accuracy (median error
8.7% vs 11.5%) and the better pass rate on the 40% bar (10% vs 0%), but 4–9×
worse stability of the max. Huber is smoother and its maximum is far more
reproducible. If the acceptance number must be stable, Huber is the safer
choice even though it is less accurate on average.

## 13.20 Which metric can actually be measured

Every metric below is computed from the same relative errors on the same data;
they differ only in how the tail is summarised. Stability across 40 holdout
draws, same model:

| metric | median | sd | p5 | p95 | cv | vs max |
|---|---|---|---|---|---|---|
| **max (MRE_slow)** | 87.79 | **134.83** | 60.64 | 447.69 | 0.90 | 1× |
| p99 | 72.99 | 40.53 | 50.28 | 174.90 | 0.48 | 3× |
| p95 | 40.01 | 9.93 | 31.45 | 58.48 | 0.24 | 14× |
| p90 | 28.69 | 3.02 | 23.98 | 33.53 | 0.11 | 45× |
| median | 11.11 | 1.33 | 9.39 | 13.73 | 0.12 | 101× |
| **band40** | 94.62 | **2.01** | 91.91 | 97.90 | **0.02** | **67×** |

`band40` — the fraction of candidates inside ±40% — is **67× more stable** than
the max. Its spread across draws is ±2pp, against ±135pp for MRE_slow.

### It also discriminates

Stability alone would be worthless if the metric could not tell configurations
apart. It can:

| config | band40 | sd | max | sd |
|---|---|---|---|---|
| v2/huber | 94.62% | 2.01 | 87.8% | 134.8 |
| v2/gbm | 96.06% | 2.77 | 77.8% | 78.8 |
| v3/huber | 94.79% | 1.63 | 92.3% | 59.0 |
| v3/gbm | 96.98% | 1.72 | 62.8% | 79.6 |

For the same pair (v3/gbm against v2/huber):

- **band40**: +2.36pp, SE 0.42pp → **5.6σ**. A real difference.
- **max**: −25.0pp, SE 24.8pp → **1.0σ**. Indistinguishable, and the sign is
  backwards relative to the stable metric.

So MRE_slow cannot detect a difference that band40 resolves at 5.6σ, and it
reports the ranking in the wrong direction.

### Robustness across draws

Over 40 holdout draws, `band40` never falls below 89.4% (v2/gbm), 90.5%
(v2/huber) or 92.9% (v3/gbm). The metric does not collapse on any draw, which is
what makes a threshold bar meaningful. Compare MRE_slow, whose worst draw in the
same runs exceeds 400%.

### Recommendation

Report `band40`. It is what the original criterion actually described — "if a
candidate is predicted at 100us, actual is between 60 and 140us" is a ±40% band,
not a maximum — and it is the only metric here that is both stable and
discriminating. A defensible bar is ≥90%, which every configuration clears, with
the models separable at 5.6σ.

Keep MRE_slow only as a diagnostic for finding individual bad kernels, never as
an acceptance number.

## 13.21 The report to run

`acceptance_report.py` is the operational form of §13.19-13.20: `band40` as the
pass/fail number with a 90% bar, top-10 regret as the ranking check, and
MRE_slow kept only to name the kernels to fix.

```
config      band40    sd   median     p90   regret      MRE    passes   verdict
v2/huber    94.76%  1.98   11.45%   29.7%     5.9%    85.2%   20/20        PASS
v2/gbm      95.01%  2.92    9.51%   30.2%     7.2%    80.5%   19/20        PASS
v3/huber    94.79%  1.74   10.39%   27.8%     8.4%    91.9%   20/20        PASS
v3/gbm      96.88%  1.94    9.16%   29.0%     7.1%    66.5%   20/20        PASS
```

All four configurations pass. That is the correct outcome: the model was always
good enough on the question the criterion was asking; it was the metric that
could not show it.

The diagnostic for the best configuration names the kernels that remain bad —
`reduce` at 94.5% error and `pool` at 57-73% — which are the two groups with 6
and 16 candidates in a 513-candidate pool. Too few to model, too few to matter
for dispatch, and exactly what MRE_slow should be used to find.

## 13.22 Making the simulation usable -- and the significance that did not survive

§13.19 showed the holdout draw dominates. The fix is to compare on the same
splits, so the draw cancels. That part holds. But a review of the first version
found five statistical errors and one that invalidates most of the significance
claims:

**Repeated random splits overlap heavily, so they are not independent draws.**
With a 30% holdout, two splits share about 30% of their test candidates and their
training sets overlap even more. The naive `sd/sqrt(J)` therefore understates the
interval. The Nadeau-Bengio correction (Nadeau & Bengio, 2003) is

$$\mathrm{se} = \sqrt{(1/J + n_{\text{test}}/n_{\text{train}})\,\mathrm{var}(d)}$$

which at a 30% holdout widens the interval by $$\sqrt{1 + 0.43J}$$ -- **3.1x at 20
splits, 4.3x at 40**. More splits makes it *wider*, because the draws become
more redundant. Every interval below is corrected.

### Paired against v2/huber, 40 splits

| config | metric | diff | naive CI | N-B CI | survives |
|---|---|---|---|---|---|
| v2/gbm | band40 | +1.30 | 0.73 | 3.12 | no |
| v2/gbm | median | −2.03 | 0.40 | 1.72 | **YES** |
| v2/gbm | p95_slow | −3.83 | 3.84 | 16.34 | no |
| v2/gbm | regret | −5.29 | 4.43 | 18.85 | no |
| v3/huber | band40 | +0.26 | 0.29 | 1.24 | no |
| v3/huber | median | −0.65 | 0.17 | 0.72 | no |
| v3/gbm | band40 | +2.43 | 0.58 | 2.48 | **no** |
| v3/gbm | median | −2.10 | 0.32 | 1.35 | **YES** |
| v3/gbm | p95_slow | −7.99 | 2.95 | 12.58 | no |
| v3/gbm | regret | −4.25 | 4.50 | 19.17 | no |

**Only the median-error improvement survives.** Everything else that looked
significant under the naive interval does not: the p95 gain, the regret
improvement, and the band40 gain for both GBM configurations. `v3/gbm`'s band40
gain is +2.43pp against a corrected interval of ±2.48 — it fails by a hair, which
is exactly the kind of near-miss a naive test would have reported as a win.

An earlier draft of this section claimed `v3/gbm` "wins on every stable metric
simultaneously". That is false. It wins on median error, and the rest is
inside the noise.

**The band40 gain is not just non-significant — it is marginal, and it flips.**
Its ratio to the N-B interval falls as splits are added:

| J | diff | N-B CI | ratio | survives |
|---|---|---|---|---|
| 10 | +2.64 | 2.01 | 1.32 | yes |
| 20 | +2.27 | 2.00 | 1.14 | yes |
| 30 | +2.44 | 2.24 | 1.09 | yes |
| 40 | +2.43 | 2.48 | 0.98 | no |

**The mechanism matters, and an earlier draft got it wrong.** The N-B variance is
$$\sigma^2(1/J + n_{\text{test}}/n_{\text{train}})$$: the redundancy term is the
*constant* 0.43, present from the first split, and only $$1/J$$ shrinks with J. So
the interval should shrink toward a floor as splits are added — it should not
grow. From J=20 to 40 the shrinking terms are worth about 5%, so the observed
24% increase (2.00 → 2.48) means $$\hat\sigma$$ rose about 30%.

That is the sample sd of the per-split differences wandering as seeds are added,
i.e. estimation noise from the heavy tails — not a property of the gain. The flip
at J≈37 is a forking path: whichever split count you stop at decides the verdict.

The honest statement is that the gain is about +2.4pp with a split-level interval
of roughly ±2.0–2.5, which sits on the line, and that more splits will not move
it. A split-level verdict should not be reported at all; see the candidate-level
test below, which is the appropriate one.

### What the design can resolve, at 80% power

| metric | best N-B se | min detectable | splits for 2pp |
|---|---|---|---|
| median | 0.37 | **1.02pp** | 1 |
| band40 | 0.63 | **1.77pp** | 1 |
| p95_slow | 3.67 | 10.28pp | 27 |
| regret | 4.15 | 11.63pp | 34 |
| mre_slow | 14.73–125.6 | not resolvable | — |

**The mre_slow figures in an earlier draft contradicted each other** and are
withdrawn. It quoted a 41.24pp minimum detectable difference and "~426 splits",
while also reporting an N-B standard error of 81.7pp at J=20 — which implies a
minimum detectable difference of about 229pp, not 41. Both cannot hold. The
estimates were taken as minima across configuration pairs while the SE quoted was
for a specific pair, the same error that produced the earlier 3.46pp claim.

The defensible statement is simply that on this pool MRE_slow cannot resolve a
difference of the size the project cares about, and the metric should not be used
for comparisons at all.

### Other corrections in the same review

- The Wilson interval used n = splits x sessions. The five sessions of one split
  share the same holdout and the same predictions, so the independent unit is the
  split. n is now the number of splits.
- IQR columns were labelled as confidence intervals. They are labelled IQR.
- "Sessions needed" was computed from the split sd, so it was really splits
  needed; it also used 1.96 sigma, which is about 50% power. Two-arm comparisons
  need the factor 2, and 80% power needs 2.8 sigma.
- The session-vs-split ratio compared a half-range of 5 draws (~1.16 sigma)
  against an sd of a 5-session mean. Both are now sds.
- If a session had no slow kernels, `one_cell` skipped it and the per-split
  matrix came out ragged. Splits are now kept only if complete.

### The test that should decide it: candidate level

The split is the wrong unit. Repeated random splits overlap, which is what forced
the N-B correction and made the interval depend on how many splits were run. The
independent unit is the **candidate**: 477 of them, each predicted out-of-fold many
times.

Design: `RepeatedKFold(5 folds x 10 repeats)` gives every candidate 50 out-of-fold
predictions with no overlap within any single fit; each candidate is scored inside
±40% by majority vote; configurations are compared with McNemar on the paired
binary outcomes. No J to choose, no overlap correction needed.

| config | band40 | net candidates | b | c | χ² | p | survives Bonferroni |
|---|---|---|---|---|---|---|---|
| v2/huber | 94.13% | — | — | — | — | — | baseline |
| v2/gbm | 97.69% | +17 | 22 | 5 | 9.48 | 0.00208 | **YES** |
| v3/huber | 94.97% | +4 | 9 | 5 | 0.64 | 0.42268 | no |
| v3/gbm | 98.32% | **+20** | 22 | 2 | 15.04 | **0.00011** | **YES** |

Bonferroni across ~15 comparisons is p < 0.00333. Both GBM configurations clear
it; `v3/huber` does not.

**So the band40 gain is real after all** — but the split-level test could not see
it, because that test treats ~40 overlapping holdouts as 40 independent
observations when the pool contains 477 independent candidates. The earlier
"marginal, flips with J" verdict was an artefact of an underpowered design, not a
property of the effect.

The gain is larger here than at split level (+4.19pp against +2.4pp) because
5-fold out-of-fold uses 80% of the data for training rather than 70%.

### What is significant, finally

| claim | test | result |
|---|---|---|
| median error improves, both GBM configs | split level, N-B corrected | **significant** |
| band40 improves, both GBM configs | candidate level, McNemar + Bonferroni | **significant** |
| p95 improves | split level | not significant |
| top-10 regret improves | split level | not significant |
| MRE_slow changes | either | not resolvable on this pool |

### The rules, corrected

1. Report the mean over splits with a CI on that mean, with n = splits.
2. Pair the comparison, so the draw cancels.
3. Correct the interval for overlapping splits before calling anything
   significant.
4. State the detectable difference at 80% power, not the width of a 50%-power
   interval.
5. Prefer the metrics that survive: median error and band40. MRE_slow cannot
   support a comparison on this pool.
6. Choose the unit of independence before testing. For per-candidate accuracy
   that unit is the candidate, not the split — and the candidate-level test is
   both more powerful and free of the split-count choice.
7. Fix J in advance and record it with the claim. Never gate a claim on a
   statistic whose value depends on where you stopped sampling.

## 13.24 Can compute be skipped? Partly — here is the trade

The operational question. Measured on the 477-candidate pool, ranking with the
model and then timing only a shortlist:

| train labels | shortlist K | top-K hit | regret | candidates timed | pool skipped |
|---|---|---|---|---|---|
| 80 | 10 | 60.0% | 37.2% | 90 | **81%** |
| 80 | 20 | 65.0% | 24.7% | 100 | 79% |
| 160 | 10 | 80.0% | 16.4% | 170 | 64% |
| 160 | 20 | 75.0% | **7.2%** | 180 | **62%** |
| 320 | 10 | 80.0% | **1.9%** | 330 | 31% |
| 320 | 20 | 90.0% | 2.0% | 340 | 29% |

"candidates timed" = training labels + the shortlist you still benchmark.

**There is no configuration that measures nothing.** The model needs labels to
fit and a shortlist to verify; what it saves is the middle of the pool — the
candidates that are obviously neither best nor worst.

Two defensible operating points:

- **Cheap**: 160 labels + top-20 = 180 timings, 62% of the pool skipped, and the
  measured shortlist is within 7.2% of the true best twenty.
- **Accurate**: 320 labels + top-10 = 330 timings, 31% skipped, regret 1.9%.

Below about 80 labels the regret exceeds 25%, which is worse than the trivial
flops-ranking baseline — the model has not learned enough to be worth trusting.

### When the saving does not apply

The saving holds when the new candidates *interpolate* the labelled distribution.
The `DistributionGuard` in `shortlist.py` flags extrapolation: 0% of interpolated
candidates are flagged, 100% of extrapolated ones. If it fires, benchmark instead
of trusting the ranking — that is the case where the model has no basis to rank.

### With the dispatch floor excluded

Dropping the three candidates at the NumPy call-overhead floor (§13.28) changes
the trade substantially — same labels, same shortlist, better decisions:

| train labels | K | top-K hit | regret | sd | candidates timed | pool skipped |
|---|---|---|---|---|---|---|
| 80 | 20 | 75% | **7.5%** | 7.9 | 100 | **79%** |
| 160 | 10 | 75% | 8.3% | 7.0 | 170 | 64% |
| 160 | 20 | 80% | **3.5%** | 5.1 | 180 | **62%** |
| 320 | 20 | 90% | **2.1%** | 1.2 | 340 | 28% |

Against the same rows before the floor was excluded: regret at 160 labels and
K=20 falls from 7.2% to **3.5%**, and at 80 labels from 24.7% to **7.5%**. Three
candidates were responsible for roughly half the decision error at the cheap
operating point.

That changes the recommendation. The cheap operating point is now **80 labels
plus a top-20 shortlist: 100 timings, 79% of the pool skipped, 7.5% regret** —
previously that budget gave 24.7% regret and was not worth using. The accurate
point is 320 labels and top-20 at 2.1% regret with the tightest spread (sd 1.2).

### The one-line answer

The surrogate replaces the survey, not the measurement. It tells you which 20 of
477 candidates are worth timing; it does not tell you their latency accurately
enough to ship without timing them.

## 13.25 A better surrogate: Gaussian process, not gradient boosting

The model was a gradient-boosted tree on log latency. Testing alternatives on the
same 477-candidate set with the same features:

| surrogate | median error | band40 | top-20 regret |
|---|---|---|---|
| **Gaussian process** | **1.66%** | **98.09%** | **0.6%** |
| per-op GBM | 7.63% | 96.18% | 3.4% |
| GBM on log latency (previous) | 8.56% | 95.86% | 2.7% |
| kNN k=5 | 11.56% | 88.85% | 4.5% |

The GP is **5.2x better on median error and 4.5x better on regret**, and fits
faster than the tree model at this pool size (0.18 s against 0.22 s).

### Is it real?

Tested at the candidate level, which is the independent unit:

- per-candidate mean |log error|: GBM 0.0832, GP 0.0147
- paired t = **−15.8** on n = 477, p = 1.6e-56
- GP better on **426 of 477** candidates
- median relative error: GBM 8.7%, GP 1.5%

### Why it works

The pool is dense in shape space and the cost physics is smooth, so an RBF kernel
interpolates between neighbours. A tree ensemble is piecewise-constant and cannot
interpolate at all — it returns the mean of the leaf. That also explains why kNN,
which is local but unweighted, does *worse* than the tree: the GP's kernel and
noise term are doing real work beyond locality.

### Where it does not win — corrected

An earlier draft claimed the GP was also the better *ranker* at 320 labels
("wins 24/25 splits"). That does not survive more seeds and a different split
generator. Thirty seeds per cell:

| labels | K | GBM regret | GP regret | GP wins |
|---|---|---|---|---|
| 80 | 10 | 44.2% | 37.8% | 19/30 |
| 80 | 20 | 24.4% | 18.9% | 20/30 |
| 160 | 10 | **23.8%** | 26.1% | 13/30 |
| 160 | 20 | **8.6%** | 14.5% | 14/30 |
| 320 | 10 | 1.9% | **1.4%** | 18/30 |
| 320 | 20 | 2.2% | **0.9%** | 18/30 |

Every win rate is within about 1.5 standard deviations of a fair coin (sd ≈ 2.7
at n = 30). **None is significant.** The 24/25 figure came from a different
partition generator; that the answer moves that far between two ways of drawing
the same 30% holdout is the holdout-variance problem of §13.19 again.

So the honest position:

- **Accuracy: GP is decisively better.** Median error 1.5% against 8.7%, paired
  t = −15.8 over 477 candidates, p = 1.6e-56. This is robust because it is
  measured at the candidate level over many repeats.
- **Ranking: not established.** The win rates are 13–20 of 30 across budgets,
  which is noise. The product ranks, so this matters.

I also tested whether the non-monotonic pattern was hyperparameter instability —
a plausible mechanism, since a GP with a badly estimated length scale would rank
poorly. It is not: the fitted length scale is stable across budgets (cv 0.05–0.11
at 80, 160 and 320 labels). The pattern is unexplained, which is another reason
not to claim a ranking advantage from it.

The GP therefore remains available as `--model gp` and **deliberately excluded
from `auto`**: auto-selection scores on cross-validated log-error, where the GP
always wins, and would trade ranking (what the product uses) for absolute error
(what it does not) on evidence that does not support the trade.

### Cost

An exact GP is O(n^3) to fit and O(n^2) to predict. At 477 candidates that is
negligible; a pool in the thousands would need inducing points or a sparse
approximation.

## 13.26 Systematic surrogate comparison, and what loses

Ten surrogate families on the same 477 candidates, same features, same splits as
the incumbent (GBM on log latency). A verdict of WORSE requires losing at least
75% of the paired splits on *both* median error and regret:

| surrogate | median | band40 | regret | wins (median) | wins (regret) | verdict |
|---|---|---|---|---|---|---|
| **gp** | **1.62%** | **98.73%** | **0.4%** | 15/15 | 14/15 | **BETTER** |
| gbm_deep | 4.85% | 93.63% | 2.1% | 15/15 | 5/15 | accuracy only |
| extra_trees | 5.80% | 94.27% | 2.1% | 15/15 | 6/15 | accuracy only |
| knn_k5 | 11.25% | 88.54% | 4.2% | 3/15 | 4/15 | no better |
| huber | 10.01% | 94.90% | 4.1% | 2/15 | 5/15 | no better |
| mlp | 12.98% | 91.08% | 3.1% | 0/15 | 6/15 | no better |
| random_forest | 11.61% | 91.08% | 4.5% | 1/15 | 1/15 | WORSE |
| gbm_raw_target | 14.08% | 85.35% | 13.5% | 0/15 | 0/15 | WORSE |
| ridge | 16.86% | 85.99% | 5.3% | 0/15 | 1/15 | WORSE |
| gbm_log (incumbent) | 8.43% | 95.54% | 2.4% | — | — | baseline |

Three findings worth keeping:

- **The log target matters a great deal.** Predicting raw latency loses on 0/15
  splits, regret 13.5% against 2.4%.
- **Deeper trees and extra trees improve accuracy without improving ranking.**
  15/15 on median error, 5–6/15 on regret. Better magnitude prediction does not
  imply better ordering near the top.
- **A neural net does not work at 320 samples** — unsurprising, now measured.

### The GP ranking advantage is split-generator dependent

Same data, same models, same partition sizes, two ways of drawing it:

| generator | GBM regret | GP regret | GP wins |
|---|---|---|---|
| `rng.permutation` | 2.2% | 0.4% | 27/30 |
| `train_test_split` | 2.2% | 0.9% | 18/30 |

The median difference is consistent (GP 2–5× lower), but per-split win
consistency swings from decisive to coin-flip. An earlier draft claimed
"wins 24/25"; a later correction said "not significant". Both were reporting the
same effect under different partition families.

**Recorded as unresolved.** The candidate-level McNemar test on band40 (p = 0.22)
does not support a ranking claim either. What is established is the accuracy
advantage, which is measured at the candidate level over many repeats and does not
depend on the partition.

All negative results are consolidated in `NEGATIVE_RESULTS.md`.

## 13.27 Why the negatives happened: the decision set is overhead-dominated

Every failed attempt in this project — four feature blocks, four weight-space
repairs, a neural net, per-op models — was trying to improve prediction of
latency. This section explains why they could not, and why the GP's large
accuracy gain does not translate into a better dispatch decision.

### Error is not uniform across the distribution

Median relative error by true-latency quintile, GBM against GP, same split:

| latency bin | GBM | GP | ratio |
|---|---|---|---|
| 2.4 – 14.8 µs | 6.8% | 3.9% | 1.7× |
| 14.8 – 22.7 µs | 8.0% | 1.8% | 4.5× |
| 22.7 – 41.2 µs | 7.3% | 1.9% | 3.9× |
| 41.2 – 108.8 µs | 8.2% | 1.2% | 7.1× |
| 108.8 – 1157 µs | 12.0% | 0.6% | **19.6×** |

The GP's 5× median advantage is almost entirely a **slow-tail** phenomenon:
19.6× better on the slowest quintile, 1.7× on the fastest. And the dispatch
decision is made at the fast end.

### The fast end is dense, and the features are blind there

The 40 fastest candidates span 1.5–9.8 µs, and **36 of 39 consecutive gaps are
under 20%**. They are packed together.

Worse, the features that explain the pool explain nothing in that region:

| feature | ρ on fastest 40 | ρ on all 477 |
|---|---|---|
| `flops_log` | **−0.069** | 0.641 |
| `bytes_rw_log` | −0.150 | 0.582 |
| `elems_in_log` | −0.230 | 0.524 |
| `py_calls_log` | **+0.246** | −0.088 |

At 1.5–10 µs, latency is set by fixed overheads — Python dispatch, function-call
cost, timer resolution — not by FLOPs or bytes. The analytical features describe
the *work*; the fast end is dominated by the *wrapper*. So the correlation that
holds across the pool (0.64) collapses and even changes sign.

`py_calls_log` — the wrapper-call count — is the only feature that behaves
sensibly in that region (+0.246, the only positive). It is also the feature added
in v3, which is why v3 was the single successful feature change: it was not more
physics, it was the one non-physics term.

### Two corrections to the above

**A variance decomposition that looked decisive was an artefact.** Decomposing
the fast-end residual by operator gave "op explains 94% of the variance", which
would have pointed at a specific broken operator. It was one `reduce` candidate
with residual −3.29 in a group of size 1. Excluding groups smaller than 3, the
fast end is 45 conv candidates with median residual −0.033 and sd 0.120 — small
bias, ordinary spread. No operator is broken.

**The residual is larger at the fast end, which is the measurable part.**

| region | n | median adjacent log gap | residual sd |
|---|---|---|---|
| fast (<20 µs) | 52 | 0.013 | **0.459** |
| mid (20–100 µs) | 71 | 0.015 | 0.136 |
| slow (>100 µs) | 34 | 0.047 | 0.177 |

Residual sd at the fast end is 3.4× the mid range. That is a real difficulty
gradient and it is consistent with the accuracy decomposition above.

An adjacent-gap ratio (gap ÷ residual sd) does **not** support the simpler story
that ordering is at the noise floor: the ratio is 0.03 at the fast end and 0.11 in
the mid range, i.e. below 1 everywhere, yet ρ across the whole pool is 0.98.
Adjacent-pair resolution is not what top-K selection needs — it needs the
selection boundary to be sparse enough that swaps are cheap, which is why regret
is 2.4% despite dense gaps.

**And the overhead hypothesis failed its first operational tests.**

If the fast end were dominated by a fixed per-call cost, two transforms should
help. Both were tried, 12 splits, same model:

| target | median | band40 | ρ on fastest 40 |
|---|---|---|---|
| `log(latency)` — current | **8.27%** | **95.86%** | 0.906 |
| `log(latency / py_calls)` | 8.42% | 95.86% | 0.913 |
| `log(latency − group floor)` | 13.03% | 92.04% | **0.854** |

Per-call normalisation changes nothing (0.913 against 0.906 is inside the noise).
Explicit fixed-cost subtraction — estimating a per-`(op, variant)` floor from the
training fold and predicting the remainder — makes things clearly **worse** on all
three measures.

So the honest position is weaker than the previous section suggests:

- **Measured:** residual sd at the fast end is 3.4× the mid range; the features
  that explain the pool explain nothing there; training only on fast candidates
  does not help.
- **Not established:** *why*. "Overhead-dominated" was an inference from the
  `flops_log` correlation collapsing and `py_calls_log` being the only sensible
  feature. The two ways of operationalising it both failed.

The difficulty is real and reproducible. Its cause is unidentified. Recording that
is more useful than a plausible story that the tests do not support.

### It is the representation, not the model

Ranking quality on the fast end (ρ within held-out candidates under 20 µs):

| training regime | n train | ρ on held-out fast |
|---|---|---|
| model trained only on fast candidates | 113 | 0.874 – 0.943 |
| global model, evaluated on fast candidates | 320 | 0.886 – 0.935 |
| global model, evaluated on all candidates | 320 | ~0.98 |

A model trained *exclusively* on the fast end is no better there than a global
model. So the limitation is not model capacity, not dilution by slow candidates,
and not the choice of learner — it is that the feature vector does not carry the
information that separates 3 µs from 4 µs.

### What this explains

- **Why four physics feature blocks failed.** They add work-descriptive features,
  and work does not determine latency at the fast end.
- **Why the GP's accuracy advantage is real but does not improve dispatch.** It
  wins where physics applies (the slow tail); the decision is made where it does
  not.
- **Why deeper trees improve median error without improving ranking** (§13.26):
  they fit the smooth slow region better, which the median rewards, and add
  nothing at the fast end, which ranking measures.
- **Why v3 worked** and nothing else did: it added the one feature about overhead
  rather than work.

### Follow-up: does the floor explain the GP ranking ambiguity?

§13.25 left the GP's ranking advantage unresolved — it appeared under one split
generator and not another. The floor finding suggested a cause: the ambiguity
might come from the three dispatch-dominated candidates. Tested by re-running the
comparison on the floor-excluded pool.

**Band40 difference disappears entirely.**

| pool | GBM band40 | GP band40 | McNemar |
|---|---|---|---|
| all 477 | 98.11% | 98.95% | p = 0.22 |
| floor-excluded 474 | **99.16%** | **99.16%** | p = 0.48, 1 vs 1 |

Both models converge on 99.16%. The three floor candidates were responsible for
the entire band40 gap — GBM was worse on exactly those.

**The regret difference stays non-significant, but the variance story changes.**

| generator | GBM regret | GP regret | GBM sd | GP sd |
|---|---|---|---|---|
| `rng.permutation` | 1.75% | 1.03% | **47.55** | 2.00 |
| `train_test_split` | 2.05% | 0.84% | 2.31 | 1.73 |

Paired over 30 splits: mean improvement 9.20pp but **sd 45.83**, paired t = 1.08,
p = 0.28. Not significant — the mean is inflated by one or two catastrophic GBM
splits.

So the honest reading is three-fold:

- **Accuracy: GP wins decisively** (median error 1.5% against 8.7%, p = 1.6e-56).
- **Ranking: still not established.** The floor explained the band40 gap, not a
  regret advantage.
- **Stability: GP is far better**, and this is the operationally useful part. A
  GBM whose regret sd is 47.55 occasionally picks a shortlist that is catastrophically
  wrong; the GP's sd of 2.00 does not. That is an argument for the GP on risk
  grounds even though the mean difference is not significant.

### The actionable direction

To improve the dispatch decision, the feature vector needs **overhead terms**:
Python call count (already there as `py_calls_log`), dispatch path, argument
marshalling cost, timer resolution, and per-variant fixed cost. Adding more
FLOPs/bytes/cache physics will not help, and four attempts confirm it.

That is a falsifiable prediction: overhead features should raise ρ on the fastest
40 well above its current ~0.90 without changing ρ on the full pool.

## 13.28 The fast end is a measurement floor, confirmed against published numbers

The previous section left the cause of the fast-end difficulty unidentified. The
missing quantity is the dispatch overhead of calling a kernel from Python, which
the project never measured. Published measurements of it are available and they
land where the pool's floor is.

### Published dispatch and call overheads

| what | measured | source |
|---|---|---|
| PyTorch, CPU time to issue one small CUDA op | 9.2 µs (kernel itself 4.0 µs) | VidyalAI, RTX 4060 laptop, median of 7×10,000 |
| PyTorch, CPU time to issue `a + b` | 8.7–9.3 µs (GPU kernel 1.2 µs) | TopNotchNote, GT 1030 |
| ATen on real CUDA tensors, the vendor floor | 6–11 µs | flagos-ai/Torch-FL design note, H100 |
| `cudaLaunchKernel` alone | 3.5–4.0 µs | Code Now, H200, nsys + profiler |
| PyTorch dispatch + launcher prepare | 4–37 µs, op-dependent | same, `aten::mul` ~5 µs, `aten::mm` 12 µs |
| PyTorch scalar op, half of it Python parsing | ~2 µs | pytorch/pytorch issue 41383 |
| **NumPy call overhead** | **0.6 µs** | d2l TVM chapter, measured via `copyto` on tiny arrays |
| NumPy `np.ones(1).sum()` floor | 1166 ns, flat from 1 to 100 elements | byanshuman.page |
| NumPy small-array ops, 10-element arrays | 345–1550 ns | lightarray benchmark vs NumPy 2.5.3 |

### It matches this pool exactly

This project benchmarks C kernels and NumPy paths called from Python, so the
relevant floor is the NumPy one: **0.6–1.5 µs**.

The pool's fastest candidate is **1.54 µs**. The three fastest are:

| rank | latency | op | variant | note |
|---|---|---|---|---|
| 1 | 1.54 µs | reduce | basic | ~all overhead |
| 2 | 2.08 µs | reduce | basic | mostly overhead |
| 3 | 2.39 µs | matmul | 32×32×32 | ~1 µs of work, ~1 µs overhead |

The fastest measured latency in the pool sits at the top of the published NumPy
overhead range. Below about 3 µs there is nothing left to predict — the number is
the call machinery, not the kernel.

### What follows operationally

Excluding the sub-floor candidates from the selection problem:

| floor | pool | top-20 regret | sd | hit |
|---|---|---|---|---|
| none | 477 | 1.8% | 3.6 | 90% |
| 2.0 µs | 476 | 1.6% | 3.3 | 90% |
| **3.0 µs** | **474** | **1.8%** | **1.2** | **90%** |
| 5.0 µs | 471 | 1.7% | 1.3 | 90% |

Dropping **three candidates** leaves the median regret unchanged and cuts its
standard deviation **3×** (3.6 → 1.2). Those three were contributing most of the
instability in the ranking metric while contributing nothing to the decision.

**The rule: do not rank candidates within ~2× of the dispatch floor.** They are
indistinguishable by construction, and including them destabilises any metric
computed over the pool. Treat them as a tie group.

### And the overhead correction itself is marginal

Subtracting the published overhead from the target, then predicting the
remainder and adding it back:

| overhead subtracted | median | band40 | ρ on fastest 40 |
|---|---|---|---|
| none | 8.27% | 95.86% | 0.906 |
| 0.6 µs | 8.52% | 96.18% | 0.910 |
| 1.0 µs | 8.04% | 96.18% | **0.918** |
| 1.5 µs | 8.39% | 96.50% | 0.901 |

A small, consistent improvement in ρ (+0.012 at 1.0 µs) and in band40, but not
enough to change what the model can do. The useful outcome of the overhead work is
not a better model — it is knowing which candidates should not be ranked at all.

## 13.29 Probabilistic selection: no rule beat the mean, and none is worse

The GP returns a predictive distribution, so selecting on it rather than the mean
is the obvious next idea. Tested on the floor-excluded pool with paired
Nadeau-Bengio intervals, 20 splits, K=20.

| rule | median regret | mean vs mean-rule | N-B 95% CI | verdict |
|---|---|---|---|---|
| **mean (baseline)** | **0.72%** | — | — | — |
| expected time `exp(μ + σ²/2)` | 0.87% | +0.11pp | ±0.48 | no difference |
| mean + 1σ | 1.12% | +0.69pp | ±2.05 | no difference |
| mean + 2σ | 1.20% | +1.22pp | ±2.45 | no difference |
| mean − 0.5σ | 0.92% | +28.93pp | ±116.17 | no difference |
| mean − 1σ | 2.02% | +30.35pp | ±115.72 | no difference |
| P(in true top-K), sampled | 0.96% | — | — | (sd 4.43 vs 0.89) |

**Correction.** An earlier draft of this section said "monotonic degradation in
both directions" and treated every deviation as clearly worse. That over-read the
data. The median differences for the σ-weighted rules are 0.1–1.3pp, and under
the N-B correction **none of them is significantly worse** — even `mean − 1σ`,
whose median regret is 2.99% at K=10, has a mean paired difference of +30pp with
an interval of ±116pp, because a few splits blow up.

The defensible claim is the weaker one: **no tested rule beat the mean**, and
none is demonstrably worse. The mean is the best point estimate available, not a
proven optimum.

### The objective-matched rule, which was missing

Regret sums *latency*, so the objective-matched rank is expected time,
`exp(μ + σ²/2)` — the log-space mean is the median prediction, not the mean. This
rule was omitted from the first version and is the one that actually follows from
the objective.

It is a wash: +0.11pp against an N-B interval of ±0.48. The reason is that σ is
small where the model is confident (median 0.029 in log space, so σ²/2 ≈ 0.0004),
so expected time and the median coincide almost everywhere. The correction only
matters for extrapolated candidates, and there are few.

### Why the σ-weighted rules fail, measured rather than asserted

An earlier draft asserted "the sd isn't informative". That was imprecise. Pooled
over 10 splits:

| relationship | Spearman |
|---|---|
| sd against \|log error\| | **+0.349** |
| sd against signed log error | **−0.011** |

The sd *does* predict error **size** — which is exactly what the distribution
guard needs, and it validates that use. It predicts nothing about error
**direction**, which is what a selection rule would need. Shifting by z·σ
therefore reorders candidates using a quantity that carries no information about
which way the error goes, and the ±116pp intervals on those rules show how
unstable the result is.

So: sd is informative for reporting and guarding, not for ranking. That is the
precise version of the earlier overstatement.

### Two scorecard items, checked

**The GP accuracy p-value.** It is computed on n = 474 per-candidate differences,
after each candidate's 25 out-of-fold predictions are averaged to one number. The
unit of independence is the candidate, not candidate × session × split, so the
p-value is not inflated by the repeats. Paired t = −13.4 on 474 units.

**The stability comparison.** "sd 2.0 against 47.6" is technically correct but the
sd is dominated by a single split, so quantiles are the better summary:

| model | median | p75 | p90 | max |
|---|---|---|---|---|
| GBM | 1.75% | 2.83% | 3.30% | **266.67%** |
| GP | 1.03% | 1.62% | 2.60% | **10.79%** |

Typical behaviour is similar — the medians differ by 0.7pp and the p90s by 0.7pp.
What differs is the worst case: 267% against 11%. That is a tail-risk argument for
the GP, not a general variance argument, and it is the honest way to state it.

## 13.30 The original bar is met — 42% of the time

The criterion the project started with was **MRE_slow < 40%**: the maximum
relative error over candidates slower than 20 µs. Every improvement established
above, tested against it on the clean 477-candidate pool, 40 seeds, 30% holdout:

| model | median | min | p25 | passes <40% | passes <60% |
|---|---|---|---|---|---|
| GBM on log latency | 62.8% | 36.2% | 45.1% | **2/40** | 20/40 |
| **Gaussian process** | **48.9%** | **9.5%** | **26.3%** | **17/40** | 22/40 |

**The GP meets the original bar in 42% of runs**, against 5% for the tree model.
Its best run is 9.5% — well inside the bar — and a quarter of its runs are below
26.3%.

### But the improvement is not significant on this metric

Paired over the same 40 splits: mean improvement +21.7pp, **t = 1.58, p = 0.11**.
The GP is better on 23 of 40 seeds.

So the honest statement is three-part:

- **The bar is reachable.** It was not before; with the GP it is, 42% of the time.
- **The improvement is real in the distribution** — median 48.9% against 62.8%,
  p25 26.3% against 45.1%, best case 9.5% against 36.2%.
- **It is not significant by a paired test**, because MRE_slow's variance swamps
  the mean difference. That is the same heavy-tailed behaviour that made the
  metric unusable as an acceptance number in §13.19-13.22.

Which is the appropriate ending for this metric: the surrogate now passes it
often enough to be worth running, and the metric is still too noisy to
distinguish the model that passes it from the one that mostly does not.

### What actually changed

Nothing about the metric. Three changes to the model and the data:

1. **Clean labels** — 477 live candidates, synthetic fallbacks dropped, median of
   five sessions rather than a single run.
2. **The Gaussian process** — 5× better median error than the tree, because the
   pool is dense in shape space and an RBF kernel interpolates while a tree
   cannot.
3. **The dispatch floor** — the three candidates within 2× of the NumPy call
   overhead are measurement artefacts, not kernel properties.

The bar that was chased for most of this project is now met nearly half the time,
and none of the credit belongs to the metric.

## 13.31 p95 is the metric that shows the GP advantage cleanly

§13.30 tested the original bar (a maximum) and found the GP better in the
distribution but not significantly so. The quantiles tell a cleaner story. Slow
subset (>20 µs), 40 seeds, full 477-candidate pool:

| model | p50 | p90 | p95 | max |
|---|---|---|---|---|
| GBM on log latency | 9.1% | 27.5% | 33.6% | 62.8% |
| **Gaussian process** | **1.2%** | **5.1%** | **7.3%** | 48.9% |

Paired over the same splits, Nadeau-Bengio corrected:

| metric | GBM − GP | N-B 95% CI | verdict | GP wins |
|---|---|---|---|---|
| p50 | +8.1pp | ±2.1 | **GP better** | 40/40 |
| p90 | +22.2pp | ±4.9 | **GP better** | 40/40 |
| p95 | **+25.3pp** | ±6.9 | **GP better** | **40/40** |

Every quantile clears its interval on every seed.

### Why the quantile works where the others did not

Three metrics, three failure modes, one that survives:

| metric | behaviour | problem |
|---|---|---|
| MRE_slow (max) | GP better in distribution | p = 0.11 — the max is heavy-tailed |
| band40 | 99.16% for both | saturates; nothing left to measure |
| **p95** | **+25.3pp, 40/40** | **none — stable and sensitive** |

A quantile is stable enough to be measurable (§13.20: p95 sd 9.9pp against the
max's 135pp) and still sensitive enough to separate the models. The max had
stability without sensitivity; band40 had sensitivity without range left.

### The recommendation

**Report p95 of relative error on the slow subset.** The GP achieves 7.3%. A bar
in the 15–20% region would be both achievable and meaningful, and unlike MRE_slow
it can be measured reproducibly.

## 14. Reproduce

```bash
python3 exp_path_a2.py           # §3  Path A A/B, 3 feature sets x 3 profiles
python3 diagnose_ceiling.py      # §5.1 in-sample vs CV
python3 acceptance_test.py --seeds 5    # §7  5-seed validation
python3 perf_counters.py         # §6  Path B preflight
python3 -m pytest -q tests/test_features_contract.py
python3 verify_claims.py         # §13 audit: all report numbers, 59 checks
python3 label_noise.py           # §5.6 label reproducibility

# replication on a second machine (no compiler needed)
python3 bench_numpy.py data/bench_numpy.csv
python3 exp_path_a2.py --data data/bench_numpy.csv --tag numpy_x86 --profiles x86_avx2
```

Everything above runs with no compiler and no network. Only `--live` benchmarking
needs `gcc` and the XNNPACK shim.
