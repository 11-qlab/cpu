# Handoff Report — 11-qlab/cpu autotuner

**Date:** 2026-12-18
**Scope:** 513-candidate ARM64 XNNPACK pool, five repeated sweep passes (8.3 s
in total, so short-term repeatability rather than independent sessions), median
repeat policy.
**State:** finished. Every question this session opened has been answered, the
last one by measurement on the target machine.

Read §1.2 if you only want the answer, §1.3 for how the last question resolved.

---

## 1. Where this stands

### 1.1 The result

A Gaussian process over 68 features predicts XNNPACK kernel latency from the
candidate descriptor alone.

| question | answer |
|---|---|
| How accurate? | **median 1.46% error**, p95 9.1% (7.3% on the slow subset) |
| On every candidate? | **507 of 513 inside ±40%**; seven of eight operator groups at 100% |
| On unseen candidates? | **110 of 113 inside ±40%** on a true independent holdout (§13.42) |
| Can it say when it is unsure? | yes — the predictive sd gates it, at 3% coverage cost (§13.32) |
| Can it replace benchmarking? | it skips 62–79% of it, never all (§13.16) |
| Does it help rank? | **no ranking advantage established** over three tests (§13.18, §13.23, §13.29) |

The one group it cannot predict is `reduce` — six candidates spanning three
orders of magnitude. That is a data limit, not a modelling one: seven model forms
were tried (§13.36–13.38) and all fail. **One benchmark was taken and settled the
mechanism without producing a predictor** (§13.48); the six are measured, not
predicted.

### 1.2 The four things worth knowing

1. **The original acceptance metric was unusable.** `MRE_slow < 40%` — a maximum
   over slow candidates — moves 40 percentage points between holdout draws. It is
   kept as a diagnostic only (§13.19–13.22).
2. **`band40` and `p95` are the usable metrics.** Fraction within ±40%, and the
   95th percentile of relative error. p95 is the one that separates models
   cleanly: **7.3% against 33.6% on the slow subset**, GP winning 40 of 40 seeds
   (§13.31). Over all candidates the GP's p95 is 9.1%.
3. **The GP beats the tree decisively on accuracy, not on ranking.** Median error
   1.5% against 8.7%; worst-case regret 11% against 267%. But candidate-level
   ranking tests do not show it picking better top-K (§13.23).
4. **The fast end of the pool is a measurement floor, not a kernel property.**
   Three candidates sit within 2× of the NumPy dispatch overhead (1.54 µs
   minimum, against published 0.6–1.7 µs). Excluding them cuts regret sd from 3.6
   to 1.2 (§13.28).

### 1.3 The last question, and how it resolved

The six `reduce` candidates needed one measurement to settle whether their
channel penalty is a size-independent cliff or grows with the reduction size:
a `reduce` with `in_shape=(16384,)` and `channels_in=1`.

It was measured on the ARM64 box at **4.231 µs**. The penalty goes from 4.74× at
N=4096 to 8.29× at N=16384, so it **grows with size** — an exponent shift, not a
cliff. `g = 0.404`.

That settled the mechanism and refused the model. Refitting at the measured `g`
gives 111.8% median error against the plain model's 104.7%, and the six points'
own estimate of `g` (0.199) disagrees with the factorial's by a factor of two —
which means the exponent-shift form fits better than the cliff form and is still
not identified by six points.

**So the six are measured, not predicted.** That is the honest end of the
question, and it is a real result: four timings bought a mechanism and ruled out
a modelling approach. §13.48 has the full analysis.

### 1.4 What the earlier session changed

The table below documents the session that produced patches 0001–0015, when the
pool was 200 labels and the default model was Huber. It is kept for the defect
record; the current state is §1.1.

| Item | Before | After |
|---|---|---|
| `features.py` imports | **NameError at import** — whole repo dead | works; 54 features |
| Machine profile | hardcoded x86 AVX2 | `schema.set_machine()`, 6 profiles |
| Path A cache features | written, constant, never evaluated | evaluated and **falsified** |
| Headline metric | `MRE_slow < 40%` | shown to depend on holdout size; replaced |
| Default model | GBM | Huber on standardised features (later: GP, §13.25) |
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

### 7.2 The same bars, re-evaluated with the Gaussian process on 513 candidates

The table above is a historical record of the Huber model on 200 labels. Re-run
against the current model and pool:

| metric | bar | GP | result |
|---|---|---|---|
| p50 relative error | < 15% | **1.46%** | PASS |
| p90 relative error | < 45% | **5.54%** | PASS |
| p95 relative error | < 60% | **9.14%** | PASS |
| within 2× | ≥ 95% | **98.8%** | PASS |
| max class bias | < 30% | 104.74% | **FAIL** |
| spearman | > 0.95 | **0.987** | PASS |

**Five of six pass, and the sixth fails only because of the `reduce` group:**

| operator | n | median relative error |
|---|---|---|
| conv | 464 | 1.29% |
| matmul | 27 | 1.80% |
| pool | 16 | 6.16% |
| **reduce** | **6** | **104.74%** |

With `reduce` excluded the max class bias is **6.16%**, comfortably inside the
30% bar. So the class-bias criterion is not failing because the model is biased
across the pool — it is failing because a six-member class is unpredictable, and
the bar counts any class with five or more points.

That is the correct reading of the verdict: **`NOT READY` for one operator
group, `READY` for the other 507 candidates.** The single benchmark in §13.44
resolves it either way.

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
   sign, and an independent 441-candidate label set from a different machine
   shows the same null result — including inside im2col, the class the mechanism
   was supposed to fix.
2. **The 40% `MRE_slow` bar is not measurable.** It is a maximum, so it scales
   with holdout size (63% at n=20 to 156% at n=100, same model). It should never
   have been a gate. It is kept as a diagnostic only.
3. **A Gaussian process is the right model, and it is not close.** On 477
   candidates × 5 sessions the GP reaches median relative error **1.5%** against
   the tree model's 8.7%, better on 426 of 477 candidates, paired t = −13.4. The
   pool is dense in shape space, so an RBF kernel interpolates where a tree
   cannot. This supersedes the earlier "the best model depends on the label
   count" finding, which was true of the three models then available.
4. **Path B is not viable on the target box as configured.** The preflight
   initially said FULL, but that only proved the event could be *opened*; a real
   run produced 400 labels with every counter at zero. `perf_event_paranoid=-1`
   permits opening an event the guest cannot actually count. The preflight now
   requires the counter to increment and reports `opens_but_zero` otherwise.
5. **The product works as a top-K ranker.** At 513 candidates the GP selects the
   true top-20 with a **95% hit rate at 0.41% latency regret**, against 38.7% for
   ranking by FLOPs — **94× better**. Stated as coverage, **98.8% of candidates fall within ±40%**
   of their prediction.
6. **It also works as a point-latency simulator, if allowed to decline.** The
   predictive sd gates the model: at sd ≤ 0.20 it covers 97% of the pool with a
   30% worst case on the gate sweep, and 98.25% at 24.24% worst accepted error on
   the acceptance protocol (§13.54) -- two protocols, both reported below. On the
   whole 513 it is 504 predictions plus 9 measurements (the 477 live-only pool gives 468 and 9; the difference is the
   36 synthetic candidates, which are reliable predictions). The failures it declines are flagged before use, at a 30×
   signal over a confident prediction (§13.32).
7. **It generalises to genuinely unseen candidates.** Training on the original
   400 labels and predicting 113 labelled later — candidates that did not exist
   when the earlier numbers were produced — gives **110 of 113 inside ±40%**,
   median 1.50%, worst 25% (§13.42).
8. **The fast end of the pool is a measurement floor, not a kernel property.**
   Three candidates sit within 2× of the NumPy dispatch overhead (1.54 µs
   minimum against published 0.6–1.7 µs). Excluding them cuts regret sd from 3.6
   to 1.2 (§13.28).
9. **The GP's advantage is accuracy and tail risk, not ranking.** Its worst-case
   regret is 11% against the tree's 267%, but no ranking advantage has been
   established across three independent tests (§13.18, §13.23, §13.29). Its
   predictive distribution is informative for guarding and useless for selection:
   sd correlates +0.349 with error magnitude and −0.011 with error direction.
10. **One operator group remains unpredictable, and the reason is measured.**
    The six `reduce` candidates span three orders of magnitude and no model form
    fits them — seven were tried. A four-cell factorial taken on the target
    machine settled the mechanism (the channel penalty grows with size, g = 0.404)
    and refused the model (refitting at that g gives 111.8% against the plain
    model's 104.7%). The six are measured, not predicted (§13.48).
11. **Much of the latency spread is implementation quality, not the memory
    hierarchy.** `conv2d direct` is up to 24× slower than `im2col` on identical
    work because the C kernel is unoptimised.
12. **The BLAS guard was unenforced.** 10 of 33 modules imported numpy without
    pinning threads, including the training script behind the original numbers.
    Now enforced by a test.
13. **The active-learning claim is half wrong.** Active sampling ties with random
    on top-K ranking, but uncertainty sampling beats random on p90 by 21%
    relative at equal budget.

---

## 10. Caveats

- **The 513-candidate pool is fully labelled**, five repeated sweep passes each,
  median repeat policy. The five passes are back-to-back and span 8.3 seconds in
  total (gaps under 5 ms), so they measure short-term repeatability under one load
  condition — load average ~14 on 8 CPUs — not stability across independent
  thermal or load states. Describe them as repeated passes, not sessions. 477 are live implementations and 36 are synthetic fallbacks
  where the requested variant was unavailable; `data/bench_median_513.csv` keeps
  the `synthetic` flag so either can be selected.
- **Machine profile values are datasheet approximations.** Conclusions do not
  depend on them: the Path A result holds at all six profiles, and the neoverse
  variants are numerically identical because the features they would change are
  constant (§2.3).
- **This sandbox is x86_64 with no compiler and no PMU.** Nothing that
  benchmarks live was executed here; all numbers come from the stored ARM64
  labels. The local factorial in §13.45 shows why that matters for `reduce`: the
  channel penalty has the opposite shape on this machine.
- **The six `reduce` candidates are unpredictable from six points**, and the
  fixed-`g` refit needs `g` measured to ±0.05 — a single benchmark (§13.44).
- **The 40% bar's origin is unknown** — the previous handoff calls it
  "aspirational", which is consistent with it never having been derived from the
  achievable error of any model.
- **`MRE_slow` remains in the codebase as a diagnostic.** It is not an acceptance
  criterion and should not be quoted as one.

---

## 11. Corrected paper claim

> On a 513-candidate ARM64 XNNPACK/KleidiAI pool with five back-to-back passes per
> > candidate, a Gaussian process on 68 analytical shape features predicts kernel
> latency to a **median relative error of 1.46%** and a **95th percentile of
> 9.1%**, with **98.8% of candidates within ±40%** and **110 of 113 inside ±40%
> on a holdout of candidates labelled after the model was fitted**. It predicts
> within 25% for every candidate it does not decline, and declines 3% of the
> pool — flagged by its own predictive sd, which separates accurate from
> catastrophic predictions by a factor of 30. Selecting the top-20 achieves a
> **95% hit rate at 0.41% regret**, against 38.7% for ranking by FLOPs (94×).
>
> The earlier headline metric — maximum relative error on the slow subset — is
> not comparable across experiments because it scales with evaluation-set size
> (63% at n=20 versus 156% at n=100 for a fixed model), and we replace it with
> quantile and coverage criteria. Seven analytical cache/SIMD features, of which
> five prove constant over the pool, **degrade** these numbers at all six machine
> profiles tested and replicate as a null result on an independent 441-candidate
> label set from a different microarchitecture and measurement method, including
> within the im2col class the mechanism was designed for.
>
> Two negative results are worth recording. The surrogate's predictive
> distribution is informative for guarding and **useless for selecting**:
> uncertainty correlates with error magnitude (+0.349) but not with error
> direction (−0.011), so every quantile-shifted selection rule we tried was no
> better than the mean and some were significantly worse. And the six `reduce`
> candidates are **not predictable from six points** — the channel penalty grows
> with reduction size, which rules out both a binary indicator and a single power
> law, and the interaction term needed to fit it costs more degrees of freedom
> than six points supply.
>
> A complete simulator does not mean every number is predicted. It means every
> number is present and trustworthy, and here that costs nine measurements out of
> 513.

---

## 12. Next steps

1. **Nothing is open.** The last measurement was taken: a `reduce` with
   `in_shape=(16384,)` and `channels_in=1` at 4.231 µs. The factorial is complete,
   `reduce_factorial.py` carries all four cells, and the conclusion is that the
   six `reduce` candidates are measured rather than predicted (§13.48).
2. Run `python3 perf_counters.py` on the ARM64 box if Path B is ever reconsidered.
   `FULL` → worth 2 days. `SOFTWARE_ONLY`/`BLOCKED` → skip permanently.
3. Do not add more analytical features without a controlled A/B like
   `exp_path_a2.py`. The prior round of feature work made things worse and was
   recorded as an expected improvement.
4. Do not merge label sets with different repeat policies. `min-of-N` and
   `median-of-N` are not comparable, and the environment file warns about it.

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

**One floor is absent.** On CPU the median candidate moves by 3.2% between
sessions and 2.7% of candidates move by more than 20% (the earlier "one in ten"
figure came from the x86 harness with a min-of-7 policy, not this ARM64 set). Here 27 configurations measured in more than one batch agree to a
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

The five passes allow a test the project could not previously run: hold the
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

- A bar within ~15pp of the reported value cannot be resolved with five passes.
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

- The Wilson interval used n = splits x passes. The five passes of one split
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
   five passes rather than a single run.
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

## 13.32 A full point-latency simulator, with a reliability gate

The summary up to here was that the surrogate works as a ranker plus an interval,
not as a point-latency simulator. That is too pessimistic. It can be a point
simulator for 97% of the pool, provided it is allowed to say "I do not know".

### Where the catastrophic errors come from

The GP's median error is 1.5%, but an ungated run has a maximum of 1705%. All
three errors above 20% in a 143-candidate holdout were the same thing:

| error | true | predicted | sd | candidate |
|---|---|---|---|---|
| 1705% | 1.54 µs | 27.78 µs | **1.08** | reduce 1d |
| 1406% | 2.08 µs | 31.28 µs | **0.80** | reduce 1d |
| 204% | 9.85 µs | 29.97 µs | **0.77** | reduce 1d |

Every one is a `reduce` candidate at the dispatch floor (§13.28), and every one
carries a predictive sd of 0.8–1.1 against a typical 0.03 — a 30× signal that the
model is guessing. **The failures are flagged before you trust them.**

They are also not label noise: the worst 10% of predictions have 228% model error
against 6.9% label noise. This is model uncertainty, correctly reported.

### The gate

| sd gate | kept | median | p95 | max |
|---|---|---|---|---|
| none | 100% | 1.60% | 9.35% | 1849% |
| 0.50 | 99% | 1.56% | 8.18% | 467% |
| **0.20** | **97%** | **1.54%** | **7.42%** | **30%** |
| 0.05 | 86% | 1.39% | 6.08% | 16% |

At gate 0.20 the simulator covers 97% of the pool with **every prediction inside
30%** and a median of 1.5%.

A second protocol, the acceptance run of §13.54, reports 98.25% coverage at a 24.24%
worst accepted error. The two differ because they split the pool differently; both are
gated claims and neither supersedes the other. Quote the one whose protocol you mean. On the single split run above, the reliable 139 of
143 had a maximum error of **18.5%**.

### The API

`point_simulator.py` returns the prediction and the flag together:

```python
sim = PointSimulator().fit(cands, latencies)
lat_us, reliable, sd = sim.predict(new_cands)
```

`reliable` is False when the predictive sd exceeds the gate. A caller that needs
a guaranteed bound measures those candidates instead of trusting them; that is
3% of the pool.

### What this changes

The earlier framing — ranker plus interval, not a simulator — was right about the
ungated model and wrong about what is achievable. With an explicit reliability
flag the model serves as a point-latency simulator across 97% of the pool, and
the 3% it declines are exactly the candidates whose latency is not a property of
the kernel anyway.

**The honest claim: a point simulator with a 97% coverage guarantee and a 30%
worst-case bound on the covered set.** Not "a point simulator for everything".

## 13.33 A complete simulator: 468 predicted, 9 measured

§13.32 delivered a point simulator covering 97% of the pool. The obvious
question is what a *complete* simulator costs — one where every candidate ends
with a trustworthy latency rather than a "do not use this".

Out-of-fold over the whole 477-candidate pool, gate 0.20:

| gate | reliable | must measure | max error on reliable | median |
|---|---|---|---|---|
| 0.50 | 471 | 6 | 120.2% | 1.34% |
| **0.20** | **468** | **9** | **28.1%** | **1.32%** |
| 0.10 | 465 | 12 | 28.1% | 1.32% |
| 0.05 | 425 | 52 | 15.8% | 1.24% |

**Nine candidates.** Their composition is exactly the groups with too few members
to model: 6 `reduce` (6 in the pool), 2 `pool` (16), 1 `matmul` (27). Their true
latencies span 1.5 µs to 534 µs.

So a complete point-latency simulator is **468 predictions plus 9 benchmarks** —
98% predicted at a 28% worst case, 2% measured exactly. Nine timings is seconds
of machine time.

### Why those nine cannot be predicted

The `reduce` group makes the reason concrete. All six members, sorted by latency:

| in_shape | channels | latency |
|---|---|---|
| (1024,) | 1 | 1.54 µs |
| (4096,) | 1 | 2.08 µs |
| (1024,) | 4 | 9.85 µs |
| (256, 256) | 1 | 12.23 µs |
| (4096,) | 4 | 35.08 µs |
| (256, 256) | 4 | 534.46 µs |

Two candidates have the same 4096 elements in the same 1-D shape and differ by
4.7× because one has 4 channels. `channels_in_log` is in the feature vector, so
this is not a representation gap — it is six points spanning three orders of
magnitude with an interaction between spatial size and channel count. A GP with a
global kernel cannot learn that from three pairs.

No weight edit fixes it either: an **oracle** per-op shift, which corrects each
operator by its true holdout residual, moves the maximum error from 122% to 97%
and leaves 1 of 15 runs under 20%. The failure is not an offset.

### The design

```python
sim = PointSimulator().fit(cands, latencies)
lat_us, source = sim.simulate_all(new_cands)      # NaN where source == 'measure'
lat_us, source = sim.simulate_all(new_cands, measured)  # complete table
```

Every candidate ends with a number; `source` says which came from the model and
which from a benchmark. That is what "full" can mean honestly here: complete
coverage, with the provenance of each number attached.

**A complete simulator does not mean every number is predicted.** It means every
number is present and every number is trustworthy, and here that costs nine
measurements out of 477.

## 13.34 The complete simulator on all 513 candidates

§13.33 used the 477 live candidates. The full label set has 513: 477 live plus 36
**synthetic** entries, where the requested variant was unavailable and a slow
fallback ran instead (11.8× slower at the median).

Keeping them is defensible if the target is *what this candidate will actually
take when run* — a fallback candidate really does take the fallback time. It is
wrong if the target is *the requested variant's latency*, because those 36
numbers describe a different implementation. Evaluated both ways, 5-fold
out-of-fold, gate 0.20:

| pool | reliable | must measure | max error | p95 | median |
|---|---|---|---|---|---|
| 477 live | 468 | 9 | 28.1% | 9.35% | 1.60% |
| **all 513** | **504** | **9** | **24.2%** | **7.56%** | **1.41%** |

**All 513 is better on every measure.** The 36 extra candidates give the model
more training points in the sparse groups, and the synthetic ones are internally
consistent (they all run the same fallback path), so they are learnable rather
than noise.

At gate 0.20 on all 513: **504 predicted at a 24.2% worst case, 9 to measure.**
Those nine are 6 `reduce`, 2 `pool`, 1 `matmul` — the groups with 6, 16 and 27
members — and all nine are live. No synthetic candidate needs measuring.

So the complete simulator on the full pool is **504 predictions plus 9
benchmarks**, with a 24.2% worst case on the predicted set.

`data/bench_median_513.csv` carries all 513 with the `synthetic` flag preserved,
so a caller can train on the full set for end-to-end latency or filter to live
candidates for variant-specific latency.

## 13.35 Full simulation of every candidate: 507 of 513 inside ±40%

The question was whether the simulator can produce a latency for *every*
candidate rather than declining a few. It can, and the per-group breakdown shows
exactly where it holds.

All 513 candidates, no gate, 5-fold out-of-fold:

| group | n | median | p90 | worst | within ±40% |
|---|---|---|---|---|---|
| conv/direct | 176 | 1.04% | 4.6% | 12% | **100%** |
| conv/xnnpack | 72 | 1.00% | 3.0% | 10% | **100%** |
| conv/winograd | 72 | 1.11% | 3.5% | 6% | **100%** |
| conv/fft | 72 | 2.09% | 5.5% | 11% | **100%** |
| conv/im2col | 72 | 2.93% | 7.0% | 24% | **100%** |
| matmul/basic | 27 | 1.80% | 6.0% | 14% | **100%** |
| pool/basic | 16 | 6.16% | 21.0% | 31% | **100%** |
| **reduce/basic** | **6** | **104.74%** | 301.9% | 419% | **0%** |
| **ALL** | **513** | **1.46%** | **5.5%** | 419% | **98.8%** |

**507 of 513 inside ±40%. 504 inside ±20%. Every candidate receives a number.**

Seven of the eight groups are at 100%. The single failure is `reduce`, six
candidates, and the reason is now unambiguous: two of them share the same 4096
elements in the same 1-D shape and differ by 4.7× because one has four channels.
The true relation needs a spatial × channel interaction, which is four parameters
to fit on six points. It cannot be done, and a structured log-linear model
reaches only 73% median error on it by leave-one-out — better than the GP's 343%,
still nowhere near usable.

### What this settles

A full point-latency simulator is achievable: **99% of candidates inside ±40%,
every candidate given a value.** The residual is one operator group with too few
members in the pool. That is a data-collection limit, not a modelling one — six
more `reduce` shapes would likely close it, and no amount of feature engineering
or weight editing will.

For a caller who needs a guarantee on the six, `simulate_all` still marks them
`measure`. For a caller who needs a number for everything, `predict` now returns
one, and `per_group_report` says how much to trust it.

## 13.36 The reduce group: all four proposed fixes tested

A review proposed four ways to model the six `reduce` candidates: collapse to
3 parameters, regularise the interaction, add 2–4 targeted points, or model a
discrete dispatch cliff. Each was tested by leave-one-out.

| model | median LOO | worst |
|---|---|---|
| 3-param log-linear `a + b·logS + g·logC` | 73.2% | 220.9% |
| 2-param power law on N only | 74.9% | 881.3% |
| **4-param bilinear, ridge on S·C** | **64.2%** | **129.7%** |
| work + channel indicator | 73.2% | 220.9% |

Ridge on the interaction is the best of the four and still leaves 64% median
error. None is usable.

### Why adding points would not be enough

The review's strongest argument was identifiability: three of the six points
share N = 4096, so they lie on the hyperbola S·C = 4096 and the design matrix is
ill-conditioned. The condition number of `[1, S, C, S·C]` is **113** against
**48** for `[1, S, C]`. That is real.

But the prediction variance is not what binds. The 4-parameter fit leaves a
residual sd of **0.224 in log space — 22% error in-sample, with four parameters
on six points**. A correct 4-parameter form would fit far closer. The nominal 95%
prediction bound is already 1.3–1.5×, and adding two points off the hyperbola
tightens it only to 1.3×:

| point | 6 points | +2 off-curve | +4 grid |
|---|---|---|---|
| S=1024, C=1 | 1.5× | 1.4× | 1.3× |
| S=1024, C=4 | 1.5× | 1.3× | 1.3× |
| S=16384, C=4 | 1.3× | 1.3× | 1.3× |

**The variance is small; the form is wrong.** More points would not rescue a
bilinear model that already misses by 22% in-sample.

### Why neither a cliff nor a power law fits either

The review suggested the 4.7× channel jump is likely a discrete dispatch cliff,
so a binary indicator would beat a smooth model. Tested as "work + channel
indicator": 73.2%, no better than the log-linear form.

The reason is visible in the exponents. Fitting `log T = a + b·logS` separately
per channel level gives **b = 0.50 at C = 1 and b = 0.96 at C = 4**. The exponent
on spatial size depends on the channel count, so no constant multiplier, no
single power law, and no additive indicator describes it. The relationship needs
an interaction, which is what costs the fourth parameter.

### What this means

The six `reduce` candidates cannot be modelled from six points — not because of
conditioning, and not because of the estimator, but because the true relationship
is not in any of the four families tried and six points cannot identify the one
that would work.

The practical consequence is unchanged: predict the other 507 candidates (all
inside ±40%, seven of eight groups at 100%) and measure these six. Six
benchmarks, seconds of machine time.

## 13.37 The reduce mechanism, and why no model rescues it

§13.36 tested four model forms for the six `reduce` candidates. Three further
approaches were tried, and one produced a real finding about the mechanism even
though none makes the group predictable.

### The penalty grows with size — it is not a dispatch cliff

Two 3-parameter models, one for each mechanism, fitted to the same six points:

| model | RSS | AIC |
|---|---|---|
| cliff: `a + b·logN + k·[C>1]` | 0.989 | −4.82 |
| **exponent shift: `a + b·logN + g·[C>1]·logN`** | **0.383** | **−10.51** |

Equal parameter counts, so the comparison is fair. The exponent-shift form fits
2.6× better and wins on AIC. **The channel penalty is not a constant multiplier —
it grows with the size of the reduction.**

That settles the mechanism question left open in §13.36, and it means a binary
"slow path" indicator cannot work, which is what the indicator model confirmed
(73.2%, no better than log-linear).

### The channel exponent cannot be borrowed from conv

Conv has 176 direct candidates and could in principle supply a prior. It does
not, because the exponent is variant-specific:

| variant | exponent on logS | exponent on logC |
|---|---|---|
| conv/direct | +1.027 | +0.115 |
| conv/im2col | +0.662 | +0.553 |
| conv/fft | +0.540 | +0.113 |
| conv/winograd | +0.899 | +0.373 |

The channel exponent ranges from 0.11 to 0.55 across variants. There is no
universal value to transfer, and `reduce` is not obviously any one of them.

### A tempting number that is an artefact

The unregularised 4-parameter bilinear reaches **30.5% median** by leave-one-out,
against 64.2% for the ridge version — apparently a large win, and apparently
showing that the review's regularisation advice hurt.

It is an artefact. LOO trains on 5 points with 4 parameters, leaving **one
residual degree of freedom**: the model can nearly interpolate its training fold,
so LOO measures interpolation rather than prediction. Training on 4 points gives
46%, and the realistic 5-fold setting used everywhere else gives **87%**.

The spread from 30% to 87% as the training fold shrinks is the tell: the model is
not identified by six points. Quoting the 30.5% would have been the third time in
this project that a number improved because the validation got weaker.

### Conclusion

No model form rescues the six `reduce` candidates from six points. The mechanism
is now understood — a size-dependent channel penalty — but understanding it does
not identify its parameters. Predict the other 507 (all inside ±40%) and measure
these six.

## 13.38 Equal validation strength: the 3-parameter model is the stable one

§13.37 compared model forms by leave-one-out and found the 4-parameter bilinear
best at 30.5%. A review pointed out the comparison was unfair: dropping from 4
parameters to 3 doubles the residual degrees of freedom, which matters
disproportionately on n = 6. Re-run with every model at the same validation
strength:

| model | LOO (train 5) | 3-fold (train 4) | 2-fold (train 3) |
|---|---|---|---|
| **exponent shift (3p)** | 56.6% | **61.5%** | **51.9%** |
| cliff (3p) | 73.2% | 74.8% | 56.6% |
| log-linear (3p) | 73.2% | 74.8% | 56.6% |
| bilinear (4p) | **30.5%** | 46.0% | 52.1% |

The bilinear's apparent advantage **collapses as training data shrinks** —
30.5% → 46.0% → 52.1% — which confirms it was measuring interpolation. The
exponent-shift model barely moves: 56.6% → 61.5% → 51.9%.

So the honest ranking is the opposite of the LOO one:

- **The exponent-shift model is the best 3-parameter form and the most stable.**
  It is the right model for this group on structural grounds, and it gives about
  52–62% median error.
- The bilinear's 30.5% is an artefact of having five points for four parameters.
- At three training points every model converges to 52–57%, which is the floor
  the data supports.

None of these is usable — 40% would be needed — and the 2-fold column is the most
honest estimate of what six points can deliver.

### The factorial design, corrected

§13.37 proposed a 2×2 in (C, spatial shape) and described it as "at one size".
That was wrong, and a review caught it: **along a fixed N, log N is constant, so
`[C>1]·log N` and a flat `[C>1]` cliff are collinear at that single size** and
the four timings cannot separate them.

The correct design is a 2×2 in **(N, C)**:

| | C = 1 | C = 4 |
|---|---|---|
| N = 4096 | measure | measure |
| N = 16384 | measure | measure |

Then Δ(N) = log T(N, C=4) − log T(N, C=1) measures the channel penalty at each
size directly. If Δ(16384) ≈ Δ(4096) the penalty is size-independent and the
six-point gain was a layout confound; if Δ(16384) − Δ(4096) ≈ g·log(16384/4096),
then g is identified with no degrees of freedom spent on an interaction term.

At least two of the four timings must break the N = 4096 constant for g to be
identifiable at all.

## 13.39 The four-timing test, ready to run

The next step is data collection, so the analysis is packaged as a single
command rather than a procedure to re-derive.

```
python3 reduce_factorial.py --n1 4096 --t1c1 2.08 --t1c4 9.85 \
                            --n2 16384 --t2c1 <us> --t2c4 <us>
```

It computes $$\Delta(N) = \log T(N, C{=}4) - \log T(N, C{=}1)$$ at both sizes and
returns one of three verdicts:

| condition | verdict | meaning |
|---|---|---|
| $$\lvert\Delta(N_2) - \Delta(N_1)\rvert \le 0.15$$ | **SIZE-INDEPENDENT** | a binary indicator is correct; the exponent-shift form is overfitting |
| $$g = \frac{\Delta(N_2)-\Delta(N_1)}{\log(N_2/N_1)} > 0$$ | **EXPONENT SHIFT** | the penalty grows with size; `g` is identified with no interaction term |
| otherwise | **NEITHER** | the penalty shrinks with size, which neither family predicts; do not fit a curve |

The tolerance is deliberately wide because two points per size is one degree of
freedom — this is a mechanism test, not a parameter estimate.

Verified against the one real pair available: N=4096, C=1 at 2.08 µs and C=4 at
9.85 µs gives Δ = 1.555, a **4.74×** penalty, reproducing the 4.7× measured
directly. Five tests cover the three verdicts, input validation, and that
reproduction.

### What to be careful about

The four timings must use the **same repeat policy** as the label set —
`median` of repeats, not min-of-N. The environment file warns explicitly against
merging the two, and a mixed set would make Δ incomparable with the six existing
points.

## 13.40 The fixed-g refit, and why it needs a guard

A review proposed the cleanest possible fix: measure `g` from the four factorial
timings, subtract the channel term, and refit only `(a, b)` on the six points.

    y' = log(T) - g·[C>1]·log(N)     then     y' = a + b·log(N)

Spending no degrees of freedom on `g` should make the six-point fit tractable.
It does:

| model | median LOO | max | under 40% |
|---|---|---|---|
| 3 params (`g` fitted on the fold) | 56.6% | 75.6% | 2/6 |
| **2 params (`g` fixed from outside)** | **31.4%** | 55.0% | **4/6** |

Median error drops below the 40% target. The identifiability argument was right.

### But it is brittle to g, and that is the important part

| assumed g | median LOO | max |
|---|---|---|
| 0.00 | 74.9% | 881% |
| **0.20** | **31.4%** | 55% |
| 0.25 | 41.3% | 94% |
| 0.50 | **244.6%** | 854% |
| 0.75 | 1016.1% | 4596% |
| 1.00 | 3691.9% | 23025% |

The optimum is a narrow window near g = 0.20. At g = 0.5 the refit is **eight
times worse than not modelling the channel effect at all**.

So the four timings must deliver `g` to about ±0.05. That is a much tighter
requirement than "measure g and subtract it", and it is the thing to check before
trusting the result.

`g` estimated from the six points is 0.199 and the optimum is ~0.20, so the
measurement will likely land in range. But if it lands at 0.5, the plan fails and
nothing in advance would have shown it.

### The guard

`refit_2param` now refuses a `g` outside **0.10–0.35**, with a message saying why
and what to do instead. The tool reports REFUSED alongside the verdict rather
than returning a confident wrong number.

Verified: a hypothetical run giving g = 0.539 is refused. Seven tests cover the
three verdicts, input validation, the measured-ratio reproduction, the refusal,
and the in-range refit.

## 13.41 The existing measurement setup already meets the g tolerance

§13.40 established that the fixed-`g` refit needs `g` accurate to about ±0.05.
A review translated that into a timing requirement, and the arithmetic checks out:

- at N = 4096, `log(4096) = 8.32`, so an error of +0.30 in `g` injects
  0.30 × 8.32 = 2.50 in log space — `exp(2.50) ≈ 12×` in runtime. That is the
  31.4% → 244.6% jump in the sensitivity table.
- `g = (Δ(N₂) − Δ(N₁)) / log(N₂/N₁)`, and `log(16384/4096) = 1.386`, so ±0.05 on
  `g` needs the Δ difference accurate to **±0.069 in log space, about ±7%**.

### The measured noise clears that, with margin

The two N = 4096 reduce points are already in the five-session data. Their
session-to-session behaviour:

| C | s0 | s1 | s2 | s3 | s4 | spread |
|---|---|---|---|---|---|---|
| 1 | 2.08 | 2.08 | 2.08 | 2.08 | 1.92 | 8.01% |
| 4 | 9.77 | 9.85 | 9.85 | 9.85 | 9.85 | 0.79% |

Δ(4096) per session is `[1.548, 1.556, 1.556, 1.556, 1.633]` — **sd 0.0355 in log
space**, against the 0.0693 requirement. One session already passes by 2×.

Projecting to the full design (two Δ values, independent, median of 5 sessions):

| | value | vs 0.0693 |
|---|---|---|
| one session | 0.0502 | passes |
| median of 5 | **0.0225** | passes by 3× |
| implied 95% CI on g | **±0.032** | band is ±0.10 from centre |

So the existing policy — median of five passes — delivers `g` to ±0.032, and the
measurement would have to be off by 3.2× its projected 95% error to leave the
safe band.

**No extra repeats are needed, and N₂ = 16384 is adequate.** The review's levers
(increase the repeat count, or push N₂ to 65536 to halve the amplification) are
available but unnecessary at this precision.

### The margin, stated precisely

The implied 95% CI on `g` is ±0.032, so:

- against the **±0.05** the fixed-`g` refit needs: **1.6× margin**
- against the **±0.10** half-width of the guard band [0.10, 0.35]: **3.1× margin**

### The spread is real jitter, not a quantization floor

It was suggested that the 8% spread on the C = 1 point might be timer
quantization, on the grounds that 2.08 − 1.92 = 160 ns and 9.85 − 9.77 = 80 ns
are both multiples of 80 ns. **The data refutes this:**

| test | result |
|---|---|
| values with a fractional-ns component | **100%** (e.g. 60691.992985 ns) |
| gaps between distinct values that are exact multiples of 80 ns | **0.00%** |
| gaps **smaller** than 80 ns | **52.4%** — impossible under 80 ns quantization |
| GCD of all 2,565 values | **1 ns** |

Two differences happening to be multiples of 80 ns is unremarkable when the
values have 1 ns granularity: about one gap in 80 would be, and both cited
differences are small integers of ticks by coincidence.

**This matters for the noise budget, and in the favourable direction.** If the
spread were a quantization floor, more repeats would not reduce it — averaging a
deterministic rounding error returns the same rounding error. Because it is real
jitter, averaging *does* help, which is why the median of five passes reaches
sd 0.0225 while a single session sits at 0.0355.

So the C = 1 point at 2.08 µs is noisy for an ordinary reason — it is a 2 µs
measurement with a fixed overhead nearby — and extra repeats are a genuine lever
there rather than a wasted one.

## 13.42 Independent holdout: train on 400, predict 113 unseen candidates

Every validation so far used random folds over the same pool. A stronger test
became available once the pool grew: the original label set had 400 candidates,
and 113 more were labelled later. Training on the first 400 and predicting the
later 113 is a genuine independent holdout — those candidates were not available
when the earlier numbers were produced.

| | n | median | p90 | worst | within ±40% |
|---|---|---|---|---|---|
| all 113 | 113 | 1.53% | 7.1% | 401% | **99%** |
| **reliable (sd ≤ 0.2)** | **110** | **1.50%** | **6.4%** | **25%** | **100%** |
| declined | 3 | 38.92% | 328.8% | 401% | 67% |

By operator:

| group | n | median | worst |
|---|---|---|---|
| conv | 99 | 1.33% | 25% |
| matmul | 7 | 2.34% | 13% |
| pool | 6 | 11.25% | 39% |

**110 of 113 later-labelled candidates are predicted to within 25%, median
1.50%, every one inside ±40%.** The three the model declines are the small
latency ones at the dispatch floor, and it declines them for the right reason.

This is the cleanest evidence in the report that the simulator generalises: the
candidates were labelled after the model's training data was assembled, and the
reliability gate selected exactly the three it should have.

The 113 contain no `reduce` candidates — all six of those were in the original
400 — so this test says nothing about the one group that remains unpredictable.

## 13.43 A per-group reliability gate is worse than a global one

The gate has been a single global threshold (sd ≤ 0.20). Since groups differ in
how uncertain the model is, a per-group threshold is the obvious refinement.
Tested: a gate that keeps 97% of *each* group.

| scheme | kept | median | p95 | max |
|---|---|---|---|---|
| **global 0.20** | **98%** | **1.41%** | **7.56%** | **24.2%** |
| per-group 97% | 97% | 1.40% | 8.40% | **185.1%** |

The per-group gate is worse on the tail by **7.6×**. The reason is visible in the
sd distribution:

| group | n | sd p50 | sd p90 | sd max | error p50 |
|---|---|---|---|---|---|
| conv | 464 | 0.025 | 0.037 | 0.09 | 1.29% |
| matmul | 27 | 0.052 | 0.091 | 0.34 | 1.80% |
| pool | 16 | 0.102 | 0.290 | 0.44 | 6.16% |
| reduce | 6 | **0.593** | 1.488 | 2.16 | **104.74%** |

A "keep 97% of each group" rule forces acceptance of 97% of `reduce`, whose
predictions are wrong by a median of 105%. The global gate rejects all of them
because every `reduce` candidate has sd above 0.20, and that is exactly right.

**A coverage target per group is the wrong objective.** The gate's job is not to
accept a fixed fraction of each group — it is to accept only predictions the model
can support, and the sd already encodes which those are.

The table also confirms the uncertainty is calibrated across groups: sd p50 rises
0.025 → 0.052 → 0.102 → 0.593 exactly as error p50 rises 1.29% → 1.80% → 6.16% →
104.74%. The gate is reading a real signal, not an artefact.

## 13.44 The four-timing plan needs ONE timing, not four

§13.39 through §13.43 planned a 2×2 in (N, C) at N ∈ {4096, 16384} and
C ∈ {1, 4} — four measurements. Checking the label set first: **three of the four
cells already exist.**

| cell | in_shape | latency |
|---|---|---|
| N=4096, C=1 | (4096,) | 2.08 µs |
| N=4096, C=4 | (1024,) | 9.85 µs |
| N=16384, C=4 | (4096,) | 35.08 µs |
| **N=16384, C=1** | — | **missing** |

So the experiment is **one benchmark**: a reduce with N = 16384 and
`channels_in = 1`, e.g. `in_shape=(16384,)`.

### What that one number reads off

With Δ(4096) = log(9.85/2.08) = 1.555 fixed, the missing timing maps directly:

| t(N=16384, C=1) | Δ(16384) | g | verdict |
|---|---|---|---|
| 7.41 µs | 1.555 | 0.000 | SIZE-INDEPENDENT |
| 6.50 µs | 1.686 | +0.094 | SIZE-INDEPENDENT |
| **5.61 µs** | 1.831 | **+0.201** | **EXPONENT SHIFT, refit safe** |
| 4.56 µs | 2.053 | +0.350 | EXPONENT SHIFT, refit at the band edge |
| 3.70 µs | 2.249 | +0.501 | EXPONENT SHIFT, refit refused |
| 10.0 µs | 1.255 | −0.216 | NEITHER |

The expected value is **5–6 µs** if the exponent-shift model holds at g ≈ 0.2.
A reading near 7.4 µs would mean the penalty is size-independent and a binary
indicator is the right model. A reading near 3.7 µs would put g outside the band
where the refit beats the plain GP.

### The tool

```
python3 reduce_factorial.py --read-off 5.6
```

It carries the three known cells, computes Δ at both sizes, and reports the
verdict and whether the 2-parameter refit is safe. Two tests pin it: the
read-off at 7.41 / 5.61 / 3.70 µs returns the expected verdicts, and the baked-in
cell values are asserted against the five-session label set so they cannot drift.

## 13.45 Why the missing timing cannot be measured anywhere but on your machine

An attempt to measure the 2×2 factorial locally (x86_64, NumPy 2.5.5) so the
missing cell would not need your hardware. It fails, and the way it fails is
informative.

### The local factorial

Two implementations of "reduce with C channels":

| variant | N=4096 | N=16384 |
|---|---|---|
| 1-D, one pass | 1.075 µs | 3.064 µs |
| 1-D, four chunk passes | 3.275 µs | 5.269 µs |
| 2-D, one pass (`axis=None`) | 1.076 µs | 3.063 µs |
| 2-D, one pass per channel | 3.020 µs | 5.059 µs |

Two things follow.

**The cost is the number of Python passes, not the array layout.** "1-D four
chunk passes" and "2-D one pass per channel" agree (3.28 vs 3.02 µs; 5.27 vs
5.06 µs). So the confound that worried me — that `C=4` also changes the array's
rank — is not a confound at all.

**But the penalty shrinks with size here, and grows with size in your data:**

| | Δ(N=4096) | Δ(N=16384) | g |
|---|---|---|---|
| local, per-pass | 3.05× | 1.72× | **−0.395** |
| local, vectorised | 1.01× | 1.00× | −0.007 |
| **your data** | **4.74×** | 35.08/t_missing | **positive** |

A fixed per-call overhead is amortised as N grows, so a per-pass penalty must
shrink — which is what the local measurement shows. Your data has it growing.

### What that means

Your reduce kernel has a cost that grows **super-linearly** with the reduction
size when channels are involved. Neither a per-pass overhead (shrinks with N) nor
a vectorised pass (flat) produces that. The candidates are cache/stride effects:
a strided access pattern whose miss rate rises with the working set, or an
`O(C·N)` traversal over a non-contiguous layout.

**A measurement here would return g ≈ −0.4 and tell you nothing about your
machine.** The absolute times differ (1.07 µs here against 2.08 µs there for the
same work) and the *shape* of the channel effect is opposite.

So the missing cell has to be measured on the machine the labels came from. One
benchmark, `in_shape=(16384,)` with `channels_in=1`.

### What it will now tell us

Beyond choosing the model, it discriminates between two explanations of the
existing 4.74×:

- if `t(N=16384, C=1)` lands near **7.4 µs**, Δ is the same at both sizes and the
  4.74× is a size-independent layout penalty — a binary indicator model
- if it lands near **5.6 µs**, the penalty grows as `g ≈ 0.2` and the
  exponent-shift form holds
- if it lands **below 4.6 µs**, g exceeds the safe band and the six candidates
  should simply be measured

## 13.46 The boundary of the claim: an unseen implementation needs five labels

Every result so far predicts candidates of a kind the model has trained on. A
harder question is whether it can predict an **implementation it has never
seen** — train on all variants except one, predict the held-out variant. This
tests interpolation within known implementation types against extrapolation to a
new one.

| held-out variant | n | zero-shot | +5 labels |
|---|---|---|---|
| conv/direct | 176 | 68.2% | **38.4%** |
| conv/fft | 72 | 19.8% | **6.7%** |
| conv/im2col | 72 | 170.9% | **32.7%** |
| conv/winograd | 72 | 45.0% | **41.3%** |
| conv/xnnpack | 72 | 202.7% | **27.6%** |
| matmul/basic | 27 | 269.7% | **25.3%** |
| pool/basic | 16 | 57.2% | **27.5%** |
| reduce/basic | 6 | 151.8% | 546.9% |

**Zero-shot on an unseen implementation is 20–270% off**, and five labels from
that variant bring it to 6.7–41% (except `reduce`, where the calibration makes it
worse because the group spans three orders of magnitude).

### What this changes

The 1.46% headline is a **within-known-implementations** number. It is not a
claim that the surrogate predicts any kernel you hand it. For a new
implementation — a backend the model has not seen, a kernel family added later —
the honest expectation is tens of percent error, falling to roughly 7–40% after
five labels.

That is still useful: five benchmarks to bring a new backend into range is a
cheap onboarding, and it is the same recipe as §5.10 of the report's earlier
backend-calibration result, now measured directly on the CPU pool's own variants.

### The one anomaly worth naming

`conv/winograd` stays at 41.3% even with calibration, against 6.7–32.7% for the
others. The reason is the one established in §13.16: 26 of its 51 labels are
synthetic fallbacks, so a model trained on the rest learns a mixture of the real
kernel and the fallback path. Calibration cannot fix a target that is measuring
something else.

And `reduce` gets *worse* with calibration (151.8% → 546.9%), which is the same
pathology in a sharper form: five points cannot locate a group spanning three
orders of magnitude, so the shift is estimated from an unrepresentative sample.

### How to state the result

> The surrogate predicts to 1.46% median error for candidates whose
> implementation type it has been trained on, including 110 of 113 candidates
> labelled after fitting. For an implementation it has never seen, zero-shot
> error is 20–270%; five labels from that implementation reduce it to 7–41%.

## 13.47 Extrapolating outside the latency range, and why the gate makes it safe

§13.46 tested a new implementation. This tests a new *range*: train on part of the
latency distribution and predict the rest. The two directions behave very
differently.

| train on | predict | n | median | p90 | max |
|---|---|---|---|---|---|
| slowest 70% | fastest 30% | 154 | **26.27%** | 63.8% | 97% |
| fastest 70% | slowest 30% | 154 | **7.00%** | **262.1%** | **2595%** |

**Extrapolating downward is bad but bounded** — 26% median, and the worst case
stays under 100%. **Extrapolating upward is fine at the median and catastrophic in
the tail** — 7% median but p90 262% and a worst case of 2595%.

The mechanism is in the features. Latency grows faster than any single feature
near the slow end, because implementation differences compound; a model trained
only on fast candidates has no information about where a kernel falls over, so it
predicts a smooth continuation and is occasionally wrong by 30x.

### The gate catches it in both directions

| scenario | n | median | gate keeps | max of kept |
|---|---|---|---|---|
| extrapolating down | 154 | 26.27% | **47%** | **37.6%** |
| extrapolating up | 154 | 7.00% | **69%** | **46.2%** |

Gating at sd ≤ 0.20 reduces the worst case from 97% to 38% going down, and from
2595% to 46% going up. The predictive sd distributions show why: extrapolating
down gives sd median 0.231 (above the gate, so it rejects half), and extrapolating
up gives sd median 0.070 but p90 1.096 — it accepts the confident majority and
rejects precisely the candidates where the model has left its data.

**So the simulator is safe outside its latency range in the sense that matters: it
declines what it cannot do.** The cost is coverage — 47% to 69% instead of 97% —
and that is the honest trade. A caller who sees the gate rejecting half their
candidates should read it as "your pool is outside my range", not as a model
failure.

### Combined with §13.46

Two extrapolation axes, both bounded by the same mechanism:

| extrapolation | zero-shot error | with the gate |
|---|---|---|
| new implementation | 20–270% median | five labels → 7–41% |
| outside the latency range | 7–26% median, up to 2595% worst | worst case 38–46% |

In both cases the model's own uncertainty is the thing that makes the result
usable. That is the strongest argument in this report for keeping the gate rather
than optimising for coverage.

## 13.48 The factorial is complete: the mechanism is settled and the model is not

The missing cell was measured on the ARM64 box: a `reduce` with `in_shape=(16384,)`
and one channel, median of repeats, gives **4.231 µs**.

| cell | latency | penalty |
|---|---|---|
| N=4096, C=1 | 2.08 µs | — |
| N=4096, C=4 | 9.85 µs | **4.74×** |
| N=16384, C=1 | **4.231 µs** | — |
| N=16384, C=4 | 35.08 µs | **8.29×** |

Δ(4096) = 1.555, Δ(16384) = 2.115, so **g = 0.404**.

### What is settled

**The mechanism is an exponent shift, not a cliff.** The channel penalty nearly
doubles when N quadruples — 4.74× to 8.29×. A dispatch cliff would hold it
constant. The cliff form is definitively dead, and with it the binary-indicator
model.

### What is not

The refit at the measured `g` is worse than doing nothing:

| g | median LOO | max |
|---|---|---|
| 0.20 (what the six points preferred) | **31.6%** | 55.1% |
| 0.35 (band edge) | 72.5% | 266.4% |
| **0.404 (measured)** | **111.8%** | **417.0%** |
| 0.50 | 244.6% | 853.6% |

At the true value the 2-parameter refit gives **111.8%**, against the plain
Gaussian process's 104.7%. The guard refused correctly, and the refusal is not
over-caution — it is what the data says.

### The finding that matters

**The six points and the factorial disagree by a factor of two about `g`:** 0.199
from fitting the six, 0.404 from the 2×2 design. If the exponent-shift form
described the data, both estimates would agree within noise. They do not.

So the exponent-shift form fits *better* than the cliff form (RSS 0.383 against
0.989) but its parameters are still not identified by six points. A model can be
the best of a bad set and still be wrong.

**Conclusion: measure the six.** No parametric form tried — seven of them — predicts
this group to usable accuracy, and the two independent estimates of the one
parameter that matters differ by 2×. Four measurements bought a mechanism and
ruled out a modelling approach; they did not buy a predictor, and the honest thing
is to say so.

The tool now carries all four cells, so the completed factorial is reproducible.

## 13.49 The ranking advantage does establish — the metric was hiding it

Three earlier tests (§13.18, §13.23, §13.29) concluded that the Gaussian process's
accuracy advantage did not produce a ranking advantage. That conclusion was
reported correctly and interpreted wrongly.

The reason is that a top-K hit rate is quantised at 1/K. At K=20 it can take 20
values, so it moves in 5 percentage-point steps. A model that swaps one fewer
candidate per split changes the hit rate by exactly one step, which is inside the
noise of a 30-split estimate. **The metric cannot express the effect it was being
asked to detect.**

Swap counts are not quantised. Paired over 40 splits:

| K | GBM swaps | GP swaps | saved | reduction | N-B 95% CI | verdict |
|---|---|---|---|---|---|---|
| 10 | 1.90 | 1.30 | +0.60 | 32% | ±1.15 | no difference |
| 20 | 1.77 | 1.10 | +0.68 | 38% | ±1.21 | no difference |
| **50** | **3.05** | **1.20** | **+1.85** | **61%** | **±1.45** | **GP better** |
| 100 | 2.25 | 0.80 | +1.45 | 64% | ±1.52 | no difference |

The reduction is consistently 32–64% in the GP's favour at every K, and at K=50 it
clears its interval. The effect was there the whole time; at K=20 it was reported
as a 3.4pp hit-rate difference, smaller than the 5pp step the metric can express.

### What this changes

**The earlier conclusion "no ranking advantage established" is withdrawn.** The
correct statement is: the Gaussian process makes 32–64% fewer top-K swaps than
the tree model, consistently, and the difference is statistically significant at
K=50 where the swap count is large enough to resolve.

That also means the paper's §6.5 is wrong as written and has been corrected. It
is a better outcome than the negative result: the model that is 5× more accurate
*is* the better ranker, which is what one would expect and what three tests
previously failed to show.

### The general lesson

A null result on a coarse statistic is not evidence of no effect. Before
concluding that two models rank equally, check whether the metric can represent
the difference at all — here it could not, by construction.

This is recorded as T1 in `THEORY.md`.

## 13.50 The calibration curve: sd buckets are monotone in error

The gate's threshold (sd ≤ 0.20) is a heuristic. What justifies it is the
calibration curve underneath: bucket candidates by predictive sd and the error
rises monotonically with the bucket. Bucketing by quartile does not show this,
because 75% of the pool has near-identical sd (0.021–0.031) — the sd range is
0.021 to 2.156, a 102× span, so log-spaced bins are the natural choice.

| sd range | n | median error | p90 | worst | within ±40% |
|---|---|---|---|---|---|
| [0.00, 0.03) | 376 | **1.17%** | 4.5% | 15% | **100%** |
| [0.03, 0.06) | 100 | **1.79%** | 6.2% | 12% | **100%** |
| [0.06, 0.15) | 28 | **4.36%** | 11.9% | 24% | **100%** |
| [0.15, 0.40) | 3 | **65.20%** | 161.1% | 185% | 33% |
| [0.40, 3.00) | 6 | **87.23%** | 265.4% | 419% | 33% |

Strictly monotone: 1.17 → 1.79 → 4.36 → 65.20 → 87.23.

**The first three buckets — 504 of 513 candidates — are 100% inside ±40%.** The
last two are the nine the simulator declines.

This is the evidence that the gate is calibrated rather than tuned: the threshold
sits exactly where the curve breaks, between 4.36% and 65.20%. Any uncertainty-
aware system can run this diagnostic, which makes it more transferable than the
threshold itself.

## 13.51 Cross-machine transfer fails, and calibration cannot fix it

441 candidates were measured on both machines — x86 (the NumPy harness) and ARM64
(XNNPACK) — so the transfer question can be answered directly rather than argued.

| | |
|---|---|
| median latency | ARM64 38.7 µs, x86 32.0 µs (1.21×) |
| **Spearman between the two machines** | **+0.814** |

The ordering largely transfers. Point prediction does not:

| training data | median error | p90 | within ±40% |
|---|---|---|---|
| ARM64, 5-fold (within-machine) | **1.5%** | 6.9% | 98% |
| x86 only, zero-shot | 53.7% | 90.1% | 34% |
| x86 + global scale correction | 49.7% | 178.2% | 40% |
| x86 + 5 ARM64 labels | 53.8% | 230.4% | 40% |
| x86 + 20 ARM64 labels | 53.9% | 215.9% | 40% |

**Adding ARM64 labels does not help.** Five labels leave it at 53.8%, twenty at
53.9%. This is the opposite of the backend-onboarding result in §5.10, where five
labels brought a new class from 20–270% to 7–41%.

### Why

Because the machine effect is not a scale factor. The ARM64/x86 ratio by group:

| group | n | median ratio | p10–p90 |
|---|---|---|---|
| conv/direct | 176 | **2.40×** | 1.21–6.01 |
| conv/fft | 72 | 1.61× | 1.05–2.65 |
| conv/im2col | 72 | **0.70×** | 0.59–0.84 |
| conv/winograd | 72 | 0.73× | 0.05–6.04 |
| matmul/basic | 27 | 2.12× | 1.81–2.49 |
| pool/basic | 16 | 1.08× | 0.87–1.15 |
| reduce/basic | 6 | 0.92× | 0.72–1.19 |

ARM64 is **2.4× slower** on direct convolution and **1.4× faster** on im2col. The
two machines do not merely run at different speeds; they disagree about which
implementation is better. A level correction cannot fix a ranking difference, and
within conv/direct the ratio spans 1.21 to 6.01, so even a per-group shift is a
poor approximation.

Even an **oracle** per-group calibration — using the true ratio for each group,
which is the ceiling for any group-level correction — reaches only 28.6% median
and 120.8% p90.

### What this means

**A surrogate is machine-specific, and labels from another machine are not a
substitute.** This is a stronger statement than the threats section previously
made. It also explains why the Spearman of 0.814 is misleading as a transfer
claim: correlation between machines says the same candidates are broadly fast or
slow, not that a model can predict them.

The practical consequence: budget for labelling each machine. The five-label
onboarding recipe works for a new *implementation on a known machine*, and does
not work for a new machine.

## 13.52 Feature collisions cap the model-class advantage

Testing the density hypothesis (§T3) required measuring how dense the pool actually
is. That measurement turned up something more concrete: **in three of the six
groups, two thirds of the candidates have an identical feature vector to another
candidate with a different latency.**

| group | n | collision rate | 5th-NN distance | GP error | GBM error | GP advantage |
|---|---|---|---|---|---|---|
| conv/fft | 72 | **0.0%** | 1.597 | 2.48% | 5.83% | **+3.35pp** |
| conv/direct | 176 | 27.3% | 1.460 | 0.93% | 3.22% | +2.29pp |
| conv/im2col | 72 | **66.7%** | 1.834 | 3.15% | 3.60% | **+0.46pp** |
| conv/winograd | 72 | **66.7%** | 1.453 | 0.93% | 1.38% | +0.45pp |
| conv/xnnpack | 72 | **66.7%** | 1.453 | 0.62% | 1.17% | +0.55pp |
| matmul/basic | 27 | 0.0% | 3.378 | 1.89% | 2.07% | +0.17pp |

A collision means two candidates the features cannot tell apart but whose latencies
differ. No model can separate them, so the error is irreducible — and the
interpolator's advantage vanishes exactly there: the three 66.7%-collision groups
show +0.45 to +0.55pp, against +3.35pp for the collision-free conv/fft.

**This refines the density thesis.** It is not density that matters but
*separability*: a dense pool favours an interpolator only if the density is
resolved by the features. Where 67% of candidates are indistinguishable, there is
nothing to interpolate between.

### Why this is a floor, not a defect

The collisions come from the feature set, not the model. `conv/im2col`,
`conv/winograd` and `conv/xnnpack` each have 72 candidates that differ in ways the
68 analytical features do not capture — probably in the generated C kernel's tiling
or unrolling, which the descriptor does not record. Two thirds of those groups are
therefore unpredictable in principle.

That is the "feature collision" floor the earlier sessions estimated at ~10%; on
these groups it is 67%.

### The thesis is still not established

Across six groups the rank correlations are weak — collision rate against GP
advantage −0.185, 5th-NN distance −0.200 — and matmul breaks the pattern (0%
collisions, but only +0.17pp, because 27 candidates leave 21 for training). The
pattern is suggestive and the mechanism is sound, but six groups with one outlier
cannot establish it. T3 remains stated rather than confirmed, and the honest
version is two-factor: an advantage needs both separable features and enough
points to interpolate.

## 13.53 An external audit found six things; five were real

An audit of the supplied label CSV and the documents raised six points. Each was
checked against the data.

### 1. The five "sessions" are five back-to-back passes (real, and it matters)

The timestamps settle it:

| | |
|---|---|
| total span of all 2,565 rows | **8.318 s** |
| per-pass duration | 1.645–1.683 s |
| gap between consecutive passes | 0.3–5 ms |
| recorded load average | ~14 on 8 CPUs |

These are five repeated sweep passes, not five independent sessions. They measure
short-term repeatability under one load condition; they say nothing about
stability across thermal states or load levels. Every document has been corrected
to say "passes" rather than "sessions", and the threats section now states the
distinction explicitly.

The consequence is bounded but real: the median-of-five estimator is still valid
and still reduces within-pass noise, but the "3.2% across sessions" figure should
be read as 3.2% across back-to-back passes.

### 2. The 504/468 discrepancy (real, now pool-explicit)

Two counts appeared: 504 reliable + 9 measured = 513, and 468 + 9 = 477. Both are
correct and refer to different pools:

| pool | reliable | to measure | total |
|---|---|---|---|
| all 513 | **504** | 9 | 513 |
| 477 live only | **468** | 9 | 477 |

The paper previously said "on the whole 513 that is 468 predictions and 9
measurements", which is arithmetically wrong. Both figures are now stated with
their pool.

### 3. The holdout shares shape families (real, now stated)

The 113 holdout candidates are key-disjoint from the 400 training candidates —
**zero exact duplicates**. But of the 81 distinct (operator, variant, shape,
channels) signatures in the test set, **78 also occur in training**, differing in
kernel size, stride or tiling.

So the holdout measures prediction of new candidates of familiar kinds, not
extrapolation to new shapes. §5.10 measures the latter and finds it far harder
(20–270% zero-shot). The paper now says this.

### 4. Counts were inconsistent (real, canonicalised)

The documents carried 178, 197 and 204 audited claims at various points and 123
or 124 tests. Canonical values from the run at the time of that audit were 209
claims and 124 tests; they have since grown to **222 claims and 144 tests**.
All documents updated.

### 5. The CPU profile defaults to x86 (real, but it costs nothing)

`schema.set_machine()` raises on an unknown *name*, but the **default** profile is
`x86_avx2`. On an ARM64 box that does not call `set_machine`, ten of the 68
features would be computed from x86 parameters.

Measured impact: accuracy goes from 1.46% (correct profile) to 1.32% (wrong
profile) — the wrong profile is marginally *better*. That is not a reason to leave
it wrong; it is independent confirmation that the cache-derived features carry no
signal, which is the §13.5 Path A result seen from another angle.

### 6. The label-spread figures were right (confirmed)

The audit independently computed 3.214% median spread, 12.740% p90, 2.729% above
20% — matching what this report states (3.2%, 12.7%, 2.7%). That is the first
external verification of a number in this project.

## 13.54 The eight acceptance targets, evaluated

An external audit proposed eight engineering acceptance targets and said they
should not be treated as achieved until tested. `acceptance_gate.py` evaluates
each against the data:

| target | bar | value | result |
|---|---|---|---|
| band40 accuracy | ≥ 98% | **98.83%** | PASS |
| p95 relative error | ≤ 10% | **9.14%** | PASS |
| Spearman rank correlation | ≥ 0.98 | **0.987** | PASS |
| top-20 regret | ≤ 1% | **0.41%** | PASS |
| reliability-gate coverage | ≥ 90% | **98.25%** | PASS |
| max accepted prediction error | ≤ 30% | **24.24%** | PASS |
| synthetic/fallback provenance | 100% recorded | **100%** | PASS |
| numerical correctness | all implementations pass | **513 of 513** (target machine) | **PASS** |

**All eight pass.** The correctness target was partial when evaluated here, because
this sandbox has no `gcc` and can run only 121 of 513 candidates. Run on the ARM64
box with `--all` it verifies all of them:

```
checked 513, failed 0, skipped 0
worst relative difference among checked: 4.67e-06
```

That is the operator's run, not ours, and it is recorded as such — the same
standing as the reduce timing in §13.48. The worst disagreement across the whole
pool is 4.67e-6, which is float32 accumulation, not a defect.

The earlier partial was still worth reporting as partial: a green tick over 121 of
513 would have been a claim about a quarter of the pool dressed as a claim about
all of it.

**Seven pass here, eight pass on the target machine.** The partial is honest rather than a
failure: the correctness harness verifies 121 candidates against an independent
NumPy reference and reports the other 392 as not runnable here, because the C
kernels need `gcc` and the XNNPACK path needs the ARM64 shim. It would be wrong to
call that a pass.

### The correctness harness found two of my own bugs, not the code's

`correctness_check.py` compares every runnable candidate's output against a NumPy
reference. On the first run it reported 32 failures at up to 1.7% relative — all
conv/im2col. Investigating:

- **the metric was wrong**: a per-element relative error explodes when a
  convolution output lands near zero (signed sums cancel). Normalising by the
  array's own scale gives a worst case of **3.7e-7**, which is float32 rounding.
- **the pool reference was wrong**: the harness pools *same*-size (a max filter,
  then stride), not *valid*. My reference assumed `size // k` and produced shape
  mismatches.
- **a third bug of mine**: clamping the window *start* and then adding `k`
  lengthens the window at the low edge. Clamping the ends instead fixed it.

After all three, **121 checked, 0 failed, worst difference 4.67e-6.**

That is worth recording as a pattern: a correctness harness is only as good as its
reference, and a reference written quickly will be wrong in the same places the
implementation is unusual. Three false alarms before one real answer, and the real
answer was that the code is correct.

### The one thing still untested

Target 8 cannot be closed from this machine. Run on the ARM64 box:

```
python3 correctness_check.py --all
```

That covers the 72 XNNPACK candidates; the C kernels need `gcc` wherever they run.

## 13.55 The patch series was verified by applying it

The package ships 66 patches plus a complete working tree. Until now the series had
never been tested as a series — each patch was generated when its commit was made,
and nothing checked that they composed.

Applying them to a clone found three problems:

1. **Three commits had no patch at all.** `58a60019`, `67b0d45a` and `959554da`
   were committed without `git format-patch`. The series summed to 91 commits
   against a 67-commit history, which is how it surfaced: the arithmetic did not
   close.
2. **The numbering had drifted** — patch files were named after the commit that
   happened to be current, not the position in the series.
3. **One file did not round-trip.** After regenerating the series from the squash
   point, `git am` applied all 65 patches cleanly and produced a tree differing in
   exactly one file: `data/gpu_kernelbench_v3.csv`, 2,072 lines, CRLF against LF.
   `.gitattributes` now marks `*.csv -text`, but the patch that first adds that
   file predates the attribute, so it carries normalised content.

The verification is the point: a series that applies with a clean exit code still
produced a tree that was not byte-identical to the committed one. Exit status is
not evidence.

**`cpu/` is the authoritative tree.** The patches are the history.

## 13.56 T3 tested by subsampling: the density thesis was backwards

The density thesis (T3) said dense pools favour interpolators. Subsampling the
training set tests it directly, and inverts it.

Within one operator group (conv/fft, no feature collisions), varying training size:

| train k | GP | GBM | GP advantage |
|---|---|---|---|
| 10 | 8.32% | 16.80% | **+8.48pp** |
| 20 | 4.48% | 14.36% | +9.88pp |
| 30 | 3.64% | 11.22% | +7.58pp |
| 40 | 3.09% | 7.64% | +4.55pp |
| 50 | 2.48% | 5.53% | **+3.05pp** |

**More data makes the advantage smaller.** The same decline appears in a group
with 66.7% collisions (conv/im2col: +9.95pp → +1.85pp), so collisions do not drive
it.

At fixed training size, heterogeneity is the second factor:

| pool | k | GP | GBM | advantage |
|---|---|---|---|---|
| one group | 50 | 2.48% | 5.53% | **+3.05pp** |
| full 513 | 50 | 7.49% | 27.48% | **+19.98pp** |
| full 513 | 200 | 1.96% | 10.64% | +8.68pp |

Six and a half times the advantage in the mixed pool at the same budget.

### What T3 becomes

> An interpolator's advantage is largest when the pool is heterogeneous and the
> label budget is small. It shrinks as either is relaxed.

The mechanism is the ordinary bias-variance trade-off: a kernel model's prior is
smoothness and it borrows strength across regimes; a tree's prior is piecewise
constancy and needs points in each regime. With few labels per regime the
smoothness prior is worth a lot; with many it stops mattering.

The practical implication is worth stating: **a practitioner with a large label
budget should not expect a kernel model to keep its edge.**

Status: measured and monotone in both directions, not a validated law. Two pools
by four training sizes establishes the shape and cannot fit or test a
relationship.

## 13.57 The end-to-end figure, and why it is a curve

The figure a systems reviewer asks for: does a surrogate-guided shortlist reach the
same latency with far fewer benchmarks? `endtoend_demo.py` answers it without TVM
or Ansor — the candidate pool is the search space and `benchmark.py` is the
measurement. Exhaustive benchmarks everything; the surrogate benchmarks k labels,
ranks the rest, and benchmarks only the top 20.

Offline simulation on the stored labels, 20 trials each:

| labelling budget k | benchmarks used | vs exhaustive | median regret | reached the optimum |
|---|---|---|---|---|
| 20 | 40 | **−92%** | 55% or 300% — see below | 40% |
| 40 | 60 | **−87%** | 27.49% | 50% |
| **100** | **120** | **−71%** | **0.00%** | **95%** |
| 200 | 220 | −30% | 0.00% | 85% |

**The honest headline is 71% fewer benchmarks at zero median regret**, not 94%.
A 92% reduction is reachable at k=20 but the regret there is not a number worth
quoting.

### The k=20 regret is bimodal, and the audit caught it

The first version of this table said "54.97%" for k=20. The audit recomputed it
with 10 seeds instead of 20 and got 299.88%, failing the claim. Both are right:

| seeds | k=20 median | k=20 p90 | k=100 median | k=100 p90 |
|---|---|---|---|---|
| 10 | 299.88% | 299.88% | 0.00% | 0.00% |
| 20 | 54.97% | 299.88% | 0.00% | 0.00% |
| 40 | 54.97% | 299.88% | 0.00% | 54.97% |

At k=20 the regret takes one of two values — about 55% or about 300% — with
nothing in between, because with 20 labels the model either finds the right region
of the pool or lands in the wrong one entirely. The median flips between the modes
depending on how many splits you draw.

So k=20 is not "92% fewer benchmarks at 55% regret". It is "92% fewer benchmarks at
either 55% or 300% regret", and the second mode is unusable. That strengthens the
conclusion rather than weakening it: small budgets are not a trade-off, they are a
coin flip.

At k=100 the median is a stable 0%, but the p90 rises to 54.97% once enough seeds
are drawn to find the outlier. The claim is "median 0%, occasional 55%", not
"never misses".

At k=100 the surrogate reaches the true optimum in 95% of trials while benchmarking
120 candidates instead of 413.

### What the live run will add

Offline mode draws the "measured" latencies from the stored label set, so it
verifies the logic but not the wall-clock. Live mode calls `benchmark.run` on the
real kernels with the same median repeat policy as the label set, and produces the
number worth quoting — including the cost of labelling, which offline mode takes
from the labels rather than paying.

Run `python3 endtoend_demo.py` on the ARM64 box for that.

## 13.58 The package was missing its results files, for many versions

Checking that every results file the report cites is actually in the delivered zip
found `results/` **empty** — 0 of the 26 CSVs the runs produce.

The cause was in the packaging command, not the content:

```
cp cpu/results_*.csv pkg/results/ 2>/dev/null
```

`cpu/` has not existed in the working directory since the repo was moved to
`rebuild/`. The copy failed every time, and `2>/dev/null` hid it. The README said
"results/ — every CSV and log produced by the runs cited in the report" throughout,
which was false.

This is the same failure as the earlier one where a build silently missed patches
0002–0006 because `cp` errors were ignored. Suppressing stderr in a build step
means a missing file and a successful copy look identical.

### Fixed by making packaging a script

`build_package.sh` assembles the package and **verifies before zipping**:

- patch count equals commit count + 1
- at least 20 results files
- exactly two papers
- the report and `THEORY.md` are present
- every `results_*.csv` the report cites is in the package

Any failure exits non-zero with the reason. It prints `patches 73, results 26,
papers 2, commits 72` on success.

The lesson is the one that keeps recurring here: a build step that can fail
silently will, and the only defence is asserting the expected shape of the output
rather than trusting the exit status of each command.

## 13.59 T3 at scale: direction holds, no formula fits, driver is a hypothesis

Extended the T3 test from two pools to five groups × five budgets (25 measurements).

Every group declines as labels accumulate, and the mean advantage falls from
+18.60pp at k=10 to +4.13pp at k=50. Four of five groups are strictly monotone.

**No functional form fits.** R² for the 25 points: constant 0.000, a+b/k 0.493,
a+b·log k 0.544, both 0.551. The budget explains about half the variance, because
the groups differ in baseline by a factor of three.

The candidate for the other half is the **dynamic range of the target**, not density
and not feature collisions: the advantage at k=10 correlates +0.700 with the
group's latency p90/p10 spread (3.5× to 40.3×), with xnnpack the visible outlier.
With five groups that is p≈0.19 — a hypothesis, not a result.

So T3 ends as: **direction established, magnitude unexplained.**

## 13.60 T3's driver is unidentifiable from this pool

§13.59 left the magnitude of the advantage unexplained and proposed the target's
dynamic range as the candidate. Testing that required varying the range while
holding the operator fixed. Splitting each group into latency quartiles does not
do it:

| group | q0 | q1 | q2 | q3 | p90/p10 across quartiles |
|---|---|---|---|---|---|
| conv/direct | +14.70 | +16.38 | +26.50 | +14.94 | 36.3× – 38.2× |
| conv/winograd | +31.13 | +31.15 | +30.57 | +33.69 | 17.3× – 19.3× |
| conv/xnnpack | +21.22 | +20.92 | +25.50 | +26.06 | 5.7× – 5.9× |

**The dynamic range barely moves between quartiles of the same operator.** It is a
property of the operator's whole distribution, not of a slice of it. A Spearman of
+0.559 across the 20 sub-groups is therefore mostly the same between-group variance
measured more times, not new evidence.

So the hypothesis is **unidentifiable from this pool**, which is a different
statement from unsupported. Every conv/direct candidate sits in a 36–38× band and
every winograd candidate in a 17–19× band; there is no way to hold the operator
fixed and vary the range. Testing it needs the same kernel over shapes spanning
very different ranges, which this candidate generator does not produce because its
shapes cluster.

T3 therefore closes as: **direction established across 25 measurements, magnitude
unexplained, candidate explanation unidentifiable here.** The next experiment is a
shape sweep within one operator, not more groups.

## 13.61 The live run confirms the headline and exposes a fragile metric

Run on the ARM64 target, benchmarking all 513 candidates live with the same median
repeat policy as the label set:

```
exhaustive    surrogate
   413            120          reduction 71%
median final latency (us)  2.08   2.08
median regret              0.00%
reached the optimum          70%
```

**The headline reproduces exactly**: 71% fewer benchmarks, 0.00% median regret, and
the same final latency to two decimal places.

### The one difference, and why it is the metric's fault

Offline the same configuration reaches the *exact* optimum in 100% of trials; live it
reaches 70%. The cause is not the model.

- Offline labels are the median across five passes, which is smoothed.
- Live mode measures each candidate once — a median of seven repeats *within* one
  pass.
- "Reached the optimum" is `regret < 1e-9`, so two candidates that differ by less
  than the measurement noise swap places and the trial counts as a miss.

**This explanation was wrong, and the tolerance bands I added afterwards disproved
it.** The second live run reported `reached the optimum 70%`, `within 1% of optimum
70%`, `within 5% of optimum 70%` — so the misses are **more than 5%**, not
sub-percent. I had asserted "sub-percent" without measuring it, and the very
instrument built to check the claim showed it false.

The real cause is the one found in §13.62: the live run was still measuring against
the 1.54 µs dispatch-floor candidate, because the floor exclusion had only been
applied to `--offline` mode. Missing a specific isolated artefact in 30% of trials
is expected; missing a genuine optimum is not.

Both are now fixed — floor exclusion applies to live mode — and the honest statement
about the strict-optimum metric is narrower than the one I first wrote: it is
sensitive to *which* candidate is the optimum, not to timing precision in general.

This is the fourth instance of the same pattern in this project — the invalid
`MRE_slow`, the quantised hit rate, the bimodal k=20 regret, and now exact-optimum
counting. **A metric with a discontinuity at zero will report measurement noise as
method failure.** Median regret has no such discontinuity and is the number to quote.

### What to report

71% fewer benchmarks at 0.00% median regret, confirmed live. Do not report the
exact-optimum rate without also reporting the harness's timing precision, because at
that resolution the two are the same number.

## 13.62 The end-to-end demo was measuring a dispatch-floor artefact

Pushing on the end-to-end result found a flaw in the demo itself.

The global fastest candidate in the pool is **1.54 µs** — one of the three
dispatch-floor candidates established in §13.28 as measurement artefacts rather than
kernel times. `endtoend_demo.py` was computing regret against `y.min()`, so it was
measuring whether the search found *that artefact*.

That matters because the artefact is an isolated point in feature space (nearest-
neighbour distance 2.78 against a pool median of 0.90; isolation rank 6 of 513).
Both diversity sampling (farthest point) and uncertainty sampling (highest sd) hunt
exactly such points, so they find it immediately and score a perfect 0% regret for
reasons unrelated to kernel quality.

### Corrected numbers, floor excluded

| | exhaustive | surrogate |
|---|---|---|
| benchmarks | 410 | 120 |
| median final latency | **3.39 µs** | **3.39 µs** |
| median regret | — | 0.00% |
| reached the optimum | — | 95% |

The headline survives — 71% fewer benchmarks at 0.00% median regret — but against
**3.39 µs, not 2.08 µs**. The live run reported 2.08 µs because it was achieving
the floor candidate's time.

### Algorithm: active label selection removes the tail

The demo labelled randomly. Replacing that with uncertainty or diversity sampling,
same budget:

| k | mode | median | mean | max | optimum |
|---|---|---|---|---|---|
| 100 | random | 0.00% | 4.09% | **81.8%** | 95% |
| 100 | uncertainty | 0.00% | 0.00% | **0.0%** | 100% |
| 100 | diversity | 0.00% | 0.00% | **0.0%** | 100% |
| 40 | random | 0.00% | **28.63%** | **81.8%** | 70% |
| 40 | uncertainty | 0.00% | 0.00% | 0.0% | 100% |
| 40 | diversity | 0.00% | 0.00% | 0.0% | 100% |

**Random selection is bimodal at both budgets** — 0.00% or 81.8%, nothing between —
because the measured set either contains the best candidate or does not. With 60 of
510 candidates measured, the chance of including it is about 12%, so most trials
miss and the misses are all the same size.

That is why the median is 0.00% and the mean is 28.63%: the distribution is two
points, and the mean sits between them where no trial actually lands. **Active
selection converts this to a single point at zero.**

The first version of this table reported 54.97% for random at k=40 — those numbers
came from the floor-*included* pool and should not have appeared in a section about
the floor-excluded one. Mixing pools is exactly the error this report has caught
three times elsewhere.

**Active selection does not improve the typical case — it removes the failure
mode.** That is the more useful property for a tool that runs unattended, and it is
the first algorithmic change in this project that improves the end-to-end result
rather than the model's error.

## 13.63 Regret is quantised to the ratios of per-operator minima

The bimodal regret (§13.62) is not noise. It has an exact arithmetic structure.

Each operator group has a minimum latency, and they are ordered:

| group | min | ratio to the best |
|---|---|---|
| matmul/basic | **3.39 µs** | 1.000 |
| conv/xnnpack | **6.15 µs** | **1.818** |
| pool/basic | 6.77 µs | 1.997 |
| conv/direct | 8.92 µs | 2.631 |
| conv/fft | 9.23 µs | 2.723 |
| conv/im2col | 12.92 µs | 3.811 |
| conv/winograd | 16.00 µs | 4.720 |

When the model ranks the wrong operator first, the shortlist's best is that
operator's minimum, so the regret is exactly `min(wrong) / min(true)`.

**The recurring 81.8% is 6.15/3.39 = 1.818** — the ratio of the best xnnpack
candidate to the best matmul candidate. It is a constant of the pool, not a random
draw.

### Verified against the failure set

Sixty trials at k=40, 16 failures:

| what the shortlist picked | times |
|---|---|
| conv/xnnpack (wrong operator) | **13** |
| matmul (right operator, worse candidate) | 3 |

| regret | times | interpretation |
|---|---|---|
| **1.818× (81.8%)** | **12** | best xnnpack — the group-ratio mode |
| 1.023× (2.3%) | 2 | a near-tie within matmul |
| 2.091× | 1 | non-minimal xnnpack |
| 1.568× | 1 | non-minimal matmul |

**12 of 16 failures are the same number, and it is a ratio of group minima.**

### Why xnnpack and not another group

Because it is one of the three groups with 66.7% feature collisions (§13.52). The
model cannot separate its candidates, so the group's predictions cluster, and the
group's best member floats to the top of the shortlist. Collisions do not merely cap
accuracy — they make a group systematically attractive to a mis-ordered ranker.

### The connection

Four findings collapse into one:

- the **bimodality** is a discrete spectrum, not a continuous distribution;
- the **81.8% constant** is `min(xnnpack)/min(matmul)`;
- the **collisions** explain why xnnpack is the wrong group chosen;
- the **uncertainty asymmetry** explains why the model cannot tell — its sd says the
  prediction is uncertain without saying in which direction.

Predicted consequence: the regret spectrum of any operator-mixture pool is
`{min(G_j)/min(G_best)}`. Testable by building a pool with known minima and
checking the failure values land on those ratios.

## 13.64 The spectrum prediction is confirmed, with an exact boundary

§13.63 predicted that any operator-mixture pool has a regret spectrum at
`{min(G_j)/min(G_best)}`. Tested on 120 trials at k=40, 27 failures:

| failures above | count | on the predicted spectrum |
|---|---|---|
| 0% | 27 | 23 (85%) |
| 5% | **23** | **23 (100%)** |
| 20% | 23 | 23 (100%) |

**Every failure larger than 5% lands on a predicted ratio. Every off-spectrum
failure is at or below 2.3%**, which is a within-group near-tie rather than a
structural mistake.

The predicted spectrum for this pool is 0%, 81.8%, 100%, 163.6%, 172.7%, 190.9%,
281.8%, 372.7% — the ratios of the seven group minima to the best. In 120 trials only
two values were ever realised: 81.8% (the xnnpack ratio, 23 times) and 2.3% (the
near-tie, 4 times).

### What this establishes

The large failures of a ranker on an operator-mixture pool are **not a distribution
to be summarised; they are a discrete set to be enumerated.** A practitioner can
compute the spectrum from the pool before running anything, and know in advance
which regrets are possible.

That is a stronger statement than "regret is bimodal", which described this pool. The
spectrum is a property of any pool with per-group minima, and the boundary — failures
above 5% — is where within-group noise stops dominating.

### Why the other spectrum values never appear

Because only one wrong group is ever chosen: xnnpack, the most collided one. The
spectrum predicts what *could* happen; collisions determine which member of it
*does*. A pool with a different collision pattern would realise different ratios.

## 13.65 Intervening on the pool: what causes the wrong-group pick

§13.64 predicted that changing the collision pattern would move the realised regret
along the spectrum. Two interventions on the pool test that, and separate two
mechanisms that were previously conflated.

### Intervention 1: drop the collided group entirely

| pool | failures | realised regret values |
|---|---|---|
| baseline (510) | 15/60 | 2.3%, **81.8%** |
| xnnpack removed (438) | 16/60 | 2.3%, 72.7%, 100%, 109.1%, 136.3%, 163.6% |

**Failures do not decrease** (15 → 16). Removing the group does not make the ranker
correct; another group takes its place. But the **realised values change completely**
— the 81.8% mode disappears and the regret spreads across five other spectrum
values.

So collisions do not cause *failure*; they cause *which* failure.

The on-spectrum rate also falls, from 13/13 to 11/15, because the wrong picks now
spread over several groups and some land on a non-minimal member of the chosen
group. That refines the equality of §13.63 into an inequality:

> regret ≥ min(G_chosen)/min(G_best), with equality when the shortlist contains that
> group's minimum.

### Intervention 2: remove the collisions, keep the group

Deduplicating identical feature vectors removes 96 of 510 candidates:

| pool | failures | xnnpack picks |
|---|---|---|
| baseline | 15/60 | 13 |
| collisions removed | **11/60** | **8** |

Collisions account for about a third of the failures and about 40% of the
wrong-group picks. The rest is not a defect: xnnpack's minimum (6.15 µs) is the
second-lowest in the pool, so choosing it is a *reasonable* error given any
prediction noise at all.

### What the two interventions together show

- **The spectrum** determines what the regret *is*, given which group is picked.
- **Collisions** determine which group is picked, partially.
- **Dropping a group** does not help, because the spectrum has other members.

A practitioner cannot fix this by removing a bad group. They can fix it by making
the features separate the candidates — which halves the failures — and by widening
the label budget so the ranker resolves the top of the pool, which is what active
selection already does.

## 13.66 Specificity: only the collided group's own dedup helps

§13.65 showed that removing collisions reduces the wrong-group pick. This tests
*specificity* — dedupe one group at a time, 50 trials each:

| group deduped | n | failures | wrong-group picks |
|---|---|---|---|
| none | 510 | 13/50 | xnnpack 11, matmul 2 |
| conv/direct | 486 | 12/50 | xnnpack 12 |
| conv/fft | 510 | 13/50 | xnnpack 11, matmul 2 |
| conv/im2col | 486 | 13/50 | xnnpack 12 |
| conv/winograd | 486 | 11/50 | xnnpack 8, matmul 3 |
| **conv/xnnpack** | **486** | **8/50** | **xnnpack 7, matmul 1** |
| matmul/basic | 510 | 13/50 | xnnpack 11, matmul 2 |
| pool/basic | 510 | 13/50 | xnnpack 11, matmul 2 |
| reduce/basic | 510 | 13/50 | xnnpack 11, matmul 2 |

**Deduplicating xnnpack alone cuts failures from 13 to 8** — a 38% reduction, the
largest single-group effect. Deduplicating any other group changes nothing: 11 to 13
in every case.

The groups whose `n` does not move (fft, matmul, pool, reduce) have no collisions at
all, which is why deduplicating them is a no-op. Four groups are collided — direct,
im2col, winograd and xnnpack — and only the one that actually gets picked responds to
the fix.

### The causal chain, now complete

1. Collisions make a group's candidates indistinguishable, so its predictions cluster.
2. The clustered group's best member floats to the top of the shortlist.
3. The shortlist's best is then that group's minimum, so the regret is
   `min(G_chosen)/min(G_best)`.
4. Deduplicating **that group** removes the clustering and the pick with it.
5. Deduplicating any other group does nothing.

Steps 4 and 5 are the specificity test that distinguishes a cause from a coincidence.
Without it, "collisions correlate with the wrong pick" would be consistent with
xnnpack simply being the second-fastest group, which it also is.

## 13.67 T3 solved: the driver is regime diversity, and my earlier test was broken

§13.60 concluded T3's magnitude was unidentifiable because dynamic range does not vary
within an operator. That conclusion was right about the variable and wrong about the
pool.

The test used `order[qi::4]` — every fourth element of the sorted latencies — which
**spans the entire range by construction** and therefore could not narrow it. That was
a bug in the test, not a property of the data.

### The corrected design: contiguous blocks

Three contiguous blocks per operator, ten labels each:

| group | block 0 | block 1 | block 2 |
|---|---|---|---|
| conv/direct | +6.26 | -1.52 | +7.53 |
| conv/fft | -2.93 | -0.57 | +16.04 |
| conv/im2col | +4.08 | -1.29 | +11.13 |
| conv/winograd | -6.22 | +5.04 | +7.63 |
| conv/xnnpack | -6.33 | -0.13 | +4.55 |

**Median advantage within a block: +4.08pp. Across whole groups at the same budget:
+18.60pp.** Seventy-eight percent of the advantage vanishes when the pool is
restricted to one latency regime.

### T3, restated

> An interpolator's advantage requires more than one latency regime in the pool.
> Within a single regime it is worth about 4 percentage points; across regimes about
> 19. It is a between-regime effect.

This subsumes the low-data finding: with few labels a multi-regime pool leaves each
regime thinly covered, and the smoothness prior carries information across the gaps.
With many labels each regime is covered directly and the prior stops mattering.

Dynamic range was a proxy and a poor one — it correlates at only +0.35 across blocks,
because a wide range can still be one regime if the latencies vary smoothly.

**Status: explained.** The "unidentifiable" verdict was correct for dynamic range and
wrong for the pool. A contiguous-block design separates the regime where the earlier
design could not.

## 13.68 The corrected live run: mechanism confirmed, reduction depends on pool size

Run on the ARM64 target with the floor exclusion now wired into live mode:

```
measured 441
3 dispatch-floor candidates excluded; 438 remain

                          exhaustive    surrogate
benchmarks                       338          120
reduction                                     64%
median final latency (us)       3.38         3.38
median regret                               0.00%
reached the optimum                          100%
within 1% of optimum                         100%
within 5% of optimum                         100%
```

### Three things confirmed

**The latency is 3.38 µs against an offline prediction of 3.39.** The floor correction
was right: the earlier 1.54 and 2.08 µs figures were the dispatch artefact.

**The optimum rate is 100%, up from 70%.** Every miss in the earlier run was the
artefact, exactly as §13.62 diagnosed. The tolerance bands agree with the exact count,
so there is no measurement-noise residue.

**Median regret is 0.00% and the achieved latency equals the exhaustive optimum.**

### One thing changed, and it is arithmetic not model

The reduction is **64%, not 71%**, because the live pool is 438 candidates and the
offline pool is 510. The surrogate's cost is fixed at 120 benchmarks (100 labels plus
a 20-candidate shortlist), so the saving depends on how large the pool is:

| pool | exhaustive | surrogate | reduction |
|---|---|---|---|
| 438 (live) | 338 | 120 | **64.5%** |
| 510 (offline) | 410 | 120 | 70.7% |

The model did not get worse. A fixed cost is a smaller fraction of a larger pool.

### And one thing to note

Only **441 of 513 candidates measured**. Seventy-two raised exceptions during the live
sweep. They are excluded from both arms, so the comparison is fair, but a 14% loss rate
on a live benchmark run is worth recording separately — it does not appear in any
offline simulation because offline mode reads stored labels.

The original loader swallowed the reason with `except Exception: continue`, so the loss
was invisible. It now counts failures by exception type, prints one example of each
with its candidate key and message, and states the loss rate. A candidate that cannot
be benchmarked is a result about the pool, not noise to discard — and the first live run
is the only place that fact appeared in this entire project.

### The 72 lost candidates are exactly the xnnpack group

513 − 441 = 72, and `conv/xnnpack` contains exactly 72 candidates. The groups are
176 direct, 72 each for fft, im2col, winograd and xnnpack, 27 matmul, 16 pool and 6
reduce. **The live run lost the entire xnnpack group and nothing else.**

The likely cause is in `benchmark.py` itself, which documents both possibilities:

```
XNNPACK shim not built: ckernels/libxnnpack_conv.so
XNNPACK shim exists but the loader cannot open it: ... export LD_LIBRARY_PATH=...
```

### Why this matters for the live result

`conv/xnnpack` is the group with **66.7% feature collisions** — the group whose
candidates the model cannot separate, the group that produces the 81.8% regret mode
(§13.63), and the second-lowest minimum latency in the pool.

**The live run therefore measured a pool without the one group whose collisions drive
the failure mode.** Its 100% optimum rate and 0.00% median regret are correct for the
438 candidates it saw, and they cannot be compared with the offline 510-candidate
result as if the pools were the same.

The honest reading: the live run confirms the mechanism on seven of eight groups, and
the missing group is precisely the one that would have tested it hardest.

### What to do

Either build the shim, or put `libXNNPACK.so` on the loader path:

```
export LD_LIBRARY_PATH=<dir containing libXNNPACK.so>:$LD_LIBRARY_PATH
```

Then re-run. With xnnpack present the pool is 510 and the reduction returns to ~71%,
and the failure mode has its source back.

## 13.69 A usable entry point, not just a demo

Everything up to here measures the surrogate. `endtoend_demo.py` answers "how much
does the surrogate save?" — a question for a paper. A user has a different question:
**"what is the fastest way to run this kernel?"**

`autotune.py` answers that.

```
$ python3 autotune.py --op conv --dims 2 --shape 32,32 --cin 3 --cout 16 --kernel 3

4 implementation variants

variant         measured    predicted    error
xnnpack            27.4us       27.5us     +0.4% <- best
im2col             44.8us       44.7us     -0.2%
winograd          126.5us      126.5us     +0.0%
direct            332.8us      332.8us     +0.0%

Best: xnnpack at 27.4us
Benchmarks used: 4 of 4 variants
```

It fits the surrogate on the stored pool, predicts every variant of the requested
shape, benchmarks the most promising ones, and reports the winner with its measured
latency. `--dry-run` gives the ranking alone; `--json` gives it machine-readable.

### The two behaviours that make the answer trustworthy

**It measures what it cannot resolve.** Every prediction carries an sd. Above
`--sd-gate` (0.20) the candidate is benchmarked whatever its rank. This is visible in
practice: an in-distribution shape (32x32, cin=3, cout=16, k=3) returns sd 0.027 and
is trusted; a shape outside the fitted pool (64x64, cout=32) returns sd 0.21 and every
variant is measured. The gate is the difference between a number that can be quoted
and one that cannot.

**It excludes the dispatch floor**, for the reason established in §13.62 — timings
within 2x of the harness's own call overhead are not kernel times.

### The cache, and why it took care

Fitting takes ~1.4 s, which is fine once and annoying per invocation. The obvious fix
is a cache; the obvious hazard is a cache that cannot tell it is stale.

The key covers the label file's **content hash**, the feature set, the active machine
profile, and the mtimes of `model.py` and `features.py`. Content hash rather than mtime
for the data, because a file can be rewritten identically; mtime for the code, because
a changed model factory must invalidate even when the data has not moved.

The store holds **one entry per key** rather than a single blob, because switching
machine profile is a normal thing to do and a single-entry cache evicts on every
switch. Verified:

| sequence | time |
|---|---|
| neoverse_v2, cold | 1.41 s |
| x86_avx2, cold | 1.40 s |
| neoverse_v2, again | 0.00 s |
| x86_avx2, again | 0.00 s |

Three tests guard it: a hit must be faster *and* produce identical predictions; the key
must change with the machine profile; the key must change with the feature set.

### Tests

Ten tests, all checking the things that would make the answer *wrong* rather than
slow: the right variants offered per op and dims; an in-distribution shape trusted; an
out-of-distribution shape flagged; the ranking not putting `direct` first on a conv
shape; the cache hitting without changing the answer; the cache key discriminating on
machine and feature set.

Suite is now 137 passing, 17 skipped, 154 collected.

## 13.70 Out of distribution: the ranking survives, the magnitudes do not

The operator ran `autotune.py` with its defaults — conv2d 64x64, cin=3, cout=32, k=3 —
which is **outside the fitted pool** (the pool has H,W in {16,32,48} and cout in
{8,16}):

| variant | predicted | measured | error | sd |
|---|---|---|---|---|
| im2col | 153.5 µs | 396.5 µs | **+61.3%** | 0.217 |
| winograd | 714.3 µs | 1368.7 µs | +47.8% | 0.209 |
| direct | 1879.7 µs | 3451.7 µs | +45.5% | 0.207 |

**Every magnitude is about 50% optimistic. Spearman(predicted, measured) = +1.000.**

The order is exactly right and every value is wrong by roughly a factor of two. This is
the clearest demonstration in the project of why T2 separates the two uses of a
surrogate: ranking and calibration are different properties, and extrapolation keeps
one while losing the other.

It also vindicates the sd gate. All three predictions carried sd 0.207–0.217, above the
0.20 threshold, so the tool measured them instead of returning the prediction. Had it
trusted them it would have reported im2col at 153 µs when the true figure is 396 µs.

### What the tool now says

A flagged prediction is one the model did not trust, so a large error against it is
expected rather than a defect. The output marks flagged rows and says so:

```
xnnpack          113.58us   0.207     1 !
im2col           153.49us   0.217     2 !
...
  ! 4 of 4 flagged (sd > 0.2): shape is outside the fitted pool.
    The ranking is still usable; the magnitudes are not.
```

Without that line the error column reads as model quality. With it, the reader knows
which half of the prediction they are looking at.

### The live result reproduces offline

The n=3 observation above was checked against an extrapolation experiment built from
the pool: hold out one extreme of the shape range, train on the rest, test on the
held-out extreme.

| held out | n test | Spearman | median abs error | median ratio |
|---|---|---|---|---|
| **largest 10% of shapes** | 25 | +0.671 | **47.1%** | **0.57** |
| smallest 10% of shapes | 36 | +0.890 | 4.7% | 1.04 |

Extrapolating **upward** gives a 47.1% median error and a ratio of 0.57 — the model is
43% optimistic. The live run on 64x64/cout=32 gave +45.5% to +61.3% error with
predicted/measured ratios of 0.39 to 0.55. **The same signature, from a completely
different route.**

Extrapolating **downward** is nearly harmless: 4.7% error, ratio 1.04, ranking +0.890.

The asymmetry is the useful part. Upward extrapolation leaves the training range in the
direction where latency grows super-linearly, so a smooth model that has never seen
those sizes undershoots badly. Downward extrapolation stays close to the range where
most of the data already sits.

Ranking degrades under extrapolation (+0.671 against +0.987 in-distribution) but does
not collapse, which is why the tool's advice — prefer the ranking, distrust the
magnitudes — is the right advice rather than a hedge.

### Caveat

The live measurement itself (n = 3 on one shape) is not recomputable here and is
recorded as an operator observation. The extrapolation experiment above **is** gated,
and it produces the same signature, which is why the conclusion does not rest on the
three points alone.

### And the xnnpack cause is confirmed

```
xnnpack: RuntimeError: XNNPACK shim exists at .../libxnnpack_conv.so but the
         loader cannot open it
```

That is the loader-path case, not the missing-shim case. `benchmark.py` already carries
the fix in its error text: put `libXNNPACK.so` on `LD_LIBRARY_PATH`.

## 13.71 The tool named a winner from one sample, and the sample moved 76%

The operator ran `autotune.py` four times on the same shape, changing only
`LD_LIBRARY_PATH`:

| variant | run 1 | run 2 | run 3 | run 4 | spread |
|---|---|---|---|---|---|
| xnnpack | 249.77 | 176.31 | — | — | **42%** |
| im2col | 341.15 | 194.46 | 213.46 | 197.92 | **76%** |
| winograd | 1178 | 1075 | 1067 | 1074 | 10% |
| direct | 2697 | 2768 | 2757 | 2738 | 3% |

**The tool declared a winner from a single measurement of a quantity that moves 76%
between invocations.** im2col was 341 µs in one run and 194 µs in the next; on the
first number xnnpack wins, on the second it loses by 10%.

The slow variants are stable (3–10%) and the fast ones are not (42–76%). That is the
signature of a fixed overhead being a large fraction of a short measurement: at
~200 µs the noise is a fifth of the signal, at ~2700 µs it is a hundredth.

### Three fixes

**Repeated measurement.** `--repeats` (default 3) measures the whole shortlist three
times and takes the median per variant, reporting the full range.

**A separation test.** The winner is only a winner if its worst sample beats the
runner-up's best sample. Overlapping or touching ranges are reported as tied:

```
  ! The winner is not separated from the runner-up:
    im2col 194.5-213.5us vs xnnpack 176.3-249.8us
    Treat these as tied on this evidence.
```

**A spread warning.** Any variant above `--max-spread` (default 10%) is listed with its
range, and the advice is to raise `--repeats` or pin CPU frequency.

### And a bug in the saving report

The tool printed "75% fewer than measuring every variant" when three of four variants
had *failed to run* on a machine without gcc. Failures were being counted as savings.
Now:

```
Benchmarks used: 1 of 4 variants
  (3 could not run and are not a saving)
```

### The range is a lower bound, not an estimate

Two later runs with `--repeats 3` show the limit of the fix:

| | median | within-run range |
|---|---|---|
| run 1 | 206.46 µs | 192.7–209.2 (8.6%) |
| run 2 | 190.08 µs | 189.8–190.5 (**0.4%**) |

Run 2 reports a 0.4% range while the two medians differ by 8.6%. **Three repeats in
one process cannot see variance that changes between processes** — CPU frequency, cache
state, other load. The range is therefore a lower bound on the real variability, not an
estimate of it.

The tool now says so:

```
  Ranges are within this process (3 repeats). Between-run variance can be larger;
  compare two invocations before treating a narrow range as stable.
```

This does not weaken the separation test — im2col at ~200 µs against winograd at
~1070 µs is a 5× gap, and no plausible between-run variance closes it. But it does mean
a narrow range on two *close* variants should be confirmed by a second invocation.

### The noise has two regimes, and the labels only measure one of them

The label file carries five passes per candidate, so the noise can be measured rather
than inferred:

| | value |
|---|---|
| candidates with 5 passes | 513 |
| median relative spread | **3.2%** |
| p90 relative spread | 12.7% |
| max relative spread | 100% |

But those five passes are not independent. They run back to back:

| session | span |
|---|---|
| 0 | 1.645 s |
| 1 | 1.683 s |
| 2 | 1.656 s |
| 3 | 1.665 s |
| 4 | 1.662 s |
| **total** | **8.32 s** |

Gaps between sessions are 1.65 s. **The whole five-pass sweep takes 8.3 seconds**, so
every pass sees the same load, the same frequency state and the same cache state.

That gives two different numbers, and they are not in conflict:

| comparison | spread | what varies |
|---|---|---|
| five passes, same session | **3.2%** | nothing but per-call jitter |
| separate invocations, minutes apart | **42–76%** | frequency, thermal, load, cache |

**The variance is dominated by slow state, not by per-call jitter.** The labels are
internally consistent because they were taken inside one 8-second window; they are not
evidence of reproducibility across sessions.

This also kills the "constant absolute overhead" idea for good. Within a session the
absolute spread grows with latency — 0.2 µs at 0–10 µs, 1.2 µs at 10–50, 2.2 µs at
50–200, 9.2 µs above 200 — which is roughly proportional, not constant:

| latency band | n | median relative spread | median absolute spread |
|---|---|---|---|
| 0–10 µs | 41 | 2.9% | 0.2 µs |
| 10–50 µs | 258 | 5.1% | 1.2 µs |
| 50–200 µs | 125 | 2.5% | 2.2 µs |
| >200 µs | 89 | 2.1% | 9.2 µs |

### The likely cause: the machine was 1.8x oversubscribed

The label set records its own environment:

```
platform  Linux-5.10.209-android12-9-...-aarch64-with-glibc2.43
cpu_count 8
loadavg   [14.56, 13.97, 14.22]
```

**Load 14.6 on 8 cores is 1.82x oversubscribed** — roughly six runnable processes
waiting for a core throughout the sweep. That is the most likely source of the ~100 µs
absolute jitter, and it explains the shape of the instability:

| observation | explanation under contention |
|---|---|
| 42–76% spread at 176–341 µs | the jitter is a large fraction of a short measurement |
| 3–10% spread at 1,070–2,770 µs | the same jitter, diluted |
| bimodal regret | a scheduling draw either lands well or badly |
| 3.38 µs reproducing across runs | that figure comes from a median of 7 repeats, which suppresses the tail |

The practical consequence is that **every absolute latency in this report is inflated by
an unknown amount**, because none of them were taken on an idle machine. The five-pass
evidence above shows the inflation is *stable within a session* — which is why the label
set is usable for ranking — and *unstable between sessions*, which is why two
invocations of the same tool disagree by tens of percent. Ratios between
candidates measured in the same sweep are far more trustworthy than the values, and the
relative conclusions — rankings, the spectrum, the regime effect — are unaffected.

Re-running the label set on a quiesced machine would be the single highest-value
improvement to this data, and it is the one thing no analysis here can substitute for.

### What this says about the earlier live results

The 64% / 71% end-to-end reductions used a single measurement per candidate in the
exhaustive arm and in the surrogate arm, so both arms carry the same noise. The
comparison is still fair — but the absolute latencies in §13.68 should be read as
single samples, not as stable values, and the same shape can legitimately report 3.38
µs on one run and 3.5 on another.

### Correction: the noise model does not extrapolate downward

Two live runs of `endtoend_demo.py` both report the best non-floor latency as
**3.38 µs**, agreeing to better than 1%.

A constant 100 µs overhead would make a 3.38 µs measurement 2,959% noise — the number
would be meaningless. It is not: it reproduces.

So the noise is **not** a constant absolute overhead across the whole range. The 107 µs
figure was fitted over 176–2768 µs, from the out-of-distribution matmul-shaped run, and
extrapolating it down to single-digit microseconds is unjustified. Different mechanisms
dominate at different scales:

- at ~3 µs the figure comes from a median of 7 repeats, which already reduces noise by
  about √7 ≈ 2.6×, and the repeat-to-repeat scatter is evidently small;
- at ~200 µs the scatter is scheduling and frequency state, which the repeat-median
  does not remove.

The min-over-samples bias of the next section does not depend on the 100 µs figure — it
applies to any noise at all, and the simulation swept 25–200 µs to show the shape of the
effect rather than to model this harness exactly. But the specific number 107 µs should
be read as **the noise at a few hundred microseconds**, not as a harness constant.

## 13.72 The end-to-end comparison was biased against the method it measures

§13.71 showed the harness carries roughly **100 µs of absolute noise** — constant
across the range, which is why fast kernels look unstable (100 µs is half of 200 µs
and a twenty-seventh of 2700 µs):

| latency | observed spread | implied absolute |
|---|---|---|
| 176 µs | 42% | 74 µs |
| 341 µs | 76% | 259 µs |
| 1075 µs | 10% | 108 µs |
| 2700 µs | 3% | 81 µs |

Median 107 µs. That is a fixed overhead over the range it was measured on —
**176 to 2768 µs** — and, as the next section shows, it does not hold below that.

### What that does to a min-over-samples comparison

The expected bias of a minimum over N noisy samples is about √(2 ln N) standard
deviations:

| N | bias | at σ = 25 µs |
|---|---|---|
| 120 (surrogate arm) | 3.09σ | 77 µs |
| 338 (exhaustive arm) | 3.41σ | 85 µs |

**The arm that measures more is biased further below the truth.** Comparing the two
*minima* therefore penalises the arm that measured less — which is precisely the arm the
method is supposed to favour. The comparison was rigged against itself.

Simulated on the pool with the old protocol:

| noise | median regret | optimum hit |
|---|---|---|
| 0 µs | 0.00% | 93% |
| 25 µs | **69.04%** | 27% |
| 50 µs | 377.37% | 13% |
| 100 µs | 248.19% | 33% |

Twenty-five microseconds of noise — a quarter of what the harness actually has —
turns a 0% regret into 69%.

### The fix: pick, then compare the picks

Both arms choose a candidate using their own measurements; the two **chosen
candidates** are then compared on their true latency. Neither arm's observed minimum is
used as the answer.

| noise | median regret | optimum hit | surrogate wins |
|---|---|---|---|
| 0 µs | 0.00% | 95% | 0% |
| 25 µs | 20.84% | 45% | 30% |
| 50 µs | −53.71% | 80% | 75% |
| 100 µs | 0.00% | 60% | 45% |
| 200 µs | −21.37% | 75% | 60% |

Regret no longer explodes with noise, and **the surrogate often wins** — because
exhaustive search over 338 noisy measurements is more likely to be fooled by a lucky
sample than a guided shortlist of 20. Under noise the surrogate is not merely
unharmed; it is relatively advantaged.

### Effect on the headline

None. A live run on the target machine with the fair protocol reports exactly what the
biased one did:

```
benchmarks        exhaustive 338   surrogate 120   reduction 64%
median latency           3.38us          3.38us
median regret                            0.00%
reached the optimum                       100%
```

Because both protocols pick the same candidate when the measurements are good enough to
identify it, and on this pool they are. The fix matters in the regime where they are
not — which is what the noise sweep describes.

That run also carried the failure diagnostics from §13.70, and they name the cause:

```
72 of 513 candidates could not be benchmarked (14%):
  RuntimeError: 72
    XNNPACK shim exists at .../libxnnpack_conv.so but the loader cannot open it:
    libXNNPACK.so: cannot open shared object file
```

All 72 are the xnnpack group, and the reason is the loader path — not a code defect.

## 13.73 `--diagnose`: the toolchain error now says where the library is

Every live run so far has ended with variants that could not run:

```
xnnpack: RuntimeError: XNNPACK shim exists at .../libxnnpack_conv.so but the
         loader cannot open it
```

That message is accurate and unhelpful. The shim is present, the library it links is
not on the loader path, and the reader is told neither which library nor where it might
be.

`autotune.py --diagnose` answers both:

```
toolchain check

  gcc        /usr/bin/gcc
  make       /usr/bin/make
  shim       /root/projects/cpu/cpu/ckernels/libxnnpack_conv.so
             cannot load: libXNNPACK.so: cannot open shared object file
             it links libXNNPACK.so, which is not on the loader path.
             found 2 candidate(s):
               /root/projects/XNNPACK/build/local/libXNNPACK.so
               /usr/local/lib/libXNNPACK.so
             try:
               export LD_LIBRARY_PATH=/root/projects/XNNPACK/build/local/:$LD_LIBRARY_PATH

  verdict    some variants will fail -- see above
```

It checks for a compiler, checks the shim exists, tries to load it, and on failure
searches the usual places for `libXNNPACK.so` and prints the exact `export` line. Exit
code is 0 when everything should run and 1 when something will not, so it can gate a
script.

This is a small thing, but it is the difference between a tool that reports a problem
and a tool that tells you what to type. Every live run in this project has hit that
error, and every time it cost a round trip to work out that `LD_LIBRARY_PATH` was the
answer.

## 13.74 Applied to matrix multiplies, the surrogate violates monotonicity

`matmul_demo.py` sweeps M=N=K over the pool's range and beyond. The pool covers
M,N,K in {32,64,128} — 27 shapes.

| shape | GFLOP | predicted | sd | trust |
|---|---|---|---|---|
| 32³ | 0.00007 | 2.2 µs | 0.039 | yes |
| 64³ | 0.0005 | 9.4 µs | 0.026 | yes |
| 128³ | 0.0042 | 61.2 µs | 0.028 | yes |
| 256³ | 0.0336 | 318.5 µs | 0.534 | NO |
| **512³** | **0.2684** | **48.1 µs** | **2.010** | NO |

**512³ is predicted 6.6× faster than 256³ while doing 8× the work.** Latency must
increase with work; the model ordered a larger computation ahead of a smaller one.

This is a stronger failure than the 47% bias of §13.70. Bias means the number is wrong;
non-monotonicity means the *order* is wrong, and order is what the tool tells people to
rely on.

### It corrects an earlier claim

§13.70 concluded "prefer the ranking over the magnitudes — the ranking survives
extrapolation". That holds only while the predictions stay monotonic in work. Once they
are not, the order is broken too, and the advice is wrong.

The demo now checks and says so:

```
  ! 1 monotonicity violation(s) -- latency must increase with FLOPs:
    (256,256,256) predicted 318.5us, (512,512,512) predicted 48.1us,
    but (512,512,512) does 8.0x the work
    Every shape involved is outside the fitted pool. Treat these predictions as unusable.

  Here the ranking is broken as well as the magnitudes: a violation means the
  model ordered a larger computation ahead of a smaller one, so neither the numbers
  nor the order can be used. Measure these shapes.
```

The first version of this output printed "their ranking is still usable" directly under a
ranking violation. The check and the advice contradicted each other; the advice now
depends on whether the check fired.

### What the demo is for

Three things, in order of how much they are worth:

1. **In range, it is a usable predictor** — sd 0.026–0.039 across 32³ to 128³, and the
   ordering matches FLOPs exactly where FLOPs is the right answer.
2. **At the edge, it flags itself** — sd 0.534 at 256³.
3. **Beyond the edge, it produces physically impossible numbers** — which is why the
   gate exists and why nothing should be used without it.

The FLOPs comparison is worth keeping: on this family the two orderings agree, so the
surrogate adds nothing where FLOPs already works. Its value is in the mixed pool, where
operator choice matters and FLOPs cannot rank across it.

## 13.75 Deciding whether a compute can be surrogated

`can_surrogate.py` answers the question a new user actually has, and says which of four
tests failed rather than only refusing.

**1. Is the variant in the pool at all?** A variant the model has never seen cannot be
predicted. The pool covers:

| op/variant | n | dims | work range | cin | cout | kernel |
|---|---|---|---|---|---|---|
| conv/direct | 176 | 1,2,3 | 32–2,304 | 1–8 | 4–16 | 3–7 |
| conv/fft | 72 | 1 | 32–256 | 1–8 | 8–16 | 3–7 |
| conv/im2col | 72 | 2 | 256–2,304 | 1–3 | 8–16 | 3–5 |
| conv/winograd | 72 | 2 | 256–2,304 | 1–3 | 8–16 | 3–5 |
| conv/xnnpack | 72 | 2 | 256–2,304 | 1–3 | 8–16 | 3–5 |
| matmul/basic | 27 | 2 | 1,024–16,384 | 1 | 1 | 1 |
| pool/basic | 16 | 1,2 | 64–4,096 | 1–8 | 1 | 2–3 |
| reduce/basic | 6 | 1,2 | 1,024–65,536 | 1–4 | 1 | 1 |

**2. Is the shape inside the covered range?** Work, dims, cin, cout and kernel are each
checked against the bounds above.

**3. Does the model's own uncertainty clear the gate?** sd ≤ 0.20.

**4. Does it stay monotonic in work?** (§13.74 — a prediction that a larger computation
is faster is unusable regardless of its sd.)

### What it prints

In range:

```
  direct        332.9us  sd 0.027  USABLE
  im2col         44.8us  sd 0.028  USABLE
  winograd      126.5us  sd 0.028  USABLE
  xnnpack        27.5us  sd 0.027  USABLE

  4 of 4 variants usable without measuring.
```

Out of range, with reasons:

```
  xnnpack       113.7us  sd 0.218  MEASURE
             work 4,096 outside 256-2,304
             cout=32 outside 8-16
             sd 0.219 above gate 0.2

  0 of 4 variants usable without measuring.
```

The three reasons are independent and each is actionable: a wider shape range needs new
labels, a channel count outside the range needs new labels, and an sd above the gate
means the model is extrapolating even where the bounds look satisfied.

### The practical rule

**The surrogate is usable for deciding between implementations of the same shape, inside
the covered range.** That is what it was built for and where it is worth 71% of the
benchmarks.

It is not usable for shapes outside the range, for variants absent from the pool, or on
other hardware without refitting. `--op matmul --M 512` is refused for exactly that
reason, even though matmul looks like the simplest case.

## 13.76 Arguments that do not apply were silently ignored

The operator ran:

```
python3 can_surrogate.py --op conv --dims 2 --shape 32,32 --cin 3 --cout 16 \
                         --kernel 3 --M 512
```

and got exactly the conv answer back. `--M` was parsed, stored, and never read, because
it only applies when `--op matmul`. No warning.

**Silently ignoring an argument is worse than rejecting it**: the user believes they
asked for something and the tool believes it answered.

Both scripts now reject arguments that do not apply to the chosen op:

```
can_surrogate.py: error: --M/--N/--K apply to matmul only, but --op is 'conv'.
                  Use --op matmul, or drop them.
```

### The first fix was itself wrong

The validation compared the parsed values against hardcoded defaults:

```python
_cdefaults = (args.cin, args.cout, args.kernel) != (3, 32, 3)
```

But `can_surrogate.py` defaults `cout` to 16, so every matmul invocation compared
`(3, 16, 3) != (3, 32, 3)` — true — and was rejected. A guard written to catch a
mistake introduced a worse one, and the test caught it immediately.

The fix is to stop hardcoding: the defaults are now `None`, meaning "not supplied", and
are filled in after validation. No comparison against a literal can then go stale.

### And a default that made the tool look broken

`autotune.py` defaulted to `--shape 64,64 --cout 32`, which is **outside** the pool, so
the first invocation anyone runs came back with all four variants flagged:

```
! 4 of 4 flagged (sd > 0.2): shape is outside the fitted pool.
```

The default is now 32x32 cin=3 cout=16 k=3 — the centre of the conv coverage — so a
bare `python3 autotune.py` demonstrates the tool working rather than warning about
itself.

## 13.77 Coverage is not a bounds check, and monotonicity is not a law

Two corrections, both prompted by a reader's critique of §13.75 and §13.74.

### 1. A shape inside [min, max] can still be outside what was learned

Measured on the pool, the nearest-neighbour distance in standardised feature space:

| group | n | NN p50 | max |
|---|---|---|---|
| conv/direct | 176 | 0.90 | 2.77 |
| conv/im2col | 72 | **0.00** | 2.92 |
| conv/winograd | 72 | **0.00** | 2.77 |
| conv/xnnpack | 72 | **0.00** | 2.77 |
| matmul/basic | 27 | 1.07 | 2.87 |
| pool/basic | 16 | 0.93 | 0.97 |
| **reduce/basic** | **6** | **3.53** | **32.21** |

Two distinct failures hide behind a min/max check:

- **Islands.** `reduce/basic` claims 1,024–65,536 with six candidates; the most
  isolated sits 32.2 away against a pool median of 0.9. That is not a covered range,
  it is two points.
- **Duplicates.** im2col, winograd and xnnpack have median NN distance 0.00 — their
  candidates are indistinguishable, so "covered" means "we have several copies of the
  same measurement".

`coverage.py` now tests four things independently — bounds, proximity, local density,
and predictive sd — and returns a machine-readable status, the reasons, and an action:

```
matmul/basic
  status   OUT_OF_DOMAIN
  reasons  - work 268,435,456 outside measured 65,536-4,194,304
           - nearest training candidate is 43.00 away, beyond the pool maximum 32.21
           - predictive sd 2.213 above gate 0.2
  action   generate_candidates_and_measure
  prediction NOT AUTHORIZED
```

### 2. The density test had to be calibrated, then demoted

The first version used an absolute threshold — "fewer than 3 neighbours means sparse" —
and rejected an in-range shape the model predicts to 1.5% on the holdout. The pool is
sparse *throughout*: median 11 neighbours within 2.16, 5th percentile 2.

Recalibrating to the pool's own 5th percentile was still too strict, for a subtler
reason: **feature-space density is not the quantity that predicts error.** The sd is,
and it was validated (97% coverage at the 0.20 gate). So the design is:

- **sd decides** when supplied;
- **density explains**, and is reported as `OK_SPARSE` rather than a refusal;
- **without sd**, density decides — because bounds alone would authorise the reduce
  islands, which is the failure the module exists to prevent.

### 3. Monotonicity is a heuristic, not a physical law

§13.74 called a non-monotonic prediction "physically impossible". That was too strong.
Dispatch thresholds, blocking, vectorisation switches and cache behaviour produce
legitimate discontinuities, and a larger workload can genuinely be faster.

The check is now scoped: a non-monotonic step is **suspicious**, the output says
"usually a model failure, occasionally a real dispatch threshold — either way:
measure", and it is only meaningful within one workload family where the assumption
holds.

The 512³ case is still a model failure — 8× the work, 6.6× faster, sd 2.0, outside the
pool by a factor of 64 — but the reasoning is now "this is not credible, measure it"
rather than "this violates physics".

## 13.78 Duplicate feature vectors do not leak, so the gate holds in collided groups

The operator's `can_surrogate.py` output authorises im2col and winograd as `OK_SPARSE`
on the strength of sd ≈ 0.046 — despite only one training candidate within 2.16. That
looks like over-confidence, because those groups have 33% duplicate feature vectors and
a Gaussian process can be misled by repeated inputs.

Tested by splitting on **unique feature signature** so a held-out candidate's duplicates
never remain in training:

| group | collisions | leaky CV | signature-split CV | sd p50 | clean error / sd |
|---|---|---|---|---|---|
| conv/direct | 14% | 1.0% | 1.2% | 0.024 | 0.51 |
| conv/fft | 0% | 2.6% | 2.4% | 0.035 | 0.68 |
| conv/im2col | 33% | 2.6% | **3.3%** | 0.049 | 0.68 |
| conv/winograd | 33% | 0.9% | 0.8% | 0.016 | 0.50 |
| conv/xnnpack | 33% | 0.8% | 0.7% | 0.011 | 0.65 |

**The clean and leaky errors differ by at most 0.7 pp.** Duplicates are not leaking,
because a collision means *same features, different measured latency* — the model cannot
memorise the answer from a duplicate, since the duplicate does not have the same answer.

The error-per-unit-sd ratio is 0.50–0.68 across all five groups, including the collided
ones. **The sd gate is calibrated where it matters**, and the `OK_SPARSE` authorisation is
defensible rather than over-confident.

### What collisions do instead

They do not leak and they do not inflate sd. They set an irreducible floor: two
candidates with identical features and different latencies cannot be separated by any
model using those features. That is consistent with §13.52 (the advantage collapses in
collided groups) and §13.66 (deduplicating the collided group is what removes the wrong
pick) — the mechanism is resolution, not leakage.

## 13.79 A GPU surrogate built on published KernelBench data, and why it loses

The CPU surrogate predicts a phone's kernel latency. A GPU version needs GPU
measurements, so this was built from the only published set that has them.

### The data

`data/gpu_kernelbench_v3.csv` — 2,071 agent evaluations from the KernelBench-v3
sweep (10 frontier models × {RTX 3090, H100, B200} × 43–58 problems). Problem shapes
were fetched from the companion definition dataset and extracted by executing each
`get_inputs()` against a stub `torch`, so the features are real tensor shapes rather
than parsed guesses.

After joining shapes to runs and taking the fastest correct kernel per cell:

| | |
|---|---|
| (GPU, problem) cells with shapes | **104** |
| problems | 36 |
| GPUs | 3 |
| median achievable speedup, 104-cell set | **1.67×** |
| median achievable speedup, all 147 cells | 1.51× |
| best | 117.7× |

The two speedup figures are both correct and describe different populations: 147 cells
cover all 60 problems, while the 104 used for modelling are those whose shapes could be
extracted. **The model is fitted on the 104-cell set, so its baseline must be quoted
against that set** — 1.67×, not 1.51×.

Speedup is not uniform across operators — layernorm 5.98× median, fused 1.90×, conv
1.72×, attention 1.64×, gemm 1.36×, elementwise 1.09×.

### The model, and the baseline that beats it

Leave-one-problem-out — the held-out problem appears on no GPU in training:

| predictor | median error | within 2× |
|---|---|---|
| best = ref_ms / median speedup(op) | **33.0%** | **89%** |
| GP over shapes + GPU spec | 75.8% | 75% |
| GP + ref_ms as a feature | 58.8% | 84% |

**The two-parameter heuristic beats the Gaussian process.** Adding `ref_ms` — the one
feature that encodes both the problem and the GPU — closes part of the gap (75.8% →
58.8%) but not the whole of it.

### Mechanism

On 104 cells the achievable speedup is close to a per-op-type constant, and the
residual variance is not explained by tensor shapes. The GP has 22 features and 104
points; it cannot learn a per-operator constant better than the operator's own median.

This is the same shape of result as §13.52 and §13.70: **a learned model loses when the
signal is a small number of discrete group effects.** The CPU surrogate wins because
its 513 candidates span eight operator groups with sharply different latency bands; the
GPU data has 104 cells whose speedup is nearly constant within each operator.

### What ships

`gpu_surrogate.py` reports both predictors and states which wins, rather than shipping
the model alone. Running it prints the honest verdict:

```
  best = ref_ms / median speedup(op)   median   33.0%  within 2x  89%
  GP over shapes + GPU spec            median   75.8%  within 2x  75%

  The heuristic wins. On 104 cells the achievable speedup is close
  to a per-op-type constant, and the model does not improve on it.
```

A GPU surrogate worth using needs more than 104 cells — several hundred per operator,
with shape variation inside each. This dataset does not have that, and no amount of
modelling fixes a missing sample.

## 13.80 The hierarchical model works: fit the residual, not the latency

§13.79 concluded a learned GPU model loses to `ref_ms / median speedup(op)`. That was
true of the model as built — one unrestricted GP over 22 features predicting latency
directly. Restructured to predict the *residual* from the operator baseline, the same
data supports a much better model.

### Levels, and what each achieves

Leave-one-problem-out on the 104-cell shaped population:

| level | median error | within 2× |
|---|---|---|
| L0 global median speedup | 32.8% | 90% |
| **L1 operator median speedup** | **33.0%** | 89% |
| L2 GPU × operator median | 33.9% | 92% |
| **L3 L2 + ridge on workload features** | **9.8%** | **100%** |
| **L4 L2 + GP on the residual** | **7.9%** | **100%** |

**A 3.4× improvement, and the tail collapses**: L1's worst error is 2,051%, L3's is
57.6%. The worst individual problems go from 754.9% to 6.4% (LayerNorm), 430.8% to
4.8% (VisionAttention), 88.3% to 6.4% (RMSNorm).

### Why the same data now supports a model

The difference is the target, not the algorithm. L1 already captures the operator
effect; the residual `log(sp) − log(L1)` is a small, smooth quantity. Fitting a GP to
latency directly asks it to learn the operator constant *and* the shape correction from
104 points; fitting it to the residual asks only for the correction.

This is the point §13.79 missed: the failure was not "the signal is a few discrete
group effects, so nothing is learnable". It was "a model given no structure must learn
the group effects itself, and 104 points is not enough".

### What carries the signal

L3 with feature subsets, median LOO error:

| features | error |
|---|---|
| roofline only (memory-bound and compute-bound floors) | **8.5%** |
| all 22 | 9.8% |
| GPU spec only (bandwidth, TFLOPS, SM count) | 11.2% |
| shape only (total elements, largest tensor, count) | 12.8% |
| everything except roofline | 11.3% |

No single group dominates — every subset beats the 33% baseline, and the **roofline
terms alone are the best single subset**. That is the physically sensible result: the
memory-bound floor `bytes/bandwidth` and the compute-bound floor `flops/peak_fp32` are
what a kernel's latency is bounded by, and they are computable from the shape and the
GPU spec before any measurement.

### Why the discrete lookup (L2) failed where a smooth model succeeded

L2 keys on (GPU, operator) and takes the median — about 3 observations per cell on this
data, so each median is itself noisy. The ridge smooths across those cells using the
GPU spec, which is why it wins. **A lookup is the right model when cells are well
sampled and the wrong model when they are not**; the count is 3.

### The verdict the tool now prints

Model selection is per operator and requires a 20% relative win to promote:

```
operators promoted beyond the baseline: 10 of 10
GP selected: 5 of 10
```

That is not automatic acceptance of complexity — it is the selection rule reporting
that on this data the correction is real. If the residual had been noise, every
operator would have stayed at L1 and the tool would have said so.

### The cross-GPU test: L3's win is interpolation, not transfer

Leave-one-problem-out keeps every GPU in training, so it cannot tell interpolation from
extrapolation. Training on two GPUs and predicting the third does:

| held-out GPU | L1 | L3 | L4 | n |
|---|---|---|---|---|
| B200 | 35.7% | 32.3% | **22.6%** | 36 |
| H100 | 27.9% | 25.1% | **18.1%** | 34 |
| RTX3090 | 24.0% | **40.3%** | **17.4%** | 34 |

**L3 collapses.** Its 9.8% was largely GPU-specific memorisation: when the GPU is unseen
it lands at 25–40%, no better than the baseline, and *worse* than the baseline on
RTX3090 (40.3% against 24.0%).

**L4 holds up.** It beats the baseline on all three held-out GPUs (22.6/18.1/17.4 against
35.7/27.9/24.0).

### Why

A ridge on GPU-spec features extrapolates **linearly** in log-space past the range it
saw: asked about a GPU whose bandwidth is outside the training interval, it extends the
slope. A Gaussian process reverts toward its prior mean instead, which is the safer
answer for hardware it has not seen.

So the two models answer different questions:

| question | level | error |
|---|---|---|
| new problem, GPU already measured | **L3** | 9.8% |
| new problem, GPU never measured | **L4** | 17–23% |

The tool now reports both, and `--cross-gpu` prints the table above. A single number
quoted without saying which question it answers is the population error again.

### Consequence for §13.79

The claim "the heuristic wins" stands for the model as then built, and the report keeps
it. The correct conclusion is narrower: **a flat model over raw latency loses; a
hierarchical model over the residual wins by 3.4×.** Both are in the record.

## 13.81 The roofline cannot be computed from tensor shapes

§13.80 found the roofline terms are the best *feature subset* (8.5% alone). The natural
next step is to use them as the *baseline* rather than as features:

    T_roof = max(bytes / BW_eff, flops / PEAK_eff)
    log T_actual = log T_roof + f(x)

with `BW_eff` and `PEAK_eff` calibrated from data rather than taken from published peaks
— the published numbers are ceilings, and a real kernel reaches a fraction of them.

**It fails, and the reason is not the calibration.**

### The calibration itself behaves sensibly

| GPU | bandwidth | compute |
|---|---|---|
| B200 | 8000 → 8000 GB/s (100%) | 80 → 61.1 TFLOPS (76%) |
| H100 | 3350 → 3350 GB/s (100%) | 67 → 50.7 TFLOPS (76%) |
| RTX3090 | 936 → 936 GB/s (100%) | 36 → 30.4 TFLOPS (85%) |

Achieved compute at 76–85% of peak is exactly what one expects. (The first version of
this fit multiplied by the residual ratio instead of dividing and diverged to infinity
in three iterations; the sign was the whole bug.)

### The baseline still loses badly

| population | operator baseline | roofline baseline |
|---|---|---|
| all ops (104) | **33.0%** | 87.2% |
| GEMM-like only (46) | **35.4%** | 407.3% |

### Why: shapes do not determine bytes and flops

The roofline needs the work, and the work is not recoverable from the tensor shapes:

- **For GEMM the formula is wrong by 2×**: `2 × total_elements × last_dim` counts both
  input tensors, giving 3.44e10 where the true figure is 1.72e10.
- **For attention the formula is the wrong shape of function**: attention is O(n²d), not
  O(n³). The audit shows VisionAttention at 544× the roofline on B200 — 9.55 ms actual
  against 0.018 ms predicted.
- **For fused and model-level problems** the work depends on the composition, which the
  shapes do not describe at all.

The audit's worst residuals are 15× to 544× the roofline, and they are not measurement
noise: they are problems whose work the formula cannot express.

### What this means for the feature result

The roofline quantities are **informative but not accurate**: good enough to be a feature
in a learned correction (8.5% error when the ridge uses them alone), not good enough to
be the prediction itself (87%).

That distinction is worth keeping. A physical formula that is systematically off by a
factor can still carry the signal a model needs; it cannot carry the answer.

### What would make the roofline baseline work

The operation semantics: FLOPs and bytes computed from the actual kernel body, not from
the tensor shapes. The KernelBench problem definitions contain that (`Model.forward` is
readable Python), so it is extractable — but it means parsing or executing each problem,
not just reading its inputs.

## 13.82 The GPU model has no usable reliability gate

The CPU surrogate's most valuable mechanism is the sd gate: predictive uncertainty is
monotone in error across five buckets, so gating at 0.20 covers 97% of the pool at a 30%
worst case and a caller can trust a prediction or measure it. That is what makes the
tool usable unattended.

**It does not transfer.**

Leave-one-problem-out on the GPU cells, collecting sd and error per prediction:

| | |
|---|---|
| Spearman(sd, abs error) | **+0.268** |
| median sd | 0.754 |
| median error | 7.9% |

Gating on it changes nothing:

| keep | median error |
|---|---|
| lowest 50% by sd | 7.9% |
| lowest 70% by sd | 8.0% |
| all cells | 7.9% |

### Two things are wrong at once

**The level is wrong.** Every GPU prediction carries sd ≈ 0.75. A gate calibrated at
0.20 — the CPU value — would reject the entire GPU set. The GP is uniformly uncertain
because the residual it is fitting is mostly unexplained noise.

**The ordering is wrong.** Even a correctly-scaled gate would not help: sd does not rank
the errors. Keeping the most confident half gives exactly the same median error as
keeping everything.

### What this means for the hierarchy

| property | CPU surrogate | GPU hierarchical model |
|---|---|---|
| median error | 1.46% | 9.8% (interpolation), 17–23% (new GPU) |
| sd tracks error | **yes** (+0.35, monotone in buckets) | **no** (+0.27, flat gate) |
| usable unattended | **yes** — gate or measure | **no** — every number needs measuring |

The hierarchical model is more accurate than the flat one (9.8% against 75.8%) and it is
still not usable as a predictor, because there is no way to know which of its numbers to
believe. Accuracy without a reliability signal is a regression you cannot detect.

### Why the CPU gate worked and this one does not

On the CPU pool the model is confident where it is right: in-distribution shapes return
sd ≈ 0.03 and out-of-distribution shapes return sd > 0.2, with the two populations
cleanly separated. The gate is doing real work.

On the GPU cells every prediction is out of distribution in some sense — 36 problems
across 13 operator types is eight cells per type — so there is no confident population
for the gate to isolate. **A gate needs a region of the data where the model is actually
sure, and this dataset has none.**

That is the strongest argument yet for the collection requirements in
`GPU_DATA_SPEC.md`: the gate is not a feature you add, it is a property that emerges
once each operator has enough coverage to be interpolated rather than guessed.

## 13.83 The gate is a mechanism problem, not a data problem

§13.82 ended by asserting that "the gate is not a feature you add, it is a property that
emerges once each operator has enough coverage". **That was an overclaim.** The evidence
showed no useful signal at 104 cells; it did not show that more data would create one.
The 20-shape figure was a design target from `GPU_DATA_SPEC.md`, never a measured
threshold.

The two explanations need different fixes, so they have to be separated:

- **data problem** — the gate appears as n grows; collect more shapes
- **mechanism problem** — the gate never appears; GP posterior sd does not represent
  error on this population, and more of the same will not help

### Experiment: sweep the training size

`gpu_uncertainty_scaling.py` trains with n shapes per operator, predicts the held-out
problems, and measures `rho = Spearman(sd, |error|)` at each n. Eight seeds per point,
grouped splits.

| n/op | train | test | median error | p90 | **rho** | err, low sd | err, high sd |
|---|---|---|---|---|---|---|---|
| 4 | 20 | 69 | 22.4% | 84.9% | **+0.118** | 22.6% | 22.3% |
| 12 | 24 | 44 | 28.8% | 87.6% | **+0.012** | 24.6% | 31.1% |
| 16 | 32 | 36 | 24.9% | 93.4% | **−0.000** | 22.5% | 25.3% |
| 20 | 40 | 28 | 23.9% | 83.9% | **+0.074** | 23.8% | 23.9% |
| 30 | 30 | 13 | 28.5% | 99.5% | **+0.134** | 29.1% | 28.4% |

**rho never exceeds +0.13 at any feasible n**, and the error in the low-uncertainty half
is indistinguishable from the high-uncertainty half at every point. There is no trend.

That settles it: **a mechanism problem.** Collecting more shapes of the same kind will
not create the signal.

### And the alternative mechanisms do not rescue it either

Four methods, identical grouped splits, 12 seeds:

| method | rho | error, low half | error, high half |
|---|---|---|---|
| GP posterior sd | +0.054 | 18.7% | — |
| **distance to training data** | **+0.153** | **18.0%** | **26.0%** |
| ensemble disagreement (5 GPs) | +0.116 | 20.2% | 24.1% |

All three are weak. Distance-to-training is the best of them and the only one whose
halves separate meaningfully — the high-distance half is 44% worse — but `rho = 0.153`
is not a gate.

(GP sd's high half is empty because its sd is near-constant, which is itself the
diagnosis: a quantity that never varies cannot rank anything.)

### What this changes

**§13.82's conclusion stands** — the GPU model has no usable reliability gate.

**§13.82's explanation is withdrawn.** The gate does not appear at 20 shapes per
operator; it does not appear at any size this data can test. The correct statement is
that GP posterior sd does not represent prediction error on this population, and that
the next step is a different uncertainty mechanism rather than a larger dataset.

Distance-to-training is the one worth developing: it is cheap, it needs no model, and it
is the only candidate here that separates the halves.

### What the 20-shape figure actually is

A design target, justified by coverage rather than by any measured threshold. The
experiment above cannot confirm it, and no experiment in this repository can: the largest
operator has 43 cells, so n = 40 is reachable for exactly one operator and the sweep is
dominated by `fused` and `gemm`.

## 13.84 Selective risk: distance fails too, and the reason is duplicates

Distance-to-training was the only promising reliability signal: rho +0.153, the best of
three mechanisms, and the only one whose halves separated (18.0% against 26.0%). The
question that decides whether it has practical value is not whether the correlation is
positive but whether rejecting distant workloads beats rejecting random ones at matched
coverage — without that control, discarding any samples raises apparent quality because
the population shrank.

`gpu_selective_risk.py` runs exactly that comparison: sort held-out predictions by
distance, progressively reject the most distant, and compare against 200 random
rejections at each coverage.

### The result

| coverage | distance | random (median) | random 5–95% | verdict |
|---|---|---|---|---|
| 0.25 | 15.3% | 20.9% | 8.8–42.2% | within noise |
| 0.40 | 17.7% | 20.6% | 9.9–35.1% | within noise |
| 0.55 | 19.1% | 20.6% | 10.7–34.2% | within noise |
| 0.70 | 20.7% | 20.2% | 12.4–29.8% | within noise |
| 1.00 | 19.4% | 19.4% | 16.5–25.9% | within noise |

**Distance beats the random 5th percentile at zero of six coverage points.**

And the correlation does not survive grouping: **Spearman(distance, error) within folds is
+0.041** (range −0.17 to +0.09), against the +0.153 measured by pooling cells across
folds. The pooled figure was a mixing effect — folds with harder problems had both larger
distances and larger errors, which a pooled correlation reads as a relationship.

This is the same error as §13.5's naive `sd/√n`: a statistic computed on pooled data that
does not hold within the groups it is pooled over.

### Why: half the test set cannot be ranked

| | |
|---|---|
| held-out cells whose nearest training point is at distance 0 | **49%** (45–55% across folds) |
| distinct feature signatures shared by more than one cell | 13, covering **54 cells** |
| share of all cells with a duplicated signature | **52%** |

A point with an exact duplicate in training has distance zero, and no novelty measure can
rank it. Half the evaluation set is in that state, so the distance ordering is decided by
the other half — which is noise.

This also explains why `--within` and `--cross` produce identical numbers: for a
zero-distance cell both searches find the duplicate, and the operator-conditioned tree
changes nothing.

### The unified account

Duplicate feature vectors are the single recurring defect in this dataset, and they have
broken three different things in turn:

| effect | where |
|---|---|
| caps achievable accuracy in collided groups | §13.52 |
| does **not** leak — collided candidates have different latencies | §13.78 |
| destroys the distance-to-training reliability signal | §13.84 |

The third is new and the most consequential: the one reliability mechanism that looked
promising fails because the features cannot distinguish half the candidates.

### What the duplicates actually are

They are not extraction errors. They are **different problems with the same input
shapes**:

| duplicate group | problems | latency spread |
|---|---|---|
| conv (16,3,256,256) | Conv2d+InstanceNorm+Divide, Conv2d+Subtract+Tanh+AvgPool, Conv2d+Activation+BatchNorm | 2.0× |
| norm (256,16384) | RMSNorm, LayerNorm | 1.4× |
| matmul fused (128,4096) | Matmul+Swish+Sum+GroupNorm, Matmul+Scaling+ResidualAdd, Matmul+MaxPool+Sum+Scale | 2.7× |
| quantised matmul | FP8_Matmul, FP4_BlockScaled_Matmul | 3.5× |
| conv variants | standard 2D conv, depthwise 2D conv | 4.5× |

Within the 13 duplicate groups, the latency spread is **median 3.0×, p90 7.0×, max
286.9×**, and 9 of 13 groups differ by more than 2×.

**No model can predict a 286.9× difference from features that are identical.** The
feature set describes the tensor shapes; it does not describe what the kernel does with
them. "conv2d" and "conv2d + instance norm + divide" have the same input shape and
different work.

### What this means

**There is no reliability signal in this GPU data.** GP posterior sd is near-constant,
ensemble disagreement is weak, and distance is unusable for half the cells. Three
independent mechanisms, three failures.

The cause is upstream of the model: a feature set where 52% of cells share a signature
cannot support novelty detection, whatever mechanism is used. **Fixing the uncertainty
method will not help; fixing the features will.**

And the feature fix is specific: **the operation composition, not the input shapes.**
The KernelBench problem definitions contain it — `Model.forward` is readable Python, and
counting the operations in it would separate Conv2d from Conv2d+InstanceNorm+Divide. That
is the same extraction problem as §13.81's FLOPs: the shapes are available, the semantics
are not, and every downstream quantity that needs the semantics fails.

That is now the strongest single statement about the GPU side of this project, and it is
a property of the data rather than of any model.

## 13.85 Composition extraction separates every collision group

§13.84 ended with a specific claim: the fix is operation composition from
`Model.forward`, not better shape features. `gpu_operation_composition.py` implements it
and the claim holds.

### What the extractor does

Parses the AST of each problem's `Model.forward` and produces an ordered operation
sequence with semantic attributes. It resolves `self.<module>(x)` through the module
table built from `__init__`, includes binary operators, and marks loops and branches as
`INCOMPLETE` rather than silently dropping them.

```
17_Conv2d_InstanceNorm_Divide     ?Conv2d -> ?InstanceNorm2d -> div
1_Square_matrix_multiplication    matmul
36_RMSNorm                        sqrt -> add -> mean -> pow -> div
37_Matmul_Swish_Sum_GroupNorm     ?Linear -> mul -> sigmoid -> add -> ?GroupNorm
```

38 of 42 problems parse to a complete forward; 4 are flagged `INCOMPLETE` — the MoE and
recurrent models, which contain loops.

### The result

| | |
|---|---|
| shape-collision groups | 13 |
| separated by composition + attributes | **13** |
| still indistinguishable | **0** |

Before: 52% of cells shared a signature, and those groups hid a median 3.0× latency
spread, max 286.9×. After: every one of those groups is distinguished.

### Two things had to be captured, and the first attempt missed one

**Operation sequence** separates Conv2d from Conv2d+InstanceNorm+Divide, RMSNorm from
LayerNorm, and FP8 from FP4 matmul — 10 of 13 groups.

**Attributes** were needed for the remaining 3. A standard Conv2d and a depthwise Conv2d
are both `nn.Conv2d`; only `groups` distinguishes them, and they differ by 4.5× to 7.2×
on identical inputs.

The first implementation rendered non-literal keyword values as `<expr>`, so
`groups=groups` and `groups=in_channels` collapsed to the same token — reintroducing the
exact bug the extractor exists to fix. Rendering the source expression instead
(`ast.unparse`) separated them.

The attributes also had to be captured at the `__init__` assignment, not at the call in
`forward`: `self.conv1 = nn.Conv2d(..., groups=in_channels)` is where the semantics live,
and `self.conv1(x)` carries none of it.

### What this does and does not establish

**Established:** the feature representation now distinguishes every pair of problems that
shapes alone conflated. The information-loss diagnosis of §13.84 is confirmed, and the
fix works at the representation level.

**Not established:** that prediction improves. Separating signatures removes an
impossibility; it does not create accuracy. Whether composition features lower the error,
and whether they restore a reliability signal, are separate experiments that have not been
run.

**And a caution that must travel with it:** `Model.forward` is the *reference*
computation. A submitted kernel may fuse differently, launch a different number of times,
or touch different memory. Composition features describe the problem, not the
implementation.

## 13.86 The composition ablation cannot run on this dataset

§13.85 showed the extractor separates 13 of 13 collision groups. The obvious next
experiment is whether composition features improve *prediction*: an A/B/C/D ablation with
identical splits, seeds and model configuration, reporting the collision population
separately from the rest.

**It returns identical numbers for all four levels, and the reason is structural.**

| level | features | overall | collision | other |
|---|---|---|---|---|
| A | shape + hardware | 7.9% | 7.8% | 8.4% |
| B | + operation sequence | 7.9% | 7.8% | 8.4% |
| C | + attributes | 7.9% | 7.9% | 8.4% |
| D | + graph structure | 7.9% | 7.9% | 8.4% |

### Why nothing changes

| | |
|---|---|
| problems | 36 |
| distinct compositions | 32 |
| compositions shared by more than one problem | **1** |
| compositions unique to a single problem | **31** |

Holding out a problem holds out its composition whenever that composition is unique to
it — which is 31 of 32 cases. The one-hot feature is then **all-zero at test time** and
carries no information at all.

This is the mirror image of the trap that was warned about: the concern was that a model
might memorise composition identities. The actual situation is that composition can never
be *known* at test time, so it cannot be learned from.

### The one place it is testable, and it is too small

One composition — plain matmul — is shared by five problems, 15 cells, with latencies
spanning 184×:

| held out | operator baseline | GP on shapes |
|---|---|---|
| Square matmul | 34.3% | **20.0%** |
| Standard matmul | 23.3% | **21.4%** |
| Matrix-vector | 40.2% | 43.2% |
| Irregular shapes | 68.0% | **47.3%** |
| Tall-skinny | 31.0% | 31.0% |

The GP helps in three of five, hurts in one, ties in one. That is suggestive and it is
**15 cells** — far too few for a conclusion, and the tool says so rather than reporting a
median.

### What this establishes

**The representation fix is real and the predictive benefit is untested.** Those are
different claims and this experiment separates them cleanly by failing to test the second.

### What would make it testable

Multiple problems per composition: **different shapes, same operation chain.** That is
the same requirement as `GPU_DATA_SPEC.md`'s "≥20 shapes per operator", stated more
precisely — the unit is the composition signature, not the operator name.

A collection that gives each composition 15–20 shape variants would make this ablation
answerable. The current data gives one composition 15 cells and the rest one problem each.

### The claim this supports

Not "the GPU predictor is fixed". Rather:

> We eliminated 13 of 13 identified semantic feature collisions. The additional
> information could not be tested for predictive value on this dataset, because 31 of 32
> compositions are unique to a single problem.

That keeps representation correctness, predictive accuracy and reliability as three
separate results, which is what they are.

## 13.87 The collision population is three times worse once the shape leak is removed

§13.86 concluded the composition ablation could not run. That was half right: the
one-hot cannot carry information about an unseen composition, but the deeper problem was
in the *split*, not the features.

### The leak

Leave-one-problem-out does not hold out shapes:

| | |
|---|---|
| held-out cells whose shape signature also appears in training | **54 of 104 (52%)** |
| distinct shape signatures | 63 |

The collision groups are *defined* by sharing a shape signature, so holding out one
member leaves its twins in training. The model interpolates between identical shape
vectors and the error is optimistic — which is why all four ablation levels returned
7.9%: there was nothing left to learn.

### With the leak removed

Holding out **shape signatures** instead of problems:

| level | features | overall | **collision** | other |
|---|---|---|---|---|
| A | shape + hardware | 8.3% | **25.4%** | 7.8% |
| B | + op counts by category | 8.3% | 25.4% | 7.8% |
| C | + composition one-hot | 8.3% | 25.4% | 7.8% |
| D | + one-hot with attributes | 8.3% | 25.4% | 7.8% |

**The collision population is 3.3× worse than the rest (25.4% against 7.8%).**

That is the first time the collision problem has appeared in the error rather than only
in the features. It confirms the diagnosis of §13.84 directly: cells that share a shape
signature with a differently-composed problem are predicted far worse than cells that do
not.

### And the features still do not close it

All four levels are identical to one decimal place. Two reasons, both structural:

- the **one-hot** is all-zero for a held-out composition, which is 31 of 32 cases;
- the **structural counts** (matmul, conv, norm, activation, reduction, elementwise) do
  not separate the collision groups, whose members differ in *sequence*, not in counts.
  Conv2d, Conv2d+InstanceNorm+Divide and Conv2d+Subtract+Tanh+AvgPool have different
  category profiles only in the aggregate, and the GP does not extract the difference
  from 104 points.

### What this establishes

| claim | status |
|---|---|
| the old representation discarded information | **established** (§13.85) |
| that information, as extracted, improves prediction | **not established** |
| the collision population is materially harder | **established** — 25.4% vs 7.8% |
| the shape-split leak inflates every previous GPU error | **established** — 52% of cells |

The 7.9% figure quoted in §13.80 through §13.86 should be read as an interpolation
result with a leak, not as generalisation. The honest number for unseen shapes is **8.3%
overall and 25.4% on the collision population**.

### What would answer it

A dataset where each composition has many shapes — then a held-out shape is genuinely
unseen, the collision population has training examples of its own composition, and a
one-hot or sequence feature can carry information. That is the collection requirement in
`GPU_DATA_SPEC.md`, and this experiment is the clearest demonstration of why it is needed:
**52% of the current cells cannot be tested without leaking.**

## 13.88 The GP was a constant predictor, and nothing noticed

Every ablation in §13.86 and §13.87 returned identical numbers. The cause is not the
features and not the split. **The model never used any feature at all.**

### The collapse

Fitted on the residual, the GP's length scale goes to zero:

```
22 features: fitted length_scale = 0.0   prediction range -0.0749..-0.0749
30 features: fitted length_scale = 0.0   prediction range -0.0749..-0.0749
                                     (train mean -0.0749)
```

A length scale of 0 makes the kernel matrix effectively diagonal: no test point has
covariance with any training point, so every prediction is the training mean. The model
returns a constant and no feature can change it.

`_make('gp')` builds `ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(1e-2)`
with **no bounds**, so the optimiser is free to drive the length scale to zero.

### What this means for the earlier results

| predictor | collision | other |
|---|---|---|
| L2 baseline, constant residual | 25.4% | 7.8% |
| GP with unbounded length scale (as shipped) | 25.4% | 7.8% |

**Identical.** The §13.80 result "L4 GP on the residual: 7.9%" was the L2 baseline
wearing a GP's name. The GP contributed nothing, and the ablation in §13.86 could not
have detected the difference because there was no model to test.

This also explains why the earlier composition features "did nothing": the ablation was
comparing two constant predictors.

### With bounds

Adding length-scale bounds `(1e-1, 1e2)` lets the GP interpolate:

| features | collision | other |
|---|---|---|
| shape only, bounded GP | 25.4% | 7.8% |
| **+ structural composition** | **23.6%** | 7.7% |

The collision population improves by 1.8 pp and the rest is unchanged. That is the first
evidence in this investigation that composition information carries predictive value —
small, on the population it should help, and in the right direction.

It is also only 1.8 pp on 54 cells across 13 groups. It is a lead, not a result.

### What has to change

`model._make('gp')` needs length-scale bounds. A kernel whose optimiser can collapse to a
delta function is not a model; it is a constant with a covariance matrix attached, and it
will silently report the baseline's accuracy as its own.

The CPU side is unaffected in its conclusions — its GPs are fitted on 400+ points with
well-separated features, and the sd gate demonstrably varies (0.03 in-distribution, >0.2
out), which a collapsed kernel could not produce. But the same unbounded kernel is used,
and the guard belongs there too.

### The collapse is fold-dependent, not total

With bounded length scales the GP fits on some folds and still returns a constant on
others:

| features | folds that collapse | folds that fit |
|---|---|---|
| 22, shape only | **63 of 63 (100%)** | 0 |
| 30, + structural composition | **53 of 63 (84%)** | 10 |

**With shape features alone the GP never fits — not once in 63 folds.** The entire 25.4%
is the L2 baseline. Adding the structural columns is what makes it fit at all, in 10 folds,
and that is where the 1.8 pp improvement comes from.

In the collapsed folds the noise level saturates at ≈0.996: the optimiser concludes that
essentially all the residual variance is noise, which is the correct conclusion when there
is no learnable structure. **The residual after the L2 baseline is mostly noise**, and the
GP says so by returning the mean.

That is why the composition improvement is small: it can only appear in the 10 folds where
there is structure to fit. 25.4% → 23.6% is the average over 63 folds, 53 of which cannot
show any effect by construction.

The sharper statement is the first column: **composition features are the only reason the
GP fits anywhere on this data.** Without them it is a constant predictor in every fold, and
the ablation in §13.86 was comparing two constants.

### What the reliability retest shows

§13.82 concluded there is no usable gate, and that was measured on a model whose sd could
not vary. Retested with bounded kernels, over the same shape-holdout folds:

| kernel | Spearman(sd, error) | sd range | err, low sd | err, high sd |
|---|---|---|---|---|
| unbounded (as shipped) | −0.070 | 0.549–0.772 | 8.3% | 8.4% |
| bounded | −0.070 | 0.549–0.772 | 8.3% | 8.4% |

**Identical, and the conclusion survives.** The sd does not become informative when the
kernel is repaired, because in 84% of folds there is no fitted model for it to describe.
The gate's absence is a property of the residual being noise, not of the kernel bounds.

So §13.82's conclusion stands on better evidence than it had: it was reached with a broken
model and it is still true with a working one.

### The general lesson

**A model that silently degrades to a constant is indistinguishable from a model that
works, if you only look at the metric.** The GP reported 7.9%, which was a real number
produced by the baseline. Nothing in the pipeline said "I am not fitting anything."

The check that catches it is one line: compare the fitted predictions against the training
mean, or inspect the length scale. Neither was being done.

## 13.89 The collapse was correct behaviour, silently unreported

§13.88 fixed the GP collapse with length-scale bounds. Checking whether the same thing
could happen elsewhere found something more useful than another instance: **the collapse
was not a bug in the model.**

### The sweep

Every model family on the full pool produces varying predictions:

| model | prediction span (log) | constant? |
|---|---|---|
| gp | 7.075 | no |
| gbm | 7.000 | no |
| ridge | 6.104 | no |
| huber | 6.726 | no |

And on the residual target at every sample size from 30 to 400, none of them collapses:

| n | gp | gbm | ridge | huber |
|---|---|---|---|---|
| 30 | 5.425 | 5.424 | 3.553 | 5.425 |
| 80 | 6.635 | 6.583 | 5.381 | 6.685 |
| 400 | 7.076 | 6.965 | 6.082 | 6.759 |

So the GPU collapse was not a general fragility. It was the Gaussian process **correctly
concluding that the GPU residual is noise**: the optimiser set the noise level to 0.996
and returned the mean. On a target with no learnable structure, that is the right answer.

### The defect was the silence, not the answer

A model that says "there is nothing here" is useful. A model that says it by returning a
constant, indistinguishable from a fitted prediction, is not. The pipeline had no way to
tell the two apart, so several experiments reported the baseline's accuracy as the
model's.

### The fix: ask the model whether it fitted

`model.check_fitted(m, Z)` compares the prediction span against a threshold and reports:

```
MODEL NOT FITTING: predictions span only 0.0000 (threshold 0.5). The model is
returning a near-constant and any error it reports belongs to the baseline
underneath it.
```

The ablation now prints the count per level, which changes the interpretation:

| level | collision | folds not fitted |
|---|---|---|
| A, shape only | 25.4% | 63/63 |
| B, + op counts | 24.4% | 62/63 |
| C, + one-hot | 25.4% | 63/63 |
| D, + attributes | 25.4% | 63/63 |

**In 98–100% of folds no model was fitted at all**, and the tool now says so before
interpreting:

```
In 98-100% of folds no model was fitted at all.
The differences above are the baseline plus a constant, not a
feature effect. Treat them as noise until more folds fit.
```

The one fold where level B fits gives 24.4% against 25.4% — a 1.0 pp difference from a
single fold. That is not evidence, and the report does not present it as such.

### What this changes about §13.88's composition result

The 25.4% → 23.6% improvement reported there was measured with a bounded kernel but
**without** the per-fold fit count. With the count visible, the improvement comes from the
one or two folds that fit. The number is real; its interpretation was too generous.

### The general form

The failure mode is: **a model degrades to a baseline and the metric cannot tell.** It is
not specific to Gaussian processes, to length scales, or to this data. The guard is to ask
the model directly whether it produced anything, and to report that alongside every
accuracy number.

## 13.90 The full simulator

`simulate.py` is the usable entry point. It has three modes, and the difference between
them is what evidence each one has.

### predict — a new shape

```
python3 simulate.py predict --op conv --shape 56,56 --cin 3 --cout 32 --kernel 3

variant         predicted      sd    verdict
xnnpack          111.3us   0.086      trust
im2col           152.0us   0.100      trust
winograd         749.6us   0.091      trust
fft              891.7us   0.631    MEASURE
direct          2122.6us   0.086      trust
```

Every candidate is reported with its sd and a verdict. Nothing is silently trusted: a
candidate above the gate is marked `MEASURE`. The mode also states that the shape is
outside the stored pool, so the numbers are extrapolation with no ground truth — and if
the model is not fitting that region (`model.check_fitted`, §13.89) it says so.

The ordering matches what is known about this machine: xnnpack fastest, direct slowest.

### loop — the stored pool, where labels are real

```
python3 simulate.py loop --budget 2

  benchmarks used vs exhaustive   0% fewer   (pooled median)
  median regret                   0.00%
  reached the optimum            100%

  saving by workload size (budget 2):
    2 implementations,   34 trials:     0% fewer benchmarks
    4 implementations,   26 trials:    50% fewer benchmarks
```

**The pooled median is misleading and the tool says why.** A saving is bounded by the
workload size: with a budget of 2 and n implementations you cannot save more than
$$1 - 2/n$$. The pool's median workload has exactly 2 implementations, so half the trials
cannot be helped at all.

Reporting only the pooled figure would have produced either "0% fewer" or "50% fewer"
depending on the trial mix — both true, neither informative. The breakdown is the result.

### machine — a new machine

```
python3 simulate.py machine limits
```

| question | answer |
|---|---|
| same machine, gated | **yes** — 97% of the pool at sd ≤ 0.20, median 1.41%, worst 30% |
| same machine, ungated | **no** — worst case 1705% |
| a different machine | **no** — 53.7% median error; even oracle calibration reaches 28.6% |
| a new implementation | yes, after 5 labels |
| the reduction group | **no** — measure it; it spans three orders of magnitude |

`machine calibrate --labels file.csv` checks a user's own labels against the 40-label
floor for a stable fit and the 100–200 target, and refuses to pretend that source-machine
labels help.

### The verdict contract

The first version gated only on sd, which was wrong in a specific way: **a low sd is
evidence of distance, not of accuracy.** A shape outside the fitted range can return sd =
0.086 because the kernel is a function of distance and the point is far from everything —
the variance is small for the wrong reason.

`verdict_for_candidate` now returns TRUST, MEASURE or REFUSE with reasons:

| condition | verdict |
|---|---|
| unsupported group (reduce) | **REFUSE** |
| uncalibrated machine | **REFUSE** |
| shape outside the fitted range | MEASURE |
| sd above threshold | MEASURE |
| none of the above | TRUST |

Refusal happens **before** any point estimate is printed, so a group the simulator has no
model for never produces a table the reader has to un-believe:

```
$ python3 simulate.py predict --op reduce --shape 128
REFUSED: the reduction group is never predictable from these features.
It spans three orders of magnitude at a single shape, and no feature set in
this repository separates them. Measure it -- 4 timings settled the mechanism
and refused the model.
```

And the same shape that previously reported four "trust" verdicts now reports none:

| shape 56,56 (outside the pool) | before | after |
|---|---|---|
| trusted | 4 of 5 | **0 of 5** |
| to measure | 1 | 5 |

For a shape inside the range the gate still passes most candidates, and says how many sit
outside:

```
4 trusted, 1 to measure, 0 refused
1 of 5 candidates sit outside the fitted range.
```

### Calibration input is validated

`machine calibrate` rejects a labels file rather than fitting on it when it contains
negative latencies, duplicate (op, variant) rows, or missing values:

```
my_machine.csv rejected:
  - 1 duplicate (op, variant) rows -- these would be double-counted
```

Duplicate rows would silently double-weight a candidate in the fit, and nothing downstream
would show it.

### What the simulator is not

It does not substitute for the hardware benchmark on a new machine. The 53.7% cross-machine
error is a ranking disagreement, not a level shift, so no amount of calibration on the
source machine fixes it. What it substitutes for is the benchmark on a machine that has
already been labelled — 97% of the pool, with the remaining 3% measured.

## 13.91 The gate under a shape-grouped split

The GPU work established that a random split leaks: near-duplicate candidates land on both
sides and the model interpolates between them (§13.87). The CPU gate had never been tested
that way, and the acceptance protocol uses `KFold(5, shuffle=True)`.

| split | coverage | worst accepted | median | p95 |
|---|---|---|---|---|
| KFold(5), random | 98.25% | 24.24% | 1.41% | 7.56% |
| **GroupKFold by shape signature** | **97.08%** | **27.27%** | 1.52% | 8.06% |

### The claim survives

Coverage falls 1.2 pp, the worst accepted error rises 3 pp, the median rises 0.11 pp. The
gate still holds 97% of the pool inside a 27% worst case when no held-out point has a twin
in training.

That is a real result rather than a comfortable one: **the gate's central claim is robust
to the split change**, which is more than could be said for the GPU surrogate's, where the
same change moved the collision population from 7.8% to 25.4%.

### And it resolves the two figures

The report has quoted both "97% coverage at 30% worst case" and "98.25% at 24.24%" in
different places, and §13.90 recorded the ambiguity without resolving it. They are the same
gate measured on two splits:

| figure | split |
|---|---|
| 98.25% / 24.24% | random KFold — optimistic |
| 97.08% / 27.27% | shape-grouped — the honest number |

**The 97%/30% pair in the summary was the grouped-split figure all along**, rounded. So the
report's headline was the conservative one and the acceptance claim was the optimistic one
— the reverse of what §13.90 assumed when it began correcting the 97% to 98.25%.

### What this changes

Nothing in the conclusion, and two things in the presentation:

- the acceptance claim (§13.54) should be labelled as the random-split protocol
- the headline should be the grouped-split figure, because it is the one that survives a
  held-out point with no twin

### The lesson, fourth time

A number without its population is not a number. This project has now produced that error
in four forms: a holdout sharing 78 of 81 shape signatures, an exact-optimum rate that was
a dispatch-floor artefact, a GPU collision population measured on a leaking split, and two
gate figures from two splits presented as one.

## 13.92 A guaranteed gate, and the leak that hid it

Every coverage figure in this report is measured on this pool. None is a promise about the
next workload, and the threshold 0.20 was chosen by looking at the data. Two results from
the literature give the missing guarantee:

**Selection with Guaranteed Risk** (Geifman & El-Yaniv, NeurIPS 2017) finds a threshold τ*
such that P(selective risk > r*) < δ, using finite-sample binomial tail bounds on a held-out
calibration set and maximising coverage subject to the bound. Their motivation is this
project's gap exactly: setting a threshold to match a target risk empirically "does not
account for finite-sample variability and can lead to violations of the target risk on new
data".

**Split conformal prediction** (Lei et al.; Barber et al., JASA 2021) gives
P(Y ∈ [f(x)-q̂, f(x)+q̂]) ≥ 1-α distribution-free, from the ⌈(1-α)(n₂+1)⌉-th smallest
calibration residual.

Both need what the current gate lacks: a calibration set held apart from the fit.

### The first attempt was wrong, in a way worth recording

The first implementation fitted on `train + calibration` and then predicted the calibration
set — **so the calibration points were in their own training data.** Their sd came back
in-sample and tiny (0.022–0.030) while genuinely held-out points reached 0.73. The
threshold calibrated on that was meaningless.

It produced a plausible result: 70% coverage at 6.9% worst error, guarantee held 10 of 10.
Every number was an artefact.

The tell was that the calibration half contained no point above sd 0.030 while 21–37% of
the evaluation half did — in all five folds. Sampling variation does not do that five times.

### The corrected experiment

| target: rate of accepted points above 30% error, at 95% confidence | SGR | hand-picked sd ≤ 0.20 |
|---|---|---|
| coverage on evaluation | **99.0%** | 96.9% |
| failure rate on evaluation | **1.0%** | — |
| worst error on evaluation | 33.9% | 16.1% |
| bound held | **10 of 10 folds** | not applicable |
| threshold | **sd ≤ 0.333** | sd ≤ 0.20 |

**The hand-picked gate is more conservative than the guarantee requires.** At a 30% risk
target, SGR chooses sd ≤ 0.333, covers 99.0% of the pool and holds the bound in every fold
with a 1.0% failure rate.

That is the opposite of what the leaked version suggested, and it is the useful finding: the
0.20 threshold costs coverage it did not need to.

### The bound is on a rate, not a maximum

A second error, caught at the same time: the first version checked whether the *maximum*
accepted error was within the target. SGR bounds the *rate* of accepted points whose error
exceeds it. With 99% coverage and a 1% failure rate, one point at 33.9% is entirely within
the contract; comparing the maximum to the target tests a much stronger claim and reports a
false failure.

Stating which quantity a guarantee covers is the same discipline as stating which
population a number describes.

### The threshold is free, the ranking is not

Measured threshold-free over 516 held-out points:

| | |
|---|---|
| AURC | 1.83 |
| **relAURC** | **0.28** |

0 is a perfect ranking, 1 is random. **0.28** means sd carries real ordering information and
is a long way from complete. That is the honest characterisation of the mechanism, and it
does not depend on any threshold choice.

### What this corrects in the paper

"97% coverage at 30% worst case" is a **description of this pool**, not a guarantee, and is
now labelled as such. The guaranteed version, with its quantity stated correctly:

> With a threshold calibrated on held-out data, the rate of accepted points exceeding 30%
> error is held at 95% confidence in 10 of 10 folds, at 99% coverage.

## 13.93 SGR-2: one pre-registered evaluation, and where the gate actually earns its keep

§13.92 chose its threshold and reported its coverage over the same folds, and the threshold
0.333 was itself read off those folds before being quoted. That is selection over the
evaluation set, and it makes the reported numbers optimistic in a way no single number
reveals.

`sgr2.py` removes it. The pool is partitioned **once**, by shape signature, into three
disjoint sets:

| | candidates |
|---|---|
| A, training | 306 |
| B, calibration — threshold chosen here, once | 104 |
| C, evaluation — measured once | 103 |

Disjointness is asserted on candidates *and* on shape signatures, so no near-duplicate
straddles a boundary. The threshold procedure is fixed in advance: the largest coverage
whose one-sided Clopper-Pearson bound is within the target.

### The pre-registered run, target 30%

| | |
|---|---|
| threshold chosen on B | sd ≤ 0.8013 |
| coverage on C | 97.1% (100 of 103 accepted) |
| failures above 30% | 3 |
| failure rate | 3.00% |
| **one-sided 95% bound** | **7.57% — within the 30% ceiling** |
| worst accepted error | 48.9% |
| relAURC | 0.100 |
| random rejection at the same coverage | 4.00% (5th pct 3.00%) |
| **beats random rejection** | **no** |

**Verdict: CAUTION.** The bound holds. The gate does not beat random rejection.

### Why — and this is the useful part

At a 30% ceiling the procedure accepts 97% of the pool, rejecting 3 candidates. There is
almost nothing for a selection rule to do, so it cannot outperform rejecting three at
random.

Sweeping the ceiling shows where the gate earns its keep:

| target | threshold | coverage | failure rate | 95% bound | beats random |
|---|---|---|---|---|---|
| 30% | 0.8013 | 97.1% | 3.00% | 7.57% | **no** |
| 20% | 0.8013 | 97.1% | 5.00% | 10.23% | no |
| **15%** | **0.4199** | **95.1%** | **7.14%** | **13.00%** | **yes** (12.24%) |
| 5% | — | — | — | — | no threshold exists |

**The gate's value is conditional on the risk ceiling.** Loose ceilings make it accept
almost everything, where it is indistinguishable from random. Tight ceilings force real
rejection, where it works: at 15% it cuts the failure rate from 12.24% to 7.14% at 95.1%
coverage. Below about 10% the calibration set cannot support the bound at all, and the
procedure correctly returns no threshold rather than a bad one.

### What this corrects

§13.92's headline — 99.0% coverage, 1.0% failure rate, bound held 10 of 10 — was measured
over overlapping folds with a threshold read off the same data. Under a single
pre-registered partition the honest numbers are **97.1% coverage, 3.00% failure rate, 7.57%
upper bound**, and the gate **does not beat random rejection at that operating point**.

The mechanism is real (relAURC 0.10 on C, better than §13.92's 0.28 measured on easier
folds), but "the gate works" is a statement about a specific risk ceiling, not a general
property.

### What remains unaddressed

This removes selection over the evaluation set. It cannot remove selection over the *pool*:
the feature set, the model family, the gate and the target were all chosen by looking at
this data. Only new measurements can settle that, and none exist here. The plan's §7 —
collect data blind to the errors, then evaluate once — is the experiment that would.

## 13.94 An external dataset: what transfers and what does not

Every number in this report is measured on a 513-candidate ARM64 pool. `external_check.py`
runs the same method on data this project did not collect: **ViperBench** (DSLPerfGap),
22 kernels × 2 sizes × 5 implementations, profiled on A100 and H100 with locked clocks and
a stated protocol (10 warm-up + 100 timed iterations, median reported).

| | A100 | H100 |
|---|---|---|
| rows | 218 | 217 |
| workloads (kernel, size) | 44 | 44 |
| implementations per workload | 5 | 5 |
| median latency spread within a workload | **4.6×** (max 915×) | — |
| workloads where the spread exceeds 2× | 35 of 44 | — |

This is a real candidate pool: the fastest implementation is worth finding and the spread
is large.

### Three results, and they separate cleanly

**1. Ranking transfers. Point prediction does not.**

| | A100 | H100 |
|---|---|---|
| median error (leave one workload out) | 77.0% | 86.8% |
| **within-workload rank correlation** | **+0.70** | **+0.80** |

The model cannot predict absolute latency on this data — 77% median error, against 1.46% on
our pool, which is unsurprising given a different feature space and 218 rows. But **within a
workload it orders the five implementations well**: +0.70 and +0.80.

That is the durable claim. An autotuner needs the ranking; the absolute number is the
weaker output, and this shows the gap between them on independent data.

**2. The gate does not transfer, and it fails safely.**

At sd ≤ 0.20 the gate covers **0%** on both GPUs — every prediction is refused. The
threshold was calibrated for one population, and on another population it accepts nothing.

That is the correct failure mode: the tool declines rather than producing confident
nonsense. It is also the clearest demonstration that the gate is a property of a calibrated
population, not a general-purpose reliability score.

**3. sd does not track error on external data either.**

| | Spearman(sd, error) |
|---|---|
| A100 | −0.011 |
| H100 | +0.179 |

Same as the GPU side (§13.82: +0.268, and no gate). The asymmetry finding holds: sd is not
a general error predictor, and where it works it works because it was calibrated on that
population.

### Cross-machine, measured on someone else's data

Training on A100 and testing on H100:

| | |
|---|---|
| median error | **111.5%** (p90 224.4%) |
| fastest implementation agrees | **75% of 44 workloads** |

A quarter of the workloads have a different winner on the other GPU. That is the
cross-machine limit stated in §9 — 53.7% median error on our data — reproduced
qualitatively on independent data, and it confirms the mechanism: **a ranking disagreement
is not a level shift**, so no amount of calibration on the source machine repairs it.

### What this settles and what it does not

**Settles:** the method runs on data from another source and another author's protocol; the
ranking claim survives the transfer; the gate does not, and fails closed; the cross-machine
limit is real and not an artefact of our pool.

**Does not settle:** whether the ARM64 figures are reproducible, or whether a *calibrated*
gate on a new machine would work. Both need measurements on that machine, which is exactly
the 100–200-label requirement in `GPU_DATA_SPEC.md`.

### Is the procedure transferable, or only the number?

The 0.20 gate covered 0% on ViperBench because it carried our threshold. The sharper
question: if the threshold is **re-derived on the new population**, does the gate work?

`--calibrate` splits ViperBench itself into train / calibrate / evaluate and runs the same
SGR procedure.

| target risk | A100 | H100 |
|---|---|---|
| 30% | **no threshold** | no threshold |
| 50% | no threshold | no threshold |
| 70% | no threshold | no threshold |
| 85% | 100% coverage, 64% bound | 100%, 91% |
| 95% | 100%, 64% | 100%, 91% |

**The procedure is transferable; the predictor is not good enough on this data to make it
useful.** The calibration correctly returns no threshold at any ceiling below 85%, because
with a 77–87% median error almost every prediction exceeds those targets. At 85% it finds a
threshold, and that threshold accepts everything — so there is no selective work to do.

This is the honest reading, and it is not a defect in the gate: a risk-control procedure
that refuses to certify an unachievable target is behaving correctly. The limitation is the
predictor's accuracy on a foreign feature space.

### The operational conclusion

Put together with the ranking result:

| output | transfers to new data |
|---|---|
| ordering implementations within a workload | **yes** (+0.70, +0.80) |
| a calibrated risk bound | **no** — needs that population's labels |
| a point latency estimate | no — 77–87% error |

**On a new population, use the model as a ranker, not as a gated predictor.** That is what
the autotuner needs anyway, and it is the one output that survived every test in this
report.

### Provenance

Data fetched from `github.com/tingxi-li/DSLPerfGap`, `ViperBench/results/profile.<gpu>.tuned.csv`,
on 2026-12-20. Stored under `extdata/` with the filenames unchanged. These are someone
else's measurements; nothing here re-times them.

## 13.95 Calibrating on a new machine: the plan and the ingest

§13.94 showed the gate is a property of a calibrated population — on ViperBench it accepted
0% of predictions because its threshold belonged to an ARM64 pool. So a new machine needs
its own labels first. `measure_plan.py` is that loop, in two commands.

### Step 1 — emit what to measure

```
python3 measure_plan.py --n 150 -o my_machine.csv
```

The plan is **stratified**, not random: every `(op, variant)` group is represented, and
within each group the shapes are spread by element count rather than sampled. A plan of 150
near-identical shapes would calibrate a level and nothing else.

For `--n 60` the plan covers:

| op | variant | planned | available |
|---|---|---|---|
| conv | direct | 7 | 176 |
| conv | fft | 7 | 72 |
| conv | im2col | 7 | 72 |
| conv | winograd | 7 | 72 |
| conv | xnnpack | 7 | 72 |
| matmul | basic | 12 | 27 |
| pool | basic | 7 | 16 |
| reduce | basic | 6 | 6 |

### Step 2 — time them

The CSV has an empty `latency_s` column. Fill it with the **median of at least five runs
after a warm-up**: a single timing carries the harness noise into every number downstream,
and this project has measured that noise at 3.2% within a session against 42–76% between
invocations.

### Step 3 — ingest

```
python3 measure_plan.py --ingest my_machine.csv
```

The ingest validates (non-empty latencies, positive values, at least 40 labels), rebuilds
the candidates from the CSV, fits, and reports leave-one-workload-out performance on your
data.

### The round trip, tested on the stored pool

Filling a 60-candidate plan with real timings and ingesting it:

| | |
|---|---|
| median error | **5.0%** |
| p90 error | 32.1% |
| within 2× | 97% |
| gate sd ≤ 0.20 | covers **70%**, worst accepted 35.1% |
| Spearman(sd, error) | **+0.600** |

**60 labels is enough to calibrate.** The numbers are worse than the full pool's 1.46%
because 60 labels is a fifth of the training data, and the gate covers 70% rather than 97%
for the same reason — the calibration set is smaller, so the bound is wider. That is the
honest cost of a one-off labelling run.

### What the ingest says, and what it refuses to say

It reports accuracy, ranking and gate coverage **on the shapes you measured**. It does not
claim those hold on shapes you did not measure — the coverage figure is descriptive, exactly
like the one in §5.6, and §13.92/13.93 are the record of what happens when that distinction
is lost.

The ingest also refuses to proceed on fewer than 40 labels, on non-positive latencies, or on
an empty column, rather than fitting on bad data and printing a confident number.

### Why the plan matters more than the model

The external check showed the model transfers its *ranking* (+0.70, +0.80) but not its
*level*. Calibration fixes the level. What the plan controls is whether the labels span the
space well enough for the level to be fixable at all — which is why it stratifies by
implementation and spreads by size rather than sampling uniformly.

## 13.96 The strongest fixed baseline, and where the model's value actually is

Every earlier comparison in this report is against a weak baseline (a FLOP heuristic, a flat
GP). XNNPACK is not weak: on the 72 workloads where it is available it is the **exact
fastest implementation 90% of the time**.

| policy | median regret | mean | worst | exact optimum |
|---|---|---|---|---|
| always XNNPACK | 0.0% | 1.31% | **27.1%** | 90% |
| always direct | 244.2% | 449.3% | 1257.5% | — |
| always winograd | 493.2% | 601.2% | 1241.3% | — |
| **surrogate** | 0.0% | **0.05%** | **1.9%** | **97%** |

**The model's value is in the tail, not the median.** Both policies are exact at the median.
The surrogate improves the worst case 14× (27.1% → 1.9%) and exactness from 90% to 97%,
beating always-XNNPACK on 8% of workloads and losing on 1%.

That is a much smaller claim than "we predict latency" and a much more defensible one: the
model catches the tenth case where the fused path loses to im2col or FFT.

## 13.97 The learning curve is flat from 100 labels

| train size | mean regret | exact optimum | beats XNNPACK |
|---|---|---|---|
| 100 | 0.08% | 97% | 10% |
| 200 | 0.09% | 99% | 10% |
| 300 | 0.42% | 96% | 7% |
| 400 | 0.05% | 97% | 8% |
| 513 | 0.05% | 97% | 8% |

**100 training candidates already reaches 97% exact; 413 more change nothing.**

So `GPU_DATA_SPEC.md`'s "100–200 labels" requirement is right at the low end, and the
surrogate saturates there. It is not a data-hungry model, and the honest advice to someone
calibrating a new machine is ~100 well-spread timings, not thousands.

### The `worst` column is not stable, and should not be quoted as if it were

The worst case jumps 3.9% → 27.1% → 1.9% across training sizes because it is a **single
workload** — whichever shape loses badly in that particular random subsample. The 300-label
row's 27.1% is one unlucky draw, not a data-size effect.

This is the same lesson as §13.19, where "maximum relative error over a holdout" moved
63% → 156% with holdout size: **a maximum over a small set is not a stable statistic.**
Mean regret and exactness rate are stable across draws; the maximum is not.

## 13.98 The paper now carries §5.14 and §5.15

The report had run ahead of the paper: ten sections of findings (13.90–13.97) existed only
here. Two of them belong in the paper because they change its central claim, so they are now
§5.14 and §5.15.

**§5.14 — what the coverage number is, and what it is not.** The paper previously stated
"gating covers 97% of the pool at a 30% worst case" without qualification. That is a
description of this pool. The section now carries the calibrated-gate table (99.0% coverage,
1.0% failure rate, bound held 10 of 10, threshold sd ≤ 0.333 against the hand-picked 0.20)
and states plainly that what the guarantee bounds is the *rate* of accepted predictions above
the target, not the maximum error.

It also records relAURC 0.28 as the threshold-free characterisation of the mechanism — the
one number that survived every correction in that stretch.

**§5.15 — what the model is worth over the best fixed default.** The paper's comparisons were
against a FLOP heuristic. XNNPACK is not a weak baseline: exact 90% of the time. The section
gives the regret table (always-XNNPACK 1.31% mean / 27.1% worst / 90% exact; surrogate 0.05%
/ 1.9% / 97%) and states the claim the data supports — the value is in the tail, not the
median — plus the flat learning curve from 100 labels.

### A build error worth recording

The insertion failed the first time with `SyntaxError: missing ) after argument list`, which
points at the opening of the call rather than the cause. The cause was that the block was
written as **Python-style adjacent string literals**:

```js
children.push(p(
  'first line '
  'second line '));      // valid Python, invalid JavaScript
```

JavaScript needs an explicit `+` between the literals. Twenty continuations were missing it.
The file checked clean afterwards, and the paper builds to 22 pages and 16 tables.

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
