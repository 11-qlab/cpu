# Related work, and what this project actually claims

This document positions the project against the closest published work. It exists because
"we predict kernel latency well" is not a claim this project can make — others predict it
better on more hardware. The claim it can make is narrower and, as far as the search below
found, unoccupied: **how far a prediction can be trusted without running the benchmark.**

Every reference here was checked against its abstract or publisher record. Where a
statement goes beyond what the abstract supports, it is marked as an assessment rather than
a fact.

## The adjacent work

### Ansor / TVM / AutoTVM — OSDI 2020

The reference autotuners. They learn a cost model (XGBoost or TreeRNN) to *guide* a search
over a large space; measurement stays in the loop.

**The difference is structural.** A cost model that is wrong in Ansor produces a slower
search, not a wrong result. Their candidate space is huge and partially explored, so the
question is search efficiency. This project's space is 513 candidates, all labelled, so the
question becomes whether a prediction can *replace* the measurement. Ansor does not ask
that.

### TTX — ISPASS 2026

Triton autotuning with an XGBoost predictor over input shapes, tuning parameters and
IR-level features. Reports **~10% MAPE** on matmul, batched matmul and convolution across
multiple GPUs, **~80% of best performance at top-1**, over 95% at top-50.

This is the closest work in task and it is *better at prediction than this project*: more
GPUs, larger spaces, comparable error. It is a point-prediction paper — it reports error,
not when to distrust the error. It has no coverage claim, no bound on the worst case of an
accepted set, and no gate.

### PTX-feature Triton predictor — RIVF 2025

Same group's line of work: XGBoost over input shapes, tiling and PTX-level features.
**9.90% MAPE on matmul, 11.31% on convolution** on A100 and V100, ~5% on common
elementwise and normalisation operations.

Same character: accurate point predictions, no reliability contract.

### HiFi-LLP — 2025

GATv2 graph network with a **Gaussian process regression head**, giving a mean and a
variance per prediction, used for hardware-aware NAS. This is the closest work on
uncertainty, and it does gate: predictions whose standard deviation exceeds **1.1778** are
re-evaluated on real hardware.

Two differences, both checkable against the paper:

- **Their threshold is a percentile heuristic.** 1.1778 is the 90th percentile of the
  model's own prediction STDs on one device's dataset, chosen as "a practical heuristic" in
  their words. It is not calibrated against observed error, and no monotone
  error-by-uncertainty curve is reported.
- **They report false positives and false negatives, not a worst-case error bound on the
  accepted set.** Our equivalent — 97% coverage at 30% worst case on the gate sweep, and
  98.25% at 24.24% on the acceptance protocol (§13.54) — has no counterpart there. Two
  protocols, both gated; the difference is how the pool is split.

They also face a different problem: NAS latency predictors over architectures, not kernel
implementations over a fixed pool.

### Selective prediction / reject option — Chow 1970 onward

The framework this project's gate belongs to. Decades of results on reject-option
optimality.

**This is a foundation, not a weakness.** The contribution is not the framework but a
calibrated instance of it on a real kernel pool, with the coverage-versus-bound trade-off
measured and with the asymmetry finding below.

## What this project adds

### 1. The uncertainty asymmetry

Predictive standard deviation correlates **+0.349 with error magnitude** and **−0.011 with
error direction**. The same statistic is therefore a good *guard* and a useless *selector*.

That single mechanism explains both the gate's success (97% coverage at 30% worst case,
or 98.25% at 24.24% under the acceptance protocol) and six failed selection rules, and it
is testable in any GP application. The search did not find it
stated in the surrogate, autotuner or selective-prediction literature.

### 2. An invalid metric, quantified

"Maximum relative error over a holdout" moves **63% → 156%** with holdout size, and spans
**40 percentage points between random draws of the same size**. Reported as a caution the
systems literature generally does not apply to its own metrics.

### 3. Measure one cell, extract the mechanism, refuse the model

The reduction group: four timings settle the mechanism (an exponent shift, not a dispatch
cliff) and simultaneously refuse the model (refitting at the measured exponent is worse
than doing nothing). Most work either fits the group or drops it; reporting that a
measurement can eliminate a hypothesis without supplying a replacement is unusual.

### 4. An operational result rather than a search-quality one

**71% fewer benchmarks at 0.00% median regret**, and 100% exact-optimum on the live run
with the dispatch floor excluded. Ansor and TTX report search quality; this reports
benchmark budget saved at equal final latency.

## Where others are ahead

Stated plainly, because a positioning document that only lists advantages is not useful:

| dimension | who is ahead | by how much |
|---|---|---|
| scale | Ansor, TVM | 10⁴–10⁶ candidates against 513 here |
| hardware breadth | TTX, PTX predictor | several GPUs against one ARM64 device |
| absolute accuracy | TTX | ~10% MAPE against 1.46% median — different domains, not directly comparable |
| autotuning integration | Ansor, Helion/BoTorch | production systems against an offline study |
| theory | selective-prediction literature | decades of results on reject-option optimality |

**This project is not the state of the art in latency prediction.** It is a characterisation
of when a latency prediction can be trusted, which is a different question and one the
accuracy-focused work does not answer.

## Verification status

| reference | how checked |
|---|---|
| TTX, ISPASS 2026 | abstract and publisher record; ~10% MAPE, ~80% top-1 confirmed |
| PTX-feature predictor, RIVF 2025 | abstract; 9.90%/11.31% MAPE confirmed |
| HiFi-LLP, 2025 | full arXiv HTML; GP head, 1.1778 threshold, "practical heuristic" wording, FP/FN reporting all confirmed |
| Ansor, OSDI 2020 | standard reference, not re-verified for this document |
| Chow 1970 | standard reference, not re-verified for this document |

Every number from this project quoted above is a gated claim:

| figure | claim |
|---|---|
| sd correlates +0.349 with error magnitude | §13.29 |
| sd correlates −0.011 with error direction | §13.29 |
| median error 1.46% | §1 |
| MRE_slow 63% → 156% across holdout size | §4 |
| gate coverage 97% / worst 30% | gate sweep, §5.6 |
| gate coverage 98.25% / worst 24.24% | acceptance protocol, §13.54 |
| 71% fewer benchmarks at k=100 | §13.61 |

**Two protocols, deliberately both quoted.** The gate sweep gives 97% coverage at 30%
worst case; the acceptance run gives 98.25% at 24.24%. They split the pool differently.
Quoting one without saying which protocol it came from is the population error this
project has already made three times, so both are stated and labelled.

The numbers from other papers are as their abstracts state them and have not been
re-measured here.

## What would change this positioning

If a published system reported a calibrated gate with a coverage-versus-worst-case curve on
a kernel pool, claim 1 and the coverage result would both need re-examination. HiFi-LLP
is the nearest miss: it gates, but on a percentile of its own uncertainty rather than on a
threshold validated against error.
