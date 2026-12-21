# Negative results

Things that were tried and did not work, or did not work as hoped. Kept
deliberately: each entry costs a future reader less than rediscovering it, and
several of them explain why the surviving method looks the way it does.

Every entry gives the evidence and where to reproduce it. Where a number is
quoted it is from the audit (`verify_claims.py`) or a named script.

---

## 1. Feature engineering: four attempts, one success

| attempt | claimed mechanism | result |
|---|---|---|
| +7 cache/SIMD features | capture L1/L2 hit rates | **null** at 200 and 400 labels |
| +2 L1-based features | use the level that actually binds | **null** |
| +H/W/asymmetry | separate shape transposes | **worse** — collisions are latency-equivalent |
| per-group models | fit unrelated performance laws separately | mixed — helps one pool, not the other |
| +`py_calls` and op×variant (v3) | repair a representational defect | **works** |

The cache features are the instructive failure. Five of the seven are *constant
across the whole pool*: the largest working set is ~156 KB while L2 is 512 KB or
more, so `min(1, cache/working_set)` never binds. Worse, the feature intended to
capture im2col's intermediate buffer divided by L2 rather than L1, returning 1.0
for every candidate. Adding the correctly-specified L1 version changes nothing,
because the model had already recovered that information elsewhere.

**Lesson:** adding physics the model cannot measure does not help. The one change
that worked came from reading the fitted weights, not from theorising.

## 2. Weight-space programming: reading works, repair does not

| attempt | result |
|---|---|
| direction removal (the loop-fix trick) | **fails** — flips the bias sign, p50 8.5% → 70.6% |
| gated shortcut circuit | **fails** — p90 worse at every setting; gate AUC only 0.63–0.78 |
| roofline prior written into weights | **fails** — 25× too fast, ranks 0.74 against 0.98 |
| per-op weight edit to fix the worst kernels | **fails** — 113.1% → 130.8% |
| oracle per-op shift (the ceiling for any level edit) | **113.1% → 102.3%, still 0/15 under 40%** |

The oracle row is the important one: even shifting each op by its *true* holdout
residual — cheating — cannot reach the bar. The residual is variance, not offset,
and a shift moves all candidates together.

Pooling shows both: median residual −0.519 (a real 1.7× over-prediction) with IQR
spread 0.403. Correct the level and the worst pooling candidate is still 2× off.

**Lesson:** these techniques presuppose redundancy. Removing a direction or
splicing in a circuit costs nothing only if other parameters can absorb the
behaviour. A 54-parameter linear map has no spare capacity.

## 3. Path B (hardware performance counters): blocked on both machines

| machine | paranoid | hardware events | verdict |
|---|---|---|---|
| x86 sandbox | 2 | ENOENT — no PMU in guest | `software_only` |
| ARM64 target | −1 | open, then read zero | `opens_but_zero` |

On the target, `perf stat` returns `<not supported>` with `armv8_pmuv3` present
and `perf_event_paranoid=-1` — the block is PMU passthrough at the hypervisor, not
an OS setting. See `PMC_EVIDENCE.md`.

The first preflight only checked whether a hardware event could be *opened*. On
that machine it could, so it printed `FULL`, and a real run then produced 400
labels with every counter column exactly zero.

**Lesson:** opening a counter is not evidence that it counts. The preflight now
requires `cycles > 0` and returns a fourth state, `opens_but_zero`.

A proxy test on real GPU counter data (AgentPerfBench, 148k Nsight Compute
profiles) found the counter improves the tail (p90 43.8% → 34.7%) and does nothing
for the median or the ranking.

> **Not reproducible from this package.** The script (`exp_counters_gpu.py`) and
> the 148k-row parquet were in the working tree during the session that ran this
> and are not included here: the sandbox working directory is wiped between
> sessions and only the report and code were carried forward. The finding is
> recorded because it is the only measurement of the counter hypothesis on real
> data, but treat the two numbers as reported rather than verified. Re-running
> needs the AgentPerfBench profile set downloaded again; the experiment is about
> 20 lines once the parquet is present.

## 4. Surrogate families that lose

320 training labels, 15 paired splits against the incumbent (GBM on log latency).
A verdict of WORSE requires losing at least 75% of splits on both median error and
regret.

| surrogate | median | band40 | regret | wins (median) | wins (regret) | verdict |
|---|---|---|---|---|---|---|
| **gp** | **1.62%** | **98.73%** | **0.4%** | 15/15 | 14/15 | **BETTER** |
| gbm_deep | 4.85% | 93.63% | 2.1% | 15/15 | 5/15 | accuracy only |
| extra_trees | 5.80% | 94.27% | 2.1% | 15/15 | 6/15 | accuracy only |
| knn_k5 | 11.25% | 88.54% | 4.2% | 3/15 | 4/15 | no better |
| huber | 10.01% | 94.90% | 4.1% | 2/15 | 5/15 | no better |
| mlp | 12.98% | 91.08% | 3.1% | 0/15 | 6/15 | no better |
| random_forest | 11.61% | 91.08% | 4.5% | 1/15 | 1/15 | **WORSE** |
| gbm_raw_target | 14.08% | 85.35% | 13.5% | 0/15 | 0/15 | **WORSE** |
| ridge | 16.86% | 85.99% | 5.3% | 0/15 | 1/15 | **WORSE** |

Three findings worth keeping:

- **The log target matters a great deal.** Predicting raw latency loses on 0/15
  splits and its regret is 13.5% against 2.4%.
- **Deeper trees and extra trees improve accuracy without improving ranking.**
  Both win 15/15 on median error and only 5–6/15 on regret. Better prediction of
  magnitude does not imply better ordering near the top.
- **A neural net does not work at 320 samples**, which is unsurprising but now
  measured rather than assumed.

## 5. The GP ranking advantage is split-generator dependent

Same data, same models, same 320/157 partition sizes, two ways of drawing it:

| generator | GBM regret | GP regret | GP wins |
|---|---|---|---|
| `rng.permutation` | 2.2% | 0.4% | **27/30** |
| `train_test_split` | 2.2% | 0.9% | 18/30 |

The median difference is consistent in both (GP 2–5× lower regret), but per-split
win consistency swings from decisive to coin-flip. An earlier draft claimed
"wins 24/25"; a later one corrected it to "not significant". Both were reporting
the same underlying effect under different partition families.

**Recorded as unresolved rather than decided either way.** The candidate-level
McNemar test on band40 (p = 0.22) does not support a ranking claim.

The dispatch-floor finding (§13.28) suggested the ambiguity came from the three
floor candidates. Excluding them: band40 becomes **identical** for both models
(99.16% against 99.16%, McNemar p = 0.48, 1 vs 1), and the regret difference
remains non-significant (mean +9.20pp, sd 45.83, paired t = 1.08, p = 0.28).

So the floor explained the band40 gap but produced no ranking advantage. What it
did reveal is a **stability** difference: GBM's regret sd is 47.55 under one
generator against the GP's 2.00. A model that occasionally picks a catastrophically
wrong shortlist is a risk even when its mean is fine, which is an argument for the
GP that does not depend on a significance test.

## 6. The acceptance metric was the wrong quantity

MRE_slow — max relative error over candidates slower than 20 µs — was the bar for
a long time. It does not measure the model:

- **It scales with the holdout size**: 63% at n=20, 96% at n=60, 156% at n=100,
  same model.
- **It is dominated by the draw**: split-to-split sd 25–97pp, against 0.3–3.7pp
  for the measurement session.
- **It cannot resolve a comparison**: Nadeau-Bengio corrected, its minimum
  detectable difference is tens of pp, and its paired differences are
  heavy-tailed (median −11.3, sd 167, individual splits to +717).
- **It ranks configurations backwards** on at least one pair.

`band40` — fraction of candidates inside ±40% — is 67× more stable (sd ±2pp) and
separates configurations at 5.6σ where MRE_slow gives 1.0σ with the wrong sign.

**Lesson:** the original criterion ("predicted 100 µs, actual between 60 and
140 µs") was an interval statement. Measuring it as a maximum turned a
distributional claim into an outlier report.

## 7. Data problems found along the way

- **36 of 513 candidates are synthetic fallbacks.** 12× slower than live (median
  384 vs 33 µs), arriving in 18 near-identical pairs, and *more* repeatable than
  live because they all run the same fallback code. Real timings of the wrong
  implementation — excluded, not treated as data.
- **A fabricated counter CSV survived a tree restore** and looked like
  measurements (`data/bench_counters_SYNTHETIC.csv`). Removed twice; now untracked.
- **`op_type` is populated only for successful submissions** in the GPU data
  (1144 of 2071 rows null, all incorrect), so failure rates cannot be cut by
  kernel type. Grouping by it silently reports 100% success.
- **Load average was 14.5 on 8 CPUs** during the five-session run. Constant
  throughout, so it cannot be shown to bias within-run comparisons (drift 0.9%,
  no position effect), but absolute values may be shifted and the 8.3 s span
  cannot detect drift across thermal states.

## 8. Cross-machine transfer does not work

| domain | transfers | does not |
|---|---|---|
| CPU weights across machines | level (intercept shift) | **ranking** — ρ 0.805 vs 0.994 in-domain |
| GPU problem cost | ρ 0.98 with a constant scale | — |
| GPU solution ranking | — | ρ 0.20–0.43; winner agrees 26–46% |
| Quantum error model, temporal split | ρ 0.986 | — |
| Quantum, new physics regime | level after calibration | ranking (ρ 0.73 unchanged) |

The unifying statement, across three domains: **a machine's effect on what work is
expensive is a scale factor and transfers; its effect on which implementation wins
is not predictable and must be measured per machine.**

## 8b. Why all of the above happened

Section 13.27 of the report gives the mechanism, and it is worth stating here
because it converts a list of failures into a single explanation.

Median error by latency quintile shows the GP is **19.6× better on the slowest
quintile and 1.7× on the fastest**. The dispatch decision is made at the fast end.

The features explain the pool and nothing at the fast end:

| feature | ρ on fastest 40 | ρ on all 477 |
|---|---|---|
| `flops_log` | **−0.069** | 0.641 |
| `bytes_rw_log` | −0.150 | 0.582 |
| `py_calls_log` | **+0.246** | −0.088 |

At 1.5–10 µs, latency is fixed overhead — Python dispatch, call cost, timer
resolution — not work. The analytical features describe work.

And it is not a modelling limit: a model trained *only* on fast candidates ranks
them no better (ρ 0.87–0.94) than a global model does (0.89–0.94). The feature
vector does not carry the information that separates 3 µs from 4 µs.

**So every failed attempt in this document was adding work-descriptive physics to
a problem whose decision region is dominated by overhead.** That is why v3 —
which added `py_calls_log`, an overhead term — was the only feature change that
worked.

**The falsifiable test was run, and it failed.** Two operationalisations of the
overhead idea, 12 splits, same model:

| target | median | band40 | ρ on fastest 40 |
|---|---|---|---|
| `log(latency)` — current | **8.27%** | **95.86%** | 0.906 |
| `log(latency / py_calls)` | 8.42% | 95.86% | 0.913 |
| `log(latency − group floor)` | 13.03% | 92.04% | **0.854** |

Per-call normalisation is a wash; explicit fixed-cost subtraction is clearly
worse. So the overhead explanation is **not supported** by the two tests it
predicts, and the fast-end difficulty remains unexplained rather than explained.

What still stands is the measurement, not the mechanism: residual sd at the fast
end is 3.4× the mid range (0.459 against 0.136), the features are uninformative
there, and training only on fast candidates does not help.

**The cause was then found in published data** (§13.28). NumPy call overhead is
measured at 0.6 µs (d2l TVM chapter), ~1.1 µs for `np.ones(1).sum()` (byanshuman),
and 0.35–1.55 µs for small-array ops (lightarray vs NumPy 2.5.3). PyTorch dispatch
is 6–11 µs on real CUDA tensors (flagos H100 note) and 8.7–9.3 µs to issue one
`a + b` (TopNotchNote).

This pool's fastest candidate is **1.54 µs** — at the top of the NumPy overhead
range. Below ~3 µs there is nothing to predict; the measurement is the call
machinery.

So the fast end is not a modelling failure. It is candidates whose latency is not
a property of the kernel. The operational fix is to exclude them: dropping the
three sub-3 µs candidates leaves median regret unchanged at 1.8% and cuts its
standard deviation 3× (3.6 → 1.2).

## 8c. Probabilistic selection: no rule beat the mean, none is worse

The GP returns a distribution, so selecting on it rather than the mean is the
obvious next idea. Tested with paired N-B intervals, 20 splits, K=20:

| rule | median regret | mean vs mean | N-B CI | verdict |
|---|---|---|---|---|
| mean (baseline) | **0.72%** | — | — | — |
| expected time `exp(μ+σ²/2)` | 0.87% | +0.11pp | ±0.48 | no difference |
| mean + 1σ | 1.12% | +0.69pp | ±2.05 | no difference |
| mean − 1σ | 2.02% | +30.35pp | ±115.72 | no difference |

**No tested rule beat the mean, and none is demonstrably worse.** An earlier draft
claimed "monotonic degradation in both directions"; under the N-B correction even
the worst-looking rule is not significantly worse, because its differences are
heavy-tailed.

The σ-weighted rules fail for a measured reason: the predictive sd correlates
**+0.349** with |log error| (it predicts error *size*, which is what the guard
needs) but **−0.011** with signed error (it predicts nothing about *direction*,
which is what a selection rule would need).

The objective-matched rule `exp(μ + σ²/2)` was missing from the first version and
is the one that follows from regret summing latency. It is a wash (+0.11pp, ±0.48)
because σ is small where the model is confident.

## 9. What this leaves

The surrogate replaces the survey, not the measurement. At 160 labels plus a
top-20 shortlist it skips 62% of the pool with 7.2% regret. It never removes the
need to time the shortlist, and it never removes the need for training labels.

The one metric that survived scrutiny is `band40`; the one model that beat the
incumbent on accuracy is the Gaussian process; and the one finding that has held
across every domain is that level transfers and ranking does not.
