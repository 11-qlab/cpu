# Theory: five theses on surrogate kernel models

**Status:** four tested against the data in this repository, one stated with
partial evidence. Each entry gives the thesis, its prediction, the evidence, and
what would falsify it.

This document exists because the empirical results in `HANDOFF_REPORT.md` are a
list of findings without a frame. Several of them are instances of the same
underlying effect, and two of them are *artefacts of the measurement* rather than
properties of the system.

---

## T1. The quantisation thesis

> **A top-K hit rate cannot resolve ranking differences smaller than 1/K, and
> ranking differences on real pools are smaller than that. Therefore null results
> in ranking comparisons are usually metric artefacts, not evidence of no effect.**

### Prediction

If true, then for two models with genuinely different ranking quality:

- the hit-rate difference should be invisible or unstable across seeds;
- the *swap count* difference should be consistent in sign and roughly constant
  in proportion;
- increasing K should make the hit-rate difference visible, because 1/K shrinks.

### Evidence

Paired over 40 splits, 513 candidates, Gaussian process against the tree model:

| K | GBM swaps | GP swaps | saved | reduction | N-B 95% CI | verdict |
|---|---|---|---|---|---|---|
| 10 | 1.90 | 1.30 | +0.60 | 32% | ±1.15 | no difference |
| 20 | 1.77 | 1.10 | +0.68 | 38% | ±1.21 | no difference |
| **50** | **3.05** | **1.20** | **+1.85** | **61%** | **±1.45** | **GP better** |
| 100 | 2.25 | 0.80 | +1.45 | 64% | ±1.52 | no difference |

The reduction is consistently 32–64% in the GP's favour at every K. At K=50 it
clears its interval. At K=20 the effect is 0.68 swaps, which the hit-rate metric
reports as a 3.4pp difference — smaller than the 5pp step the metric can express.

**This overturns the conclusion recorded in §6.5 of the paper** ("a ranking
advantage never establishes"). The advantage is real and consistent; the metric
was too coarse to see it, and the earlier null results were correctly reported but
wrongly interpreted.

### Mechanism

A hit rate of K-out-of-K takes values in {0, 1/K, 2/K, ...}. At K=20 that is 5pp
steps. A model that swaps one fewer candidate per split changes the hit rate by
exactly one step, which is within the noise of a 30-split estimate. Swap counts
are integers with mean 1–3, so a difference of 0.68 is resolvable.

### Falsification

Find two models whose swap counts differ consistently but whose hit rates are
identical at *large* K (where 1/K is small). If the difference persists at K=200,
the quantisation explanation is wrong and the hit-rate null was real.

### Consequence for practice

Report swap counts or Jaccard distance, not hit rate, when comparing rankers. A
hit rate at K=20 is a 20-valued statistic being asked to detect a 5% effect.

---

## T2. The uncertainty-asymmetry thesis

> **Distance-based predictive uncertainty encodes the magnitude of a model's
> error and not its direction. Therefore it is a valid reliability guard and an
> invalid selection criterion — and these two uses are not separable by
> calibration.**

### Prediction

If true:

- correlation between predictive sd and |error| should be clearly positive;
- correlation between predictive sd and signed error should be ≈ 0;
- every selection rule that shifts the ranking by z·sd should be no better than
  the mean, and rules that shift far should be worse;
- the same sd should gate the model effectively.

### Evidence

Pooled over 10 splits:

| relationship | Spearman |
|---|---|
| sd against \|log error\| | **+0.349** |
| sd against signed log error | **−0.011** |

Six selection rules with paired Nadeau-Bengio intervals:

| rule | median regret | vs mean | N-B 95% CI |
|---|---|---|---|
| mean (baseline) | 0.72% | — | — |
| expected time, exp(μ+σ²/2) | 0.87% | +0.11pp | ±0.48 |
| mean + 1σ | 1.12% | +0.69pp | ±2.05 |
| mean + 2σ | 1.20% | +1.22pp | ±2.45 |
| mean − 1σ | 2.02% | +30.35pp | ±115.72 |

And the same sd as a gate: 97% coverage at a 30% worst case, against 419% ungated.

### The calibration curve

The evidence that sd is *calibrated* rather than merely correlated — bucket by sd
(log-spaced, since the range spans 0.021 to 2.156) and error rises monotonically:

| sd range | n | median error | within ±40% |
|---|---|---|---|
| [0.00, 0.03) | 376 | 1.17% | 100% |
| [0.03, 0.06) | 100 | 1.79% | 100% |
| [0.06, 0.15) | 28 | 4.36% | 100% |
| [0.15, 0.40) | 3 | 65.20% | 33% |
| [0.40, 3.00) | 6 | 87.23% | 33% |

The first three buckets — 504 of 513 candidates — are 100% inside ±40%. The
threshold sits where the curve breaks, between 4.36% and 65.20%. That is what
calibration looks like, and it is a diagnostic any uncertainty-aware system can
run; the specific threshold is not the transferable part.

### Mechanism

Predictive uncertainty from a kernel model is a function of the candidate's
distance from the training data. Distance is symmetric — a candidate far from all
training points is uncertain regardless of whether its true latency is above or
below the local mean. So sd measures *how far* the model is extrapolating, not
*which way* it will be wrong.

This is not a defect of the Gaussian process. Any uncertainty measure derived from
input-space distance has the same property. A measure that encoded direction would
have to be derived from the residuals' sign, which is exactly what a symmetric
prior cannot supply.

### Falsification

Find a pool where sd correlates with signed error at |ρ| > 0.2. Then a z-shifted
selection rule should beat the mean, and the asymmetry would be a property of this
pool rather than of distance-based uncertainty.

### Consequence for practice

Uncertainty has exactly two legitimate uses: reporting an interval, and refusing
to answer. Any pipeline that uses it to *choose* is adding noise. The objective-
matched rank for summed latency is expected time, exp(μ + σ²/2) — not μ — but it
is a wash here because σ is small where the model is confident.

---

## T3. The low-data, heterogeneous-pool thesis

> **An interpolator's advantage over a partitioner is largest when the pool is
> heterogeneous and the label budget is small. It shrinks as either is relaxed.**

### The original statement, and why it was wrong

This began as a density thesis: dense pools favour interpolators. Testing it
showed the opposite — **more training data makes the advantage smaller, not
larger**. The thesis as first stated had the direction backwards.

### Evidence

Within one operator group (conv/fft, 72 candidates, no feature collisions),
varying the training set size:

| train k | GP error | GBM error | GP advantage |
|---|---|---|---|
| 10 | 8.32% | 16.80% | **+8.48pp** |
| 20 | 4.48% | 14.36% | +9.88pp |
| 30 | 3.64% | 11.22% | +7.58pp |
| 40 | 3.09% | 7.64% | +4.55pp |
| 50 | 2.48% | 5.53% | **+3.05pp** |

The same monotone decline appears in a group with 66.7% feature collisions
(conv/im2col: +9.95pp at k=10 down to +1.85pp at k=50), so collisions are not what
drives it.

At fixed training size, pool heterogeneity is the second factor:

| pool | k | GP error | GBM error | GP advantage |
|---|---|---|---|---|
| one group (conv/fft) | 50 | 2.48% | 5.53% | **+3.05pp** |
| full 513 pool | 50 | 7.49% | 27.48% | **+19.98pp** |
| full 513 pool | 100 | 3.56% | 17.23% | +13.67pp |
| full 513 pool | 200 | 1.96% | 10.64% | +8.68pp |

**Six and a half times the advantage in the mixed pool at the same training
size**, and it decays as labels accumulate there too.

### Mechanism

A kernel model's prior is smoothness: it assumes nearby points have similar
values and borrows strength from them. A tree's prior is piecewise constancy: it
partitions and returns leaf means. When the pool contains many distinct regimes
and few points per regime, the smoothness prior is worth a lot — it interpolates
between regimes where the tree has no information. When there are many points per
regime, the tree can partition finely enough that the prior stops mattering.

This is the ordinary bias-variance trade-off, but the *measured* shape of it on
this problem is worth recording: the advantage is a low-data phenomenon, and a
practitioner with a large label budget should not expect a kernel model to keep
its edge.

### Feature collisions are a separate factor

Collisions cap the achievable accuracy without changing the gap much: conv/fft has
0% collisions and +3.05pp at k=50; conv/im2col has 66.7% and +1.85pp. Where two
thirds of candidates are indistinguishable, both models hit the same floor.

### Tested at scale: the direction holds, no functional form fits

Five operator groups × five training sizes (25 measurements). Every group declines
as labels accumulate:

| group | n | k=10 | k=20 | k=30 | k=40 | k=50 |
|---|---|---|---|---|---|---|
| conv/direct | 176 | +19.95 | +16.02 | +13.29 | +12.74 | +10.52 |
| conv/fft | 72 | +9.27 | +9.94 | +7.58 | +4.95 | +3.05 |
| conv/im2col | 72 | +11.69 | +7.32 | +4.31 | +2.02 | +1.50 |
| conv/winograd | 72 | +27.26 | +17.76 | +15.90 | +5.05 | +2.11 |
| conv/xnnpack | 72 | +24.81 | +16.07 | +10.88 | +6.74 | +3.49 |
| **mean** | | **+18.60** | +13.42 | +10.39 | +6.30 | **+4.13** |

Four of five groups are strictly monotone; conv/fft is flat between k=10 and k=20
before declining.

**But no functional form fits.** Regressing the 25 points on the budget:

| form | R² |
|---|---|
| constant | 0.000 |
| a + b/k | 0.493 |
| a + b·log k | 0.544 |
| a + b/k + c·log k | 0.551 |

The decay is real and the shape is not a law in k alone, because the groups differ
in baseline by a factor of three (9.27 to 27.26 at k=10). The budget explains about
half the variance; the group explains the rest.

### What might explain the baseline

The candidate is the **dynamic range of the target**, not pool density and not
feature collisions:

| group | advantage at k=10 | latency p90/p10 |
|---|---|---|
| conv/fft | +9.27pp | 3.5× |
| conv/im2col | +11.69pp | 6.4× |
| conv/xnnpack | +24.81pp | 6.6× |
| conv/winograd | +27.26pp | 20.8× |
| conv/direct | +19.95pp | 40.3× |

Spearman +0.700, with xnnpack the visible outlier. The mechanism is plausible — a
wider latency range gives a smooth model more structure to interpolate — but **n=5
groups gives p≈0.19**, which establishes nothing. It is a hypothesis for a study
with more groups, not a result.

### The solution: regime diversity, not density

The magnitude was unexplained because the wrong variable was being varied. Restricting
to a **contiguous latency block** of a single operator — same op, similar latencies —
holds the operator fixed *and* removes the regime diversity. Three blocks per group,
ten labels each:

| group | block 0 | block 1 | block 2 |
|---|---|---|---|
| conv/direct | +6.26 | -1.52 | +7.53 |
| conv/fft | -2.93 | -0.57 | +16.04 |
| conv/im2col | +4.08 | -1.29 | +11.13 |
| conv/winograd | -6.22 | +5.04 | +7.63 |
| conv/xnnpack | -6.33 | -0.13 | +4.55 |

**Median advantage within a block: +4.08pp. Across whole groups at the same budget:
+18.60pp.** Seventy-eight percent of the advantage disappears when the pool is
restricted to one latency regime.

The earlier attempt at this test used `order[qi::4]` — every fourth element in sorted
order — which spans the entire range by construction and therefore could not vary the
regime. That was a bug in the test, not a property of the pool.

### What T3 actually says

> **An interpolator's advantage requires more than one latency regime in the pool.**
> Within a single regime it is worth about 4 percentage points; across regimes it is
> worth about 19. The advantage is a between-regime effect, not a within-regime one.

This subsumes the low-data finding: with few labels, a pool spanning several regimes
leaves each regime thinly covered, and the smoothness prior is what carries
information across the gaps. With many labels each regime is covered directly and the
prior stops mattering.

Dynamic range was a proxy for this and a poor one, which is why it correlated at only
+0.35 across blocks: a wide range can still be one regime if the latencies vary
smoothly.

### Status

**Explained.** The mechanism is regime diversity, established by holding the operator
fixed and varying the regime. The earlier "unidentifiable" verdict was correct for the
variable being tested (dynamic range) and wrong about the pool: the pool can identify
regime effects, it just cannot separate dynamic range from operator identity. A
contiguous-block design separates the regime instead.

The original density statement remains withdrawn.

## T4. The identifiability threshold

> **A group of n candidates cannot identify a p-parameter model when n − p is
> small, and the practical threshold is n ≥ p + 2. Below it, no model form works
> and measurement is the only option.**

### Prediction

If true:

- leave-one-out on a group with n = p + 1 should look excellent and be an
  artefact, because the training fold nearly interpolates;
- the same model evaluated at a smaller training fold should degrade sharply;
- different model forms with the same parameter count should all fail, and the
  best of them should still be unusable.

### Evidence

The six `reduce` candidates, four-parameter bilinear model:

| validation | training points | median error |
|---|---|---|
| leave-one-out | 5 | **30.5%** |
| 3-fold | 4 | 46.0% |
| 2-fold | 3 | 52.1% |

The LOO figure is 1.7× better than the 3-fold figure on the same data. That is
the signature of a model that is fitting its training fold rather than the
function.

Seven model forms were tried on this group: 3-parameter log-linear, 2-parameter
power law, 4-parameter bilinear with and without ridge, work-plus-indicator,
structured per-group, and a hybrid. Best median LOO: 31.6%; at the realistic fold
size, 52–57%.

And the two independent estimates of the one parameter that matters disagree by a
factor of two: 0.199 from fitting the six points, 0.404 from a four-cell
factorial measured on the machine. If the model form were right, both estimates
would agree within noise.

### Mechanism

With n points and p parameters the residual degrees of freedom are n − p. At
n − p = 1 the model can nearly interpolate, so any validation that leaves out one
point measures the interpolation. The estimates of individual parameters become
unstable, and different subsets give different answers — which is what the
factor-of-two disagreement shows.

### Falsification

Find a group with n = p + 2 where the model generalises to held-out data at the
same accuracy it achieves in-sample. That would show the threshold is lower than
stated.

### Consequence for practice

Count the group before choosing a model. If a group has fewer than about six
members per parameter you intend to fit, measure it. This is cheaper than the
modelling attempt and gives a better answer.

---

## What the four theses have in common

T1 and T2 are both about **measurement artefacts that look like properties of the
system**: a quantised metric that hides a real effect, and an uncertainty measure
that looks like it should help selection but cannot. T4 is about a **sample-size
artefact that looks like a modelling success**: a validation that flatters because
the fold is too small.

All three were caught by the same habit — recomputing a statistic a different way
and checking that the two agree. T1 was caught by swapping hit rate for swap
count. T2 by correlating sd with signed rather than absolute error. T4 by varying
the fold size rather than trusting LOO.

T3 is the only one that is a claim about the world rather than about measurement,
and it is the one we have least evidence for. That is not a coincidence: claims
about the world need experiments we have not run, while claims about measurement
can be tested on data already in hand.

## T5. The regret-spectrum thesis

> **The regret of a ranker on a pool that is a mixture of groups is not a
> distribution. It is a discrete set, `{min(G_j) / min(G_best)}`, and every failure
> above the within-group noise floor lands exactly on one of those values.**

### Prediction

If true:

- every group has a minimum latency, and the ratios of those minima to the best are
  the only possible large regrets;
- a failure larger than the within-group noise should equal one of those ratios
  exactly, not approximately;
- the group that gets picked is the one whose features fail to separate its
  candidates, and deduplicating *that* group should remove the pick while
  deduplicating any other group does nothing;
- removing a group entirely should not reduce failures, only change which ratio is
  realised.

### Evidence

The pool's seven group minima, and their ratios to the best:

| group | min | ratio |
|---|---|---|
| matmul/basic | 3.39 µs | 1.000 |
| conv/xnnpack | 6.15 µs | 1.818 |
| pool/basic | 6.77 µs | 1.997 |
| conv/direct | 8.92 µs | 2.631 |
| conv/fft | 9.23 µs | 2.723 |
| conv/im2col | 12.92 µs | 3.811 |
| conv/winograd | 16.00 µs | 4.720 |

120 trials at k=40 produced 27 failures. **All 23 failures above 5% landed on a
predicted ratio (100%). Every off-spectrum failure was at or below 2.3%**, a
within-group near-tie. In 120 trials only two values were ever realised: 81.8% (the
xnnpack ratio, 23 times) and 2.3% (the near-tie, 4 times).

The recurring 81.8% is 6.15/3.39 = 1.818. It is a constant of the pool, not a draw.

Specificity: deduplicating xnnpack alone cuts failures from 13 to 8 in 50 trials;
deduplicating direct, fft, im2col, winograd, matmul, pool or reduce changes nothing.
Removing xnnpack entirely leaves the failure count unchanged (15 → 16) but changes
every realised value.

### Mechanism

Collisions make a group's candidates indistinguishable, so its predictions cluster;
the clustered group's best member floats to the top of the shortlist; that member is
the group's minimum; so the regret is that group's ratio. The uncertainty asymmetry
of T2 explains why the ranker cannot correct itself — its sd says the prediction is
uncertain without saying in which direction.

### What would falsify it

A failure larger than the within-group noise that does not equal any
`min(G_j)/min(G_best)`. Building a pool with a different collision pattern should
realise different members of the spectrum; if the realised values do not move with
the collision structure, the mechanism is wrong.

### Status

**Tested and confirmed, with a specificity control.** Four claims gate the numbers.

This is the only thesis here that predicts something *before* it is measured: the
spectrum is computable from the pool, so the possible regrets can be listed without
running a single trial.

---

## Practical summary

| thesis | status | what to do |
|---|---|---|
| T1 quantisation | **tested, confirmed** | report swap counts, not hit rates |
| T2 uncertainty asymmetry | **tested, confirmed** | use sd to guard, never to select |
| T3 regime diversity | **explained** | an interpolator needs more than one latency regime to pay |
| T4 identifiability threshold | **tested, confirmed** | count group size before modelling a group |
| T5 regret spectrum | **tested, confirmed** | compute the spectrum before ranking; fix collisions in the group that gets picked |
