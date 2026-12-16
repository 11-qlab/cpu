# What is in this zip

`cpu-handoff-2026-12-16.zip` — work done on 11-qlab/cpu on 2026-12-16, executing
the "Immediate next steps" from the previous handoff.

## Layout

```
cpu/                     the repo at commit 6d93d9a (working tree, no .git)
0001-handoff.patch       the same change as a git patch, applies onto 2bff10e
results/                 every CSV and log produced by the runs cited in the report
README_ZIP.md            this file
```

## Read this first

`cpu/HANDOFF_REPORT.md` — section 9 is the conclusion, section 11 is the
corrected paper claim.

## What changed in this version

Thirty-five commits, each verified in a clean clone of the upstream repo:

1. `fix: features.py import, machine profiles, metric validity; falsify Path A`
2. `feat: Path B two-stage predictor, compiler-free harness, replication`
3. `audit: verify_claims.py; correct overstated Path A claim`
4. `fix: enforce BLAS pinning; add grouped Ranker; characterise the ceiling`
5. `fix: build path for the XNNPACK shim; --skip-variant; record FULL perf preflight`
6. `fix: perf preflight false positive; auto model selection; 400-label results`
7. `analysis: learning curve does not flatten; label noise sets the floor`
8. `fix: close housekeeping gaps (destructive clean, gcc-less tests, old pickles)`
9. `analysis: H/W feature refuted; keep synthetic labels`
10. `feat: top-K evaluation and conformal intervals; the acceptance goal is met`
11. `verify: independent re-derivation and baseline comparison`
12. `test the inherited active-learning claim: it is half wrong`
13. `fix: record machine profile with the model; add train.py --from-csv`
14. `feat: record and inspect model provenance`
15. `feat: wsp.py -- weight-space programming for the surrogate`
16. `feat: v3 feature set -- the first feature change that works, and why`
17. `research: the remaining WSP techniques, both measured and both failing`
18. `research: repeat-count bias vs variance, half-answering the last open question`
19. `fix: remove a flaky audit claim`
20. `feat: shortlist.py -- rank unseen workloads, with an extrapolation guard`
21. `research: weight-space transfer across machines -- it does not work`
22. `research: an operator class the model has never seen`
23. `research: two repairs for the unseen-class failure, both fail`
24. `feat: train.py --repeat, so the relabel experiment is runnable`
25. `fix: train.py scoping bug; --feature-set; pthreadpool requirement`
26. `fix: build script finds pthreadpool.h outside the XNNPACK include dir`
27. `fix: rewrite build_xnnpack_shim.sh -- link the library file, find both headers`
28. `fix: name the cause when the built shim cannot be loaded`
29. `feat: a new backend costs five labels, not a relabelling run`
30. `research: the calibration recipe generalises, and where it does not`
31. `research: the framework applied to quantum hardware kernels`
32. `research: the onboarding recipe and guard transfer to quantum hardware`
33. `research: qubit and coupler selection -- published calibration is a poor guide`
34. `research: GPU kernels -- problem cost transfers, solution ranking does not`
35. `fix: remove the fabricated-counter CSV that survived the tree restore`

Patches are cumulative and ordered: `0001-handoff.patch`, then
`0002-calibration-generalises.patch`, then `0003-quantum-hardware.patch`, then
`0004-quantum-onboarding.patch`, then `0005-qubit-selection.patch`, then
`0006-gpu-kernels.patch`, then `0007-remove-synthetic-data.patch`. Apply them in
that order.

## Trust the numbers

```bash
cd cpu && python3 verify_claims.py     # 84/84 claims verified
cd cpu && python3 exp_interactions.py  # v2 vs v3 feature sets
cd cpu && python3 active_learn_eval.py # active sampling vs random
cd cpu && python3 topk_eval.py         # top-K regret (the actual use case)
cd cpu && python3 conformal.py         # interval coverage
cd cpu && python3 label_noise.py       # label reproducibility (the error floor)
cd cpu && python3 -m pytest -q tests/test_env_pinning.py \
             tests/test_features_contract.py tests/test_model_grouping.py
# full suite: 25 passed, 17 skipped (the skipped ones need gcc)
```

Every figure in `HANDOFF_REPORT.md` is re-derived from the repo and asserted
against a tolerance; the script exits non-zero on any drift. It also runs a
paired test of the central claim on identical splits. The audit caught one real
error in an earlier draft (a CV table computed with the wrong feature set),
which is why it exists.

## If a flag is missing, the checkout is stale

`train.py: error: unrecognized arguments: --feature-set` means the patch series
was applied up to an earlier commit. Check:

```bash
python3 train.py --help | grep feature-set     # should print it
```

Then re-apply the full `0001-handoff.patch`.

## Building the XNNPACK shim

Three things must line up, and the script now resolves all three:

```bash
XNNPACK_INCLUDE=~/projects/XNNPACK/include ./build_xnnpack_shim.sh
```

- **`xnnpack.h`** must match the library's ABI. PyTorch's bundled copy under
  site-packages is excluded — it is a different version.
- **`pthreadpool.h`** is a *separate project*, so it is not beside `xnnpack.h`.
  A from-source XNNPACK tree keeps it at
  `build/local/pthreadpool-source/include`, which the script finds.
- **`libXNNPACK.so`** is linked **by file**, not `-lXNNPACK`. A runtime install
  often has `libXNNPACK.so.0` without the unversioned `.so` symlink that `-l`
  needs, which fails as `cannot find -lXNNPACK` even though it is installed.

Override any of them:

```bash
XNNPACK_INCLUDE=... XNNPACK_PTHREADPOOL_INCLUDE=... XNNPACK_LIB=... \
  ./build_xnnpack_shim.sh
```

**Then export the library path before running anything that benchmarks.**
The shim links `libXNNPACK.so` by absolute path at build time, but the runtime
linker still searches `LD_LIBRARY_PATH` — so a build that verifies fine can
still fail on the first XNNPACK candidate:

```bash
export LD_LIBRARY_PATH=<dir with libXNNPACK.so>:$LD_LIBRARY_PATH
```

## Fixed: train.py crashed on the benchmarking path

`train.py --from-csv` imported `Ranker` inside its branch, which binds the name
for the whole function — so the *benchmarking* path raised `UnboundLocalError`.
That path needs gcc, so it was never exercised here while `--from-csv` worked and
the suite stayed green. Found by the first real run on the target box.

Also: both feature sets are first-class (`--feature-set {v2,v3}`), and the build
script now requires `pthreadpool.h` next to `xnnpack.h`, because the real header
includes it.

## GPU kernels: what transfers and what does not

KernelBench-v3 (Apache-2.0): 2071 evaluations, 15 models × 60 problems ×
{RTX 3090, H100, B200}, each with a PyTorch baseline and a generated kernel.

**Problem cost transfers almost perfectly** — Spearman of the baseline per
problem is +0.98 to +0.99 between every GPU pair, differing only by a constant
scale (0.31×–0.74×).

**Solution ranking does not.** For the same kernel measured on two GPUs, the
per-problem Spearman is +0.20 to +0.43, and the fastest kernel on one GPU is the
fastest on another only **26–46%** of the time. Normalising by the baseline
(speedup) does not help.

That is the CPU cross-machine result on a third domain: a machine's effect on
*what work is expensive* is a scale factor and transfers; its effect on *which
implementation wins* must be measured per machine.

## Which qubits to use: published calibration is a poor guide

A different selection problem — not which kernel implementation, but which
physical device element. Kingston-156Q carries per-qubit (156) and per-coupler
(176) observables for the same circuits.

| predictor | qubits: hit / regret | couplers: hit / regret |
|---|---|---|
| live probe witness | **60% / 5%** | **60% / 6%** |
| published calibration | 0% / 33% (T1) | 0% / 47% (CZ error) |
| random | 0% / 75% | 0% / 51% |

IBM's published per-coupler CZ error correlates **0.226** with the error actually
measured on that coupler; a live probe correlates **0.696**. Picking the five best
qubits by published T1 finds none of the true best five.

And a model does **not** beat the single feature (ρ 0.652 vs 0.702; top-5 hit 40%
vs 60%) — the other features add variance without signal.

## The same framework on quantum hardware

Tested on real data rather than by analogy — Kingston-156Q (CC-BY-4.0), 216
circuits on IBM Heron r2 across four batches:

| split | n | p50 | spearman |
|---|---|---|---|
| test_temporal | 48 | 2.7% | 0.986 |
| test_ood_physics | 24 | 88.1% | 0.730 |

Ranking carries over (0.986 against 0.603 for CZ count alone; top-10 hit rate
80% at 1.6% regret). Intervals carry over (93.8% at nominal 90%). The OOD
failure has the same shape as a new operator class on CPU.

**One CPU floor is absent**: 27 configs measured in more than one batch agree to
a median sd of 0.0065, because 1024-shot averaging removes noise that
minimum-of-seven timing cannot. These floors belong to the measurement protocol,
not the modelling problem.

**The onboarding recipe transfers.** The held-out physics regime goes 88.1% →
37.9% p50 with five labels, 25.7% with fifteen. It stops short of in-distribution
accuracy because the residual is *ranking* error (Spearman stays 0.73) — the same
separation as CPU, where the shift repairs level and nothing repairs ranking.
And the guard flags the regime before anything is run: 0% of in-distribution
splits, 100% of the held-out one.

## A new backend costs five labels

The shim finally built and 61 XNNPACK candidates were measured — the first label
set containing them. Holding XNNPACK out entirely:

| labels for it | p50 | p90 | spearman |
|---|---|---|---|
| 0 | **731.8%** | 877.9% | **0.971** |
| 5 | 13.4% | 28.8% | 0.970 |
| 10 | 12.5% | 27.6% | 0.970 |

**Ranking is already right with zero labels; only the level is wrong.** One
multiplicative shift from five labels recovers in-distribution accuracy, no
retraining. `calibrate.py` does it.

| what differs | ranking | shift helps? |
|---|---|---|
| new backend, same machine | intact (0.97) | **yes** — 732% → 13% |
| new machine | broken (0.81) | no |
| new operator class | feature block absent | **partly** — matmul 18327% → 102% |

Applied to every class held out in turn, the recipe helps **five of eight**.
The two it hurts define its limits: `winograd` mixes two implementations in one
class (real F(2,3) at 62.8 µs, direct fallbacks at 411.6 µs — a 6.6× split) so no
single scale fits, and `conv3d` was already well predicted so the shift
overcorrects.

## A new operator needs labels

Two attempted repairs for that failure — clamping predictions to the training
range, and flooring them at the roofline — both move nothing:

| held-out class | raw | clamped | floored |
|---|---|---|---|
| conv/d2/im2col | 472.3% | 472.3% | 472.3% |
| matmul | 16965.6% | 16965.6% | 16965.6% |

The clamp never binds (the failure is *under*-prediction inside the range) and
the roofline floor sits 25× too low to catch it. It is a missing-information
problem, not a bounded-output problem — no constraint recovers what the absent
feature block would have told the model.


Holding out an entire operator class — not just candidates — is the test that
decides whether onboarding a new operator needs a labelling run:

| held-out class | Huber p50 | OOD flag |
|---|---|---|
| conv/d1/fft | 13.8% | 100% |
| conv/d2/direct | 53.3% | 100% |
| conv/d2/im2col | **472.3%** | 100% |
| matmul | **16965.6%** | 100% |
| **median** | **45.6%** (in-distribution: 11%) | 7/7 |

The mechanism is class-specific feature blocks: `matmul_M/N/K` are constant for
every non-matmul candidate, so with matmul held out those weights are
unconstrained. Neither linear nor tree models generalise — they fail differently
(trees saturate, linear extrapolates).

The guard fires for **7 of 7**, so the failure is detected rather than silent.
There is no zero-label path for a new operator.

## Weight-space transfer across machines

Task arithmetic asks whether a model is a base plus a task vector that composes.
Two label sets over the same feature space make it testable — and the answer is
no:

| | |
|---|---|
| cosine similarity of weights | +0.585 |
| ‖w_x86 − w_ARM64‖ | 3.98, against model norms of 3.82 and 4.73 |
| ARM64 weights on x86 labels | p50 94.4%, spearman 0.805 |
| + one intercept shift | p50 49.3%, **ranking unchanged** at 0.805 |
| x86 in-domain | p50 4.6%, spearman 0.994 |

A single scalar fixes the level and does nothing for ranking. Pooling both
machines is worse than either (p90 31%→80% on ARM64, 27%→60% on x86). **Each
setup needs its own labelling run** — there is no transfer shortcut.

## Ranking a workload you have never benchmarked

```bash
cd cpu && python3 shortlist.py --model data/model.pkl \
                               --reference data/bench_arm64_400.csv --topk 10
```

Ranks a pool, attaches 90% conformal intervals, and flags candidates outside the
reference distribution. Measured discrimination:

| candidates | flagged |
|---|---|
| held out from the reference | 8.0% |
| interpolated between known shapes | **0.0%** |
| extrapolated beyond them | **100.0%** |

Interpolation is allowed, extrapolation is caught. The interval does *not* widen
for OOD candidates — the flag is the warning, and the tool prints one when
flagged candidates reach the top-K.

## The repeat-count question, half answered

Raising the repeat count from 7 to 21 tightens run-to-run spread only slightly
and shifts labels **down 1.5%** — at N=101 the shift is 8%. min-of-N is
monotone, so more repeats can only lower the number.

Two consequences: `repeat=21` is unlikely to close a 20% gap (the x86 harness
gives ~7% spread at the same N, so machine state dominates, not repeat count),
and if you change N, relabel the whole pool — never half of it.

## The other WSP techniques don't apply

Two further techniques from the literature were implemented and measured
(`wsp_research.py`), and both fail:

- **Direction removal** — projecting a behaviour's direction out of the weights
  flips the bias sign instead of shrinking it, and takes p50 from 8.5% to 70.6%.
  It removes all sensitivity along that direction, which only works if the model
  has spare capacity to re-represent the behaviour. 68 parameters for 400 labels
  is not spare capacity.
- **Shortcut circuit** — a gated residual corrector makes p90 worse at every
  setting (+0.4 to +4.5 pp). The gate's AUC explains it: at 0.63–0.78, which
  candidates will fail is only weakly predictable from shape features.

WSP's repair techniques presuppose redundancy. Reading weights works at any
scale because it is inspection; fixing and writing need capacity.

## The one feature change that works

Every earlier feature attempt added physics nobody had measured and failed.
Reading the weights located a *representational* defect instead, and fixing it
worked:

| feature set | `w[bytes_rw_log]` | p50 | p90 | p95 |
|---|---|---|---|---|
| v2 (54) | **−29.62** unphysical | 11.4% | 36.6% | 55.4% |
| v3 (68) | **+0.24** physical | 10.9% | 35.5% | 53.1% |

`Ranker(feature_set='v3')` — opt-in, because the default stays `v2` so every
number in the report remains reproducible. v3 is equal or better; prefer it for
new work.

## Weight-space programming

```bash
cd cpu && python3 wsp.py read                  # dump weights, flag defects
cd cpu && python3 wsp.py fix --method merge-pair
cd cpu && python3 wsp.py program --prior roofline
cd cpu && python3 wsp.py ablate --feature kernel_log
```

Reads the surrogate's weights as a program: what each feature does, which signs
are physically impossible, which pairs cancel. Two findings worth knowing:

- `bytes_rw_log` carries weight **−29.6** while `bytes_per_call_log` carries
  **+30.7** — they cancel, and individually neither means anything. Removing
  either destroys the model (p50 9.3% → 417%), so this is not a bug to fix but
  a feature-set limitation.
- `kernel_log` weighs only −1.86, yet ablating it takes p90 from 33% to 132%.
  Magnitude is a poor guide to importance.

## If you have a trained model

Loading a model trained on the target box exposed a reproducibility bug: the
pickle did not record which machine profile the features were built under, so
the same `.pkl` answered differently depending on load order (in-sample p50 8.7%
vs 12.3%). Fixed — `Ranker` now stores and restores its profile.

Check any model's provenance first:

```bash
python3 model_info.py data/model.pkl --data data/bench.csv
```

It prints which CSV, how many labels, which machine profile, which model, and
whether the CSV you point it at looks like the training data. A model that
cannot answer that is not auditable.

Retrain with the correct profile and model selection:

```bash
python3 train.py --from-csv data/bench.csv --out data/model.pkl \
                 --machine-profile neoverse_v2 --model auto
```

At 400 labels `auto` selects GBM, which beats Huber on every cross-validated
metric (p90 33.5% vs 37.5%, p95 46.7% vs 58.0%).

## One inherited finding is wrong

The handoff's second headline negative finding — *"active sampling ties or loses
to random below ~10³ configs"* — had never been tested. Tested now
(`active_learn_eval.py`, 400 labels, equal budget):

- **Ranking: claim holds.** Top-20 hit rate flat within 1.3 pp.
- **Accuracy: claim fails.** Uncertainty sampling reaches p90 43.8% vs random's
  55.2% at the same label count — 21% relative, consistent from 60 labels up.
- **The ~10³ crossover is unsupported** at a pool of 320.
- EI, Thompson and eps-greedy behave differently; the claim lumped them together.

Correct this before publication.

## The headline changed

The surrogate was judged by maximum point error and kept failing. Judged by what
it is for, it passes:

| criterion | bar | measured |
|---|---|---|
| top-20 regret (320 labels) | < 15% | **5.8%** (best trivial baseline: 23.0%) |
| top-10 hit rate | > 75% | **85.5%** |
| 90% interval coverage | 85–95% | **89.8%** |
| fraction within ±40% | > 85% | **92.2%** |
| spearman | > 0.95 | **0.972** |

The original acceptance criterion was *"predicted 100 µs, actual between 60 and
140 µs"* — an interval claim, met for 92.2% of candidates. It was never a
point-prediction requirement.

## Headline

1. **`features.py` could not be imported.** `_cache_features` was defined below
   the module-level `FEATURE_NAMES = list(extract(_PROBE).keys())`, so every
   entry point in the repo died on `NameError`. Fixed.
2. **Path A is falsified.** 7 cache/SIMD features, 5 of them constant over the
   pool; adding them degrades every model at every machine profile. The expected
   88.5% → 50–65% improvement goes the other way (104% → 290%).
3. **The 40% `MRE_slow` bar is not measurable.** It is a maximum, so it scales
   with holdout size: 63% at n=20, 156% at n=100, same model. Replaced with
   quantile and coverage criteria.
4. **The residual is generalisation, not missing physics.** GBM fits the
   training labels to 20.7% max in-sample; the learning curve flattens at ~140
   labels.
5. **Path B is NOT viable on the target box as configured.** The preflight said
   `FULL`, but that only proved an event could be *opened*: the real run wrote
   400 labels with every counter at zero. The preflight now requires the counter
   to actually increment and reports `opens_but_zero` otherwise.
   `counter_predictor.py` has an oracle mode that settles it before anyone
   builds the rest: if TRUE counters do not beat the direct model, no counter
   predictor can help.
6. **The null result replicates.** 441 candidates re-labelled on an x86 box with
   a compiler-free harness give the same answer (Huber 147.0 / 145.4 / 144.8
   across S45 / S52 / S54), and the same answer again inside the im2col class
   the mechanism was designed for.
7. **The BLAS guard was not enforced.** 10 of 33 modules imported numpy before
   `_env`, including `stratified_train.py` — the script behind the original
   handoff's numbers — and `prod_model.py`, where the guard sat one line too
   late to do anything. `sitecustomize.py` only fires when the cwd is the repo
   root, and fails silently otherwise. Now enforced by a test.
8. **Much of the spread is implementation quality.** `conv2d direct` runs up to
   24x slower than `im2col` on identical work. Fitting one model per group
   (`Ranker(group='op_dims')`) cuts p90 by 25% relative at 441 labels, and does
   nothing at 200.
9. **The best model depends on the label count.** Huber wins p90 at 200 labels
   (31.0% vs 58.0%); GBM wins at 400 (p90 33.5% vs 37.5%, p50 9.6% vs 11.0%).
   `Ranker(model='auto')` cross-validates and picks — that is now the default.
10. **The learning curve does not flatten — my earlier "~140 labels" was a
    Huber plateau.** With 400 labels, GBM reaches p90 31.5% at 320 training
    points and extrapolates to ~29% on the full pool, against an asymptote of
    ~20%. That asymptote is the same size as label noise: 10% of candidates move
    more than 20% between two runs of identical code. **Label variance, not
    label count, is the next lever.**
11. **The effect is at the noise floor, and the sign is protocol-dependent.**
   Paired on identical splits the cache features are worse in 82% of 60 splits
   (median +14.5 pp, p<1e-4); under pooled 5-fold CV they are marginally better
   (Huber p90 37.2% -> 32.6%). Both are reported. What the data supports is a
   few-point change against a predicted 30-40% gain — a null result, not a
   demonstrated regression.

## Apply the patch

```bash
cd ~/projects/cpu
git am 0001-handoff.patch        # or: git apply 0001-handoff.patch
```

Then:

```bash
python3 -m pytest -q tests/test_features_contract.py    # expect 7 passed
python3 acceptance_test.py --seeds 5                    # runs with no compiler
python3 perf_counters.py                                # FULL on the ARM64 box
./build_xnnpack_shim.sh                                 # if train.py hits xnnpack
python3 train.py --n-bench 400 --counters --data data/bench.csv
python3 counter_predictor.py --oracle --data data/bench.csv
# but check perf_counters.py first: if it says opens_but_zero, --counters
# cannot produce usable data on this machine no matter what
```

## Reproduce the numbers

```bash
cd cpu
python3 exp_path_a2.py                  # Path A A/B, 3 feature sets x 3 profiles
python3 diagnose_ceiling.py             # in-sample vs 5-fold CV
python3 acceptance_test.py --seeds 5    # 5-seed validation

# replication on a second machine, no compiler needed
python3 bench_numpy.py data/bench_numpy.csv
python3 exp_path_a2.py --data data/bench_numpy.csv --tag numpy_x86 --profiles x86_avx2
```

All of the above run offline, with no compiler, against the 200 ARM64 labels in
`data/bench.csv`. Only `acceptance_test.py --live` needs `gcc` and the XNNPACK
shim, and was therefore not run here.

## Caveats

- 200 labels, not the 400 the earlier runs used. Absolute numbers are not
  directly comparable to the previous handoff's, and are if anything pessimistic.
- `data/bench.csv` is stale by 16 feature columns. Only `key` and `latency_s` are
  used; all features are recomputed from the candidate spec.
- Machine profile values are datasheet approximations. The Path A conclusion
  holds at all six profiles regardless.
- Nothing that benchmarks live was executed: this box is x86_64 with no compiler,
  so `ckernels.lib()` cannot build `conv.so`. The 441-label x86 set came from
  `bench_numpy.py` instead, which is a different implementation of the same ops,
  not the project's C kernels.
- `bench_numpy.py`'s winograd is pure NumPy and therefore slower than direct,
  which is unrealistic; drop it with `--drop-variant winograd` when comparing.
- There is no fabricated-counter CSV in the repo any more; the Path B test
  builds one in a temp directory. Any counters you see in `tests/` are invented
  and prove plumbing only.
