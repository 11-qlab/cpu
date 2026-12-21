# What is in this zip

`cpu-handoff-2026-12-16.zip` — work on `11-qlab/cpu`, the ARM64 XNNPACK
autotuner. The surrogate is finished and validated, and the last open question
was closed by measurement on the target machine.

## Read this first

`cpu/HANDOFF_REPORT.md`

- **§1** — the result, in six questions
- **§1.2** — the four things worth knowing
- **§1.3** — the last question and how it resolved
- **§13.48** — the completed factorial: mechanism settled, model refused

## State in one table

| question | answer |
|---|---|
| How accurate is the surrogate? | median **1.46%** error, p95 **9.1%** |
| On every candidate? | **507 of 513** inside ±40%; seven of eight operator groups at 100% |
| On candidates it never saw? | **110 of 113** inside ±40% on an independent holdout |
| Can it say when it is unsure? | yes — predictive sd gates it, 3% coverage cost |
| Does it replace benchmarking? | skips 62–79%, never all |
| Does it help rank? | **no ranking advantage established** over three tests |

One boundary: the six `reduce` candidates are measured rather than predicted. A
completed four-cell factorial settled why — the channel penalty grows with
reduction size, and no form identifiable from six points fits it (§13.48).

## Layout

```
cpu/                     the repo at HEAD (working tree, no .git) -- AUTHORITATIVE
0001-handoff.patch       the first session's 29 commits, squashed as 4b397a1
0002..0066-*.patch       the 65 commits since, in order
results/                 every CSV and log produced by the runs cited in the report
cpu-autotuner-paper.pdf  the main paper (17 pages)
paper-negatives.pdf      the standalone negatives paper (8 pages)
README_ZIP.md            this file
```

## Acceptance targets

`cpu/acceptance_gate.py` evaluates the eight engineering targets proposed in an
external audit:

| target | bar | value | result |
|---|---|---|---|
| band40 accuracy | ≥ 98% | 98.83% | PASS |
| p95 relative error | ≤ 10% | 9.14% | PASS |
| Spearman | ≥ 0.98 | 0.987 | PASS |
| top-20 regret | ≤ 1% | 0.41% | PASS |
| gate coverage | ≥ 90% | 98.25% | PASS |
| max accepted error | ≤ 30% | 24.24% | PASS |
| provenance | 100% | 100% | PASS |
| numerical correctness | all pass | 121 of 513 runnable | **PARTIAL** |

Seven pass, one partial. Target 8 holds for the 121 candidates that can run
against a NumPy reference here; the other 392 need `gcc` or the ARM64 shim. Run
`python3 correctness_check.py --all` on the target box to close it.

## Applying the patch series

Verified by doing it: clone, check out `4b397a1`, `git am` the 65 patches, then
diff against the committed HEAD. All 65 apply with a clean exit and reproduce the
tree **except for one file**: `data/gpu_kernelbench_v3.csv` comes back with LF
line endings where the committed copy has CRLF.

That is a `git am` normalisation, not a content difference — 2,072 lines differing
only in `\r`. `.gitattributes` now marks `*.csv -text` so it cannot recur, but the
patch that first adds the file predates that file, so it carries normalised
content.

**Use `cpu/` as the authoritative tree.** The patches are the history; `cpu/` is
the state.

## Verification

- `python3 verify_claims.py` — **371 gated claims**, each recomputed from the
  data and compared against the number quoted in the report
- `python3 -m pytest tests` — **144 tests collected**, 127 passing, 17 skipped
- `python3 acceptance_gate.py` — the eight engineering targets
- `python3 correctness_check.py` — numerical correctness against a NumPy reference
- `python3 -m pyflakes *.py tests/*.py` — clean

Run the first two before trusting anything in the report.

## Using it

`cpu/autotune.py` is the entry point. Give it a shape; it returns the fastest
implementation and says how many benchmarks it used.

```bash
cd cpu
python3 autotune.py --op conv --dims 2 --shape 32,32 --cin 3 --cout 16 --kernel 3
```

```
4 implementation variants

variant         measured    predicted    error
xnnpack            27.4us       27.5us     +0.4% <- best
im2col             44.8us       44.7us     -0.2%
winograd          126.5us      126.5us     +0.0%
direct            332.8us      332.8us     +0.0%

Best: xnnpack at 27.4us
Benchmarks used: 4 of 4 variants
```

Other forms:

```bash
python3 autotune.py --op matmul --M 256 --N 256 --K 256
python3 autotune.py --op conv --dims 1 --shape 256 --cin 8 --cout 16 --kernel 5
python3 autotune.py --op conv --dims 2 --shape 64,64 --cin 3 --cout 32 --kernel 3 --dry-run
python3 autotune.py ... --json
```

Two things it does that matter:

**It measures what it cannot resolve.** Every prediction carries a standard
deviation. Above `--sd-gate` (default 0.20) the candidate is benchmarked whatever
its rank, so the answer is measured exactly when the model is unsure. An
in-distribution shape comes back at sd ~0.03 and is trusted; a shape outside the
fitted pool comes back at sd ~0.21 and everything is measured. The flag is the
difference between a number you can quote and one you cannot.

**It excludes the dispatch floor.** Timings within 2x of the harness's own call
overhead are not kernel times, and including them makes "best" mean "closest to
the measurement artefact".

`can_surrogate.py` answers whether a given compute is in scope, and why not when it
is not:

```bash
python3 can_surrogate.py --op conv --dims 2 --shape 32,32 --cin 3 --cout 16 --kernel 3
```

It checks four things independently -- is the variant in the pool, is the shape inside
the covered range, does the model's sd clear the gate, is the prediction monotonic in
work -- and names whichever failed. `4 of 4 variants usable` means trust the numbers;
`0 of 4` with reasons means measure.

`matmul_demo.py` applies the same surrogate to matrix multiplies and shows where it
stops working:

```bash
python3 matmul_demo.py --sizes 32,64,128,256,512
```

The pool covers M,N,K in {32,64,128}. Inside that range sd is 0.026-0.039 and the
ordering matches FLOPs; at 256 it flags itself (sd 0.534); at 512 it predicts 48 us for
a matmul that does 8x the work of the 318 us one, and the demo says so rather than
printing the number as usable.

`--dry-run` skips benchmarking and prints the ranking with sd, which is useful for
seeing whether a shape is inside the fitted distribution at all.

**The surrogate is cached.** Fitting takes ~1.4 s and the result is reused across
invocations, keyed on the label file's content hash, the feature set, the machine
profile and the mtimes of `model.py` and `features.py`. Any of those changing forces
a refit, so a stale cache cannot serve a confident prediction from data that no longer
exists. `--no-cache` bypasses it. The cache file is `data/surrogate_cache.pkl` and is
gitignored.

## THEORY.md

`cpu/THEORY.md` states five theses with predictions, evidence, mechanisms and
falsification tests:

| thesis | status |
|---|---|
| T1 Quantisation — a hit rate cannot resolve differences below 1/K | **tested, confirmed** |
| T2 Uncertainty asymmetry — sd encodes magnitude, not direction | **tested, confirmed** |
| T3 Regime diversity — an interpolator needs more than one latency regime to pay; within one it is worth ~4pp, across regimes ~19pp | **explained** |
| T4 Identifiability — n >= p + 2 to identify a p-parameter model | **tested, confirmed** |
| T5 Regret spectrum — failures land on `min(G_j)/min(G_best)`, a discrete set | **tested, confirmed** |

T1 is the one that changed a result: three tests had reported no ranking advantage
for the better model, and the metric was the reason. Swap counts show a 32-64%
reduction that the quantised hit rate could not express.

T5 is the only one that predicts before measuring: the spectrum is computable from
the pool's per-group minima, so the possible regrets can be listed without running a
trial. Every failure above 5% landed on a predicted ratio (23 of 23); every
off-spectrum failure was below 2.3%.

T3 was stated backwards when first written and withdrawn. What replaced it is
narrower and tested at 25 points: the advantage shrinks as labels accumulate.

## The two papers

`cpu-autotuner-paper.pdf` (17 pages) — the main paper, retitled **"What Makes a
Surrogate Trustable? Calibration, uncertainty asymmetry, and six failures"**. It
leads with the thesis rather than the simulator claim: a measurement can eliminate
a hypothesis without supplying a replacement. Generated from `paper.js`.

`cpu/paper-negatives.pdf` (8 pages) — the standalone negatives paper, **"Seven
Things That Do Not Improve a Surrogate"**. Negative results with mechanisms, the
invalid-metric finding, and the coarse-statistic blindness that produced a wrong
null. Generated from `paper-negatives.js`.

Both are generated from scripts, so tables and numbers regenerate when results
change.

The report (`cpu/HANDOFF_REPORT.md`) remains the authoritative record — it has
the full experiment log at §13.1-13.45 and the 222 gated claims. The paper is the
readable summary of it.

## What changed in this version

**68 patches**, 67 commits over two sessions. Each verified in a clean
clone of the upstream repo. Patch `0001` applies onto `2bff10e`; the rest apply in
order.

| patch | subject |
|---|---|
| `0001` | fix: features.py import, machine profiles, metric |
| `0002` | research: the calibration recipe generalises, and where it |
| `0003` | research: the framework applied to quantum hardware kernels |
| `0004` | research: the onboarding recipe and guard transfer to quantum |
| `0005` | research: qubit and coupler selection -- published |
| `0006` | research: GPU kernels -- problem cost transfers across GPUs, |
| `0007` | fix: remove the fabricated-counter CSV that survived the tree |
| `0008` | research: five-session label audit -- the noise floor was |
| `0009` | research: the reported metric moves 7.5pp from measurement |
| `0010` | research: the holdout, not the measurement, dominates |
| `0011` | research: band40 is the metric that can actually be measured |
| `0012` | feat: acceptance_report.py -- the report to run |
| `0013` | feat: simulate_stable.py -- pairing, CIs, and a |
| `0014` | fix: Nadeau-Bengio correction -- only the median improvement |
| `0015` | fix: candidate-level McNemar -- the band40 gain is real after |
| `0016` | docs: the operational trade -- how much benchmarking can be |
| `0017` | feat: Gaussian process surrogate -- 5.2x better median error |
| `0018` | fix: the GP ranking advantage does not survive more seeds |
| `0019` | docs: systematic surrogate comparison + consolidated negative |
| `0020` | docs: why the negatives happened -- the decision set is |
| `0021` | fix: two artefacts in the overhead analysis |
| `0022` | fix: the overhead hypothesis fails its operational tests |
| `0023` | docs: the fast end is a measurement floor, confirmed against |
| `0024` | feat: enforce the dispatch floor, and the operational trade |
| `0025` | research: the floor explains the GP band40 gap but yields no |
| `0026` | research: probabilistic selection does not beat the point |
| `0027` | fix: probabilistic selection over-read, plus the missing |
| `0028` | fix: acceptance_report.model silently returned GBM for |
| `0029` | research: p95 is the metric that shows the GP advantage |
| `0030` | feat: point_simulator.py -- a full latency simulator for 97% |
| `0031` | feat: a complete simulator -- 468 predicted, 9 measured |
| `0032` | feat: the complete simulator on all 513 candidates -- 504 |
| `0033` | feat: full simulation of every candidate -- 507 of 513 inside |
| `0034` | research: all four proposed reduce models tested; the form is |
| `0035` | research: the reduce penalty grows with size; no model |
| `0036` | research: equal validation strength flips the reduce model |
| `0037` | feat: reduce_factorial.py -- the four-timing mechanism test |
| `0038` | feat: guard the fixed-g refit against an out-of-band g |
| `0039` | research: the existing measurement setup already meets the g |
| `0040` | fix: the C=1 spread is real jitter, not 80ns timer |
| `0041` | research: independent holdout -- train on 400, predict 113 |
| `0042` | research: a per-group reliability gate is worse than the |
| `0043` | feat: the four-timing plan needs ONE timing -- three cells |
| `0044` | research: the missing timing cannot be measured locally -- |
| `0045` | docs: rewrite section 1 -- it described the state 40 patches |
| `0046` | docs: rewrite sections 9-12 -- all four described a |
| `0047` | research: the GP passes 5 of 6 revised bars; the sixth fails |
| `0048` | fix: gate the summary numbers, and correct three that had |

## Negative results

`cpu/NEGATIVE_RESULTS.md` records every negative with its evidence: Path A, Path
B, the ten surrogate families, the probabilistic selection rules, the per-group
gate, the WSP repairs, the local factorial, and the six `reduce` candidates.

## Data

| file | contents |
|---|---|
| `data/bench_median_513.csv` | all 513 candidates, median of 5 sessions, `synthetic` flag preserved |
| `data/bench_median_full.csv` | the 477 live candidates only |
| `data/repeated_labels_full_513.csv` | 2,565 rows, five back-to-back passes each |
| `data/bench_arm64_xnn.csv` | the original 400 labels (the independent-holdout training set) |
| `data/gpu_kernelbench_v3.csv` | KernelBench-v3, Apache-2.0 |
| `data/gpu_kernel_profiles.parquet` | AgentPerfBench, 148,077 NCU profiles |
| `data/quantum_*.parquet` | Kingston-156Q, CC-BY-4.0 |

Third-party data carries attribution in the per-directory READMEs.
