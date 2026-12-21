# What a GPU kernel latency dataset needs to support a surrogate

Written after building one on 104 cells and watching it lose to a two-parameter
heuristic (33% vs 76% median error, report §13.79). Every requirement below is
there because its absence was measurable, not because it sounds thorough.

---

## 1. Rows, not models

**One row per (problem, GPU, implementation).** The published KernelBench-v3 file
has 2,071 rows but only **60 distinct problems** — the rows are 10 language models
answering the same problems. That is 10 samples of *model quality*, not 10 samples
of *kernel behaviour*.

A surrogate needs the second. Collapse the model dimension:

```
problem, gpu, implementation, shapes, ref_ms, sol_ms, correct, precision
```

Keep `model` as a provenance column, not as a dimension you learn from.

## 2. Shape variation inside every operator

The failure mode is visible in the current data:

| op_type | correct cells | distinct problems |
|---|---|---|
| fused | 282 | ~20 |
| gemm | 235 | ~10 |
| moe_grouped_gemm | 7 | 1–2 |
| unknown | 1 | 1 |

282 cells of `fused` are mostly the *same shapes* measured repeatedly. What the
model needs is the opposite: many shapes, few repeats.

**Target: ≥20 distinct shapes per operator family, spanning at least 2 orders of
magnitude in work.** At 13 operators that is ~260 problems — roughly 4× the current
set, and far more useful than 4× the rows.

## 3. Three GPU generations minimum

The current set has RTX 3090 (Ampere), H100 (Hopper), B200 (Blackwell) — good. But
every problem appears on only some of them:

| gpu | problems |
|---|---|
| RTX3090 | 43 |
| H100 | 54 |
| B200 | 58 |

**Every problem should appear on every GPU**, or you cannot separate problem effects
from machine effects. Missing cells are not a small loss: they make the machine
term unidentifiable.

Add SM120 / consumer Blackwell if you care about it — it is absent entirely.

## 4. Several implementations per cell, not just the best

Storing only the fastest kernel makes the task a regression on a moving target. Store
every implementation you measured:

```
problem, gpu, implementation, ms, correct
```

Then you can learn two things the current data cannot support:

- **ranking** — which implementation wins, the property that survives extrapolation
- **the floor** — how fast the best one gets

Ranking is the more transferable target. The CPU work in this repo found exactly that
split: ranking survived extrapolation at Spearman +0.67 while magnitudes were 47% off.

## 5. `ref_ms` is not optional

Adding the PyTorch reference time as a feature moved the GPU model from 75.8% to
58.8% median error in one step. It is the only column that encodes *both* the problem
and the GPU, so it carries information the shape features cannot.

Record it for every cell, with the same precision and the same measurement protocol as
`sol_ms`. If they are measured differently, the ratio is meaningless.

## 6. Correctness, and a precision tag

Never train on a kernel that produces the wrong answer — its timing is irrelevant.
Keep the flag and filter at fit time, not collection time, so the loss is visible.

Record precision (`fp32`, `bf16`, `fp16`, `fp8`, `int8`). Latency at different
precisions is not comparable and mixing them silently is a data bug that looks like
model error.

---

## Measurement protocol

The CPU work in this repo established the numbers behind each of these:

| requirement | why |
|---|---|
| **≥5 repeats, report the median AND the spread** | within-session spread was 3.2%; a single sample hides it |
| **Report run-to-run spread separately** | between-session spread was 42–76% on the same kernel |
| **Idle machine, or record the load average** | the CPU labels were taken at 1.8× oversubscription, which inflated every absolute value by an unknown amount |
| **Pin clocks / disable boost, or record whether you did** | frequency state is the dominant between-session variable |
| **Warm up before timing** | first-call cost is not the kernel |
| **Time the kernel, not the launch** | at microsecond scale, launch overhead is the signal |

If you can only do one: **record the load average and the spread.** Without them you
cannot tell a fast kernel from a lucky one, and neither can anyone reading your data.

---

## Splits and validation

- **Split by problem, never by row.** Rows from the same problem on the same GPU are
  near-duplicates; splitting them leaks and inflates every metric.
- **Hold out shapes, not problems, when you can.** A held-out problem with the same
  shape as a training problem tests nothing. The CPU work hit this: the holdout shared
  78 of 81 shape signatures with training.
- **Always report a baseline.** `ref_ms / median speedup(op)` scored 33% median error
  on the current data. A model that cannot beat that has not earned its complexity,
  and the comparison is the only thing that shows it.

---

## Minimum viable collection

If you want the smallest thing that could work, rather than a full sweep:

| | |
|---|---|
| operators | 3–4, not 13 |
| shapes per operator | 25–30, spanning 2 orders of magnitude |
| GPUs | 2–3 |
| implementations per cell | ≥3 |
| repeats | 5, with spread recorded |
| total cells | **~600** |

That is roughly 600 benchmark runs — a few hours of GPU time. It would be enough to
tell whether a surrogate is worth building at all, which the current 104 cells cannot.

The first 20 measurements are worth more than any further modelling: they tell you the
spread, and the spread decides everything else.
