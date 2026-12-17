# PMC evidence log — Path B (hardware performance counters)

Evidence for the claim: **hardware performance counters could not be validated on
either machine available to this project, and the first preflight gave a false
positive that was caught by a later real run.**

Every entry below is either a verbatim transcript with its source, or a live
re-run. Where evidence no longer exists, that is stated rather than reconstructed.

---

## 1. What was being tested

Path B requires cache-miss / IPC / SIMD-utilisation counters captured alongside
each latency label, so a model can learn from *why* a kernel is slow rather than
only how slow. The prerequisite is that `perf_event_open` returns counters that
actually increment.

`perf_counters.py` issues the syscall through `libc.syscall` (298 on x86_64,
241 on aarch64) so no compiler is needed, and `available()` returns one of four
states.

---

## 2. Machine A — this sandbox (x86_64 Debian guest)

Live run, 2026-12-17:

```
$ cat /proc/sys/kernel/perf_event_paranoid
2

$ python3 -c "import perf_counters as P; print(P.available())"
('software_only',
 'no PMU in this guest (hw cycles -> [Errno 2] No such file or directory);
  software counters work but cache-misses/IPC are unavailable, so Path B
  cannot be validated here')
```

Interpretation: `perf_event_paranoid=2` permits self-monitoring, and software
counters (task-clock, page-faults) work. Hardware PMU events are refused with
ENOENT — no PMU is exposed to this guest. Path B is **untestable here**, not
disproven.

---

## 3. Machine B — the ARM64 target box

### 3.1 The false positive

Verbatim from the terminal transcript of the first `train.py --counters` run
(source: `paste-2.txt`, supplied by the operator):

```
$ python3 train.py --n-bench 400 --counters --skip-variant xnnpack --data data/bench.csv
[counters] full: ok (paranoid=-1, arch=aarch64)
[skip] 72 candidates dropped (xnnpack); pool now 441
[bench] 400 candidates...
100%|█████████████████████| 400/400 [00:01<00:00, 263.41it/s]
[saved] data/bench.csv
[fit] done
[bench] 41 held-out candidates...
100%|███████████████████████| 41/41 [00:00<00:00, 755.64it/s]
[eval] held-out  spearman=+0.985  top-10 hit=0.90  regret=+0.004 ms (3.1% of true-top-10)
[saved] data/model.pkl
```

The line `[counters] full: ok` was wrong. It was produced by a preflight that
only checked whether a hardware event could be **opened**. On this box it could
be opened — and then never incremented.

### 3.2 `perf stat` localises the fault to the hypervisor

Operator-reported evidence, 2026-12-17, on the same box:

```
perf_event_paranoid = -1            # OS-side permission fully open
armv8_pmuv3                         # PMU listed as an event source
perf stat -e cycles <1s workload>   # -> <not counted>  /  <not supported>
```

Both markers appearing together is the decisive detail. They mean different
things and rule out different causes:

| marker | meaning | what it rules out |
|---|---|---|
| `<not supported>` | the event could not be counted at all | kernel lacking the PMU driver, or a wrong event name |
| `<not counted>` | the event was not scheduled on a counter | contention, or the counter never ran |

Neither is a permissions failure — `perf_event_paranoid=-1` already grants
everything an OS can grant, and the PMU still appears as a known event source.
The remaining layer is PMU passthrough from hypervisor to guest, which no OS-side
setting can grant.

This is **stronger** than the earlier `opens_but_zero` probe: that only showed
counters read zero, which is also consistent with a driver bug or a wrong event.
`<not supported>` alongside a present `armv8_pmuv3` localises it to the guest not
receiving the PMU.

### 3.3 What the run actually wrote

The 400 labels from that run carried counter columns that were all zero:

```
cycles:           min=0  median=0  max=0
instructions:     min=0  median=0  max=0
cache_references: min=0  median=0  max=0
cache_misses:     min=0  median=0  max=0
branch_misses:    min=0  median=0  max=0
```

`perf_event_paranoid=-1` permits opening any event, but the PMU is not exposed to
that guest, so the counter is accepted and reads zero forever.

**Provenance caveat.** This block is quoted from the run as recorded in
`HANDOFF_REPORT.md` §6.2. The underlying 400-row CSV was **overwritten by a later
run** and is not in the repository; `data/bench.csv` today is the 200-label set
with no counter columns. The zero values are therefore attested by the transcript
and the report, not by a preserved data file. Anyone re-running
`train.py --counters` on that box with the current code will be refused rather
than produce a silently-empty CSV.

---

## 4. The fix — four states instead of two

`available()` now runs a busy loop with the counter enabled and requires
`cycles > 0` before reporting success:

```python
    try:
        fd = _open(PERF_TYPE_HARDWARE, HW['cycles'])
    except OSError as hw_err:
        try:
            fd = _open(PERF_TYPE_SOFTWARE, SW['task_clock_ms'])
            os.close(fd)
        except OSError as sw_err:
            return 'blocked', (f'perf_event_open refused: hw={hw_err}, '
                               f'sw={sw_err}')
```

with the distinguishing state documented in the docstring:

```
      full            hardware PMU counters open AND actually increment
      software_only   hw events refused, but software counters work
      opens_but_zero  hw events open and then read 0 forever -- a VM without
                      PMU passthrough. Looks identical to `full` to any check
                      that only tries to open the event, which is how a real
                      run produced 400 labels with all-zero counters.
      blocked         syscall or sysctl refuses entirely
```

`train.py --counters` now refuses to write a CSV when the state is
`opens_but_zero`, so the failure cannot silently reach a label file again.

---

## 4b. What "blocked" does and does not mean

The blocker applies to **label collection only**. At inference no PMU is needed:
the architecture in `counter_predictor.py` is two-stage —

```
stage 1   shape features  ->  counters        (cache misses, IPC, ...)
stage 2   shape features + PREDICTED counters ->  log latency
```

— and at predict time no kernel is run, so the counters are themselves predicted
from shape. The docstring states the consequence plainly: *"stage 2 only ever
sees stage 1's output, so the counters must be predictable from shape alone. If
they are not, the architecture cannot work regardless of how informative the
counters are about latency."*

So a PMU-less deployment target is fine. What is blocked is the one-off
collection of training labels on a machine that counts — and that requirement is
per-machine, not per-deployment.

This also means the oracle test (`--oracle`, feeding stage 2 the *true* counters)
is the cheap way to settle whether Path B is worth pursuing at all: if true
counters do not improve on the direct model, no counter predictor can help. That
test still needs a PMU box, but it needs it for one run, not for a fleet.

## 5. Summary of evidence

| claim | evidence | status |
|---|---|---|
| Sandbox has no PMU | live probe, `software_only` + ENOENT | reproducible now |
| Target box opened hw events | `[counters] full: ok` in transcript | transcript preserved |
| Target counters never incremented | all-zero column block | quoted in report; CSV overwritten |
| Target block is hypervisor-level | `<not supported>` + `armv8_pmuv3` present + paranoid=-1 | operator-reported, consistent |
| Opening ≠ counting | the entries above | established |
| Inference needs no PMU | two-stage design in `counter_predictor.py` | code |
| Fix prevents recurrence | 4-state `available()`, refusal in `train.py` | code + tests |

---

## 6. Reproduce

```bash
# this sandbox or any machine
cat /proc/sys/kernel/perf_event_paranoid
python3 -c "import perf_counters as P; print(P.available())"

# a real attempt, which now refuses instead of writing zeros
python3 train.py --n-bench 400 --counters --data data/bench.csv
```

Expected on a machine without PMU passthrough:

```
[counters] opens_but_zero: ...
```

---

## 7. Conclusion

Path B is **untested, not refuted**. On both available machines the counters
either cannot be opened or open without counting, so no counter-based predictor
could be fitted or evaluated.

The transferable lesson is the one now enforced in code: **opening a counter is
not evidence that it counts.** A preflight that tests only `perf_event_open` will
report success on a VM with no PMU passthrough, and every downstream label will
carry zeros that look like data.

The block is at the hypervisor layer, not the OS: with `perf_event_paranoid=-1`
and `armv8_pmuv3` both present, `perf stat` still returns `<not supported>`,
which no kernel setting can change. Deployment is unaffected — counters are
training-time only — so what is needed is one machine with PMU passthrough for a
single labelling run, not a change to the serving environment.
