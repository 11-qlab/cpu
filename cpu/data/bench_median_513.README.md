# bench_median_513.csv

All 513 candidates, labels = median across the 5 sessions of
`repeated_labels_full_513.csv` (the operator's own run, aarch64 Android,
8 CPUs, loadavg 14.2-14.6, repeat_policy = median).

Unlike `bench_median_full.csv` (477 rows) this keeps the 36 **synthetic**
candidates — entries where the requested variant was unavailable and a slow
fallback ran instead (11.8x slower at the median).

Keeping them is legitimate if the target is *what this candidate will actually
take when run*, because a fallback candidate really does take the fallback time.
It is wrong if the target is *the requested variant's latency*, because those
36 numbers describe a different implementation.

Out-of-fold over all 513 with the Gaussian process, gate 0.20: 504 predicted at a
24.2% worst case, 9 to measure (6 reduce, 2 pool, 1 matmul; all live).
