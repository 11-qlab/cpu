# bench_median_full.csv

Derived from `repeated_labels_full_513.csv` (513 candidates x 5 sessions,
median-of-repeats policy), supplied 2026-12-17.

- 36 synthetic candidates dropped (fallback implementations, 12x slower than
  live, arriving in 18 near-identical pairs -- see HANDOFF_REPORT 13.17)
- the remaining 477 live candidates, label = median across the 5 sessions
- features computed from the regenerated pool (all 477 keys match)
- full pool coverage: 428 conv, 27 matmul, 16 pool, 6 reduce

Do not merge with the min-of-7 label sets (bench.csv, bench_arm64_400.csv,
bench_arm64_xnn.csv): the repeat policy differs and the warning in
benchmark_environment_full_513.json applies.
