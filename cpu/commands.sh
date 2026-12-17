# Measurement reproducibility
python measurement_audit.py \
  --a data/bench.csv \
  --b data/bench_arm64_400.csv

# Exact acceptance feasibility
python acceptance_floor.py \
  --a data/bench.csv \
  --b data/bench_arm64_400.csv

# Measurement variability
python measurement_noise.py \
  data/bench.csv data/bench_arm64_400.csv

# Actual kernel stability experiment
python kernel_stability.py \
  --sessions 5 --limit 20 --repeat 21

# Actual repeated benchmark experiment
python benchmark_protocol.py \
  --sessions 5 --limit 20 --repeat 7 \
  --repeat-policy min

# Ranker evaluation without prediction-file dependency
python ranking_regret.py \
  data/bench_arm64_400.csv \
  --fit-cv --seeds 10 --ks 1,5,10,20