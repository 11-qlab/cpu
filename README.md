# cpu-op-candidates

Predict which CPU kernel op candidates (1D/2D/3D conv, pool, matmul, reduce,
across variants like direct / im2col / fft / winograd and dtypes / layouts)
are worth running exactly.

Idea (matches the "prediction replaces expensive run" table):
  - Generate a big candidate set (thousands).
  - Extract cheap analytical features per candidate (FLOPs, bytes, AI,
    cache-fit, tile waste, vector alignment, variant factor).
  - Benchmark a small subset exactly on CPU (this is the expensive step).
  - Train a surrogate (gradient boosting on log-latency) -> **ranker**.
  - Rank remaining candidates; only run the top-K exactly.
  - Active loop: predict -> run top-K -> retrain -> repeat.

Prediction is used as a *filter/ranker*, not ground truth. Final reported
numbers still come from exact CPU runs.

## Files
  schema.py               Candidate dataclass + machine profile
  features.py             Analytical features (cheap, no run)
  generate_candidates.py  Candidate grid across 1D/2D/3D
  benchmark.py            Exact CPU run -> median latency (the expensive step)
  model.py                Surrogate (GBM on log latency) + ranking metrics
  train.py                Generate + benchmark subset + fit + save model
  rank.py                 Load model, rank a candidate pool, emit top-K
  active_loop.py          Predict -> run top-K -> retrain -> repeat
  demo.py                 End-to-end quick demo
  tests/test_smoke.py     Sanity checks

## Quickstart
    pip install -r requirements.txt
    python demo.py
    python train.py --n-bench 200 --out data/model.pkl --data data/bench.csv
    python rank.py --model data/model.pkl --topk 20 --out data/ranked.csv
    python active_loop.py --rounds 4 --init 40 --per-round 30

## Notes
  - No GPU needed. Shapes are small so benchmarks finish in seconds.
  - To swap in real C/OpenMP kernels: only edit `benchmark.run()`.
  - "winograd" candidates are marked but synthetic; the surrogate can still
    rank them from the analytical `variant_factor` feature.
