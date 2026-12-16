"""Force single-threaded BLAS at process start.

Must be imported BEFORE numpy/scipy. Use `import _env` as the first
non-stdlib import of any entry point (diagnose.py, active_loop.py,
train.py, demo.py, regret_sweep.py).

Rationale: every candidate in this pool is 1-5 MFLOP. Multi-threaded
OpenBLAS spawns a thread pool with ~5 ms sync overhead, inflating
small matmul/im2col labels by 30-100x. Pinned single-thread makes
matmul(128,128) ~60 us instead of ~8 ms.
"""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
