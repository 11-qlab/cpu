"""Auto-imported by Python at startup if this dir is in sys.path.
Pins BLAS threads before any user code runs — belt-and-suspenders for
scripts that don't explicitly `import _env`."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
