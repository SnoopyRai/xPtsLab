"""FPL expected-points pipeline."""
import os

# One maths thread per process: backtests already run several processes side by side.
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
