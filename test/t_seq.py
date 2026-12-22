# successive calls on the same cells: the 2nd+ calls are sorted by the step counts of the previous one
import ctypes as ct, time, os, numpy as np
from t_sort import lib, st, fill, n
for rep in range(5):
    fill(np.arange(n))
    t0 = time.time(); lib.cb5_run_pinned(st, n, 900.0); print(f'call {rep}: {1e3*(time.time()-t0):.1f} ms')
