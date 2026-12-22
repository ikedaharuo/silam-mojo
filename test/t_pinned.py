import ctypes as ct, time, numpy as np
t0 = time.time()
from check_cb5 import lib, fp
t1 = time.time()
lib.cb5_run_pinned.argtypes = [ct.c_void_p, ct.c_int64, ct.c_float]
lib.cb5_host_ptr.restype = ct.c_void_p
lib.cb5_host_ptr.argtypes = [ct.c_void_p, ct.c_int32]
n = 117600
t2 = time.time(); st = lib.cb5_create(n); t3 = time.time()
atol = np.full(64, 6.0e5, np.float32); rtol = np.full(64, 0.01, np.float32)
lib.cb5_set_params(st, atol.ctypes.data_as(fp), rtol.ctypes.data_as(fp), 1e-3, 0, 0, 0, 0)
# fill pinned arrays with something sane: small concentrations, T=290, cair 2.5e19
def arr(which, k, dt=np.float32):
    p = lib.cb5_host_ptr(st, which)
    return np.ctypeslib.as_array(ct.cast(p, ct.POINTER(ct.c_float if dt == np.float32 else ct.c_int32)), shape=(k, n))
conc = arr(0, 64); conc[:] = 1e9
fix = arr(1, 5); fix[:] = [[4e17], [1e13], [5e18], [4.5e13], [2.5e19]]
met = arr(2, 5); met[:] = [[290.0], [2.5e19], [1e5], [4e17], [0.5]]
ph = arr(3, 24); ph[:] = 1e-4
hs = arr(4, 1); hs[:] = 0
vol = arr(5, 1); vol[:] = 1e9
for i in range(4):
    t4 = time.time(); r = lib.cb5_run_pinned(st, n, 900.0); t5 = time.time()
    print(f'run {i}: {1e3*(t5-t4):.1f} ms rc={r}')
print(f'import/libload {t1-t0:.2f} s, create {t3-t2:.2f} s')
