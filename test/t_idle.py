import ctypes as ct, time, os, numpy as np
from check_cb5 import lib, P, read_dump, pdidx, names, fp
lib.cb5_run_pinned.argtypes = [ct.c_void_p, ct.c_int64, ct.c_float]
lib.cb5_host_ptr.restype = ct.c_void_p
lib.cb5_host_ptr.argtypes = [ct.c_void_p, ct.c_int32]
h, d = read_dump(os.environ['DUMP'])
n = len(d['temp'])
st = lib.cb5_create(n)
lib.cb5_set_params(st, P(np.ascontiguousarray(h['atol'])), P(np.ascontiguousarray(h['rtol'])), h['hmin'], h['asoa'], h['bsoa'], h['ivoc'], h['ifmt'])
def arr(which, k):
    return np.ctypeslib.as_array(ct.cast(lib.cb5_host_ptr(st, which), ct.POINTER(ct.c_float)), shape=(k, n))
def fill():
    arr(0, 64)[:] = d['v_in'].T; arr(1, 5)[:] = d['fix'].T
    arr(2, 5)[:] = np.stack([d['temp'], d['cair'], d['press'], d['ch2o'], d['soa_b']])
    arr(3, 24)[:] = np.stack([d['photo'][:, pdidx[nm] - 1] for nm in names])
    arr(4, 1)[:] = d['h_in']; arr(5, 1)[:] = 1.0
for pause in (0, 0, 0, 3, 3, 0, 0, 3):
    fill(); time.sleep(pause)
    lib.cb5_run_pinned(st, n, 900.0)
