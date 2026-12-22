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
def fill(perm):
    arr(0, 64)[:] = d['v_in'][perm].T; arr(1, 5)[:] = d['fix'][perm].T
    arr(2, 5)[:] = np.stack([d['temp'], d['cair'], d['press'], d['ch2o'], d['soa_b']])[:, perm]
    arr(3, 24)[:] = np.stack([d['photo'][perm, pdidx[nm] - 1] for nm in names])
    arr(4, 1)[:] = d['h_in'][perm]; arr(5, 1)[:] = 1.0
orders = {'dump order': np.arange(n), 'by CPU nsteps': np.argsort(d['istatus'][:, 2], kind='stable'),
          'by h_in': np.argsort(d['h_in'], kind='stable'), 'random': np.random.default_rng(0).permutation(n)}
for name, perm in (orders.items() if __name__ == "__main__" else []):
    ts = []
    for rep in range(4):
        fill(perm)
        t0 = time.time(); lib.cb5_run_pinned(st, n, 900.0); ts.append(1e3 * (time.time() - t0))
    print(f'{name:15s} call ms: ' + ' '.join(f'{t:.1f}' for t in ts))
