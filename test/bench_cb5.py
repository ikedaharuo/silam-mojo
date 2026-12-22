import ctypes as ct, os, sys, time
import numpy as np
sys.argv += []
from check_cb5 import lib, P, read_dump, pdidx, names, fp
lib.cb5_bench.restype = ct.c_double
lib.cb5_bench.argtypes = [ct.c_void_p, ct.c_int64, ct.c_float, ct.c_int32]
h, d = read_dump(os.environ['DUMP'])
n = len(d['temp'])
st = lib.cb5_create(n)
lib.cb5_set_params(st, P(np.ascontiguousarray(h['atol'])), P(np.ascontiguousarray(h['rtol'])), h['hmin'], h['asoa'], h['bsoa'], h['ivoc'], h['ifmt'])
conc = np.ascontiguousarray(d['v_in'].T); fix = np.ascontiguousarray(d['fix'].T)
met = np.ascontiguousarray(np.stack([d['temp'], d['cair'], d['press'], d['ch2o'], d['soa_b']]))
photo = np.ascontiguousarray(np.stack([d['photo'][:, pdidx[nm] - 1] for nm in names]))
hst = d['h_in'].copy(); garb = np.zeros_like(conc); stat = np.zeros(2 * n, np.int32)
for i in range(3):
    t0 = time.time(); lib.cb5_run(st, n, 900.0, P(conc.copy()), P(fix), P(met), P(photo), P(hst.copy()), P(garb), stat.ctypes.data_as(ct.POINTER(ct.c_int32))); t1 = time.time()
print(f'full call (H2D+kernel+D2H): {1e3*(t1-t0):.1f} ms')
lib.cb5_run(st, n, 900.0, P(conc.copy()), P(fix), P(met), P(photo), P(d['h_in'].copy()), P(garb), stat.ctypes.data_as(ct.POINTER(ct.c_int32)))
print(f'kernel only: {lib.cb5_bench(st, n, 900.0, 5):.2f} ms  ({n} cells)')
