"""Run the GPU CB5 solver on a SILAM dump and compare with the Fortran results.
usage: python check_cb5.py dump.bin [dump2.bin ...]"""
import ctypes as ct, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from dump import read_dump

ROOT = Path(__file__).resolve().parents[1]
MODLIB = Path.home() / 'projects/mini-wrf/.venv/lib/python3.12/site-packages/modular/lib'
for so in ('libKGENCompilerRTShared.so', 'libAsyncRTMojoBindings.so'):
    ct.CDLL(str(MODLIB / so), mode=ct.RTLD_GLOBAL)
import os
lib = ct.CDLL(str(ROOT / 'build' / os.environ.get('CB5LIB', 'libcb5.so')))
fp = ct.POINTER(ct.c_float)
lib.cb5_create.restype = ct.c_void_p
lib.cb5_create.argtypes = [ct.c_int64]
lib.cb5_set_params.argtypes = [ct.c_void_p, fp, fp] + [ct.c_float] * 5
lib.cb5_run.argtypes = [ct.c_void_p, ct.c_int64, ct.c_float] + [fp] * 6 + [ct.POINTER(ct.c_int32)]
lib.cb5_run_dbg.argtypes = lib.cb5_run.argtypes + [fp, ct.c_int32]

# default photolysis indices (photolysis.silam.mod.f90, used by the text LUT)
src = (Path.home() / 'silam/silam-v6_1-20260406/source/photolysis.silam.mod.f90').read_text()
pdidx = {}
for line in src.splitlines():
    if re.match(r'\s*integer, public, save :: pd_\w+=\d', line):
        for nm, v in re.findall(r'(pd_\w+)=(\d+)', line):
            pdidx[nm] = int(v)
pdidx['pd_open'] = 85   # set at run time: num_reactions+1 for the 84-rate text LUT
names = (ROOT / 'chem/kpp_cbm5_soa.photo.txt').read_text().split()
P = lambda a: a.ctypes.data_as(fp)

for path in (sys.argv[1:] if __name__ == "__main__" else []):
    h, d = read_dump(path)
    n = len(d['temp'])
    nv = h['nvar']
    st = lib.cb5_create(n)
    lib.cb5_set_params(st, P(np.ascontiguousarray(h['atol'])), P(np.ascontiguousarray(h['rtol'])),
                       h['hmin'], h['asoa'], h['bsoa'], h['ivoc'], h['ifmt'])
    conc = np.ascontiguousarray(d['v_in'].T)            # [nvar][n]
    fix = np.ascontiguousarray(d['fix'].T)
    met = np.ascontiguousarray(np.stack([d['temp'], d['cair'], d['press'], d['ch2o'], d['soa_b']]))
    photo = np.ascontiguousarray(np.stack([d['photo'][:, pdidx[nm] - 1] for nm in names]))
    hst = np.ascontiguousarray(d['h_in'].copy())
    garb = np.zeros_like(conc)
    stat = np.zeros(2 * n, dtype=np.int32)
    from cmp_ref import load_ref, stats
    refs = {}
    for a in os.environ.get('REFS', '').split():
        k, f = a.split('=')
        refs[k] = load_ref(f, n, nv)
    rc_dump = np.ascontiguousarray(d['rconst'].T)
    rc_gpu = np.zeros_like(rc_dump)
    for mode, rct in ((2, rc_gpu), (1, rc_dump.copy())):
        c2, h2 = conc.copy(), hst.copy()
        t0 = time.time()
        rc = lib.cb5_run_dbg(st, n, float(d['dt'][0]), P(c2), P(fix), P(met), P(photo), P(h2), P(garb),
                             stat.ctypes.data_as(ct.POINTER(ct.c_int32)), P(rct), mode)
        t1 = time.time()
        assert rc == 0
        tag = 'GPU own rates' if mode == 2 else 'GPU dumped rates'
        print(f'== {Path(path).name} [{tag}] {n} cells, {1e3*(t1-t0):.0f} ms, ierr {np.unique(stat[:n])}')
        stats(f'{tag} vs dump', c2.T, d['v_out'], h['atol'], stat[n:], d['istatus'][:, 2])
        for k, r in refs.items():
            stats(f'{tag} vs {k}', c2.T, r['v_out'], h['atol'], stat[n:], r['nstp'])
        if mode == 2:
            rel = np.abs(rc_gpu - rc_dump) / np.maximum(np.abs(rc_dump), 1e-37)
            bad = np.argsort(-rel.max(1))[:5]
            print('   rates: median rel', f'{np.median(rel):.1e}', 'worst reactions (1-based):',
                  ', '.join(f'{i+1}:{rel[i].max():.1e}' for i in bad))
