import sys, numpy as np
sys.path.insert(0, '.')
from dump import read_dump
def load_ref(path, n, nv):
    a = np.fromfile(path, dtype=np.float32).reshape(n, 2 * nv + 3)
    return dict(v_out=a[:, :nv], garbage=a[:, nv:2*nv], h_out=a[:, 2*nv], ierr=a[:, 2*nv+1], nstp=a[:, 2*nv+2])
def stats(name, out, ref, atol, nst=None, nst_ref=None):
    sig = np.abs(ref) > 100 * atol[None, :]
    rel = np.abs(out - ref) / np.maximum(np.abs(ref), 1e-30)
    s = f'{name:22s} equal {np.mean(out == ref):.4f}  rel(|c|>100atol): median {np.median(rel[sig]):.1e} p99 {np.percentile(rel[sig],99):.1e} p99.99 {np.percentile(rel[sig],99.99):.1e} max {rel[sig].max():.1e}'
    if nst is not None: s += f'  same nsteps {np.mean(nst == nst_ref):.4f}'
    print(s)
def _main():
  dump = sys.argv[1]
  h, d = read_dump(dump)
  n, nv = len(d['temp']), h['nvar']
  refs = {v: load_ref(f, n, nv) for v, f in (a.split('=') for a in sys.argv[2:])}
  for v, r in refs.items():
      stats(f'{v} vs dump(SILAM)', r['v_out'], d['v_out'], h['atol'], r['nstp'], d['istatus'][:, 2])

if __name__ == '__main__':
    _main()