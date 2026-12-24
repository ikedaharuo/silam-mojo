"""Compare two SILAM NetCDF output directories (same case): per variable relative differences.
usage: cmp_silam_nc.py dirA dirB [hours]
Prints key species at hours 6/12/18/23 of each day, then a per-output-time summary over all cnc_ variables."""
import sys, glob, os
import numpy as np, netCDF4 as nc
a, b = sys.argv[1], sys.argv[2]
files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a, '*.nc')))
hours = [int(h) for h in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
key = ['cnc_O3_gas', 'cnc_NO2_gas', 'cnc_NO_gas', 'cnc_HNO3_gas', 'cnc_OH_gas', 'cnc_CO_gas', 'cnc_HCHO_gas',
       'cnc_C5H8_gas', 'cnc_PAN_gas', 'cnc_SO2_gas', 'cnc_PM2_5', 'cnc_PM10']
rows = {}
for f in files:
    h = int(f[-5:-3]); t = f[-13:-3]
    if hours and h not in hours: continue
    da, db = nc.Dataset(os.path.join(a, f)), nc.Dataset(os.path.join(b, f))
    for v in da.variables:
        x = da[v]
        if x.ndim < 3 or not v.startswith('cnc_'): continue
        xa, xb = np.asarray(x[:], np.float64), np.asarray(db[v][:], np.float64)
        scale = np.max(np.abs(xa)) + 1e-300
        rel = np.abs(xa - xb) / np.maximum(np.abs(xa), 1e-3 * scale)
        rows.setdefault(v, []).append((t, h, np.mean(xa == xb), np.median(rel), np.percentile(rel, 99), rel.max(),
                                       abs(xb.sum() / xa.sum() - 1) if xa.sum() else 0))
print(f'{"variable":22s} {"time":10s} {"equal":>6s} {"median":>8s} {"p99":>8s} {"max":>8s} {"dsum":>8s}')
worst = []
for v, r in rows.items():
    for t, h, eq, med, p99, mx, ds in r:
        worst.append((p99, v, t))
        if v in key and (hours is None and h in (6, 12, 18, 23) or hours):
            print(f'{v:22s} {t} {eq:6.3f} {med:8.1e} {p99:8.1e} {mx:8.1e} {ds:8.1e}')
worst.sort(reverse=True)
print('worst p99 (var, time):', ', '.join(f'{v}@{t}:{p:.1e}' for p, v, t in worst[:8]))
print(f'\n{"time":10s} {"min_equal":>9s} {"mean_equal":>10s} {"max_p99":>8s} {"max_dsum":>8s}  (over all cnc_ variables)')
times = sorted({x[0] for r in rows.values() for x in r})
for t in times:
    xs = [x for r in rows.values() for x in r if x[0] == t]
    print(f'{t:10s} {min(x[2] for x in xs):9.4f} {np.mean([x[2] for x in xs]):10.4f} {max(x[4] for x in xs):8.1e} {max(x[6] for x in xs):8.1e}')
