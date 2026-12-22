"""Compare two SILAM hourly NetCDF output directories (same case): per variable relative differences.
usage: cmp_silam_nc.py dirA dirB [hours]"""
import sys, glob, os
import numpy as np, netCDF4 as nc
a, b = sys.argv[1], sys.argv[2]
files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a, '*.nc')))
hours = [int(h) for h in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
key = ['cnc_O3_gas', 'cnc_NO2_gas', 'cnc_NO_gas', 'cnc_HNO3_gas', 'cnc_OH_gas', 'cnc_CO_gas', 'cnc_HCHO_gas',
       'cnc_C5H8_gas', 'cnc_PAN_gas', 'cnc_SO2_gas', 'cnc_PM2_5', 'cnc_PM10']
rows = {}
for f in files:
    h = int(f[-5:-3])
    if hours and h not in hours: continue
    da, db = nc.Dataset(os.path.join(a, f)), nc.Dataset(os.path.join(b, f))
    for v in da.variables:
        x = da[v]
        if x.ndim < 3 or not v.startswith('cnc_'): continue
        xa, xb = np.asarray(x[:], np.float64), np.asarray(db[v][:], np.float64)
        scale = np.max(np.abs(xa)) + 1e-300
        rel = np.abs(xa - xb) / np.maximum(np.abs(xa), 1e-3 * scale)
        rows.setdefault(v, []).append((h, np.mean(xa == xb), np.median(rel), np.percentile(rel, 99), rel.max(),
                                       abs(xb.sum() / xa.sum() - 1) if xa.sum() else 0))
print(f'{"variable":22s} {"h":>3s} {"equal":>6s} {"median":>8s} {"p99":>8s} {"max":>8s} {"dsum":>8s}')
worst = []
for v, r in rows.items():
    for h, eq, med, p99, mx, ds in r:
        worst.append((p99, v, h))
        if v in key and (hours is None and h in (6, 12, 18, 23) or hours):
            print(f'{v:22s} {h:3d} {eq:6.3f} {med:8.1e} {p99:8.1e} {mx:8.1e} {ds:8.1e}')
worst.sort(reverse=True)
print('worst p99 (var, hour):', ', '.join(f'{v}@{h}:{p:.1e}' for p, v, h in worst[:8]))
