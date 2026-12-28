import sys, numpy as np, netCDF4
a = netCDF4.Dataset(sys.argv[1]); b = netCDF4.Dataset(sys.argv[2])
rows = []
for v in a.variables:
    x = a.variables[v]
    if v not in b.variables or x.ndim < 2: continue
    p = np.asarray(x[:], dtype=np.float64); q = np.asarray(b.variables[v][:], dtype=np.float64)
    mx = np.nanmax(np.abs(p))
    if not mx > 0: continue
    d = np.abs(p - q)
    rel = d / (np.abs(p) + 1e-6 * mx)
    rows.append((np.nanmax(d) / mx, v, np.nanmedian(rel), np.nanpercentile(rel, 99)))
rows.sort(reverse=True)
print('n vars', len(rows), ' identical', sum(r[0] == 0 for r in rows))
for r in rows[:int(sys.argv[3]) if len(sys.argv) > 3 else 8]:
    print('%-28s maxdiff/max %.3e  median rel %.2e  p99 rel %.2e' % (r[1], r[0], r[2], r[3]))
