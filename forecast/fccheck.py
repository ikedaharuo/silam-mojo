#!/usr/bin/env python3
"""Sanity check of a SILAM forecast. usage: fccheck.py <case dir> <bnd.nc> <wrfout pattern with %s> <first YYYY-MM-DD HH> <hours>
domain mean/max per 6 h, comparison with FMI at the surface (ppb), and city values (ug/m3, nearest cell)."""
import sys, os, datetime as dt, numpy as np, netCDF4 as nc
case, bnd, wrf, t0, n = sys.argv[1:6]; n = int(n); T0 = dt.datetime.strptime(t0, '%Y-%m-%d %H')
G = {'O3': 48., 'NO2': 46., 'SO2': 64., 'CO': 28.}; b = nc.Dataset(bnd); bt = nc.num2date(b['time'][:], b['time'].units, only_use_cftime_datetimes=False)
la, lo = np.array(b['latitude'][:]), np.array(b['longitude'][:]); jj, ii = np.where((la > 37.1) & (la < 45.4))[0], np.where((lo > 56.1) & (lo < 73.4))[0]
C = {'Ташкент': (41.31, 69.28), 'Самарканд': (39.65, 66.96), 'Бухара': (39.77, 64.42), 'Нукус': (42.46, 59.61), 'Фергана': (40.39, 71.79), 'Карши': (38.86, 65.79), 'Ургенч': (41.55, 60.63)}
S = {c: {k: [] for k in list(G) + ['PM25', 'PM10']} for c in C}; bad = 0; miss = []
for h in range(1, n + 1):
    f = case + '/ALL_SRCS_AQ_' + (T0 + dt.timedelta(hours=h)).strftime('%Y%m%d%H') + '.nc'
    if not os.path.exists(f): miss.append(h); continue
    d = nc.Dataset(f); F = {}; p10 = p25 = 0.
    for v in d.variables:
        if not v.startswith('cnc_'): continue
        x = d[v][:]
        if np.ma.count_masked(x) == x.size: continue   # H2SO4, SO4 gas: never filled, on the CPU either
        x = np.ma.filled(x, np.nan).squeeze().astype(float); bad += (~np.isfinite(x)).sum() + (x < -1e-12).sum(); s = v[4:]
        if s.endswith('_gas'):
            if s[:-4] in G: F[s[:-4]] = x
            continue
        m = s.rsplit('_m', 1)[1]; D = float('0.' + m[1:]) if m.startswith('_') else float(m.replace('_', '.')); D = D if m.startswith('_') else D
        mm = d[v].getncattr('molar_mass') if 'molar_mass' in d[v].ncattrs() else ''; u = d[v].units
        if u.startswith('mole'): x = x * float(str(mm).split()[0]) * (1 if 'kg' in str(mm) else 1e-3)
        if D <= 10: p10 = p10 + x * 1e9
        if D <= 2.5: p25 = p25 + x * 1e9
    F['PM25'], F['PM10'] = p25, p10
    X, Y = d['lon'][:], d['lat'][:]
    for c, (y, x) in C.items():
        j, i = abs(Y - y).argmin(), abs(X - x).argmin()
        for k in S[c]: S[c][k].append(F[k][j, i] * (G[k] * 1e6 if k in G else 1))
    if h % 6 == 0:
        t = T0 + dt.timedelta(hours=h); w = nc.Dataset(wrf % t.strftime('%Y-%m-%d_%H')); air = float((w['PSFC'][0] / 8.31446 / w['T2'][0]).mean()); k = int(np.argmin([abs((q - t).total_seconds()) for q in bt]))
        print(f'{t:%d %b %H}', ' '.join('%s %.1f/%.1f' % (g, F[g].mean() / air * 1e9, b['v_%s_gas' % g][k][-1][np.ix_(jj, ii)].mean() * 1e9) for g in G), '| PM2.5 %.0f (max %.0f) PM10 %.0f (max %.0f)' % (p25.mean(), p25.max(), p10.mean(), p10.max()))
print('missing hours', miss, 'NaN/negative cells', bad)
if len(miss) == n: sys.exit(1)
for c in C: print('%-10s' % c, '  '.join('%s %.0f (%.0f-%.0f)' % (k, np.mean(v), min(v), max(v)) for k, v in S[c].items()))
sys.exit(1 if miss or bad else 0)
