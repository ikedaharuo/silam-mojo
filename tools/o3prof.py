#!/usr/bin/env python3
"""O3 profile of a SILAM run (3-D output) against the global FMI fields on the same height layers. usage: o3prof.py <case dir> <bnd.nc> <wrfout pattern with %s> <YYYY-MM-DD> [hours]
model: hourly mean, mol/m3 -> ppb with P/(RT) of mini-WRF at the layer height; FMI: mixing ratio at the same height above ground (its layers on mini-WRF ps, T)."""
import sys, datetime as dt, numpy as np, netCDF4 as nc
case, bnd, wrf, day = sys.argv[1:5]; hrs = [int(x) for x in (sys.argv[5].split(',') if len(sys.argv) > 5 else '3,6,9,12,15,18,21,24'.split(','))]
DZ = np.array([25., 50, 100, 200, 400, 750, 1200, 2000, 2000, 2000]); zm = np.cumsum(DZ) - DZ / 2; D0 = dt.datetime.strptime(day, '%Y-%m-%d')
b = nc.Dataset(bnd); bt = nc.num2date(b['time'][:], b['time'].units, only_use_cftime_datetimes=False); la, lo = np.array(b['latitude'][:], float), np.array(b['longitude'][:], float)
a, h = np.array(b['a'][:], float), np.array(b['b'][:], float); am, hm = ((a[1:] + a[:-1]) / 2)[::-1], ((h[1:] + h[:-1]) / 2)[::-1]
for H in hrs:
    t = D0 + dt.timedelta(hours=H); f = nc.Dataset(case + '/ALL_SRCS_AQ_' + t.strftime('%Y%m%d%H') + '.nc'); w = nc.Dataset(wrf % t.strftime('%Y-%m-%d_%H'))
    X, Y = np.array(w['XLONG'][0]), np.array(w['XLAT'][0]); g = lambda n: np.array(w[n][0], float)
    P = g('P') + g('PB'); T = (g('T') + 300) * (P / 1e5) ** .2857; zf = (g('PH') + g('PHB')) / 9.81; Z = (zf[1:] + zf[:-1]) / 2 - g('HGT'); ps = g('PSFC')
    k = int(np.argmin([abs((q - t).total_seconds()) for q in bt])); q = np.array(b['v_O3_gas'][k], float)[::-1] * 1e9; c = np.array(f['cnc_O3_gas'][0], float)
    print(f'-- {t:%d %b %H} UTC   O3 ppb, model/FMI per layer (centres {zm[:7].astype(int)} m)')
    for name, x0, x1 in (('W edge 56-57E', 56, 57.05), ('57-60E', 57.05, 60), ('60-68E', 60, 68), ('68-73.4E', 68, 73.45)):
        m = (X >= x0) & (X < x1) & (Y > 37.1) & (Y < 45.4); p_ = np.array([np.interp(zz, Z[:, m].mean(1), P[:, m].mean(1)) for zz in zm]); t_ = np.array([np.interp(zz, Z[:, m].mean(1), T[:, m].mean(1)) for zz in zm])
        i = (f['lon'][:] >= x0) & (f['lon'][:] < x1); mod = c[:, :, i].mean((1, 2)) * 8.31446 * t_ / p_ * 1e9
        ib, jb = (lo >= x0) & (lo < x1), (la > 37.1) & (la < 45.4); col = q[:, jb][:, :, ib].mean((1, 2)); pf = am + hm * ps[m].mean(); fm = np.interp(np.log(p_), np.log(pf)[::-1], col[::-1])
        fj = f['BLH'][0][:, i].mean(); print(f'{name:14s}', ' '.join(f'{u:3.0f}/{v:<3.0f}' for u, v in zip(mod[:7], fm[:7])), f' BLH {fj:.0f} (WRF {g("PBLH")[m].mean():.0f})  Kz1m {float(f["Kz_1m"][0][:, i].mean()):.2f}  vd {float((f["dd_O3_gas"][0][:, i] / f["cnc_O3_gas"][0, 0][:, i]).mean()) * 100:.2f} cm/s')
