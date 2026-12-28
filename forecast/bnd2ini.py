#!/usr/bin/env python3
"""Initial concentrations for SILAM (GrADS + super_ctl) from a boundary file of fmi2bnd.py and mini-WRF meteo.
usage: bnd2ini.py <bnd.nc> <wrfout> <any SILAM output .nc of the same setup> <out prefix> <YYYY-MM-DD HH>
concentration = mixing ratio * P/(R T); the global layers sit at a + b*ps of mini-WRF, linear in ln p."""
import sys, datetime as dt, numpy as np, netCDF4 as nc
def nearest(px, py, qx, qy):   # index of the nearest p for every q, by blocks
    d, i = np.empty(len(qx)), np.empty(len(qx), int)
    for s in range(0, len(qx), 500):
        e = (px[None] - qx[s:s + 500, None]) ** 2 + (py[None] - qy[s:s + 500, None]) ** 2; i[s:s + 500] = e.argmin(1); d[s:s + 500] = np.sqrt(e.min(1))
    return d, i
bnd, wrf, ref, out, start = sys.argv[1:6]; T0 = dt.datetime.strptime(start, '%Y-%m-%d %H')
DZ = np.array([25., 50, 100, 200, 400, 750, 1200, 2000, 2000, 2000]); zm = np.cumsum(DZ) - DZ / 2
r = nc.Dataset(ref); lon, lat = np.asarray(r['lon'][:], float), np.asarray(r['lat'][:], float); nx, ny, nz = len(lon), len(lat), len(DZ)
w = nc.Dataset(wrf); g = lambda n: np.asarray(w[n][0], float)
X, Y = np.meshgrid(lon, lat); c = np.cos(np.radians(41.))
dist, idx = nearest(g('XLONG').ravel() * c, g('XLAT').ravel(), X.ravel() * c, Y.ravel()); assert dist.max() < 0.08, dist.max()
col = lambda a: a.reshape(a.shape[0], -1)[:, idx]
P = col(g('P') + g('PB')); TK = (col(g('T')) + 300.) * (P / 1e5) ** (287. / 1004.5)
H = (g('PH') + g('PHB')) / 9.81; Z = col(0.5 * (H[1:] + H[:-1]) - g('HGT')[None]); ps = g('PSFC').ravel()[idx]
b = nc.Dataset(bnd); t = nc.num2date(b['time'][:], b['time'].units, only_use_cftime_datetimes=False); it = int(np.argmin([abs((q - T0).total_seconds()) for q in t])); assert t[it] == T0
a, bb = np.asarray(b['a'][:], float), np.asarray(b['b'][:], float); am, bm = (a[1:] + a[:-1]) / 2, (bb[1:] + bb[:-1]) / 2   # top -> down
n = nx * ny; pz, tz = np.empty((nz, n)), np.empty((nz, n))
for i in range(n):
    pz[:, i] = np.exp(np.interp(zm, Z[:, i], np.log(P[:, i]))); tz[:, i] = np.interp(zm, Z[:, i], TK[:, i])
dens = pz / 8.31446 / tz   # mole of air per m3
la, lo = np.asarray(b['latitude'][:], float), np.asarray(b['longitude'][:], float)
fy, fx = np.interp(Y.ravel(), la, np.arange(len(la))), np.interp(X.ravel(), lo, np.arange(len(lo))); j, i = fy.astype(int), fx.astype(int); wy, wx = fy - j, fx - i
lg = np.log(am[:, None] + bm[:, None] * ps[None]); q = np.log(pz)
k = np.array([np.clip(np.searchsorted(lg[:, m], q[:, m]) - 1, 0, len(am) - 2) for m in range(n)]).T; m = np.arange(n)[None]
wk = np.clip((q - lg[k, m]) / (lg[k + 1, m] - lg[k, m]), 0, 1)
pairs = {}
for v in b.variables:
    if v.startswith('v_'): pairs['cnc_' + v[2:].replace('PAR7', 'PAR5').replace('OLE7', 'OLE5').replace('PM_m6_0', 'mineral_m6_0')] = v
blocks, ctl = [], []; f = open(out + '.grads', 'wb'); k0 = 0
for name, v in pairs.items():
    if name not in r.variables: print('skipped (not in the model):', name); continue
    x = np.asarray(b[v][it], float); h = (1 - wy) * (1 - wx) * x[:, j, i] + (1 - wy) * wx * x[:, j, i + 1] + wy * (1 - wx) * x[:, j + 1, i] + wy * wx * x[:, j + 1, i + 1]
    y = ((1 - wk) * h[k, m] + wk * h[k + 1, m]) * dens; assert np.isfinite(y).all(); k0 += 1; y.astype('<f4').tofile(f); vn = 'cnc_%03d' % k0
    A = {s: r[name].getncattr(s) for s in r[name].ncattrs()}
    blocks += [f'LIST = {vn}', '   quantity_short_name = cnc'] + [f'  {s} = {str(A[s]).strip()}' for s in A if s in ('substance_name',) or s.startswith(('mode_', 'fix_diam', 'molar_mass'))] + ['   vertical_feature = FIELD_3D', f'END_LIST = {vn}']
    ctl.append(f'{vn}  {nz} 99 99 0 concentration {name}')
    if name[4:] in ('O3_gas', 'CO_gas', 'NO2_gas', 'dust_m6_0'): print(name, 'layer means', ['%.2e' % s for s in y.mean(1)])
f.close(); B = out.split('/')[-1]
open(out + '.ctl', 'w').write('\n'.join([f'DSET  ^{B}.grads', 'TITLE SILAM initial fields', 'OPTIONS LITTLE_ENDIAN', 'UNDEF    -0.999999E+15', f'XDEF {nx} LINEAR {lon[0]:.7f} 0.1', f'YDEF {ny} LINEAR {lat[0]:.7f} 0.1',
    f'ZDEF {nz} LEVELS ' + ' '.join('%.1f' % s for s in zm), 'TDEF  1  LINEAR      ' + T0.strftime('%H:00Z%d%b%Y').lower().replace('z', 'Z') + ' 1hr', f'VARS   {len(ctl)}'] + ctl + ['ENDVARS', '']))
open(out + '.super_ctl', 'w').write('\n'.join(['LIST = general', f'  ctl_file_name = ^{B}.ctl', ' grid_title = GEMS output grid', ' grid_type = LON_LAT', ' lon_s_pole = 0.', ' lat_s_pole = -90.', f'lon_start = {lon[0]:.7f}', f'lat_start = {lat[0]:.7f}',
    f'nx = {nx}', f'ny = {ny}', 'dx = 0.1', 'dy = 0.1', 'resol_flag = 128', 'ifReduced = 0', 'earth_flag = 0', 'wind_component = 0', 'reduced_nbr_str = 0', 'lat_pole_stretch = 0.', 'lon_pole_stretch = 0.',
    f' number_of_levels = {nz}', ' vertical_method = CUSTOM_LAYERS', ' level_type = HEIGHT_FROM_SURFACE', ' layer_thickness = ' + ' '.join('%.2f' % s for s in DZ), ' time_label_position  =  instant_fields', 'END_LIST = general'] + blocks + ['']))
print(out, len(ctl), 'species')
