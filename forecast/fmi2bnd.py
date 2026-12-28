#!/usr/bin/env python3
"""FMI global SILAM fields (fetch_fmi_global.sh) -> one boundary file for SILAM, laid out like the C-IFS files
of the EU test (layers from the top down, half-level coefficients a, b). Also prints the name table and header lines.
usage: fmi2bnd.py <fmi_dir[,fmi_dir2..]> <levels_L28.csv> <run YYYY-MM-DD> <out.nc> <table.silam> <header.ini> <boundary_file pattern>
Times are interpolated linearly to 0, 3, .. h; hour 0 = the first field (01 UTC); files from hour 48 on (fetch_fmi_range.sh) give 48, 51, ..;
hours without data (NaN: the server keeps 24 h of the older runs) are dropped."""
import sys, os, csv, glob, datetime as dt, numpy as np, netCDF4 as nc
src, levf, run, out, tabf, hdrf, patt = sys.argv[1:8]
# file species -> [(transport substance, nominal diameter or GAS, factor)]
REN = {'PAR7_gas': 'PAR5', 'OLE7_gas': 'OLE5'}
AER = {'m_05': 0.05e-6, 'm_20': 0.2e-6, 'm_30': 0.3e-6, 'm_50': 0.5e-6, 'm_70': 0.7e-6, 'm1_5': 1.5e-6, 'm3_0': 3e-6,
       'm6_0': 6e-6, 'm9_0': 9e-6, 'm20': 20e-6}
rows = list(csv.DictReader(open(levf)))
a = np.array([float(r['a_Pa']) for r in rows])[::-1]; b = np.array([float(r['b']) for r in rows])[::-1]
dirs = src.split(','); files = sorted(glob.glob(dirs[0] + '/vmr_*.nc'))
def load(f):
    T = {}
    for q in dirs:
        d = nc.Dataset(q + '/' + os.path.basename(f)); v = d['vmr_' + os.path.basename(f)[4:-3]]; x = np.ma.filled(v[:].astype('f8'), np.nan)
        for h, y in zip(np.round(nc.date2num(nc.num2date(d['time'][:], d['time'].units), 'hours since ' + run + ' 00:00:00'), 3), x):   # units count from the oldest run on the server
            if np.isfinite(y).any(): T[h] = y
    return d, v, np.array(sorted(T)), np.array([T[h] for h in sorted(T)])
d0, _, t, _ = load(files[0]); lat, lon = d0['lat'][:], d0['lon'][:]
assert d0.dimensions['hybrid'].size == len(a) - 1 and lat[1] > lat[0]
tn = np.arange(0 if t[0] <= 3 else np.ceil(t[0] / 3) * 3, t[-1] + 1e-6, 3.)   # a later part of a run starts at its first hour
o = nc.Dataset(out + '.part', 'w', format='NETCDF4_CLASSIC')
for n, s in (('time', None), ('level', len(a) - 1), ('model_level_coefficients', len(a)), ('latitude', len(lat)), ('longitude', len(lon))): o.createDimension(n, s)
def var(n, ty, dims, val, **at):
    v = o.createVariable(n, ty, dims); v.setncatts(at); v[:] = val; return v
base = dt.datetime.strptime(run, '%Y-%m-%d'); h0 = (base - dt.datetime(1900, 1, 1)).days * 24
var('time', 'i4', ('time',), (h0 + tn).astype(int), standard_name='time', units='hours since 1900-01-01 00:00:00.0', calendar='gregorian')
var('level', 'f8', ('level',), np.arange(1, len(a)), long_name='model_level_number', axis='Z')
var('latitude', 'f4', ('latitude',), lat, standard_name='latitude', units='degrees_north')
var('longitude', 'f4', ('longitude',), lon, standard_name='longitude', units='degrees_east')
var('a', 'f4', ('model_level_coefficients',), a, units='Pa'); var('b', 'f4', ('model_level_coefficients',), b, units='1')
tab, par, rep = [], [], []
for f in files:
    sp = os.path.basename(f)[4:-3]; d, v, tt, x = load(f)
    assert np.allclose(tt, t) and v.shape[1] == len(a) - 1; assert np.isfinite(x).all() and x.min() >= -1e-20, sp
    y = np.empty((len(tn),) + x.shape[1:])
    for k, h in enumerate(tn):
        i = min(max(np.searchsorted(t, h) - 1, 0), len(t) - 2); w = np.clip((h - t[i]) / (t[i + 1] - t[i]), 0, 1); y[k] = (1 - w) * x[i] + w * x[i + 1]
    name = 'v_' + sp; w = o.createVariable(name, 'f4', ('time', 'level', 'latitude', 'longitude'), zlib=True, complevel=1); w.units = v.units; w[:] = y[:, ::-1]
    sub, mode = d['vmr_' + sp].substance_name, sp.rsplit('_', 1) if sp.endswith('_gas') else sp.split('_m', 1)
    if sp.endswith('_gas'): m = '-1'; bm = tm = 'GAS'; to = REN.get(sp, sub)
    else:
        diam = AER['m' + sp.rsplit('_m', 1)[1]] if '_m' in sp else None; m = bm = tm = '%.2E' % diam; to = 'mineral' if sub == 'PM' else sub
    tab.append(f'var = {name} volume_mixing_ratio XXX -1 {sub} {m} -1 1. 0'); par.append(f'par_str = {sub} {to} {bm} {tm} 1.')
    rep.append('%-14s -> %-10s %-9s %-9s surface mean %.3e max %.3e' % (sp, to, tm, v.units, x[:, 0].mean(), x[:, 0].max()))
o.setncatts(dict(title='FMI_GLOB', Conventions='CF-1.6', source='FMI global SILAM v6.1, run ' + run)); o.close(); os.replace(out + '.part', out)
open(tabf, 'w').write('\n'.join(['LIST = FMI_GLOB', 'dim = longitude x longitude *', 'dim = latitude y latitude *', 'dim = level z level hybrid_lyr',
    'dim = time t time *', 'title = FMI_GLOB', 'aHalfVar = level a', 'bHalfVar = level b', 'time_label_position = instant'] + tab + ['END_LIST = FMI_GLOB', '']))
open(hdrf, 'w').write('\n'.join(['boundary_file = ' + patt, 'file_format = NETCDF:FMI_GLOB', 'boundary_names = NSEWT', 'ifClimatology = NO', f'nBoundSpecies = {len(par)}'] + par + ['']))
print('\n'.join(rep)); print(out, len(files), 'species, hours', tn)
