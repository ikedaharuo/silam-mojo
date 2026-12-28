#!/usr/bin/env python3
"""Point sources: expected emission change when the time factors f are applied once instead of twice, sum q*(f*f - f), against two SILAM runs.
usage: ptcheck.py <old .nc> <new .nc> <YYYY-MM-DD HH = start of the averaging hour, UTC> <folder with the .src files>"""
import sys, datetime as dt, numpy as np, netCDF4 as nc
A, B = nc.Dataset(sys.argv[1]), nc.Dataset(sys.argv[2]); T = dt.datetime.strptime(sys.argv[3], '%Y-%m-%d %H')
lo, la = A['lon'][:], A['lat'][:]; S = sys.argv[4].rstrip('/') + '/'
for f, vs, sp in (('so2', {'ems_SO2_gas': .064}, 'SO2'), ('nox', {'ems_NO2_gas': .046, 'ems_NO_gas': .030}, 'NOX'), ('co', {'ems_CO_gas': .028}, 'CO')):
    one = two = 0.; n = 0; cur = None
    for l in open(S + f + '.src'):
        w = l.split()
        if l.startswith('POINT_SOURCE'): cur = {}
        elif cur is None or not w: continue
        elif w[0] == 'source_longitude': cur['x'] = float(w[2])
        elif w[0] == 'source_latitude': cur['y'] = float(w[2])
        elif w[0] == 'par_str_point': cur['q'] = float(w[-1])
        elif w[0].endswith('_index'): cur[w[0][:4]] = np.array(w[3:], float)
        elif l.startswith('END_POINT'):
            if lo[0] - .05 <= cur['x'] <= lo[-1] + .05 and la[0] - .05 <= cur['y'] <= la[-1] + .05:
                n += 1
                for k in range(12):
                    t = T + dt.timedelta(minutes=5 * k) + dt.timedelta(hours=((cur['x'] + 180) % 360 - 180) / 15)
                    g = cur['hour'][t.hour] * cur['day_'][t.weekday()] * cur['mont'][t.month - 1]; one += cur['q'] * g / 12; two += cur['q'] * g * g / 12
            cur = None
    m = lambda d: [float(np.ma.filled(d[v][:], 0).sum()) for v in vs]; a, b = m(A), m(B)
    print(f, 'points in the grid', n, ': kg/s with f %.3f, with f*f %.3f, expected change %.3f | SILAM' % (one, two, one - two),
          {v: '%.3f -> %.3f' % (x * u, y * u) for (v, u), x, y in zip(vs.items(), a, b)})
