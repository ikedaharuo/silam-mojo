#!/usr/bin/env python3
"""Input checks for forecast.sh. Broken files are deleted so that the next round downloads them again; exit code 1 if anything is missing.
fc_inputs.py gfs <dir> <HH> <hours>      every 3-hourly file whole (GRIB2 messages end in 7777)
fc_inputs.py fmi <dir> <run> <h1> <h2>   45 species, all 3-hourly times h1..h2 present and finite"""
import sys, os, glob
k, d = sys.argv[1:3]; bad = []
if k == 'gfs':
    hh, n = sys.argv[3], int(sys.argv[4])
    for h in range(0, n + 1, 3):
        f = f'{d}/gfs.t{hh}z.pgrb2.0p25.f{h:03d}'
        if not os.path.exists(f): bad.append(f'f{h:03d}'); continue
        b = open(f, 'rb').read(); p = m = 0
        while p < len(b) and b[p:p + 4] == b'GRIB':
            L = int.from_bytes(b[p + 8:p + 16], 'big')
            if L < 20 or b[p + L - 4:p + L] != b'7777': break
            p += L; m += 1
        if p != len(b) or m < 600: os.remove(f); bad.append(f'f{h:03d} broken ({m} messages)')
else:
    import numpy as np, netCDF4 as nc
    run, h1, h2 = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); need = set(range(h1, h2 + 1, 3)); fs = glob.glob(d + '/vmr_*.nc')
    if len(fs) < 45: bad.append(f'{45 - len(fs)} species missing')
    for f in fs:
        try:
            q = nc.Dataset(f); t = np.round(nc.date2num(nc.num2date(q['time'][:], q['time'].units), f'hours since {run} 00:00:00'), 2)
            x = np.ma.filled(q[os.path.basename(f)[:-3]][:], np.nan); ok = need <= {int(h) for h, y in zip(t, x) if np.isfinite(y).all()}; q.close()
        except Exception as e: ok = False
        if not ok: os.remove(f); bad.append(os.path.basename(f) + ' incomplete')
print('missing or broken: ' + ', '.join(bad[:8]) + (' ...' if len(bad) > 8 else '') if bad else 'all complete'); sys.exit(1 if bad else 0)
