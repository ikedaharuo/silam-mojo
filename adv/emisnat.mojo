# Natural (meteo-driven) emission sources on the GPU: one thread per dispersion column writes the
# source's contributions for its own emission species ("slots") and levels into a value buffer,
# which emis_kernel adds after the CPU-packed sources, as SILAM adds them into mapEmis.
# Floating-point order follows the gfortran -O3 -ffast-math code (x86-64 SSE, no FMA): see the
# disassembly notes at each formula. Values: val[((slot*4 + k)*ncol + col)*nzn + L], k = m,x,y,z.

from max.gpu import global_idx
from adv.fmath import expf_glibc, logf_glibc, cbrtf_glibc, powf_glibc, fsqrt, _f

comptime GP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]

comptime NAT_ERR_WIND = 1        # fu_effective_wind_pwr_gust: very strong wind
comptime NAT_ERR_Z = 2           # fu_effective_wind_pwr_gust: very high z/z0
comptime NAT_ERR_SALINITY = 3    # compute_emission_for_sea_salt: strange salinity
comptime NAT_ERR_DMS = 4         # compute_emission_for_dms: bad cnc_dms or fract_water
comptime NAT_ERR_BVOC = 5        # compute_emission_for_bio_voc: negative isoprene or monoterpene


@always_inline
def nat_gv(f: GP, col: Int, ncoef: Int, cidx: IP, cw: GP) -> Float32:
    """fu_get_value (2-D field on the meteo grid at a dispersion cell): ncoef 0 = no horizontal
    interpolation (cidx = ix + (iy-1)*nx_meteo), else the one-coefficient weighted value."""
    if ncoef == 0:
        return f[unsafe_offset=Int(cidx[unsafe_offset=col])]
    return cw[unsafe_offset=col] * f[unsafe_offset=Int(cidx[unsafe_offset=col])]


@always_inline
def _trunc_max1(x: Float32) -> Int:
    """max(1, int(x)) as cvttss2si + cmovle (NaN and overflow give INT_MIN -> 1)."""
    if not (x < Float32(2147483648.0)) or not (x > Float32(-2147483648.0)):
        return 1
    var i = Int(x)
    return i if i > 1 else 1


@always_inline
def nat_gust(fw: Float32, zr: Float32, gw: GP, gz: GP, gv: GP, nw: Int, nzt: Int, err: IP) -> Float32:
    """fu_effective_wind_pwr_gust for one wind power table gv(nw, nzt) (Fortran order).
    gfortran: iWind from w + w; iZ from logf(z) * (1/log 1.5 as 0x401dd7eb); the bilinear sum and
    its weight sum are re-associated with (1 - zy) factored out."""
    var iw = _trunc_max1(fw + fw) + 1
    if iw > nw - 1:
        err[unsafe_offset=0] = NAT_ERR_WIND
        return 0.0
    var iz = _trunc_max1(logf_glibc(zr) * _f(0x401DD7EB))
    if iz > nzt - 1:
        err[unsafe_offset=0] = NAT_ERR_Z
        return 0.0
    var w0 = gw[unsafe_offset=iw - 1]
    var z0 = gz[unsafe_offset=iz - 1]
    var zx = (fw - w0) / (gw[unsafe_offset=iw] - w0)
    var zy = (zr - z0) / (gz[unsafe_offset=iz] - z0)
    var g11 = gv[unsafe_offset=(iw - 1) + nw * (iz - 1)]
    var g21 = gv[unsafe_offset=iw + nw * (iz - 1)]
    var g12 = gv[unsafe_offset=(iw - 1) + nw * iz]
    var g22 = gv[unsafe_offset=iw + nw * iz]
    var omx = Float32(1.0) - zx
    var omy = Float32(1.0) - zy
    var zxy = zy * zx
    var omxzy = omx * zy
    var fsum = (omx + zx) * omy + (zxy + omxzy)
    var num = (g11 * omx + g21 * zx) * omy + (g12 * omxzy + g22 * zxy)
    return num / fsum


def nat_blend_kernel(n: Int64, past: GP, fut: GP, wp: Float32, wf: Float32, dst: GP):
    """past*weight_past + future*(1 - weight_past) (fu_get_value without a ready present field)."""
    var i = Int(global_idx.x)
    if i < Int(n):
        dst[unsafe_offset=i] = past[unsafe_offset=i] * wp + fut[unsafe_offset=i] * wf


def sslt_kernel(ncol32: Int32, nzn32: Int32, slot0: Int32, nsp32: Int32, nlev32: Int32,
                nt32: Int32, ns32: Int32, nw32: Int32, nzt32: Int32, spume: Int32,
                itfix: Int32, isfix: Int32, ncoef32: Int32, ts: Float32, height: Float32,
                mask: GP, dx: GP, dy: GP, gidx: IP, cidx: IP, cw: GP,
                w10: GP, z0f: GP, sst: GP, sal: GP,
                levfr: GP, fz: GP, isnum: IP, fm: GP, fnb: GP, sm: GP, snb: GP,
                gw: GP, gz: GP, gv: GP, val: GP, flag: IP, err: IP):
    """compute_emission_for_sea_salt, HYBRID(_AND_SPUME)_WIND_10M, no ice, species moments.
    itfix/isfix >= 1: static water temperature / salinity index, else the meteo fields at the
    fu_grid_index cell gidx. Tables fm/fn (nsp, nt, ns), sm/sn (nsp, ns) in Fortran order."""
    var col = Int(global_idx.x)
    var ncol = Int(ncol32)
    if col >= ncol:
        return
    flag[unsafe_offset=col] = 0
    var fr = mask[unsafe_offset=col]
    if fr < Float32(0.001):
        return
    if not (fr > Float32(0.0)):
        return
    var ncoef = Int(ncoef32)
    var ws = nat_gv(w10, col, ncoef, cidx, cw)
    var z0 = nat_gv(z0f, col, ncoef, cidx, cw)
    if _f(0x2EDBE6FF) > z0:                  # z0 < 1e-10 -> 1e-6
        z0 = Float32(1.0e-6)
    var g = nat_gust(ws, height / z0, gw, gz, gv, Int(nw32), Int(nzt32), err)
    var wc = (_f(0x36A7C5AC) * fr) * g       # W_scale * frOpenWater * gust
    if not (wc < Float32(1.0)):
        wc = Float32(1.0)
    if _f(0x2EDBE6FF) > wc:                  # fWhiteCaps < 1e-10
        return
    var nt = Int(nt32)
    var ns = Int(ns32)
    var gi = Int(gidx[unsafe_offset=col])
    var it = Int(itfix)
    if it < 1:
        it = _trunc_any((sst[unsafe_offset=gi] - _f(0x43861333)) + Float32(0.5)) + 1
        it = max(1, min(nt, it))
    var isal = Int(isfix)
    if isal < 1:
        isal = _trunc_any(sal[unsafe_offset=gi] * _f(0x4479FFFF) + Float32(0.5)) + 1
        if isal < 0 or isal > 2 * ns:
            err[unsafe_offset=0] = NAT_ERR_SALINITY
            return
        isal = max(1, min(ns, isal))
    var fsp: Float32 = 0.0
    if spume != 0 and ws > Float32(6.0):
        var a = ws - Float32(5.0)
        var e = (Float32(0.32) * ws - Float32(0.5)) / (ws * Float32(0.008) + Float32(1.0)) - Float32(20.0) / (a * a)
        fsp = expf_glibc(e) * Float32(45.0)
    var dxy = dx[unsafe_offset=col] * dy[unsafe_offset=col]
    var nsp = Int(nsp32)
    var nzn = Int(nzn32)
    var st = ncol * nzn
    for L in range(Int(nlev32)):
        var lf = levfr[unsafe_offset=L]
        if abs(lf) < _f(0x3727C5AC):         # 1e-5
            continue
        var dt = dxy * (lf * ts)
        var wdt = wc * dt
        var fzl = fz[unsafe_offset=L]
        for q in range(nsp):
            var it3 = q + nsp * ((it - 1) + nt * (isal - 1))
            var is2 = q + nsp * (isal - 1)
            var bub: Float32
            var spm: Float32
            if isnum[unsafe_offset=q] != 0:
                bub = fnb[unsafe_offset=it3]
                spm = snb[unsafe_offset=is2]
            else:
                bub = fm[unsafe_offset=it3]
                spm = sm[unsafe_offset=is2]
            var f: Float32
            if spume != 0:
                f = (bub * wc + spm * fsp) * dt
            else:
                f = bub * wdt
            var b = ((Int(slot0) + q) * 4 * ncol + col) * nzn + L
            val[unsafe_offset=b] = f
            val[unsafe_offset=b + st] = 0.0
            val[unsafe_offset=b + 2 * st] = 0.0
            val[unsafe_offset=b + 3 * st] = f * fzl
    flag[unsafe_offset=col] = 1


@always_inline
def _trunc_any(x: Float32) -> Int:
    """int(x) as cvttss2si (NaN and overflow give INT_MIN)."""
    if not (x < Float32(2147483648.0)) or not (x > Float32(-2147483648.0)):
        return -2147483648
    return Int(x)


def dms_kernel(ncol32: Int32, nzn32: Int32, slot0: Int32, nlev32: Int32, mon0: Int32, ncoef32: Int32,
               ts: Float32, yld: Float32, sstmin: Float32, dx: GP, dy: GP, cidx: IP, cw: GP,
               w10: GP, sstf: GP, mapd: GP, wmask: GP, levfr: GP, fz: GP, val: GP, flag: IP, err: IP):
    """compute_emission_for_dms (species moments), get_flux_dms as gfortran computes it:
    Schmidt number (0.038 t + 3.726) t^2 + (2674 - 147.12 t), (660/Sc)^(2/3) = cbrtf()^2,
    ^(1/2) = sqrtss, flux = kw * (cnc * 1/3600*0.01*1000); emis = ((fw*yield)*flux) * ((dx*dy)*ts)."""
    var col = Int(global_idx.x)
    var ncol = Int(ncol32)
    if col >= ncol:
        return
    flag[unsafe_offset=col] = 0
    var ncoef = Int(ncoef32)
    var ws = nat_gv(w10, col, ncoef, cidx, cw)
    var sst = nat_gv(sstf, col, ncoef, cidx, cw)
    if sst < sstmin:
        return
    var cnc = mapd[unsafe_offset=Int(mon0) + 12 * col]
    var fw = wmask[unsafe_offset=col]
    if not (cnc >= Float32(0.0)) or not (fw >= Float32(0.0)):
        err[unsafe_offset=0] = NAT_ERR_DMS
        return
    var cs = (dx[unsafe_offset=col] * dy[unsafe_offset=col]) * ts
    var t = sst - _f(0x43889333)                                  # 273.15
    var sch = (t * _f(0x3D1BA5E3) + _f(0x406E76C9)) * (t * t) + (Float32(2674.0) - t * _f(0x43131EB8))
    var scr = Float32(660.0) / sch
    var c = cbrtf_glibc(scr)
    var c2 = c * c
    var kw: Float32
    if not (_f(0x40666666) < ws):                                 # ws <= 3.6
        kw = c2 * (ws * _f(0x3E2E147B))                           # 0.17
    else:
        var sq = fsqrt(scr)
        var base = c2 * _f(0x3F1CAC08)                            # 0.612
        if not (Float32(13.0) < ws):
            kw = base + (ws * _f(0x40366666) - _f(0x412428F6)) * sq   # 2.85, 10.26
        else:
            kw = base + (ws * _f(0x40BCCCCD) - _f(0x4247999A)) * sq   # 5.90, 49.90
    var flux = kw * (cnc * _f(0x3B360B61))                        # 1/3600 * 0.01 * 1000
    var emis = ((fw * yld) * flux) * cs
    var nzn = Int(nzn32)
    var st = ncol * nzn
    var b0 = Int(slot0) * 4 * ncol * nzn + col * nzn
    for L in range(Int(nlev32)):
        var lf = levfr[unsafe_offset=L]
        if lf < _f(0x3727C5AC):                                   # 1e-5 (no abs here)
            continue
        var m = lf * emis
        val[unsafe_offset=b0 + L] = m
        val[unsafe_offset=b0 + L + st] = 0.0
        val[unsafe_offset=b0 + L + 2 * st] = 0.0
        val[unsafe_offset=b0 + L + 3 * st] = m * fz[unsafe_offset=L]
    flag[unsafe_offset=col] = 1


def sno_kernel(ncol32: Int32, nzn32: Int32, slot0: Int32, nsp32: Int32, nlev32: Int32, ts: Float32,
               dx: GP, dy: GP, gidx: IP, smf: GP, snow: GP, landfr: GP, t2m: GP, rh: GP, n0: GP,
               levfr: GP, fz: GP, val: GP, flag: IP):
    """compute_emission_for_soil_NO (species moments) as gfortran computes it:
    flux = (((max(rh,.5)+.5) * N0) * exp(-(5 sm^2))) * (exp(0.103 T) * (sm * (ts * 0.35/0.03))),
    fTmp = (dx*dy) * (levfr * flux) for every species."""
    var col = Int(global_idx.x)
    var ncol = Int(ncol32)
    if col >= ncol:
        return
    flag[unsafe_offset=col] = 0
    var gi = Int(gidx[unsafe_offset=col])
    if _f(0x3727C5AC) > landfr[unsafe_offset=gi]:                 # 1e-5
        return
    if snow[unsafe_offset=gi] > _f(0x3BA3D70A):                   # 0.005
        return
    var sm = sm_load(smf, gi)
    var t = t2m[unsafe_offset=gi] - Float32(273.0)
    if not (t > Float32(0.0)):
        t = 0.0
    if not (t < Float32(30.0)):
        t = 30.0
    var e1 = expf_glibc(t * _f(0x3DD2F1AA))                       # 0.103
    var e2 = expf_glibc(-(Float32(5.0) * (sm * sm)))
    var r = rh[unsafe_offset=gi]
    if not (r > Float32(0.5)):
        r = 0.5
    r = r + Float32(0.5)
    var flux = ((r * n0[unsafe_offset=col]) * e2) * (e1 * (sm * (ts * _f(0x413AAAAB))))
    var dxy = dx[unsafe_offset=col] * dy[unsafe_offset=col]
    var nzn = Int(nzn32)
    var st = ncol * nzn
    for L in range(Int(nlev32)):
        var lf = levfr[unsafe_offset=L]
        if abs(lf) < _f(0x26901D7D):                              # 1e-15
            continue
        var ft = dxy * (lf * flux)
        var fzl = ft * fz[unsafe_offset=L]
        for q in range(Int(nsp32)):
            var b = ((Int(slot0) + q) * 4 * ncol + col) * nzn + L
            val[unsafe_offset=b] = ft
            val[unsafe_offset=b + st] = 0.0
            val[unsafe_offset=b + 2 * st] = 0.0
            val[unsafe_offset=b + 3 * st] = fzl
    flag[unsafe_offset=col] = 1


@always_inline
def sm_load(p: GP, i: Int) -> Float32:
    return p[unsafe_offset=i]


def bvoc_kernel(ncol32: Int32, nzn32: Int32, nlev32: Int32, ts: Float32, ifcc: Int32, hasiso: Int32,
                hasmono: Int32, fiso: Float32, fmono: Float32, sha: Float32, shb: Float32, gidx: IP,
                t2m: GP, swf: GP, ps: GP, cosz: GP, ef: GP, levfr: GP, fz: GP, val: GP, flag: IP,
                err: IP):
    """compute_emission_for_bio_voc (Guenther updated v1, species moments) as gfortran computes it.
    ef: per column totBiomass, isoprene, T-monoterpene, T+light monoterpene of the month; cosz:
    max(fu_solar_zenith_angle_cos, 0) (host). Slots: isoprene first (if any), then monoterpene."""
    var col = Int(global_idx.x)
    var ncol = Int(ncol32)
    if col >= ncol:
        return
    flag[unsafe_offset=col] = 0
    var gi = Int(gidx[unsafe_offset=col])
    var t = t2m[unsafe_offset=gi]
    if not (t > _f(0x43889333)):                                   # 273.15
        return
    if not (ef[unsafe_offset=col] > Float32(0.0)):
        return
    var swr = swf[unsafe_offset=gi]
    if not (swr > Float32(0.0)):                                   # maxss: SWR > 0 ? SWR : 0
        swr = 0.0
    var sq: Float32
    if ifcc != 0:
        var psf = ps[unsafe_offset=gi]
        var cz = cosz[unsafe_offset=col]
        if cz > _f(0x3727C5AC):                                    # 1e-5
            var att = Float32(1.0) - powf_glibc(swr, _f(0x4059999A)) * Float32(0.75)
            var e = expf_glibc(-((shb * (psf * _f(0x3727C5AC))) / cz))
            swr = (cz * sha) * (e * att)
            var a = _f(0x3BB723EE) * swr                           # alpha_SWR
            sq = fsqrt(a * a + Float32(1.0))
        else:
            swr = 0.0
            sq = 1.0
    else:
        var a = swr * _f(0x3BB723EE)
        sq = fsqrt(a * a + Float32(1.0))
    var rt = _f(0x451D73B9) * t                                     # R * Ts
    var ets = expf_glibc((_f(0x47B98C00) * (t - Float32(303.0))) / rt)
    var den = expf_glibc((_f(0x48609C00) * (t - Float32(314.0))) / rt) + Float32(1.0)
    var eiso: Float32 = 0.0
    var nq = 0
    if hasiso != 0:
        var x = ((((_f(0x3BC33A45) * ef[unsafe_offset=ncol + col]) * swr) / sq) * ets) / den
        eiso = (x * ts) * (_f(0x41855555) * fiso)
        if Float32(0.0) > eiso:
            err[unsafe_offset=0] = NAT_ERR_BVOC
            return
        nq = 1
    var emono: Float32 = 0.0
    if hasmono != 0:
        var es = expf_glibc((t - Float32(303.0)) * _f(0x3DB851EC))  # 0.09
        var x = ((((_f(0x3BC33A45) * ef[unsafe_offset=3 * ncol + col]) * swr) / sq) * ets) / den
        emono = ((x + es * ef[unsafe_offset=2 * ncol + col]) * ts) * (_f(0x41055555) * fmono)
        if Float32(0.0) > emono:
            err[unsafe_offset=0] = NAT_ERR_BVOC
            return
    var nzn = Int(nzn32)
    var st = ncol * nzn
    var any = False
    for L in range(Int(nlev32)):
        var lf = levfr[unsafe_offset=L]
        if lf == Float32(0.0):
            continue
        var fzl = fz[unsafe_offset=L]
        if hasiso != 0:
            var b = col * nzn + L
            var m: Float32 = 0.0
            var z: Float32 = 0.0
            if eiso > Float32(0.0):
                m = lf * eiso
                z = fzl * m
                any = True
            val[unsafe_offset=b] = m
            val[unsafe_offset=b + st] = 0.0
            val[unsafe_offset=b + 2 * st] = 0.0
            val[unsafe_offset=b + 3 * st] = z
        if hasmono != 0:
            var b = (nq * 4 * ncol + col) * nzn + L
            var m: Float32 = 0.0
            var z: Float32 = 0.0
            if emono > Float32(0.0):
                m = lf * emono
                z = fzl * m
                any = True
            val[unsafe_offset=b] = m
            val[unsafe_offset=b + st] = 0.0
            val[unsafe_offset=b + 2 * st] = 0.0
            val[unsafe_offset=b + 3 * st] = z
    if any:
        flag[unsafe_offset=col] = 1


@always_inline
def _clamp01(x: Float32) -> Float32:
    """max(0., min(1., x)) as minss 1 then maxss 0."""
    var y = x if x < Float32(1.0) else Float32(1.0)
    return y if y > Float32(0.0) else Float32(0.0)


@always_inline
def wbd_coastal(f: GP, landfr: GP, gi: Int, dflt: Float32, div: Bool) -> Float32:
    """set_coastal_value as gfortran compiled it: its ixMeteo, iyMeteo are never set and the code
    takes them as 0, so the only "neighbour" is meteo cell 1 (unless it is the cell itself)."""
    var lfi = landfr[unsafe_offset=gi]
    var fi = f[unsafe_offset=gi]
    if not (_f(0x3F59999A) > lfi):                                   # 0.85
        return fi / _clamp01(lfi) if div else fi
    var l0 = landfr[unsafe_offset=0]
    if gi == 0 or l0 < _f(0x3F59999A):
        return dflt
    var s = f[unsafe_offset=0] / _clamp01(l0) if div else f[unsafe_offset=0]
    s = (Float32(0.0) + s) / Float32(1.0)
    if s > fi:
        return s
    if div:
        return fi / (lfi if lfi > Float32(0.0) else Float32(0.0))
    return fi


def wbd_kernel(ncol32: Int32, nzn32: Int32, nlev32: Int32, nsp32: Int32, ts: Float32, dx: GP, dy: GP,
               gidx: IP, smf: GP, w10: GP, snowf: GP, laif: GP, landfr: GP, e0f: GP, spf: GP,
               levfr: GP, fz: GP, val: GP, flag: IP):
    """compute_emission_for_wb_dust, SIMPLE_DUST with species moments, as gfortran computes it:
    saltation ((max(.02-snow,0)*50) * s^2) * (landfr' * s), s = max((-5 - 50 sm) + w10, 1.4);
    flux (ts*E0) * ((max(1.5-lai,0)*0.178/1.5) * saltation); per species
    ((dx*dy) * (levfr*flux)) * spf, spf = fluxPerModeNbr or density*fluxPerModeVol."""
    var col = Int(global_idx.x)
    var ncol = Int(ncol32)
    if col >= ncol:
        return
    flag[unsafe_offset=col] = 0
    var e0 = e0f[unsafe_offset=col]
    if _f(0x283424DC) > e0:                                          # 1e-14
        return
    var gi = Int(gidx[unsafe_offset=col])
    var lf = landfr[unsafe_offset=gi]
    if _f(0x3727C5AC) > lf:                                          # 1e-5
        return
    var sm: Float32
    var lai: Float32
    var sn: Float32
    if _f(0x3F733333) > lf:                                          # 0.95
        sm = wbd_coastal(smf, landfr, gi, _f(0x3E99999A), True)      # 0.3
        lai = wbd_coastal(laif, landfr, gi, Float32(2.0), False)
        sn = wbd_coastal(snowf, landfr, gi, Float32(0.0), False)
    else:
        sm = smf[unsafe_offset=gi]
        lai = laif[unsafe_offset=gi]
        sn = snowf[unsafe_offset=gi]
    if snowf[unsafe_offset=gi] > _f(0x3CA3D70A):                     # 0.02
        return
    if laif[unsafe_offset=gi] > Float32(1.5):
        return
    var s = (Float32(-5.0) - sm * Float32(50.0)) + w10[unsafe_offset=gi]
    if not (s > _f(0x3FB33333)):                                     # 1.4
        s = _f(0x3FB33333)
    var lc = _clamp01(lf)
    var sf = _f(0x3CA3D70A) - sn
    if not (sf > Float32(0.0)):
        sf = 0.0
    var salt = ((sf * Float32(50.0)) * (s * s)) * (lc * s)
    if not (salt > Float32(0.0)):
        return
    var vl = Float32(1.5) - lai
    if not (vl > Float32(0.0)):
        vl = 0.0
    var flux = (ts * e0) * ((vl * _f(0x3DF30783)) * salt)            # 0.178/1.5
    var dxy = dx[unsafe_offset=col] * dy[unsafe_offset=col]
    var nzn = Int(nzn32)
    var st = ncol * nzn
    var any = False
    for L in range(Int(nlev32)):
        var lv = levfr[unsafe_offset=L]
        if _f(0x358637BD) > abs(lv):                                 # 1e-6
            continue
        any = True
        var a = dxy * (lv * flux)
        var fzl = fz[unsafe_offset=L]
        for q in range(Int(nsp32)):
            var ft = a * spf[unsafe_offset=q]
            var b = (q * 4 * ncol + col) * nzn + L
            val[unsafe_offset=b] = ft
            val[unsafe_offset=b + st] = 0.0
            val[unsafe_offset=b + 2 * st] = 0.0
            val[unsafe_offset=b + 3 * st] = ft * fzl
    if any:
        flag[unsafe_offset=col] = 1
