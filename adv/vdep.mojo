# Dry deposition velocities on the GPU for the fast (float) mode of the vertical transport:
# get_Rs_2013 (surface resistances of the gases) and fu_get_vd with the KS2011 / KS2011_TF schemes.
# Plain float arithmetic: the results agree with SILAM to rounding, not bit for bit.

from std.math import exp, log, log10, sqrt, atan, cos
from max.gpu import global_idx

comptime GP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]

# per-column input (packed on the host from the meteo buffer, the photolysis attenuations and the sun)
comptime VI_T2 = 0
comptime VI_PS = 1
comptime VI_USTAR = 2
comptime VI_INVL = 3
comptime VI_LANDFR = 4
comptime VI_Z0 = 5
comptime VI_SHF = 6
comptime VI_PREC = 7
comptime VI_RH1 = 8          # relative humidity of the lowest meteo level (time-interpolated)
comptime VI_RH2M = 9
comptime VI_SNOW = 10
comptime VI_LAI = 11
comptime VI_GSTO = 12
comptime VI_TCC = 13
comptime VI_HVEG = 14
comptime VI_SM = 15
comptime VI_AATT = 16
comptime VI_CATT = 17
comptime VI_AATT0 = 18
comptime VI_CATT0 = 19
comptime VI_COSZA = 20
comptime NVDI = 21

# per depositing species (index idep)
comptime VS_KIND = 0         # 1 gas, 2 aerosol
comptime VS_H298 = 1
comptime VS_HTDEP = 2
comptime VS_F0 = 3
comptime VS_DIFF = 4         # molecular diffusivity in air
comptime VS_SPECIAL = 5      # 1 HNO3, 2 NH3, 3 SO2
comptime VS_DMM = 6
comptime VS_DELIQ = 7
comptime VS_DENS = 8
comptime VS_ALPHA = 9
comptime VS_BETA = 10
comptime VS_AERPOSS = 11
comptime NVDS = 12

# per-column intermediates
comptime VC_GNSS = 0
comptime VC_GNSO = 1
comptime VC_RNSNH3 = 2
comptime VC_LOWT = 3
comptime VC_FSNOW = 4
comptime VC_RSNOWS = 5
comptime VC_GSTO = 6         # after the light correction
comptime VC_ROUGH = 7        # rough fraction after the smooth-surface check
comptime VC_Z0 = 8
comptime VC_KINV = 9
comptime VC_DYNV = 10
comptime VC_SHVP = 11        # sensible-heat velocity plus
comptime VC_STICK = 12
comptime NVC = 13

comptime PI_F: Float32 = 3.14159265
comptime G_F: Float32 = 9.815
comptime BOLTZ: Float32 = 1.38e-23
comptime RA_DRY: Float32 = 287.04
comptime CP_DRY: Float32 = 1005.7


@always_inline
def psi(zl: Float32) -> Float32:
    var s = Float32(2.35) * (zl + abs(zl))
    var u = Float32(0.5) * (abs(zl) - zl)
    u = -Float32(4.0) * u / (Float32(2.65) * sqrt(u * sqrt(u)) + Float32(1.0))
    return s + u


@always_inline
def gsto_f_light(lai: Float32, aer_att: Float32, cld_att: Float32, aer_att_0: Float32, cld_att_0: Float32,
                 coszen: Float32, tcc: Float32, julian_day: Int32) -> Float32:
    if lai <= Float32(0.05):
        return 0.0
    comptime g_night: Float32 = 40.0
    comptime wm2_2uepar: Float32 = 0.45 * 4.57
    comptime fl: Float32 = 8e-3
    comptime gmax: Float32 = 200.0
    comptime cosa: Float32 = 0.5
    comptime toa: Float32 = 1361.0
    comptime rayl: Float32 = 0.95
    comptime dlai: Float32 = 0.05
    var tcc_eff = tcc
    var f_light: Float32 = 0.0
    if coszen > Float32(1e-5):
        var toa_scaling = Float32(1.0) + Float32(0.034) * cos(Float32(2.0) * PI_F * Float32(julian_day) / Float32(365.25))
        var idir_cloud: Float32 = 0.0
        var idif_cloud: Float32 = 0.0
        if tcc_eff > Float32(0.02):
            var ifull = cld_att * aer_att * toa_scaling * toa
            idir_cloud = cld_att_0 * aer_att_0 * toa_scaling * toa
            idif_cloud = ifull - idir_cloud
        else:
            tcc_eff = 0.0
        var idir_clear: Float32 = 0.0
        var idif_clear: Float32 = 0.0
        if tcc_eff < Float32(1.0):
            var ifull = aer_att * toa_scaling * toa
            var idir = aer_att_0 * toa_scaling * toa
            idif_clear = ifull - rayl * idir
            idir_clear = rayl * idir
        var fsun_clear: Float32 = 0.0
        var fshade_clear: Float32 = 0.0
        var fsun_cloud: Float32 = 0.0
        var fshade_cloud: Float32 = 0.0
        var parsun_clear = wm2_2uepar * idir_clear * cosa
        var parsun_cloud = wm2_2uepar * idir_cloud * cosa
        var laifrac: Float32 = 0.0
        while laifrac <= lai:
            var e = exp(-Float32(0.5) * laifrac)
            var parshade_clear = wm2_2uepar * idif_clear * e
            var parshade_cloud = wm2_2uepar * idif_cloud * e
            var sunfrac = exp(-Float32(0.5) * laifrac / coszen)
            fsun_clear += sunfrac * (Float32(1.0) - exp(-fl * (parsun_clear + parshade_clear))) * dlai
            fshade_clear += (Float32(1.0) - sunfrac) * (Float32(1.0) - exp(-fl * parshade_clear)) * dlai
            fsun_cloud += sunfrac * (Float32(1.0) - exp(-fl * (parsun_cloud + parshade_cloud))) * dlai
            fshade_cloud += (Float32(1.0) - sunfrac) * (Float32(1.0) - exp(-fl * parshade_cloud)) * dlai
            laifrac += dlai
        f_light = (Float32(1.0) - tcc_eff) * (fsun_clear + fshade_clear) + tcc_eff * (fsun_cloud + fshade_cloud)
        f_light = f_light / lai
    return max(g_night / gmax, f_light)


def vdcol_kernel(ncol: Int64, vin: GP, vc: GP, julian_day: Int32):
    """Column parts of get_Rs_2013 and fu_get_vd."""
    var col = Int(global_idx.x)
    if col >= Int(ncol):
        return
    var b = col * NVDI
    var o = col * NVC
    var z0 = vin[unsafe_offset=b + VI_Z0]
    var ustar = vin[unsafe_offset=b + VI_USTAR]
    var ps = vin[unsafe_offset=b + VI_PS]
    var t2m = vin[unsafe_offset=b + VI_T2]
    var t2c = t2m - Float32(273.15)
    var rh2m = vin[unsafe_offset=b + VI_RH2M]
    var sdepth = vin[unsafe_offset=b + VI_SNOW] * Float32(5.0)
    var lai = vin[unsafe_offset=b + VI_LAI]
    if lai < 0.0:
        lai = 0.0
    var gsto = vin[unsafe_offset=b + VI_GSTO]
    var landfr = vin[unsafe_offset=b + VI_LANDFR]
    var tcc = min(Float32(1.0), max(vin[unsafe_offset=b + VI_TCC], Float32(1e-2)))
    var hveg = vin[unsafe_offset=b + VI_HVEG]
    var sm = vin[unsafe_offset=b + VI_SM]
    if gsto > 0.0:
        gsto = gsto * gsto_f_light(lai, vin[unsafe_offset=b + VI_AATT], vin[unsafe_offset=b + VI_CATT],
                                   vin[unsafe_offset=b + VI_AATT0], vin[unsafe_offset=b + VI_CATT0],
                                   vin[unsafe_offset=b + VI_COSZA], tcc, julian_day)
    var canopy = hveg > Float32(2.0)
    var sai = lai + Float32(1.0) if canopy else lai
    var sdmax = max(hveg / Float32(10.0), Float32(0.01))
    var fsnow = min(max(Float32(2.0) * sdepth / sdmax, Float32(0.0)), Float32(1.0))
    var lowt = exp(Float32(0.2) * (-Float32(1.0) - t2c))
    lowt = max(Float32(1.0), min(Float32(2.0), lowt))
    var rsnows = Float32(70.0) * (Float32(2.0) - t2c)
    if t2c < -Float32(1.0):
        rsnows = 700.0
    rsnows = max(Float32(70.0), min(Float32(700.0), rsnows))
    comptime rsnowo: Float32 = 4000.0
    var rns_nh3: Float32
    var rns_so2: Float32
    if t2c > 0.0:
        var f1 = Float32(10.0) * log10(t2c + Float32(2.0)) * exp(Float32(100.0) * (Float32(1.0) - rh2m) / Float32(7.0))
        var f2 = Float32(48.0) * exp(-Float32(2.53))
        rns_nh3 = max(Float32(10.0), min(Float32(200.0), Float32(1.0 / 22.0) * f1 * f2))
        # alphaSNdep**0.3 with alphaSNdep = 1000
        rns_so2 = Float32(8.0) * Float32(7.943282347242815) * exp(-Float32(1.67) * log(rh2m))
        rns_so2 = max(Float32(10.0), min(Float32(1000.0), rns_so2))
    else:
        rns_nh3 = 500.0
        rns_so2 = 500.0
    var rinc: Float32 = 0.0
    if canopy:
        rinc = Float32(14.0) * sai * hveg / ustar
    # is_veg is always true in get_Rs_2013
    var gnss = (Float32(1.0) - fsnow) / (rns_so2 * lowt) + fsnow / rsnows
    var rgso0 = Float32(700.0) * exp(-max(Float32(0.0), Float32(0.45) - sm))
    var rgso = Float32(1.0) / ((Float32(1.0) - landfr) / Float32(1800.0) + landfr / rgso0)
    var gigso = (Float32(1.0) - fsnow) / rgso + fsnow / rsnowo
    var rigso = lowt / gigso + rinc
    var gnso = sai / (Float32(2500.0) * lowt) + Float32(1.0) / rigso
    vc[unsafe_offset=o + VC_GNSS] = gnss
    vc[unsafe_offset=o + VC_GNSO] = gnso
    vc[unsafe_offset=o + VC_RNSNH3] = rns_nh3
    vc[unsafe_offset=o + VC_LOWT] = lowt
    vc[unsafe_offset=o + VC_FSNOW] = fsnow
    vc[unsafe_offset=o + VC_RSNOWS] = rsnows
    vc[unsafe_offset=o + VC_GSTO] = gsto
    # fu_get_vd column part
    var airden = ps / (RA_DRY * t2m)
    var dynv = Float32(4.89032e-08) * (t2m - Float32(273.15)) + Float32(1.72558e-05)
    var kinv = dynv / airden
    var shvp = vin[unsafe_offset=b + VI_SHF] / (CP_DRY * airden * t2m * ustar)
    if z0 < Float32(1e-10):
        z0 = 1e-6
    var rough = landfr
    if z0 < Float32(3.0) * kinv / ustar:
        rough = 0.0
    vc[unsafe_offset=o + VC_ROUGH] = rough
    vc[unsafe_offset=o + VC_Z0] = z0
    vc[unsafe_offset=o + VC_KINV] = kinv
    vc[unsafe_offset=o + VC_DYNV] = dynv
    vc[unsafe_offset=o + VC_SHVP] = shvp
    vc[unsafe_offset=o + VC_STICK] = Float32(1.0) if vin[unsafe_offset=b + VI_PREC] > 0.0 else Float32(0.0)


@always_inline
def nutp(x: Float32) -> Float32:
    return Float32(0.4) * x * x * x / (x * x + Float32(200.0))


@always_inline
def il_(x: Float32) -> Float32:
    return -Float32(0.16667) * log(x * x - x + Float32(1.0)) + Float32(0.57735) * atan((Float32(2.0) * x - Float32(1.0)) * Float32(0.57735)) + \
           Float32(0.3333) * log(x + Float32(1.0))


@always_inline
def it_(x: Float32) -> Float32:
    return Float32(2.5) * log(x) - Float32(100.0) / (x * x)


@always_inline
def ex_step(fivd: Float32, v: Float32, r: Float32, mut zero: Bool) -> Float32:
    """FIvd after a layer of resistance r with drift velocity v (the repeated block of fu_vdplus_smooth)."""
    var ft = v * r
    if abs(ft) > Float32(0.001):
        if ft < -Float32(20.0):
            zero = True
            return fivd
        var e = exp(-ft)
        return fivd * e + (Float32(1.0) - e) / v
    return fivd + r


def vdplus_smooth(taup: Float32, sc: Float32, vsplus: Float32, rplus: Float32, rsplus: Float32, moplus: Float32,
                  zpmax: Float32) -> Float32:
    comptime zbuf: Float32 = 3.0
    comptime ztf: Float32 = 18.0
    comptime taultf: Float32 = 5.0
    var s = exp(Float32(0.3333) * log(sc))
    var zl = Float32(20.0) / s
    if zl > zbuf:
        if zl > zpmax:
            return Float32(1.0) / (rsplus + zpmax * sc)
        var ft = Float32(2.5) / sc
        var ft1 = exp(Float32(0.3333333) * log(ft * ft * ft / Float32(27.0) +
                      ft * (Float32(100.0) + Float32(5.0) * sqrt(Float32(8.0) * ft / Float32(27.0) + Float32(400.0)))))
        zl = ft1 + ft * ft / (Float32(9.0) * ft1) + Float32(0.333333) * ft
        ft = zl * zl / (zl * zl + Float32(200.0))
        ft = Float32(1.2) * ft - Float32(0.8) * ft * ft
        ft1 = Float32(1.0) / (sc * ft)
        ft = Float32(1.0) / sc
        var fivd = rsplus + (zl - ft1) * sc + Float32(0.333333) * ft1 * (
            Float32(1.0) / (ft + nutp(zl - ft1)) + Float32(4.0) / (ft + nutp(zl)) + Float32(1.0) / (ft + nutp(zl + ft1)))
        ft = it_(zpmax) - it_(zl + ft1) + Float32(2.5) * psi(zpmax * moplus)
        fivd = fivd + Float32(0.5) * (ft + abs(ft))
        return Float32(1.0) / fivd
    var r = Float32(7.92) * s * s * (il_(zl * s / Float32(7.92)) - il_(rplus * s / Float32(7.92)))
    r = Float32(0.5) * (r + abs(r))
    zl = Float32(0.5) * (rplus + zl + abs(rplus - zl))
    var r1 = it_(zbuf) - it_(zl)
    r = r + Float32(0.5) * (r1 + abs(r1))
    var zero = False
    var fivd = ex_step(rsplus, vsplus, r, zero)
    if zero:
        return 0.0
    var sgn = Float32(1.0) if vsplus >= 0.0 else -Float32(1.0)
    var v = Float32(0.81) * taup / (ztf - zbuf) / (Float32(1.0) + taup / taultf) * sgn + vsplus
    r = (it_(ztf) - it_(zbuf)) * (Float32(1.0) + taup / taultf)
    fivd = ex_step(fivd, v, r, zero)
    if zero:
        return 0.0
    if zpmax < ztf:
        return Float32(1.0) / fivd
    var ztf2 = min(Float32(2.0) * taup, zpmax)
    if ztf2 > ztf:
        v = Float32(0.4) + vsplus
        r = Float32(0.16667) * ((Float32(1.0) + taup / (Float32(0.5) * ztf)) / nutp(ztf) +
                                Float32(4.0) * (Float32(1.0) + taup / (Float32(0.25) * (ztf + ztf2))) / nutp(Float32(0.5) * (ztf + ztf2)) +
                                (Float32(1.0) + taup / (Float32(0.5) * ztf2)) / nutp(ztf2)) * (ztf2 - ztf)
        fivd = ex_step(fivd, v, r, zero)
        if zero:
            return 0.0
    else:
        ztf2 = ztf
    r = it_(zpmax) - it_(ztf2) + Float32(2.5) * psi(zpmax * moplus)
    r = Float32(0.5) * (r + abs(r))
    fivd = ex_step(fivd, vsplus, r, zero)
    if zero:
        return 0.0
    return Float32(1.0) / fivd


def vdplus_rough(st: Float32, sc: Float32, vsplus: Float32, dpa: Float32, rsplus: Float32, restar: Float32,
                 moplus: Float32, zz0: Float32) -> Float32:
    comptime stcr: Float32 = 0.15
    comptime utus: Float32 = 3.0
    var re12 = sqrt(restar)
    var vdif = Float32(1.0) / (rsplus + Float32(0.5) * re12 * exp(Float32(0.6666667) * log(sc)))
    var vint = Float32(80.0) * dpa * dpa * re12
    var vimp: Float32 = 0.0
    var impar = st - Float32(1.0) / (utus * re12) - stcr
    if impar > 0.0:
        vimp = Float32(2.0) / utus * exp(-Float32(0.1) / impar - Float32(1.0) / sqrt(impar))
    var ft = vdif + vint + vimp + vsplus
    if ft <= 0.0:
        return 1e-6
    var fivd = Float32(1.0) / ft
    var ra = Float32(2.5) * (log(zz0) + psi(zz0 * moplus))
    ra = Float32(0.5) * (ra + abs(ra))
    ft = vsplus * ra
    if abs(ft) > Float32(0.001):
        if ft > Float32(10.0):
            fivd = Float32(1.0) / vsplus
        elif ft < -Float32(10.0):
            return 1e-6
        else:
            var e = exp(-ft)
            fivd = fivd * e + (Float32(1.0) - e) / vsplus
    else:
        fivd = fivd + ra
    return Float32(1.0) / fivd


def vdsp_kernel(nt: Int64, nsrc32: Int32, ndep32: Int32, nz32: Int32, ncf32: Int32, vin: GP, vc: GP, vsp: GP,
                colf: GP, m1: GP, zref: GP, vd: GP, tf32: Int32, tsign: Float32):
    """Rs (get_Rs_2013) and vd (fu_get_vd, KS2011[_TF]) for every (column, depositing species, source)."""
    var t = Int(global_idx.x)
    if t >= Int(nt):
        return
    var nsrc = Int(nsrc32)
    var ndep = Int(ndep32)
    var src = t % nsrc
    var r = t // nsrc
    var idep = r % ndep
    var col = r // ndep
    var z = zref[unsafe_offset=t]
    if not (z >= 0.0):
        vd[unsafe_offset=t] = -1.0
        return
    var b = col * NVDI
    var o = col * NVC
    var p = idep * NVDS
    var kind = Int(vsp[unsafe_offset=p + VS_KIND])
    var t2 = vin[unsafe_offset=b + VI_T2]
    var ps = vin[unsafe_offset=b + VI_PS]
    var ustar = vin[unsafe_offset=b + VI_USTAR]
    var invl = vin[unsafe_offset=b + VI_INVL]
    var kinv = vc[unsafe_offset=o + VC_KINV]
    var rs: Float32 = 0.0
    var sc: Float32
    var tauplus: Float32 = 0.0
    var vsplus: Float32 = 0.0
    var rplus: Float32 = 0.0
    var rsplus: Float32 = 0.0
    var vtfplus: Float32 = 0.0
    if kind == 1:
        # ---- get_Rs_2013 for this gas
        var h298 = vsp[unsafe_offset=p + VS_H298]
        if h298 < 0.0:
            vd[unsafe_offset=t] = -1.0
            return
        var special = Int(vsp[unsafe_offset=p + VS_SPECIAL])
        var t2c = t2 - Float32(273.15)
        if special == 1:
            rs = max(Float32(10.0), -Float32(2.0) * t2c)
        else:
            var hstar = h298 * exp(vsp[unsafe_offset=p + VS_HTDEP] * (Float32(1.0) / t2 - Float32(1.0 / 298.0)))
            var drx = vsp[unsafe_offset=p + VS_DIFF] / Float32(2.178e-5)
            var f0 = vsp[unsafe_offset=p + VS_F0]
            var lowt = vc[unsafe_offset=o + VC_LOWT]
            var fsnow = vc[unsafe_offset=o + VC_FSNOW]
            var gns: Float32
            if special == 2:
                gns = (Float32(1.0) - fsnow) / (vc[unsafe_offset=o + VC_RNSNH3] * lowt) + fsnow / vc[unsafe_offset=o + VC_RSNOWS]
            else:
                gns = hstar * Float32(0.67e-5) * vc[unsafe_offset=o + VC_GNSS] + f0 * vc[unsafe_offset=o + VC_GNSO]
            var gmes = Float32(3.3e-4) * Float32(1.01e5) * hstar + Float32(100.0) * f0
            var lai = max(vin[unsafe_offset=b + VI_LAI], Float32(0.0))
            var gs = vc[unsafe_offset=o + VC_GSTO]
            var ft = max(lai * drx * gs * gmes / (gmes + drx * gs) + gns, Float32(1e-10))
            rs = Float32(1.0) / ft
            if special == 3:
                comptime mmrsat: Float32 = 10.0e-6 / 1.2 / 0.064
                var ncf = Int(ncf32)
                var msum: Float32 = 0.0
                for s in range(nsrc):
                    msum += m1[unsafe_offset=col * nsrc + s]
                var mmr = msum / colf[unsafe_offset=col * ncf + Int(nz32) + 1]
                rs = rs * (mmr + mmrsat) / mmrsat
        sc = kinv / vsp[unsafe_offset=p + VS_DIFF]
        rsplus = rs * ustar
    else:
        # ---- particles
        var rough0 = vc[unsafe_offset=o + VC_ROUGH]
        var hum: Float32 = 0.99
        if rough0 > Float32(0.5):
            hum = vin[unsafe_offset=b + VI_RH1]
        var gf: Float32 = 1.0
        var wdens: Float32 = 0.0
        if vsp[unsafe_offset=p + VS_AERPOSS] != 0.0:
            var deliq = vsp[unsafe_offset=p + VS_DELIQ]
            var beta = vsp[unsafe_offset=p + VS_BETA]
            var alpha = vsp[unsafe_offset=p + VS_ALPHA]
            if hum < deliq:
                wdens = vsp[unsafe_offset=p + VS_DENS]
            elif hum <= Float32(0.98):
                gf = alpha * exp(Float32(0.333333333333) * log((beta - hum) / (Float32(1.0) - hum)))
                var f = Float32(1.0) / (gf * gf * gf)
                wdens = vsp[unsafe_offset=p + VS_DENS] * f + Float32(1000.0) * (Float32(1.0) - f)
            else:
                var c = exp(Float32(0.3333333333333) * log(beta - Float32(0.98)))
                var c2 = exp(Float32(0.6666666667) * log(beta - Float32(0.98)))
                if hum <= Float32(1.03):
                    gf = alpha * (Float32(3.684) * c + Float32(61.4) * (hum - Float32(0.98)) * (beta - Float32(1.0)) / c2)
                else:
                    gf = alpha * (Float32(3.684) * c + Float32(8.6) * (beta - Float32(1.0)) / c2)
                wdens = 1000.0
        var dwet = gf * vsp[unsafe_offset=p + VS_DMM]
        var lam = Float32(2.37e-5) * t2 / ps
        var kn = Float32(2.0) * lam / dwet
        var cun = Float32(1.0) + kn * (Float32(1.257) + Float32(0.4) * exp(-Float32(1.1) * kn))
        var dynv = vc[unsafe_offset=o + VC_DYNV]
        var diff = BOLTZ * t2 * cun / (Float32(3.0) * PI_F * dynv * dwet)
        var tau = dwet * dwet * wdens * cun / (Float32(18.0) * dynv)
        comptime fprm: Float32 = 0.7
        comptime fkgkp: Float32 = 0.02
        vtfplus = -vc[unsafe_offset=o + VC_SHVP] * fprm * Float32(2.0) * cun * Float32(1.17) * (fkgkp + Float32(2.18) * kn) / \
                  (Float32(1.0) + Float32(3.0) * Float32(1.14) * kn) / (Float32(1.0) + Float32(2.0) * fkgkp + Float32(2.0) * Float32(2.18) * kn) * tsign
        sc = kinv / diff
        tauplus = tau * ustar * ustar / kinv
        vsplus = tau * G_F / ustar * tsign
        rplus = Float32(0.5) * dwet * ustar / kinv
    # ---- KS2011 / KS2011_TF
    var rough = vc[unsafe_offset=o + VC_ROUGH]
    var z0 = vc[unsafe_offset=o + VC_Z0]
    var corr: Float32 = vtfplus if tf32 != 0 else Float32(0.0)
    var vds: Float32 = 0.0
    var vdr: Float32 = 0.0
    if rough < Float32(1.0):
        var zs = kinv / ustar
        vds = (Float32(1.0) - rough) * ustar * vdplus_smooth(tauplus, sc, vsplus + corr, rplus, rsplus, invl * zs, z / zs)
        if not (vds >= 0.0):
            vds = (Float32(1.0) - rough) * ustar if z < zs else Float32(0.0)
    corr = Float32(0.5) * (corr + abs(corr))
    if rough > 0.0:
        comptime ascale: Float32 = 2e-3
        var re = ascale * ustar / kinv
        var st = Float32(2.0) * tauplus / re * vc[unsafe_offset=o + VC_STICK]
        var dpa = Float32(2.0) * rplus / re
        vdr = rough * ustar * vdplus_rough(st, sc, vsplus + corr, dpa, rsplus, re, invl * z0, max(z / z0, Float32(1.0)))
        if not (vdr >= 0.0):
            vdr = 0.0
    vd[unsafe_offset=t] = vds + vdr
