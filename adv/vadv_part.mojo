

# =============================================================================================== VERTICAL
# adv_diffusion_vertical_v5 (advection with settling + vertical diffusion + dry deposition) on GPU.
# One thread per (species, source, group of VG columns); the column arrays live in thread-local memory.
# The species-independent column parameters (winds, air masses, densities, pressures, meteo resistances)
# are prepared by SILAM on the CPU (same expressions), as are the surface resistances and the deposition
# velocities: those need the CPU's meteo/land-use machinery and depend on the species' centre of mass
# in the lowest layer, so the step runs in two phases:
#   phase 1: load + get_linestuff_from_mm; if advection goes first: boundaries + advection (result stashed
#            in the output map set); returns z_ref = dh1*(0.5 + zCM(1)) of depositing species and the
#            lowest-layer masses of depositing gases (for the SO2 co-deposition Rs).
#   host:    get_Rs_2013 + fu_get_vd per column (original Fortran).
#   phase 2: diffusion with dry deposition (+ advection if diffusion goes first) and the write-back.
# The float expressions follow the gfortran -O3 -ffast-math code of the CPU build (checked in the
# disassembly), e.g. B = (x+ + x-) + 1, Q = (...) * (1/den), settling C*(1/18/mu).

comptime NZMAX = 16                 # max dispersion levels (thread-local arrays)
comptime NZ2 = NZMAX + 2
comptime VG = 8                     # columns per thread

comptime NVP = 5                    # partial sums: garbage, bottom in, top in, bottom out, top out
comptime NSPI = 5                   # species int table: top boundary index, dep index, gas index, settles, aerosol possible
comptime NSPF = 6                   # species float table: thr, massmean_d, deliq, dry density, alpha, beta

comptime VE_CM_FIXED = 0
comptime VE_CM_BAD = 1
comptime VE_BND_NEG = 2
comptime VE_SLAB_NEG = 3
comptime VE_ZC_MSG = 4
comptime VE_ZC_BAD = 5
comptime VE_CB = 6
comptime VE_BOTTOM = 7              # "Gotcha bottom mass"
comptime VE_CMOUT = 8               # trislab ifCMout: wrong CM at output
comptime VE_DIFF_B = 9              # make_diffusion_passengers: B <= 0
comptime VE_DIFF_MASS = 10          # make_diffusion_passengers: mass not conserved
comptime VE_R_NEG = 11              # prepareDiffColumnPressure: resistance < 0
comptime VE_STRANGE_CM = 12         # write-back: strange X/Y/Z position (clamped to 0.499)
comptime VE_LEVMET = 13             # meteo level search ran out of the column
comptime NVERR = 14

comptime REAL_MISSING: Float32 = -999998980358144.0


struct VCol(TrivialRegisterPassable):
    """Thread-local column arrays."""
    var pin: UP      # [3][NZ2] passengers in: mass, x moment, y moment (levels 0..nz+1)
    var pout: UP     # [3][NZ2]
    var cm: UP       # [NZ2] z centre of mass in (cm_line), levels 1..nz
    var mo: UP       # [NZ2] z moment/CM out (moment_line_out)
    var w: UP        # [NZ2] windRightTmp 0..nz
    var pt: UP       # [NZ2] passtime scratch for cb_fwd
    var rr: UP       # [NZ2] rho_over_R 0..nz
    var xr: DP       # [NZ2] cell boundaries
    var xa: DP       # [NZ2] advected boundaries
    var da: DP       # [NZ2] A
    var db: DP       # [NZ2] B
    var dc: DP       # [NZ2] C
    var dp: DP       # [NZ2] P
    var dq: DP       # [3][NZ2] Q

    @always_inline
    def __init__(out self, pin: UP, pout: UP, cm: UP, mo: UP, w: UP, pt: UP, rr: UP, xr: DP, xa: DP,
                 da: DP, db: DP, dc: DP, dp: DP, dq: DP):
        self.pin = pin
        self.pout = pout
        self.cm = cm
        self.mo = mo
        self.w = w
        self.pt = pt
        self.rr = rr
        self.xr = xr
        self.xa = xa
        self.da = da
        self.db = db
        self.dc = dc
        self.dp = dp
        self.dq = dq


@always_inline
def vset_flag(err: IP, k: Int):
    err[unsafe_offset=k] = 1


@always_inline
def wet_particle(aer: Bool, rh: Float32, deliq: Float32, dens: Float32, alpha: Float32, beta: Float32
                 ) -> Tuple[Float32, Float32]:
    """materials fu_wet_particle_simple as compiled (cbrtf; (b-0.98)**(2/3) = cbrt^2)."""
    if not aer:
        return (Float32(1.0), Float32(0.0))
    if not (rh >= deliq):
        return (Float32(1.0), dens)
    if Float32(0.98) >= rh:
        var c = cbrtf_glibc((beta - rh) / (Float32(1.0) - rh))
        var gf = c * alpha
        var f = Float32(1.0) / ((gf * gf) * gf)
        return (gf, f * dens + (Float32(1.0) - f) * Float32(1000.0))
    var c = cbrtf_glibc(beta - Float32(0.98))
    var c2 = c * c
    var t4 = c * Float32(3.684)
    var gf: Float32
    if Float32(1.03) >= rh:
        gf = ((((rh - Float32(0.98)) * Float32(61.4)) * (beta - Float32(1.0))) / c2 + t4) * alpha
    else:
        gf = (((beta - Float32(1.0)) * Float32(8.6)) / c2 + t4) * alpha
    return (gf, Float32(1000.0))


@always_inline
def settling_pa(t: Float32, p: Float32, rho_lev: Float32, rh: Float32, dmm: Float32, aer: Bool, deliq: Float32,
                dens: Float32, alpha: Float32, beta: Float32) -> Float32:
    """get_settling_motion_species for one aerosol species and level, ifPressure = .true. (Pa/s)."""
    var mu = (t - Float32(273.15)) * Float32(4.89032e-08) + Float32(1.72558e-05)
    var b = mu * Float32(18.0)
    var bb4 = (b * b) * Float32(9.999999747378752e-05)
    var rmu = Float32(0.0555555559694767) / mu
    var rho_air = p / (Float32(287.04) * t)
    var ra = rho_air * Float32(0.45)
    var tk = t * Float32(2.18e-05)
    var wp = wet_particle(aer, rh, deliq, dens, alpha, beta)
    var dpw = dmm * wp[0]
    var a = ra * dpw
    var c = -((wp[1] * Float32(7.36125)) * (dpw * dpw))
    var ca = c * a
    var vs: Float32
    if bb4 > abs(ca):
        var lod = tk / (dpw * p)
        var e = expf_glibc(-(Float32(0.55) / lod))
        var fcun = (lod + lod) * (e * Float32(0.4) + Float32(1.26)) + Float32(1.0)
        vs = -(fcun * (c * rmu))
    else:
        var det = b * b - ca * Float32(4.0)
        vs = ((fsqrt(det) - b) * Float32(0.5)) / a
    return vs * (Float32(9.815) * rho_lev)


@always_inline
def vtrislab(v: VCol, n: Int, istart: Int, iend: Int, haveneg: Bool, thr: Float32, err: IP):
    """advect_mass_trislab, ifLoop = .false., nPass = 2, cmrelax = 1, ifCMout = .true.
    pin/cm -> pout/mo with v.xr (lineParams) and v.xa (lineParamsAdvected)."""
    var fzc_max: Float64 = 1.0 / 6.0
    var dm = drop_mass()
    var xr = v.xr
    var xa = v.xa
    for i in range(1, n + 1):
        v.mo[unsafe_offset=i] = 0.0
    for r in range(3):
        for i in range(n + 2):
            v.pout[unsafe_offset=r * NZ2 + i] = 0.0
    var ix = istart
    while ix <= iend:
        if abs(v.pin[unsafe_offset=ix]) < dm:
            ix += 1
            continue
        break
    if ix > iend:
        return
    var ixto = 0
    if ix == 0:
        var ss = xa[unsafe_offset=0] - xr[unsafe_offset=0]
        ixto = 1
        while ixto <= n and ss > xr[unsafe_offset=ixto] - xr[unsafe_offset=0]:
            var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
            var f = dxt / ss
            for r in range(3):
                v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(f * Float64(v.pin[unsafe_offset=r * NZ2]))
            ixto += 1
        var ft = xa[unsafe_offset=0] - xr[unsafe_offset=ixto - 1]
        var f = ft / ss
        for r in range(3):
            v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(f * Float64(v.pin[unsafe_offset=r * NZ2]))
        var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
        v.mo[unsafe_offset=ixto] = Float32((f32lit(-0.5) * (1.0 - ft / dxt)) * Float64(v.pout[unsafe_offset=ixto]))
        ix = 1
    var xn = xr[unsafe_offset=n]
    var ilast = min(iend, n)
    while ix <= ilast:
        var m = v.pin[unsafe_offset=ix]
        if m == 0.0:
            ix += 1
            continue
        var p1 = v.pin[unsafe_offset=NZ2 + ix]
        var p2 = v.pin[unsafe_offset=2 * NZ2 + ix]
        var fzc = Float64(v.cm[unsafe_offset=ix] * Float32(1.0))
        if abs(fzc) >= 0.5:
            vset_flag(err, VE_ZC_MSG)
            if haveneg:
                fzc = 0.0
            else:
                if abs(fzc) < 0.5001:
                    fzc = f32lit(0.999) * fzc
                else:
                    vset_flag(err, VE_ZC_BAD)
                    return
        if not (abs(fzc) < fzc_max):
            fzc = -fzc_max if fzc < 0.0 else fzc_max
        var bl_abs = xa[unsafe_offset=ix - 1]
        var br_abs = xa[unsafe_offset=ix]
        var ss = br_abs - bl_abs
        var mmrl = 1.0 - 6.0 * fzc
        var alpha = 12.0 * fzc
        if bl_abs >= xn:
            ixto = n + 1
            v.pout[unsafe_offset=n + 1] = v.pout[unsafe_offset=n + 1] + m
            v.pout[unsafe_offset=NZ2 + n + 1] = v.pout[unsafe_offset=NZ2 + n + 1] + p1
            v.pout[unsafe_offset=2 * NZ2 + n + 1] = v.pout[unsafe_offset=2 * NZ2 + n + 1] + p2
            ix += 1
            continue
        var bl_tmp = bl_abs
        while ixto <= n:
            if bl_tmp < xr[unsafe_offset=ixto]:
                break
            ixto += 1
        if not (ss > DROP_FRACTION * (xr[unsafe_offset=ix] - xr[unsafe_offset=ix - 1])):
            if not (ss >= 0.0):
                vset_flag(err, VE_SLAB_NEG)
            v.pout[unsafe_offset=ixto] = v.pout[unsafe_offset=ixto] + m
            v.pout[unsafe_offset=NZ2 + ixto] = v.pout[unsafe_offset=NZ2 + ixto] + p1
            v.pout[unsafe_offset=2 * NZ2 + ixto] = v.pout[unsafe_offset=2 * NZ2 + ixto] + p2
            if ixto >= 1 and ixto <= n:
                var geo = ((br_abs + bl_abs) - xr[unsafe_offset=ixto - 1]) - xr[unsafe_offset=ixto]
                var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
                v.mo[unsafe_offset=ixto] = Float32(Float64(v.mo[unsafe_offset=ixto]) +
                                                   (Float64(m * Float32(0.5)) * geo) / dxt)
            ix += 1
            continue
        while br_abs > xr[unsafe_offset=ixto]:
            var br_tmp = xr[unsafe_offset=ixto]
            var ss1 = (br_tmp - bl_tmp) / ss
            var ft = (mmrl + (f32lit(0.5) * alpha) * ss1) * ss1
            v.pout[unsafe_offset=ixto] = Float32(Float64(v.pout[unsafe_offset=ixto]) + Float64(m) * ft)
            v.pout[unsafe_offset=NZ2 + ixto] = Float32(Float64(v.pout[unsafe_offset=NZ2 + ixto]) + Float64(p1) * ft)
            v.pout[unsafe_offset=2 * NZ2 + ixto] = Float32(Float64(v.pout[unsafe_offset=2 * NZ2 + ixto]) +
                                                           Float64(p2) * ft)
            if ixto > 0:
                var fo = (bl_tmp - 0.5 * (xr[unsafe_offset=ixto] + xr[unsafe_offset=ixto - 1])) / ss
                var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
                var inner = (ss1 * (div_rn(ss1 * alpha, 3.0, RTHIRD) + f32lit(0.5) * mmrl +
                             (f32lit(0.5) * alpha) * fo) + mmrl * fo)
                v.mo[unsafe_offset=ixto] = Float32(Float64(v.mo[unsafe_offset=ixto]) +
                                                   ((Float64(m) * (br_tmp - bl_tmp)) * inner) / dxt)
            mmrl = mmrl + alpha * ss1
            bl_tmp = xr[unsafe_offset=ixto]
            ixto += 1
            if ixto > n:
                break
        var br_tmp = br_abs
        if ss == 0.0:
            ix += 1
            continue
        var ss1 = (br_tmp - bl_tmp) / ss
        var ft = (mmrl + (f32lit(0.5) * alpha) * ss1) * ss1
        v.pout[unsafe_offset=ixto] = Float32(Float64(v.pout[unsafe_offset=ixto]) + Float64(m) * ft)
        v.pout[unsafe_offset=NZ2 + ixto] = Float32(Float64(v.pout[unsafe_offset=NZ2 + ixto]) + Float64(p1) * ft)
        v.pout[unsafe_offset=2 * NZ2 + ixto] = Float32(Float64(v.pout[unsafe_offset=2 * NZ2 + ixto]) +
                                                       Float64(p2) * ft)
        if ixto <= n and ixto > 0:
            var fo = (bl_tmp - 0.5 * (xr[unsafe_offset=ixto] + xr[unsafe_offset=ixto - 1])) / ss
            var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
            var inner = ss1 * (ss1 * (div_rn(ss1 * alpha, 3.0, RTHIRD) + 0.5 * (mmrl + alpha * fo)) + mmrl * fo)
            v.mo[unsafe_offset=ixto] = Float32(Float64(v.mo[unsafe_offset=ixto]) + ((Float64(m) * inner) * ss) / dxt)
        ix += 1

    # right (top) boundary
    if v.pin[unsafe_offset=n + 1] != 0.0:
        var ss = xr[unsafe_offset=n] - xa[unsafe_offset=n]
        while ixto <= n:
            if xa[unsafe_offset=n] < xr[unsafe_offset=ixto]:
                break
            ixto += 1
        if ixto <= n:
            var ft = xr[unsafe_offset=ixto] - xa[unsafe_offset=n]
            var f = ft / ss
            for r in range(3):
                v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(Float64(v.pout[unsafe_offset=r * NZ2 + ixto]) +
                                                               f * Float64(v.pin[unsafe_offset=r * NZ2 + n + 1]))
            var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
            v.mo[unsafe_offset=ixto] = Float32(Float64(v.mo[unsafe_offset=ixto]) +
                                               (((f32lit(0.5) * (1.0 - ft / dxt)) * ft) / ss) *
                                               Float64(v.pin[unsafe_offset=n + 1]))
            ixto += 1
            while ixto <= n:
                dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
                var g = dxt / ss
                for r in range(3):
                    v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(g * Float64(v.pin[unsafe_offset=r * NZ2 + n + 1]))
                ixto += 1

    # ifCMout: moments to centres of mass
    for i in range(1, n + 1):
        var fm = v.pout[unsafe_offset=i]
        if abs(fm) > thr:
            var c = v.mo[unsafe_offset=i] / fm
            if abs(c) > Float32(0.4999):
                if haveneg:
                    c = 0.0
                elif abs(c) < Float32(0.5001):
                    c = Float32(-0.499) if c < 0.0 else Float32(0.499)
                else:
                    vset_flag(err, VE_CMOUT)
            v.mo[unsafe_offset=i] = c
        else:
            v.mo[unsafe_offset=i] = 0.0


@always_inline
def vcellbounds(v: VCol, colf: GP, cb: Int, n: Int, tsign: Float32, vs: UP, settle: Bool, fwfac: Float32,
                abs_sec: Float32, err: IP):
    """advect_cellboundaries for the column: w = timeSign*(wind_right + vSettling)."""
    v.xr[unsafe_offset=0] = 0.0
    for i in range(1, n + 1):
        v.xr[unsafe_offset=i] = v.xr[unsafe_offset=i - 1] + Float64(colf[unsafe_offset=cb + n + i])
    for i in range(n + 1):
        var wr = colf[unsafe_offset=cb + i]
        if settle:
            wr = wr + vs[unsafe_offset=i]
        v.w[unsafe_offset=i] = tsign * wr
    var wg = rebind[GP](v.w)
    var pg = rebind[GP](v.pt)
    if fwfac > -1.0:
        if cb_fwd(wg, 0, n, False, Float32(0.0), fwfac + Float32(1.0), v.xr, v.xa, pg, 0, abs_sec) != 0:
            vset_flag(err, VE_CB)
    else:
        for i in range(n + 1):
            v.xa[unsafe_offset=i] = v.xr[unsafe_offset=i]
    # fwfac < 1 would need xr_from /= xr (not supported: the host refuses it)


@always_inline
def vdiffuse(v: VCol, prow: UP, cmd: UP, colf: GP, cold: DP, cb: Int, db: Int, n: Int, nzm: Int,
             pm: UP, sec_abs: Float32, vd: Float32, cmrel: Bool, err: IP) -> Float32:
    """Vertical diffusion of the 3 passenger rows prow[r*NZ2 + 0..nz] (mass and the x, y moments) with the
    z centres of mass cmd (relaxed here if cmrel). vd < -0.5: no dry deposition. Returns passDiff(0,0)."""
    var o_rho = 2 * n + 1
    var o_gdp = 3 * n + 2
    var o_cmr = 4 * n + 2
    var o_rd = 7 * n + 2
    for r in range(3):
        prow[unsafe_offset=r * NZ2] = 0.0
    for r in range(1, 3):
        prow[unsafe_offset=r * NZ2 + n + 1] = 0.0
    if cmrel:
        for i in range(1, n + 1):
            cmd[unsafe_offset=i] = colf[unsafe_offset=cb + o_cmr + i - 1] * cmd[unsafe_offset=i]
    # ---- prepareDiffColumnPressure
    var rr = v.rr
    var ilm = 1
    var rs: Float32 = 0.0
    var pprev = Float64(pm[unsafe_offset=0])
    var frac: Float32 = 1.0
    var rhoprev = colf[unsafe_offset=cb + o_rho + 1]
    for il in range(1, n + 1):
        var c = cmd[unsafe_offset=il]
        var pcm = cold[unsafe_offset=db + il] * Float64(c + Float32(0.5)) + \
                  cold[unsafe_offset=db + il - 1] * Float64(Float32(0.5) - c)
        while Float64(pm[unsafe_offset=ilm]) > pcm:
            rs = rs + colf[unsafe_offset=cb + o_rd + ilm] * frac
            pprev = Float64(pm[unsafe_offset=ilm])
            frac = 1.0
            ilm += 1
            if ilm > nzm + 1:
                vset_flag(err, VE_LEVMET)
                ilm = nzm + 1
                break
        frac = Float32((pcm - pprev) / Float64(pm[unsafe_offset=ilm] - pm[unsafe_offset=ilm - 1]))
        rs = colf[unsafe_offset=cb + o_rd + ilm] * frac + rs
        if not (rs > 0.0):
            if not (rs == 0.0):
                vset_flag(err, VE_R_NEG)
            rs = Float32(0.009999999776482582)
        var rho_l = colf[unsafe_offset=cb + o_rho + il]
        rr[unsafe_offset=il - 1] = ((rhoprev + rho_l) * Float32(0.5)) / rs
        rhoprev = rho_l
        rs = 0.0
        pprev = pcm
        frac = Float32((Float64(pm[unsafe_offset=ilm]) - pcm) / Float64(pm[unsafe_offset=ilm] - pm[unsafe_offset=ilm - 1]))
    rr[unsafe_offset=n] = 0.0
    var om_max = Float32(1.0) / sec_abs
    var om_lim = Float32(25.0) / sec_abs
    for il in range(1, n):
        var ft = colf[unsafe_offset=cb + o_gdp + il - 1] + colf[unsafe_offset=cb + o_gdp + il]
        var myo = rr[unsafe_offset=il] * ft
        if myo > om_lim:
            rr[unsafe_offset=il] = om_lim / ft
            myo = om_lim
        om_max = max(om_max, myo)
    var xo = (sec_abs + sec_abs) * om_max
    var hx = Float32(0.4999999701976776)
    var nst = Int(xo + (hx if xo >= 0.0 else -hx))
    nst = min(nst, 5)
    # ---- dry deposition
    var ilmin = 1
    if vd >= Float32(-0.5):
        ilmin = 0
    else:
        vd = 0.0
    rr[unsafe_offset=0] = vd * colf[unsafe_offset=cb + o_rho]
    rr[unsafe_offset=n] = 0.0
    # ---- make_diffusion_passengers
    var tau = Float64(sec_abs / Float32(max(1, nst)))
    var xmc: Float64 = 0.0
    var xpp: Float64 = 0.0
    for il in range(ilmin, n):
        var t = Float64(rr[unsafe_offset=il]) * tau
        var g0 = Float64(colf[unsafe_offset=cb + o_gdp + il - 1]) if il >= 1 else 0.0
        var g1 = Float64(colf[unsafe_offset=cb + o_gdp + il])
        var xpc = g0 * t
        var xmn = g1 * t
        v.da[unsafe_offset=il] = -xpp
        var bsum = xpc + xmc
        if not (bsum > -1.0):
            vset_flag(err, VE_DIFF_B)
        v.db[unsafe_offset=il] = bsum + 1.0
        v.dc[unsafe_offset=il] = -xmn
        xmc = xmn
        xpp = xpc
    v.da[unsafe_offset=n] = -xpp
    v.db[unsafe_offset=n] = xmc + 1.0
    v.dc[unsafe_offset=n] = 0.0
    var mb: Float64 = 0.0
    var mba: Float64 = 0.0
    for il in range(ilmin, n + 1):
        mb += Float64(prow[unsafe_offset=il])
        mba += Float64(abs(prow[unsafe_offset=il]))
    for _ in range(nst):
        var rb = 1.0 / v.db[unsafe_offset=ilmin]
        v.dp[unsafe_offset=ilmin] = -(v.dc[unsafe_offset=ilmin] / v.db[unsafe_offset=ilmin])
        for r in range(3):
            v.dq[unsafe_offset=r * NZ2 + ilmin] = Float64(prow[unsafe_offset=r * NZ2 + ilmin]) * rb
        for i in range(ilmin, n - 1):
            var den = v.dp[unsafe_offset=i] * v.da[unsafe_offset=i + 1] + v.db[unsafe_offset=i + 1]
            v.dp[unsafe_offset=i + 1] = -(v.dc[unsafe_offset=i + 1] / den)
            var rd = 1.0 / den
            for r in range(3):
                v.dq[unsafe_offset=r * NZ2 + i + 1] = (Float64(prow[unsafe_offset=r * NZ2 + i + 1]) -
                                                      v.dq[unsafe_offset=r * NZ2 + i] * v.da[unsafe_offset=i + 1]) * rd
        var rl = 1.0 / (v.dp[unsafe_offset=n - 1] * v.da[unsafe_offset=n] + v.db[unsafe_offset=n])
        for r in range(3):
            v.dq[unsafe_offset=r * NZ2 + n] = (Float64(prow[unsafe_offset=r * NZ2 + n]) -
                                              v.dq[unsafe_offset=r * NZ2 + n - 1] * v.da[unsafe_offset=n]) * rl
            prow[unsafe_offset=r * NZ2 + n] = Float32(v.dq[unsafe_offset=r * NZ2 + n])
        var i = n - 1
        while i >= ilmin:
            for r in range(3):
                prow[unsafe_offset=r * NZ2 + i] = Float32(v.dq[unsafe_offset=r * NZ2 + i] + v.dp[unsafe_offset=i] *
                                                          Float64(prow[unsafe_offset=r * NZ2 + i + 1]))
            i -= 1
    var ma: Float64 = 0.0
    for il in range(ilmin, n + 1):
        ma += Float64(prow[unsafe_offset=il])
    if not (abs(ma - mb) <= mba * 1.0e-4):
        vset_flag(err, VE_DIFF_MASS)
    var dd = prow[unsafe_offset=0]
    prow[unsafe_offset=0] = 0.0
    return dd


def vcv_kernel(nt: Int64, nsp32: Int32, nsrc32: Int32, nz32: Int32, m: GP, spf: GP, cv: IP):
    """Column validity: cv[(nsrc+1)*col + src] = 1 if any level of any species has |m| >= thr;
    cv[(nsrc+1)*col + nsrc] = 1 if the column is not skipped."""
    var t = Int(global_idx.x)
    if t >= Int(nt):
        return
    var nsp = Int(nsp32)
    var nsrc = Int(nsrc32)
    var nz = Int(nz32)
    var sp = t % nsp
    var r = t // nsp
    var src = r % nsrc
    var col = r // nsrc
    var thr = spf[unsafe_offset=sp * NSPF]
    for lev in range(nz):
        var k = sp + nsp * (src + nsrc * (lev + nz * col))
        if not (abs(m[unsafe_offset=k]) < thr):
            cv[unsafe_offset=(nsrc + 1) * col + src] = 1
            cv[unsafe_offset=(nsrc + 1) * col + nsrc] = 1
            return


@always_inline
def vwrite_zero(om: GP, ox: GP, oy: GP, oz: GP, k0: Int, cs: Int, n: Int):
    for lev in range(n):
        var k = k0 + lev * cs
        om[unsafe_offset=k] = 0.0
        ox[unsafe_offset=k] = 0.0
        oy[unsafe_offset=k] = 0.0
        oz[unsafe_offset=k] = 0.0


def vkernel(phase32: Int32, nthr: Int64, nsp32: Int32, nsrc32: Int32, nz32: Int32, nzm32: Int32, ncol: Int64,
            im: GP, ix_: GP, iy_: GP, iz_: GP, om: GP, ox: GP, oy: GP, oz: GP,
            colf: GP, cold: DP, abm: GP, spi: IP, spf: GP, bnd: GP, nbt32: Int32, cv: IP,
            m1: GP, zref: GP, vdv: GP, ddep: GP, ngas32: Int32, ndep32: Int32,
            part: DP, err: IP, sec: Float32, tsign: Float32, advfirst32: Int32, ifmom32: Int32, haveneg32: Int32,
            fwfac: Float32, cmrel32: Int32, settle32: Int32, humdep32: Int32, defrh: Float32, topdir32: Int32,
            ione32: Int32):
    var tid = Int(global_idx.x)
    if tid >= Int(nthr):
        return
    var phase = Int(phase32)
    var nsp = Int(nsp32)
    var nsrc = Int(nsrc32)
    var n = Int(nz32)
    var nzm = Int(nzm32)
    var nss = nsp * nsrc
    var sp = tid % nsp
    var r0 = tid // nsp
    var src = r0 % nsrc
    var grp = r0 // nsrc
    var advfirst = advfirst32 != 0
    var ifmom = ifmom32 != 0
    var haveneg = haveneg32 != 0
    var cmrel = cmrel32 != 0
    var ngas = Int(ngas32)
    var ndep = Int(ndep32)
    var abs_sec = abs(sec)
    var ncf = 7 * n + nzm + 8
    var ncd = n + 1

    var bsp = Int(spi[unsafe_offset=sp * NSPI + 0])
    var idep = Int(spi[unsafe_offset=sp * NSPI + 1])
    var igas = Int(spi[unsafe_offset=sp * NSPI + 2])
    var settle = spi[unsafe_offset=sp * NSPI + 3] != 0 and settle32 != 0
    var thr = spf[unsafe_offset=sp * NSPF + 0]
    var dmm = spf[unsafe_offset=sp * NSPF + 1]
    var deliq = spf[unsafe_offset=sp * NSPF + 2]
    var dens = spf[unsafe_offset=sp * NSPF + 3]
    var alpha_g = spf[unsafe_offset=sp * NSPF + 4]
    var beta_g = spf[unsafe_offset=sp * NSPF + 5]
    var aerposs = spi[unsafe_offset=sp * NSPI + 4] != 0

    var pin = rebind[UP](stack_allocation[3 * NZ2, Float32]())
    var pout = rebind[UP](stack_allocation[3 * NZ2, Float32]())
    var cmv = rebind[UP](stack_allocation[NZ2, Float32]())
    var mov = rebind[UP](stack_allocation[NZ2, Float32]())
    var wv = rebind[UP](stack_allocation[NZ2, Float32]())
    var ptv = rebind[UP](stack_allocation[NZ2, Float32]())
    var rrv = rebind[UP](stack_allocation[NZ2, Float32]())
    var vsv = rebind[UP](stack_allocation[NZ2, Float32]())
    var pmv = rebind[UP](stack_allocation[96, Float32]())
    var v = VCol(pin, pout, cmv, mov, wv, ptv, rrv,
                 rebind[DP](stack_allocation[NZ2, Float64]()), rebind[DP](stack_allocation[NZ2, Float64]()),
                 rebind[DP](stack_allocation[NZ2, Float64]()), rebind[DP](stack_allocation[NZ2, Float64]()),
                 rebind[DP](stack_allocation[NZ2, Float64]()), rebind[DP](stack_allocation[NZ2, Float64]()),
                 rebind[DP](stack_allocation[3 * NZ2, Float64]()))

    var garb: Float64 = 0.0
    var bin_: Float64 = 0.0
    var tin: Float64 = 0.0
    var bout: Float64 = 0.0
    var tout: Float64 = 0.0
    var cs = nss                       # level stride in the maps
    var c0 = grp * VG
    var c1 = min(Int(ncol), c0 + VG)
    for col in range(c0, c1):
        var k0 = sp + nsp * (src + nsrc * (n * col))
        var cb = col * ncf
        var db = col * ncd
        var colok = cv[unsafe_offset=(nsrc + 1) * col + nsrc] != 0
        var srcok = cv[unsafe_offset=(nsrc + 1) * col + src] != 0
        # does this phase read the input set?
        var reads_input = (phase == 1 and advfirst and colok and srcok) or \
                          (phase == 2 and not (advfirst and colok and srcok))
        var does_adv = (phase == 1 and advfirst) or (phase == 2 and not advfirst)
        if phase == 1 and not colok:
            continue
        var need_load = reads_input or (phase == 1 and not advfirst)
        # ---------------- load + get_linestuff_from_mm (moment_z is "my", x and y are passengers)
        var g_here: Float64 = 0.0
        for lev in range(1, n + 1):
            if not need_load:
                break
            var k = k0 + (lev - 1) * cs
            var m = im[unsafe_offset=k]
            if abs(m) < thr:
                g_here += Float64(m)
                cmv[unsafe_offset=lev] = 0.0
                pin[unsafe_offset=lev] = 0.0
                pin[unsafe_offset=NZ2 + lev] = 0.0
                pin[unsafe_offset=2 * NZ2 + lev] = 0.0
            else:
                var c = iz_[unsafe_offset=k]
                var a = ix_[unsafe_offset=k]
                var b = iy_[unsafe_offset=k]
                if ifmom:
                    c = c / m
                else:
                    a = a * m
                    b = b * m
                var ft = abs(c)
                if not (ft < 0.5):
                    if haveneg:
                        c = 0.0
                    else:
                        vset_flag(err, VE_CM_FIXED)
                        if ft < Float32(0.500001):
                            c = c * Float32(0.9999)
                        else:
                            vset_flag(err, VE_CM_BAD)
                cmv[unsafe_offset=lev] = c
                pin[unsafe_offset=lev] = m
                pin[unsafe_offset=NZ2 + lev] = a
                pin[unsafe_offset=2 * NZ2 + lev] = b
        if reads_input:
            garb += g_here
        if phase == 1 and igas >= 0 and need_load:
            m1[unsafe_offset=(col * ngas + igas) * nsrc + src] = pin[unsafe_offset=1]
        if not colok or not srcok:
            # phase 2 only: skipped column or invalid source: everything was below the threshold
            if phase == 2:
                vwrite_zero(om, ox, oy, oz, k0, cs, n)
            if not colok or not does_adv:
                continue
        # ---------------- boundaries (top Dirichlet; bottom is zero: wind_right(0) = 0)
        var istart = 1
        var iend = n
        for r in range(3):
            pin[unsafe_offset=r * NZ2] = 0.0
            pin[unsafe_offset=r * NZ2 + n + 1] = 0.0
        if does_adv:
            var air_in = (-tsign * colf[unsafe_offset=cb + n]) * abs_sec
            if air_in > 0.0 and topdir32 != 0:
                if sec > 0.0 and bsp >= 0:
                    var fm = bnd[unsafe_offset=col * Int(nbt32) + bsp] * air_in
                    if fm > 0.0:
                        iend = n + 1
                        pin[unsafe_offset=n + 1] = fm
                        tin += Float64(fm)
                    elif fm > -(Float32(1.0) * thr):
                        if src == 0:
                            garb += Float64(fm)
                    else:
                        vset_flag(err, VE_BND_NEG)
                if sp == Int(ione32):
                    iend = n + 1
                    pin[unsafe_offset=n + 1] = air_in
                    tin += Float64(air_in)
            if not srcok:
                continue
        # ---------------- settling velocities (only where this phase advects)
        if settle and does_adv:
            var area = colf[unsafe_offset=cb + 7 * n + nzm + 6]
            var kk = area * Float32(0.10188487009679063)
            vsv[unsafe_offset=0] = -(Float32(0.0) * kk)
            for lev in range(1, n + 1):
                var t = colf[unsafe_offset=cb + 5 * n + 2 + lev - 1]
                var rh = colf[unsafe_offset=cb + 6 * n + 2 + lev - 1] if humdep32 != 0 else defrh
                var p = Float32(cold[unsafe_offset=db + lev])
                var rho_l = colf[unsafe_offset=cb + 2 * n + 1 + lev]
                var vp = settling_pa(t, p, rho_l, rh, dmm, aerposs, deliq, dens, alpha_g, beta_g)
                vsv[unsafe_offset=lev] = -(vp * kk)
        var dh1 = colf[unsafe_offset=cb + 7 * n + nzm + 4]
        if phase == 1:
            if advfirst:
                vcellbounds(v, colf, cb, n, tsign, vsv, settle, fwfac, abs_sec, err)
                vtrislab(v, n, istart, iend, haveneg, thr, err)
                if abs(pout[unsafe_offset=0]) > thr:
                    vset_flag(err, VE_BOTTOM)
                bout += Float64(pout[unsafe_offset=0])
                tout += Float64(pout[unsafe_offset=n + 1])
                # stash
                for lev in range(1, n + 1):
                    var k = k0 + (lev - 1) * cs
                    om[unsafe_offset=k] = pout[unsafe_offset=lev]
                    ox[unsafe_offset=k] = pout[unsafe_offset=NZ2 + lev]
                    oy[unsafe_offset=k] = pout[unsafe_offset=2 * NZ2 + lev]
                    oz[unsafe_offset=k] = mov[unsafe_offset=lev]
                if idep >= 0:
                    var c1v = mov[unsafe_offset=1]
                    if cmrel:
                        c1v = colf[unsafe_offset=cb + 4 * n + 2] * c1v
                    zref[unsafe_offset=(col * ndep + idep) * nsrc + src] = max((c1v + Float32(0.5)) * dh1, Float32(0.005))
            else:
                if idep >= 0:
                    var c1v = cmv[unsafe_offset=1]
                    if cmrel:
                        c1v = colf[unsafe_offset=cb + 4 * n + 2] * c1v
                    zref[unsafe_offset=(col * ndep + idep) * nsrc + src] = max((c1v + Float32(0.5)) * dh1, Float32(0.005))
            continue
        # ---------------- phase 2
        # meteo pressures p_met = a_met + b_met*ps (double), ps in the column record
        var psd = Float64(colf[unsafe_offset=cb + 7 * n + nzm + 7])
        for k in range(nzm + 2):
            pmv[unsafe_offset=k] = Float32(Float64(abm[unsafe_offset=k]) + Float64(abm[unsafe_offset=nzm + 2 + k]) * psd)
        var vd = Float32(-1.0)
        if idep >= 0:
            vd = vdv[unsafe_offset=(col * ndep + idep) * nsrc + src]
        var ddv: Float32 = 0.0
        if advfirst:
            # reload the stash (already in the output set)
            for lev in range(1, n + 1):
                var k = k0 + (lev - 1) * cs
                pout[unsafe_offset=lev] = om[unsafe_offset=k]
                pout[unsafe_offset=NZ2 + lev] = ox[unsafe_offset=k]
                pout[unsafe_offset=2 * NZ2 + lev] = oy[unsafe_offset=k]
                mov[unsafe_offset=lev] = oz[unsafe_offset=k]
            ddv = vdiffuse(v, pout, mov, colf, cold, cb, db, n, nzm, pmv, abs_sec, vd, cmrel, err)
        else:
            ddv = vdiffuse(v, pin, cmv, colf, cold, cb, db, n, nzm, pmv, abs_sec, vd, cmrel, err)
            vcellbounds(v, colf, cb, n, tsign, vsv, settle, fwfac, abs_sec, err)
            vtrislab(v, n, istart, iend, haveneg, thr, err)
            if abs(pout[unsafe_offset=0]) > thr:
                vset_flag(err, VE_BOTTOM)
            bout += Float64(pout[unsafe_offset=0])
            tout += Float64(pout[unsafe_offset=n + 1])
        if idep >= 0:
            ddep[unsafe_offset=(col * ndep + idep) * nsrc + src] = ddv
        # ---------------- write-back
        for lev in range(1, n + 1):
            var k = k0 + (lev - 1) * cs
            var fm = pout[unsafe_offset=lev]
            if abs(fm) <= thr:
                garb += Float64(fm)
                om[unsafe_offset=k] = 0.0
                ox[unsafe_offset=k] = 0.0
                oy[unsafe_offset=k] = 0.0
                oz[unsafe_offset=k] = 0.0
            else:
                var xc = pout[unsafe_offset=NZ2 + lev] / fm
                var yc = pout[unsafe_offset=2 * NZ2 + lev] / fm
                var zc = mov[unsafe_offset=lev]
                if haveneg:
                    if abs(xc) > 0.5:
                        xc = 0.0
                    if abs(yc) > 0.5:
                        yc = 0.0
                    if abs(zc) > 0.5:
                        zc = 0.0
                else:
                    if not (abs(xc) <= 0.5):
                        vset_flag(err, VE_STRANGE_CM)
                        xc = Float32(-0.499) if xc < 0.0 else Float32(0.499)
                    if not (abs(yc) <= 0.5):
                        vset_flag(err, VE_STRANGE_CM)
                        yc = Float32(-0.499) if yc < 0.0 else Float32(0.499)
                    if not (abs(zc) <= 0.5):
                        vset_flag(err, VE_STRANGE_CM)
                        zc = Float32(-0.499) if zc < 0.0 else Float32(0.499)
                om[unsafe_offset=k] = fm
                ox[unsafe_offset=k] = xc
                oy[unsafe_offset=k] = yc
                oz[unsafe_offset=k] = zc
    # part layout: [grp][k][ss]
    var gb = grp * NVP * nss + (tid % nss)
    part[unsafe_offset=gb + 0 * nss] = part[unsafe_offset=gb + 0 * nss] + garb
    part[unsafe_offset=gb + 1 * nss] = part[unsafe_offset=gb + 1 * nss] + bin_
    part[unsafe_offset=gb + 2 * nss] = part[unsafe_offset=gb + 2 * nss] + tin
    part[unsafe_offset=gb + 3 * nss] = part[unsafe_offset=gb + 3 * nss] + bout
    part[unsafe_offset=gb + 4 * nss] = part[unsafe_offset=gb + 4 * nss] + tout


def vreduce_kernel(nss32: Int32, ngrp: Int64, part: DP, res: DP):
    """res[k*nss + ss] = sum over groups of part[(g*NVP + k)*nss + ss], in group order."""
    var t = Int(global_idx.x)
    var nss = Int(nss32)
    if t >= NVP * nss:
        return
    var k = t // nss
    var ss = t % nss
    var s: Float64 = 0.0
    for g in range(Int(ngrp)):
        s += part[unsafe_offset=(g * NVP + k) * nss + ss]
    res[unsafe_offset=t] = s
