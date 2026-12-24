# SILAM transform_maps on the GPU for resident maps: the column work around the CB5 solver.
# pass1_kernel: one thread per column: photolysis (AOD, detailed cloud, LUT), DMAT sulphur, CB5 packing.
# pass2_kernel: one thread per column: CB5 unpacking, SIMPLE and VBS aerosol dynamics, mass check,
#               2018 scavenging (wet deposition per column).
# Follows chemistry_manager.transform_maps and the routines it calls, statement by statement.
# Parameters come in three flat arrays: ip (int32), fp (float32), ft (float32 tables at offsets in ip).
from std.math import exp, log, log10, sqrt, tanh, acos, cos, sin
from std.memory import stack_allocation
from max.gpu import global_idx

comptime GP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime DP = Pointer[Float64, MutAnyOrigin]
comptime UP = Pointer[Float32, MutUntrackedOrigin]

comptime MAXZ = 32
comptime MAXSP = 128
comptime MAXSL = 8
comptime MAXPH = 32

# ---- ip slots (all species / met / region indices 0-based, -1 = absent)
comptime P_NSP = 0
comptime P_NZ = 1
comptime P_NMET = 2
comptime P_NVAR = 3
comptime P_NSL = 4
comptime Q_TEMP = 5
comptime Q_RH = 6
comptime Q_HGT = 7
comptime Q_TCC = 8
comptime Q_ABLH = 9
comptime Q_PRESS = 10
comptime Q_SHUM = 11
comptime Q_DX = 12
comptime Q_DY = 13
comptime Q_LAT = 14
comptime Q_CWC3D = 15
comptime Q_CIC = 16
comptime Q_CC3D = 17
comptime Q_DZ = 18
comptime Q_AIRDENS = 19
comptime Q_AIRMASS = 20
comptime Q_CWC = 21
comptime Q_O3COL = 22
comptime Q_ALBEDO = 23
comptime Q_PREC = 24
comptime Q_PWC3D = 25
comptime Q_U = 26
comptime Q_V = 27
comptime Q_CAPE = 28
comptime Q_LANDFRAC = 29
comptime P_NPH = 30        # CB5 photo slots
comptime P_NREG = 31
comptime P_NSEA = 32
comptime P_NALB = 33
comptime P_NO3 = 34
comptime P_NSZA = 35
comptime P_NPR = 36
comptime P_REG_SP = 37
comptime P_REG_SM = 38
comptime P_REG_TR = 39
comptime P_REG_NM = 40
comptime P_REG_NP = 41
comptime P_O3TYPE = 42     # 0 standard atmosphere, 1 meteo column
comptime P_PHOTOAOD = 43
comptime P_NRHOPT = 44
comptime P_NSOOT = 45
comptime P_ISO2 = 46       # DMAT
comptime P_IOH = 47
comptime P_IH2SO4SL = 48
comptime P_ISO4WSL = 49
comptime P_NINDT = 50
comptime P_NINDZ = 51
comptime P_IXO2 = 52       # CB5
comptime P_INO = 53
comptime P_IHO2 = 54
comptime P_IFSO4H2SO4 = 55 # SIMPLE
comptime P_IH2SO4GSL = 56
comptime P_ISO4WASL = 57
comptime P_ISO4F = 58
comptime P_ISO4C = 59
comptime P_IFNH4NO3 = 60
comptime P_INH3 = 61
comptime P_IHNO3 = 62
comptime P_INH4NO3 = 63
comptime P_IFSO4NH3 = 64
comptime P_INH415SO4C = 65
comptime P_INH415SO4F = 66
comptime P_IFNO3C = 67
comptime P_INO3C = 68
comptime P_NSSLT = 69
comptime P_IFVBS = 70
comptime P_ITR = 71        # 20 entries: iTr(ga, bin, ab) at (ga-1) + 2*bin + 10*(ab-1)
comptime P_SCSO2 = 91      # scavenging: SO2 index
comptime P_SCNH3 = 92
comptime P_NACID = 93
comptime P_MSRMODE = 94    # 0 horizontal wind, 1 cape, 2 cape and wind
comptime P_IFSCAV = 95
comptime P_SLOT_NO2 = 96
comptime P_SLOT_OPEN = 97
comptime P_FIXALB = 98     # 1: fixed albedo fp[F_FIXALB]
comptime P_DMAT = 99       # 1: DMAT runs in pass 1
comptime P_EQNT = 100
comptime P_EQNRH = 101
# table offsets (ft)
comptime T_LUT = 110       # (slot, reg, sea, alb, o3, sza, pr)
comptime T_ATMP = 111      # (reg, sea, pr)
comptime T_ATMO3 = 112
comptime T_SZA = 113
comptime T_LO3 = 114
comptime T_LALB = 115
comptime T_EXT = 116       # (nsp, nrhopt)
comptime T_SCAT = 117
comptime T_FSOOT = 118
comptime T_NDEN = 119      # aerosol number denominators (0: not an aerosol)
comptime T_SO2OH = 120     # (nIndT, nIndZ)
comptime T_SSLTD = 121
comptime T_EQ = 122        # (nRH, nT)
comptime T_RHLUT = 123
comptime T_LOWC = 124
comptime T_LOWM = 125
comptime T_SPF = 126       # 6 per species: kind (0 none, 1 gas, 2 aerosol), a, b, c, d, e
# int lists (ip)
comptime L_ISOOT = 140
comptime L_ISSLT = 141
comptime L_ACID = 142

# ---- fp slots
comptime F_MOL2MOLEC = 0
comptime F_PSL = 1
comptime F_RGAS = 2
comptime F_MWAIR = 3
comptime F_MWWAT = 4
comptime F_FIXALB = 5
comptime F_CONVAQ = 6
comptime F_PI = 7
comptime F_STICK = 8
comptime F_SSALPHA = 9
comptime F_SSBETA = 10
comptime F_SSDRH = 11
comptime F_SSDENS = 12
comptime F_MHNO3 = 13
comptime F_EQTMIN = 14
comptime F_MSRWIND = 15
comptime F_MSRCAPE = 16
comptime F_RDRY = 17
comptime F_FREEZE = 18
comptime F_BOLTZ = 19
comptime F_CSAT = 20      # 5
comptime F_DH = 25        # 5
comptime F_ZEROC = 30
comptime F_DRIZZLE = 31   # unused

# ---- error / counter slots (err, int32)
comptime E_RATES = 0      # "Trouble with LUT-photorates"
comptime E_DMAT = 1       # Neg cOH / strange temperature
comptime E_NH4NO3 = 2     # nh3_hno3_to_nh4no3 negative in/out
comptime E_NEGMASS = 3    # check_mass_vector: negative mass beyond the threshold
comptime E_CB5 = 4        # integrator error status
comptime E_SCAV = 5       # scavenging errors
comptime E_CB5NEG = 6     # negative concentrations after CB5 (message only on the CPU)
comptime NERRC = 8


@always_inline
def gi(ip: IP, k: Int) -> Int:
    return Int(ip[unsafe_offset=k])


@always_inline
def bump(err: IP, k: Int):
    from std.atomic import Atomic
    _ = Atomic.fetch_add(err.unsafe_offset(k), Int32(1))


@always_inline
def interp_w(v: Float32, vals: GP, n: Int, mut ind: Int, mut w: Float32):
    """get_interp_weights: ind 0-based low index."""
    if v < vals[unsafe_offset=0]:
        ind = 0
        w = 1.0
    elif v > vals[unsafe_offset=n - 1]:
        ind = n - 2
        w = 0.0
    else:
        var i = 0
        while i < n - 2:
            if v <= vals[unsafe_offset=i + 1]:
                break
            i += 1
        ind = i
        w = (vals[unsafe_offset=i + 1] - v) / (vals[unsafe_offset=i + 1] - vals[unsafe_offset=i])


@always_inline
def interp_w_rev(v: Float32, vals: GP, stride: Int, n: Int, mut ind: Int, mut w: Float32):
    """get_interp_weights_rev on a strided profile (values decreasing)."""
    if v < vals[unsafe_offset=(n - 1) * stride]:
        ind = n - 2
        w = 0.0
    elif v > vals[unsafe_offset=0]:
        ind = 0
        w = 1.0
    else:
        var i = n - 2                      # Fortran ind_low = n-1 .. 2
        while i >= 1:
            if v <= vals[unsafe_offset=i * stride]:
                break
            i -= 1
        if i < 1:
            i = 0
        ind = i
        var a = vals[unsafe_offset=(i + 1) * stride]
        var b = vals[unsafe_offset=i * stride]
        w = (a - v) / (a - b)


@always_inline
def imet4rh(rh: Float32) -> Int:
    """iMet4RH, 1-based."""
    if rh >= 0.99:
        return 21
    elif rh >= 0.95:
        return Int((rh - Float32(0.775)) * Float32(100.0))
    elif rh >= 0.85:
        return Int((rh - Float32(0.60)) * Float32(50.0))
    elif rh >= 0.70:
        return Int((rh - Float32(0.475)) * Float32(33.333))
    elif rh >= 0.50:
        return Int((rh - Float32(0.40)) * Float32(25.0))
    return 1


def eff_albedo_v2(ssa: Float32, g: Float32, tau: UP, alb_sfc: Float32,
                  cosza_in: Float32, nz: Int, att: UP,
                  mut alb_eff: Float32, mut att0_sp: Float32):
    """effective_albedo_v2: two-stream (Liou), double precision."""
    var cosza = Float64(max(Float32(0.01), cosza_in))
    var f = Float64(g * g)
    var ssa8 = Float64(ssa)
    var taufactor = 1.0 - f * ssa8
    var ssap = (1.0 - f) * ssa8 / (1.0 - f * ssa8)
    var gprime = (Float64(g) - f) / (1.0 - f)
    var gama1 = 0.25 * (7.0 - (4.0 + 3.0 * gprime) * ssap)
    var gama2 = -0.25 * (1.0 - (4.0 - 3.0 * gprime) * ssap)
    var gama3 = 0.25 * (2.0 - 3.0 * ssap * cosza)
    var fk = sqrt(gama1 * gama1 - gama2 * gama2)
    var v = 0.5 * (1.0 + (gama1 - gama2) / fk)
    var u = 0.5 * (1.0 - (gama1 - gama2) / fk)
    var egf = cosza * ssap / (1.0 - cosza * cosza * fk * fk)
    var eps = (gama3 * (1.0 - gama1 * cosza) - gama2 * cosza * (1.0 - gama3)) * egf
    var gama = -1.0 * ((1.0 - gama3) * (1.0 + gama1 * cosza) + gama2 * gama3 * cosza) * egf
    var taup0 = min(Float64(tau[0]) * taufactor, 300.0)
    if fk * taup0 > 1.0e-5:
        var d = exp(fk * taup0)
        var att0 = exp(-taup0 / cosza)
        att0_sp = Float32(att0)
        var a = Float64(alb_sfc)
        var d2 = d * d
        var ae = -(((d2 - att0 * d) * gama * u * u + (1.0 - d2) * eps * u * v + (att0 * d - 1.0) * gama * v * v
                    + (att0 * d * cosza * v * v - att0 * d * cosza * u * u)) * a + (d2 - att0 * d) * eps * v * v
                   + (1.0 - d2) * gama * u * v + (att0 * d - 1.0) * eps * u * u) / (
                   (cosza * u * u - d2 * cosza * v * v) + (d2 - 1.0) * cosza * u * v * a)
        alb_eff = Float32(ae)
        var ae8 = Float64(alb_eff)
        var den = u * u - d2 * v * v + (d2 - 1.0) * u * v * a
        var H = (((att0 * d - d2) * gama * u + att0 * d * cosza * u) * a + d2 * gama * v - att0 * d * eps * u) / den
        var K = -(((att0 * d - 1.0) * gama * v + att0 * d * cosza * v) * a - att0 * d * eps * v + gama * u) / den
        var vpuK = (v + u) * K
        var vpuH = (v + u) * H
        for L in range(nz):
            var taup = min(Float64(tau[L]) * taufactor, 300.0)
            var dp = exp(fk * taup)
            var attdir = exp(-taup / cosza)
            att[L] = Float32((vpuK * dp + vpuH / dp + (eps + gama + 1.0) * attdir) / (1.0 + cosza * ae8))
    else:
        att0_sp = 1.0
        alb_eff = alb_sfc
        for L in range(nz):
            att[L] = 1.0


# =====================================================================================================
def pass1_kernel(ncolc: Int32, col0: Int32, ch: Int32, ip: IP, fp: GP, ft: GP,
                 m: GP, sl: GP, met: GP, colf: GP, vol: GP, hst_all: GP, att4: GP,
                 conc: GP, fixg: GP, cmet: GP, photo: GP, hst: GP, cvol: GP, err: IP,
                 dt: Float32, ch4b: Float32, toa: Float32, season: Int32):
    var t = Int(global_idx.x)
    if t >= Int(ncolc):
        return
    var c = Int(col0) + t
    var nsp = gi(ip, P_NSP)
    var nz = gi(ip, P_NZ)
    var nmet = gi(ip, P_NMET)
    var nvar = gi(ip, P_NVAR)
    var nsl = gi(ip, P_NSL)
    var nn = Int(ch)
    var mb = (c * nz) * nmet                     # met[(c*nz + L)*nmet + q]
    var lat_grid = colf[unsafe_offset=3 * c]
    var zen = colf[unsafe_offset=3 * c + 1]
    var area_d = colf[unsafe_offset=3 * c + 2]

    var aodext = rebind[UP](stack_allocation[MAXZ, Float32]())
    var aodscat = rebind[UP](stack_allocation[MAXZ, Float32]())
    var soot = rebind[UP](stack_allocation[MAXZ, Float32]())
    var numc = rebind[UP](stack_allocation[MAXZ, Float32]())
    var taucl = rebind[UP](stack_allocation[MAXZ + 1, Float32]())
    var tauae = rebind[UP](stack_allocation[MAXZ + 1, Float32]())
    var aer_att = rebind[UP](stack_allocation[MAXZ, Float32]())
    var cld_att = rebind[UP](stack_allocation[MAXZ, Float32]())
    var rates = rebind[UP](stack_allocation[MAXPH, Float32]())
    var cc = rebind[UP](stack_allocation[MAXSP, Float32]())
    var csl = rebind[UP](stack_allocation[MAXSL, Float32]())
    for L in range(nz):
        aodext[L] = 0.0
        aodscat[L] = 0.0

    # ---------------- photolysis inputs
    if gi(ip, P_PHOTOAOD) != 0:
        var cellarea = met[unsafe_offset=mb + gi(ip, Q_DX)] * met[unsafe_offset=mb + gi(ip, Q_DY)]
        var qrh = gi(ip, Q_RH)
        var nro = gi(ip, P_NRHOPT)
        var oe = gi(ip, T_EXT)
        var osc = gi(ip, T_SCAT)
        for L in range(nz):
            var irh = 1
            if qrh >= 0:
                irh = imet4rh(met[unsafe_offset=mb + L * nmet + qrh])
            var k0 = (irh - 1) * nsp
            var se: Float32 = 0.0
            var ss: Float32 = 0.0
            var cb = (c * nz + L) * nsp
            for sp in range(nsp):
                var mm = m[unsafe_offset=cb + sp]
                se += mm * ft[unsafe_offset=oe + k0 + sp]
                ss += mm * ft[unsafe_offset=osc + k0 + sp]
            aodext[L] = se / cellarea
            aodscat[L] = ss / cellarea
    # soot column (detailed cloud model)
    for L in range(nz):
        soot[L] = 0.0
    var nsoot = gi(ip, P_NSOOT)
    var ofs = gi(ip, T_FSOOT)
    var lso = gi(ip, L_ISOOT)
    for i in range(nsoot):
        var isp = gi(ip, lso + i)
        var fr = ft[unsafe_offset=ofs + i]
        for L in range(nz):
            soot[L] = soot[L] + fr * m[unsafe_offset=(c * nz + L) * nsp + isp] / area_d
    # aerosol number concentration
    var oden = gi(ip, T_NDEN)
    var qad = gi(ip, Q_AIRDENS)
    var qam = gi(ip, Q_AIRMASS)
    for L in range(nz):
        var s: Float32 = 0.0
        var cb = (c * nz + L) * nsp
        for sp in range(nsp):
            var den = ft[unsafe_offset=oden + sp]
            if den != 0.0:
                s += m[unsafe_offset=cb + sp] / den
        numc[L] = s * met[unsafe_offset=mb + L * nmet + qad] / met[unsafe_offset=mb + L * nmet + qam]
    # compute_water_cloud_properties (tau_above_bott, ssa; pwc only for 2020 scavenging)
    var ssa: Float32 = 0.0
    for L in range(nz + 1):
        taucl[L] = 0.0
    var qcwc = gi(ip, Q_CWC)
    var qcic = gi(ip, Q_CIC)
    var mx: Float32 = -3.0e38
    for L in range(nz):
        mx = max(mx, met[unsafe_offset=mb + L * nmet + qcwc] + met[unsafe_offset=mb + L * nmet + qcic])
    if mx < 1.0e-25:
        ssa = 0.9999
    else:
        var area = met[unsafe_offset=mb + gi(ip, Q_DX)] * met[unsafe_offset=mb + gi(ip, Q_DY)]
        var qcc = gi(ip, Q_CC3D)
        var qt = gi(ip, Q_TEMP)
        var norm: Float32 = 0.0
        var m_liq: Float32 = 3.0 * 14.0
        var m_ice: Float32 = 3.0 * 1800.0
        var L = nz - 1
        while L >= 0:
            var o = mb + L * nmet
            var ccov = met[unsafe_offset=o + qcc]
            if ccov < 0.01:
                ccov = 0.01
            if ccov > 0.99:
                ccov = 0.99
            var cwc = met[unsafe_offset=o + qcwc]
            var cic = met[unsafe_offset=o + qcic]
            if cwc < 1.0e-10:
                cwc = 1.0e-10
            if cic < 1.0e-10:
                cic = 1.0e-10
            var clw_dens = cwc * met[unsafe_offset=o + qad] / ccov
            var ciw_dens = cic * met[unsafe_offset=o + qad] / ccov
            var lwc = cwc * met[unsafe_offset=o + qam] / area / ccov
            var iwc = cic * met[unsafe_offset=o + qam] / area / ccov
            var lwc_d = Float32(1.0e-3) * clw_dens
            var tau: Float32
            if lwc_d > 0.0:
                var anc = numc[L]
                var cdnc: Float32
                if anc > 9.0e7:
                    cdnc = max(Float32(-765.5) + Float32(395.71) * log10(anc * Float32(1.0e-6)), Float32(15.0))
                else:
                    cdnc = 15.0
                var dpd = Float32(7.0) * (Float32(1.0e9) * lwc_d / cdnc) ** Float32(0.33)
                dpd = max(dpd, Float32(3.0))
                dpd = min(dpd, Float32(20.0))
                tau = Float32(3.0) / (Float32(2.0) * Float32(1000.0) * dpd * Float32(1.0e-6)) * lwc
            else:
                tau = 0.0
            var iwcn = ciw_dens / Float32(0.05)
            if iwcn > 0.0:
                var T = min(met[unsafe_offset=o + qt], Float32(272.99))
                var B = Float32(-2.0) + Float32(1.0e-3) * (Float32(273.0) - T) ** Float32(1.5) * log10(iwcn)
                var dpd = Float32(377.4) + Float32(203.3) * B + Float32(37.91) * B * B + Float32(2.3696) * B * B * B
                dpd = max(dpd, Float32(3.0))
                tau = tau + Float32(3.0) / (Float32(2.0) * Float32(910.0) * dpd * Float32(1.0e-6)) * iwc
            var ssa0 = max(Float32(0.8), Float32(0.9999) - (Float32(0.005) * soot[L] / (iwc + lwc)) / Float32(8.0e-6))
            ssa = ssa + ssa0 * tau
            norm = norm + tau
            if L < nz - 1:
                taucl[L] = tau + taucl[L + 1]
            else:
                taucl[L] = tau
            L -= 1
        ssa = ssa / norm

    # ---------------- get_photorates_column (rates per level below)
    var nph = gi(ip, P_NPH)
    var nsza = gi(ip, P_NSZA)
    var osza = gi(ip, T_SZA)
    var sza = acos(zen)
    var dark = sza > ft[unsafe_offset=osza + nsza - 1]
    var a_surf: Float32 = 0.0
    var c_surf: Float32 = 0.0
    var a_0 = att4[unsafe_offset=4 * c + 2]       # kept when not assigned (Fortran intent(out) not set)
    var c_0 = att4[unsafe_offset=4 * c + 3]
    var min_cc: Float32 = 0.02
    var alb_sfc: Float32
    if gi(ip, P_FIXALB) != 0:
        alb_sfc = fp[unsafe_offset=F_FIXALB]
    else:
        alb_sfc = met[unsafe_offset=mb + gi(ip, Q_ALBEDO)]
    var fcc = met[unsafe_offset=mb + gi(ip, Q_TCC)]
    var lat_m = met[unsafe_offset=mb + gi(ip, Q_LAT)]
    var albedo_cld: Float32 = alb_sfc
    var albedo_aer: Float32 = alb_sfc
    var ind_lat = 0
    var ind_lat2 = 0
    var wlat1: Float32 = 1.0
    if dark:
        a_0 = 0.0
        c_0 = 0.0
    else:
        if fcc > min_cc:
            # detailed cloud: effective_albedo_cld with the cloud tau profile and ssa
            eff_albedo_v2(ssa, 0.8, taucl, alb_sfc, zen, nz, cld_att, albedo_cld, c_0)
            c_surf = cld_att[0]
        else:
            c_surf = 1.0
        if gi(ip, P_PHOTOAOD) != 0:
            var sscat: Float32 = 0.0
            var sext: Float32 = 0.0
            for L in range(nz):
                sscat += aodscat[L]
                sext += aodext[L]
            var ssa_a = Float32(0.999) * sscat / sext
            tauae[nz] = 0.0
            var L = nz - 1
            while L >= 0:
                tauae[L] = tauae[L + 1] + aodext[L]
                L -= 1
            eff_albedo_v2(ssa_a, 0.6, tauae, alb_sfc, zen, nz, aer_att, albedo_aer, a_0)
        else:
            for L in range(nz):
                aer_att[L] = 1.0
            albedo_aer = alb_sfc
        a_surf = aer_att[0]
        # latitude regions (smoothing between neighbours)
        var sharp: Float32 = 0.35
        var lat = lat_m
        if lat < -60.0:
            ind_lat = gi(ip, P_REG_SP)
            ind_lat2 = gi(ip, P_REG_SM)
            wlat1 = Float32(0.5) * (tanh(sharp * (abs(lat) - Float32(60.0))) + Float32(1.0))
        elif lat > 60.0:
            ind_lat = gi(ip, P_REG_NP)
            ind_lat2 = gi(ip, P_REG_NM)
            wlat1 = Float32(0.5) * (tanh(sharp * (lat - Float32(60.0))) + Float32(1.0))
        elif lat < -30.0:
            ind_lat = gi(ip, P_REG_SM)
            if lat < -45.0:
                ind_lat2 = gi(ip, P_REG_SP)
                wlat1 = Float32(0.5) * (tanh(sharp * (Float32(60.0) + lat)) + Float32(1.0))
            else:
                ind_lat2 = gi(ip, P_REG_TR)
                wlat1 = Float32(0.5) * (tanh(sharp * (abs(lat) - Float32(30.0))) + Float32(1.0))
        elif lat > 30.0:
            ind_lat = gi(ip, P_REG_NM)
            if lat > 45.0:
                ind_lat2 = gi(ip, P_REG_NP)
                wlat1 = Float32(0.5) * (tanh(sharp * (Float32(60.0) - lat)) + Float32(1.0))
            else:
                ind_lat2 = gi(ip, P_REG_TR)
                wlat1 = Float32(0.5) * (tanh(sharp * (lat - Float32(30.0))) + Float32(1.0))
        else:
            ind_lat = gi(ip, P_REG_TR)
            if lat < 0.0:
                ind_lat2 = gi(ip, P_REG_SM)
                wlat1 = Float32(0.5) * (tanh(sharp * (Float32(30.0) - abs(lat))) + Float32(1.0))
            else:
                ind_lat2 = gi(ip, P_REG_NM)
                wlat1 = Float32(0.5) * (tanh(sharp * (Float32(30.0) - lat)) + Float32(1.0))
    var wlat2 = Float32(1.0) - wlat1
    att4[unsafe_offset=4 * c] = a_surf
    att4[unsafe_offset=4 * c + 1] = c_surf
    att4[unsafe_offset=4 * c + 2] = a_0
    att4[unsafe_offset=4 * c + 3] = c_0

    var nreg = gi(ip, P_NREG)
    var nsea = gi(ip, P_NSEA)
    var nalb = gi(ip, P_NALB)
    var no3 = gi(ip, P_NO3)
    var npr = gi(ip, P_NPR)
    var sea = Int(season)
    var olut = gi(ip, T_LUT)
    var oatp = gi(ip, T_ATMP)
    var oato = gi(ip, T_ATMO3)
    var olo3 = gi(ip, T_LO3)
    var olalb = gi(ip, T_LALB)
    var slot_no2 = gi(ip, P_SLOT_NO2)
    var slot_open = gi(ip, P_SLOT_OPEN)
    var o3type = gi(ip, P_O3TYPE)
    var o3_tot: Float32 = 0.0
    if o3type == 1:
        o3_tot = met[unsafe_offset=mb + gi(ip, Q_O3COL)] / Float32(2.1415e-5)
    var o3factor: Float32 = 0.0
    # strides of the sub-LUT (slot, reg, sea, alb, o3, sza, pr)
    var s_reg = nph
    var s_sea = s_reg * nreg
    var s_alb = s_sea * nsea
    var s_o3 = s_alb * nalb
    var s_sza = s_o3 * no3
    var s_pr = s_sza * nsza
    var atp_stride = nreg * nsea               # atm_press(reg, sea, pr)

    # ---------------- per level: rates, DMAT, CB5 packing, write-back
    var mol2molec = fp[unsafe_offset=F_MOL2MOLEC]
    var Rg = fp[unsafe_offset=F_RGAS]
    var psl = fp[unsafe_offset=F_PSL]
    var Pi = fp[unsafe_offset=F_PI]
    var qt = gi(ip, Q_TEMP)
    var qp = gi(ip, Q_PRESS)
    for L in range(nz):
        var o = mb + L * nmet
        var cell = c * nz + L
        var lc = t * nz + L                    # cell in the chunk buffers
        # ---- photolysis rates of the CB5 slots
        for s in range(nph):
            rates[s] = 0.0
        if not dark:
            var press = met[unsafe_offset=o + qp]
            var ind_press = 0
            var q4: Float32 = 0.0
            interp_w_rev(press, ft.unsafe_offset(oatp + ind_lat + nreg * sea), atp_stride, npr, ind_press, q4)
            var ind_sza = 0
            var q3: Float32 = 0.0
            interp_w(sza, ft.unsafe_offset(osza), nsza, ind_sza, q3)
            var ind_o3 = 0
            var q2: Float32 = 0.0
            if o3type == 0:
                interp_w(1.0, ft.unsafe_offset(olo3), no3, ind_o3, q2)
            else:
                if L == 0:
                    var b0 = oato + ind_lat + nreg * sea
                    var o3std = q4 * ft[unsafe_offset=b0 + atp_stride * ind_press] + \
                                (Float32(1.0) - q4) * ft[unsafe_offset=b0 + atp_stride * (ind_press + 1)]
                    o3std = o3std / Float32(2.68683701e16)
                    o3factor = o3_tot / o3std
                interp_w(o3factor, ft.unsafe_offset(olo3), no3, ind_o3, q2)
                wlat1 = 1.0
                wlat2 = 0.0
            for icld in range(2):
                var q1: Float32 = 1.0
                var istep = 0
                var ind_alb = 0
                if nalb > 1:
                    if icld == 0:
                        interp_w(albedo_aer, ft.unsafe_offset(olalb), nalb, ind_alb, q1)
                    elif fcc > min_cc:
                        interp_w(albedo_cld, ft.unsafe_offset(olalb), nalb, ind_alb, q1)
                    istep = 1
                var p1 = Float32(1.0) - q1
                var p2 = Float32(1.0) - q2
                var p3 = Float32(1.0) - q3
                var p4 = Float32(1.0) - q4
                var w = rebind[UP](stack_allocation[16, Float32]())   # w4(a, o, z, p), a fastest
                w[0] = q1 * q2 * q3 * q4
                w[8] = q1 * q2 * q3 * p4
                w[4] = q1 * q2 * p3 * q4
                w[12] = q1 * q2 * p3 * p4
                w[2] = q1 * p2 * q3 * q4
                w[10] = q1 * p2 * q3 * p4
                w[6] = q1 * p2 * p3 * q4
                w[14] = q1 * p2 * p3 * p4
                w[1] = p1 * q2 * q3 * q4
                w[9] = p1 * q2 * q3 * p4
                w[5] = p1 * q2 * p3 * q4
                w[13] = p1 * q2 * p3 * p4
                w[3] = p1 * p2 * q3 * q4
                w[11] = p1 * p2 * q3 * p4
                w[7] = p1 * p2 * p3 * q4
                w[15] = p1 * p2 * p3 * p4
                var base1 = olut + s_reg * ind_lat + s_sea * sea + s_alb * ind_alb + s_o3 * ind_o3 + \
                            s_sza * ind_sza + s_pr * ind_press
                var base2 = base1 + s_reg * (ind_lat2 - ind_lat)
                for s in range(nph):
                    if s == slot_open:
                        continue
                    var sum1: Float32 = 0.0
                    var sum2: Float32 = 0.0
                    for pz in range(2):
                        for zz in range(2):
                            for oo in range(2):
                                for aa in range(istep + 1):
                                    var off = s + s_alb * aa + s_o3 * oo + s_sza * zz + s_pr * pz
                                    var ww = w[aa + 2 * oo + 4 * zz + 8 * pz]
                                    sum1 += ww * ft[unsafe_offset=base1 + off]
                                    sum2 += ww * ft[unsafe_offset=base2 + off]
                    var fT = Float32(10.0) ** (wlat1 * sum1 + wlat2 * sum2)
                    if icld == 0:
                        rates[s] = toa * fT * aer_att[L] * (Float32(1.0) - fcc)
                    else:
                        rates[s] = rates[s] + toa * fT * cld_att[L] * aer_att[L] * fcc
                    if not (rates[s] >= 0.0):
                        bump(err, E_RATES)
                if not (fcc > min_cc):
                    break
            if slot_open >= 0:
                rates[slot_open] = Float32(0.028) * rates[slot_no2]

        # ---- concentrations
        var v = vol[unsafe_offset=cell]
        var cb = cell * nsp
        for sp in range(nsp):
            cc[sp] = m[unsafe_offset=cb + sp] / v
        for k in range(nsl):
            csl[k] = 0.0
        var tempr = met[unsafe_offset=o + qt]

        # ---- DMAT (mass-map OH, simple solubility)
        if gi(ip, P_DMAT) != 0:
            var iso2 = gi(ip, P_ISO2)
            if not (cc[iso2] == 0.0):
                var fHeight = met[unsafe_offset=o + gi(ip, Q_HGT)]
                var cOH = cc[gi(ip, P_IOH)]
                if not (cOH >= 0.0):
                    bump(err, E_DMAT)
                elif tempr > 372.0 or tempr < 74.0:
                    bump(err, E_DMAT)
                else:
                    var nIT = gi(ip, P_NINDT)
                    var nIZ = gi(ip, P_NINDZ)
                    var indT = min(Int(tempr - Float32(71.65)), nIT)
                    var indZ = min(Int(fHeight / Float32(500.0)) + 1, nIZ)
                    var rate_air = Float64(ft[unsafe_offset=gi(ip, T_SO2OH) + (indT - 1) + nIT * (indZ - 1)] * cOH)
                    var scaling: Float32 = 0.0
                    var rh = met[unsafe_offset=o + gi(ip, Q_RH)]
                    if rh > 0.5:
                        scaling = rh - Float32(0.5)
                    if fHeight > met[unsafe_offset=o + gi(ip, Q_ABLH)]:
                        scaling = scaling + met[unsafe_offset=o + gi(ip, Q_TCC)]
                    if tempr < 270.0:
                        scaling = 0.0
                    else:
                        scaling = scaling * (tempr - Float32(270.0))
                    var rate_water = Float64(fp[unsafe_offset=F_CONVAQ] * scaling)
                    var adt = Float64(abs(dt))
                    var alphat = -(rate_air + rate_water) * adt
                    var fTmp: Float64
                    if abs(alphat) > 0.05:
                        fTmp = (1.0 - exp(alphat)) / (rate_air + rate_water)
                    else:
                        fTmp = adt * (0.999999993201951 - alphat * (0.499999996857818 - alphat * (
                            0.166688704367924 - alphat * 0.0416714248986641)))
                    var so2 = Float64(cc[iso2])
                    var dair = so2 * rate_air * fTmp
                    var dwat = so2 * rate_water * fTmp
                    cc[iso2] = Float32(so2 - dair - dwat)
                    var ih = gi(ip, P_IH2SO4SL)
                    var iw = gi(ip, P_ISO4WSL)
                    csl[ih] = Float32(Float64(csl[ih]) + dair)
                    csl[iw] = Float32(Float64(csl[iw]) + dwat)

        # ---- CB5 packing (transform_cbm5_SOA with gpu_icell)
        var fP = met[unsafe_offset=o + qp]
        var fMix = fP / (Rg * tempr)
        var sl2 = sin(Pi * lat_grid / Float32(180.0))
        var ch4alt = tanh((fP / psl) / (Float32(0.01) + Float32(0.09) * sl2 * sl2)) ** Float32(0.5)
        var cCH4 = ch4b * ch4alt
        cCH4 = cCH4 * (Float32(1.0) + Float32(0.04) * sl2)
        cCH4 = cCH4 * fP / (tempr * Rg)
        cCH4 = cCH4 * mol2molec
        var cAir = fP / (tempr * Rg) * mol2molec
        var cH2 = Float32(5.0e-7) * cAir
        var cO2 = Float32(0.2095) * cAir
        var cH2O = met[unsafe_offset=o + gi(ip, Q_SHUM)] * fMix * fp[unsafe_offset=F_MWAIR] / fp[unsafe_offset=F_MWWAT]
        cH2O = cH2O * mol2molec
        var soa_b: Float32
        var xo2 = cc[gi(ip, P_IXO2)]
        if xo2 < 5.0e-5 and xo2 > -5.0e-5:
            soa_b = 1.0
        else:
            var no = cc[gi(ip, P_INO)]
            var e1 = no * Float32(2.6) * exp(Float32(365.0) / tempr)
            soa_b = e1 / (e1 + xo2 * Float32(6.8e-2) + cc[gi(ip, P_IHO2)] * Float32(7.737e-2) * exp(Float32(-1300.0) / tempr))
        for sp in range(nsp):
            cc[sp] = cc[sp] * mol2molec
        for i in range(nvar):
            conc[unsafe_offset=i * nn + lc] = cc[i]
        fixg[unsafe_offset=lc] = cH2O
        fixg[unsafe_offset=nn + lc] = cH2
        fixg[unsafe_offset=2 * nn + lc] = cO2
        fixg[unsafe_offset=3 * nn + lc] = cCH4
        fixg[unsafe_offset=4 * nn + lc] = cAir
        cmet[unsafe_offset=lc] = tempr
        cmet[unsafe_offset=nn + lc] = cAir
        cmet[unsafe_offset=2 * nn + lc] = fP
        cmet[unsafe_offset=3 * nn + lc] = cH2O
        cmet[unsafe_offset=4 * nn + lc] = soa_b
        for s in range(nph):
            photo[unsafe_offset=s * nn + lc] = rates[s]
        var h0 = hst_all[unsafe_offset=cell]
        hst[unsafe_offset=lc] = h0 if h0 > 0.0 else Float32(0.0)
        cvol[unsafe_offset=lc] = v
        for sp in range(nsp):
            cc[sp] = cc[sp] / mol2molec
        # ---- back to masses
        for sp in range(nsp):
            m[unsafe_offset=cb + sp] = cc[sp] * v
        for k in range(nsl):
            sl[unsafe_offset=cell * nsl + k] = csl[k] * v


# =====================================================================================================
@always_inline
def fu_cequil(T: Float32, rh: Float32, ip: IP, fp: GP, ft: GP) -> Float32:
    var nT = gi(ip, P_EQNT)
    var nRH = gi(ip, P_EQNRH)
    var oeq = gi(ip, T_EQ)
    var orh = gi(ip, T_RHLUT)
    var fT = T - fp[unsafe_offset=F_EQTMIN]
    var indT: Int
    if not (fT > 1.0):
        indT = 1
        fT = 0.0
    elif fT >= Float32(nT):
        indT = nT - 1
        fT = 1.0
    else:
        var fl = Float32(Int(fT))              # floor (fT > 1)
        indT = Int(fl)
        fT = fT - fl
    var indRh = 0
    for i in range(nRH):
        if ft[unsafe_offset=orh + i] < rh:
            indRh += 1
    var fRh: Float32
    if indRh == 0:
        indRh = 1
        fRh = 0.0
    elif indRh == nRH:
        indRh = nRH - 1
        fRh = 1.0
    else:
        var a = ft[unsafe_offset=orh + indRh - 1]
        var b = ft[unsafe_offset=orh + indRh]
        fRh = (a - rh) / (a - b)
    # eq(iRH, iT) 1-based at oeq + (iRH-1) + nRH*(iT-1)
    var e11 = ft[unsafe_offset=oeq + indRh + nRH * indT]            # (indRh+1, indT+1)
    var e10 = ft[unsafe_offset=oeq + indRh + nRH * (indT - 1)]      # (indRh+1, indT)
    var e01 = ft[unsafe_offset=oeq + (indRh - 1) + nRH * indT]      # (indRh, indT+1)
    var e00 = ft[unsafe_offset=oeq + (indRh - 1) + nRH * (indT - 1)]
    return (e11 * fT + e10 * (Float32(1.0) - fT)) * fRh + \
           (e01 * fT + e00 * (Float32(1.0) - fT)) * (Float32(1.0) - fRh)


@always_inline
def wet_growth(rh: Float32, alpha: Float32, beta: Float32, drh: Float32) -> Float32:
    """fu_wet_particle_simple growth factor."""
    if rh < drh:
        return 1.0
    elif rh <= 0.98:
        return alpha * ((beta - rh) / (Float32(1.0) - rh)) ** Float32(0.333333333333)
    elif rh <= 1.03:
        return alpha * (Float32(3.684) * (beta - Float32(0.98)) ** Float32(0.3333333333333) +
                        Float32(61.4) * (rh - Float32(0.98)) * (beta - Float32(1.0)) /
                        ((beta - Float32(0.98)) ** Float32(0.6666666667)))
    return alpha * (Float32(3.684) * (beta - Float32(0.98)) ** Float32(0.3333333333333) +
                    Float32(8.6) * (beta - Float32(1.0)) / ((beta - Float32(0.98)) ** Float32(0.6666666667)))


def pass2_kernel(ncolc: Int32, col0: Int32, ch: Int32, ip: IP, fp: GP, ft: GP,
                 m: GP, sl: GP, met: GP, vol: GP, cv: IP, hst_all: GP,
                 conc: GP, hst: GP, stat: IP, gcol: GP, wd: GP, err: IP, dt: Float32):
    var t = Int(global_idx.x)
    if t >= Int(ncolc):
        return
    var c = Int(col0) + t
    var nsp = gi(ip, P_NSP)
    var nz = gi(ip, P_NZ)
    var nmet = gi(ip, P_NMET)
    var nvar = gi(ip, P_NVAR)
    var nsl = gi(ip, P_NSL)
    var nn = Int(ch)
    var nct = Int(ncolc)
    var mb = (c * nz) * nmet
    var mol2molec = fp[unsafe_offset=F_MOL2MOLEC]
    var Rg = fp[unsafe_offset=F_RGAS]
    var cc = rebind[UP](stack_allocation[MAXSP, Float32]())
    var g = rebind[UP](stack_allocation[MAXSP, Float32]())
    var csl = rebind[UP](stack_allocation[MAXSL, Float32]())
    var olc = gi(ip, T_LOWC)
    for sp in range(nsp):
        g[sp] = 0.0
    var qt = gi(ip, Q_TEMP)
    var qrh = gi(ip, Q_RH)
    for L in range(nz):
        var o = mb + L * nmet
        var cell = c * nz + L
        var lc = t * nz + L
        var v = vol[unsafe_offset=cell]
        var cb = cell * nsp
        for sp in range(nsp):
            cc[sp] = m[unsafe_offset=cb + sp] / v
        for k in range(nsl):
            csl[k] = sl[unsafe_offset=cell * nsl + k] / v
        # ---- CB5 unpacking
        for i in range(nvar):
            var x = conc[unsafe_offset=i * nn + lc] / mol2molec
            if x < 0.0:
                g[i] = g[i] + x * v
                x = 0.0
                bump(err, E_CB5NEG)
            cc[i] = x
        hst_all[unsafe_offset=cell] = hst[unsafe_offset=lc]
        if stat[unsafe_offset=lc] < 0:
            bump(err, E_CB5)
        var T = met[unsafe_offset=o + qt]
        var rh = met[unsafe_offset=o + qrh]
        # ---- SIMPLE aerosol dynamics (forward, tau = 0, no OH aging: checked on the host)
        if gi(ip, P_IFSO4H2SO4) != 0:
            var ih = gi(ip, P_IH2SO4GSL)
            if ih >= 0:
                cc[gi(ip, P_ISO4F)] = cc[gi(ip, P_ISO4F)] + csl[ih]
                csl[ih] = 0.0
            var iw = gi(ip, P_ISO4WASL)
            if iw >= 0:
                cc[gi(ip, P_ISO4C)] = cc[gi(ip, P_ISO4C)] + csl[iw]
                csl[iw] = 0.0
        var inh3 = gi(ip, P_INH3)
        var ihno3 = gi(ip, P_IHNO3)
        var inh4no3 = gi(ip, P_INH4NO3)
        if gi(ip, P_IFNH4NO3) != 0:
            cc[inh3] = cc[inh3] + cc[inh4no3]
            cc[ihno3] = cc[ihno3] + cc[inh4no3]
            cc[inh4no3] = 0.0
        if gi(ip, P_IFSO4NH3) != 0:
            var iso4c = gi(ip, P_ISO4C)
            var iso4f = gi(ip, P_ISO4F)
            var SO4c = cc[iso4c]
            var SO4f = cc[iso4f]
            var NH3 = cc[inh3]
            var SO4tot = SO4c + SO4f
            var excNH3 = NH3 - SO4tot * Float32(1.5)
            if excNH3 < 0.0:
                var fracc = SO4c / SO4tot
                var fracf = SO4f / SO4tot
                cc[iso4c] = -excNH3 * fracc / Float32(1.5)
                cc[iso4f] = -excNH3 * fracf / Float32(1.5)
                var ic = gi(ip, P_INH415SO4C)
                var jf = gi(ip, P_INH415SO4F)
                cc[ic] = cc[ic] + cc[inh3] * fracc / Float32(1.5)
                cc[jf] = cc[jf] + cc[inh3] * fracf / Float32(1.5)
                cc[inh3] = 0.0
            else:
                cc[iso4c] = 0.0
                cc[iso4f] = 0.0
                var ic = gi(ip, P_INH415SO4C)
                var jf = gi(ip, P_INH415SO4F)
                cc[ic] = cc[ic] + SO4c
                cc[jf] = cc[jf] + SO4f
                cc[inh3] = excNH3
        if gi(ip, P_IFNH4NO3) != 0:
            var CEQ2 = fu_cequil(T, rh, ip, fp, ft)
            var NH3 = cc[inh3]
            var HNO3 = cc[ihno3]
            var NH4NO3 = cc[inh4no3]
            if not (NH3 >= 0.0 and HNO3 >= 0.0 and NH4NO3 == 0.0):
                bump(err, E_NH4NO3)
            else:
                var eps = NH3 * HNO3 - CEQ2
                if eps > 0.0:
                    var CEQ = sqrt(CEQ2)
                    var delta = Float32(0.5) * (NH3 - HNO3) / CEQ
                    if delta > 1.0e3:
                        cc[inh4no3] = HNO3
                        cc[ihno3] = 0.0
                        cc[inh3] = -HNO3 + NH3
                    elif delta < -1.0e3:
                        cc[inh4no3] = NH3
                        cc[ihno3] = HNO3 - NH3
                        cc[inh3] = 0.0
                    else:
                        var s = NH3 + HNO3
                        eps = eps / (s * s)
                        if eps < 1.0e-4:
                            var fTmp = (NH3 + HNO3) * eps
                            cc[inh4no3] = fTmp
                            cc[ihno3] = HNO3 - fTmp
                            cc[inh3] = NH3 - fTmp
                        else:
                            var fTmp = CEQ * sqrt(Float32(1.0) + delta * delta)
                            cc[inh4no3] = Float32(0.5) * (NH3 + HNO3) - fTmp
                            cc[ihno3] = Float32(0.5) * (HNO3 - NH3) + fTmp
                            cc[inh3] = Float32(0.5) * (NH3 - HNO3) + fTmp
                    if not (cc[inh4no3] >= 0.0 and cc[ihno3] >= 0.0 and cc[inh3] >= 0.0):
                        bump(err, E_NH4NO3)
        if gi(ip, P_IFNO3C) != 0:
            var fracconv: Float32 = 1.0
            var stick = fp[unsafe_offset=F_STICK]
            if stick > 0.0:
                if cc[ihno3] > 0.0:
                    var na: Float32 = 0.0
                    var nss = gi(ip, P_NSSLT)
                    var lss = gi(ip, L_ISSLT)
                    for i in range(nss):
                        na = na + cc[gi(ip, lss + i)] * Float32(0.4) / Float32(23.0e-3)
                    var sink: Float32 = 0.0
                    if na > 0.0:
                        var gf = wet_growth(rh, fp[unsafe_offset=F_SSALPHA], fp[unsafe_offset=F_SSBETA],
                                            fp[unsafe_offset=F_SSDRH])
                        var P = met[unsafe_offset=o + gi(ip, Q_PRESS)]
                        var D = Float32(13.13e-6) * (T / Float32(273.15)) ** Float32(1.75) * fp[unsafe_offset=F_PSL] / P
                        var mfp = Float32(2.0) * D * sqrt(fp[unsafe_offset=F_PI] * fp[unsafe_offset=F_MHNO3] /
                                                          (Float32(8.0) * Rg * T))
                        var oD = gi(ip, T_SSLTD)
                        for i in range(nss):
                            var Di = ft[unsafe_offset=oD + i]
                            var Kn = Float32(2.0) * mfp / gf / Di
                            sink = sink + Float32(12.0) * gf * D * cc[gi(ip, lss + i)] * (Float32(1.0) + Kn) / \
                                   (Float32(1.0) + (Float32(2.0) * Kn * (Float32(1.0) + Kn)) / stick) / \
                                   (fp[unsafe_offset=F_SSDENS] * Di * Di)
                    fracconv = exp(-dt * sink)
            var ino3c = gi(ip, P_INO3C)
            cc[ino3c] = cc[ino3c] + (Float32(1.0) - fracconv) * cc[ihno3]
            cc[ihno3] = fracconv * cc[ihno3]
        # ---- VBS gas-particle partitioning
        if gi(ip, P_IFVBS) != 0:
            for ib in range(5):
                var csat = fp[unsafe_offset=F_CSAT + ib] / T * Float32(298.0) * \
                           exp(fp[unsafe_offset=F_DH + ib] / Rg * (Float32(1.0) / Float32(298.0) - Float32(1.0) / T))
                for ab in range(2):
                    var igas = gi(ip, P_ITR + 0 + 2 * ib + 10 * ab)
                    var iaer = gi(ip, P_ITR + 1 + 2 * ib + 10 * ab)
                    var ctot = cc[igas] + cc[iaer]
                    if ctot > csat:
                        cc[igas] = csat
                        cc[iaer] = ctot - csat
                    else:
                        cc[igas] = ctot
                        cc[iaer] = 0.0
        # ---- check_mass_vector
        for sp in range(nsp):
            var x = cc[sp]
            if not (x >= 0.0):
                if -x < ft[unsafe_offset=olc + sp]:
                    g[sp] = g[sp] + x * v
                    cc[sp] = 0.0
                else:
                    bump(err, E_NEGMASS)
        for sp in range(nsp):
            m[unsafe_offset=cb + sp] = cc[sp] * v
        for k in range(nsl):
            sl[unsafe_offset=cell * nsl + k] = csl[k] * v
    for sp in range(nsp):
        gcol[unsafe_offset=sp * nct + t] = g[sp]

    # ---------------- scavenging, 2018 scheme
    var prc = cc                      # precipitation contents (reuse the local array)
    for sp in range(nsp):
        prc[sp] = 0.0
    var precip = met[unsafe_offset=mb + gi(ip, Q_PREC)]
    var scav = gi(ip, P_IFSCAV) != 0 and not (precip < Float32(1.0e-30) / Float32(3600.0)) and cv[unsafe_offset=c] != 0
    if scav:
        scavenge_col(c, nz, nsp, nmet, mb, ip, fp, ft, m, met, prc, err, dt, precip)
    for sp in range(nsp):
        wd[unsafe_offset=c * nsp + sp] = prc[sp]


def scavenge_col(c: Int, nz: Int, nsp: Int, nmet: Int, mb: Int, ip: IP, fp: GP, ft: GP, m: GP, met: GP,
                 prc: UP, err: IP, dt: Float32, precip: Float32):
    var tcc = met[unsafe_offset=mb + gi(ip, Q_TCC)]
    var mode = gi(ip, P_MSRMODE)
    var cape: Float32 = 0.0
    var abl: Float32 = 0.0
    var landfrac: Float32 = 0.0
    if mode == 1 or mode == 2:
        cape = met[unsafe_offset=mb + gi(ip, Q_CAPE)]
        abl = met[unsafe_offset=mb + gi(ip, Q_ABLH)]
    if mode == 2:
        landfrac = min(max(Float32(0.0), met[unsafe_offset=mb + gi(ip, Q_LANDFRAC)]), Float32(1.0))
    var qcw = gi(ip, Q_CWC3D)
    var qpw = gi(ip, Q_PWC3D)
    var qp = gi(ip, Q_PRESS)
    var qt = gi(ip, Q_TEMP)
    var Rg = fp[unsafe_offset=F_RGAS]
    var Pi = fp[unsafe_offset=F_PI]
    var adt = abs(dt)
    var iso2 = gi(ip, P_SCSO2)
    var inh3 = gi(ip, P_SCNH3)
    var olm = gi(ip, T_LOWM)
    var ospf = gi(ip, T_SPF)
    var cwc0 = met[unsafe_offset=mb + qcw]
    var L = nz - 1
    while L >= 0:
        var o = mb + L * nmet
        # ---- make_rain_in_cell_col
        var cwc_layer: Float32
        if L < nz - 1:
            cwc_layer = met[unsafe_offset=o + qcw] - met[unsafe_offset=o + nmet + qcw]
        else:
            cwc_layer = met[unsafe_offset=o + qcw]
        cwc_layer = max(Float32(0.0), cwc_layer)
        var fCC = min(Float32(0.999), max(tcc, Float32(1.0e-2)))
        var fP = met[unsafe_offset=o + qp]
        var fT = met[unsafe_offset=o + qt]
        var msr: Float32 = 1.0e3
        if mode == 0:
            var u = met[unsafe_offset=o + gi(ip, Q_U)]
            var v = met[unsafe_offset=o + gi(ip, Q_V)]
            msr = fp[unsafe_offset=F_MSRWIND] * sqrt(u * u + v * v + Float32(1.0)) / Float32(10000.0)
        elif mode == 1:
            msr = fp[unsafe_offset=F_MSRCAPE] * Float32(0.01) * (Float32(1.0) + sqrt(cape)) / max(Float32(500.0), abl)
        else:
            var u = met[unsafe_offset=o + gi(ip, Q_U)]
            var v = met[unsafe_offset=o + gi(ip, Q_V)]
            msr = fp[unsafe_offset=F_MSRCAPE] * Float32(0.01) * (Float32(1.0) + sqrt(cape)) / max(Float32(500.0), abl)
            msr = landfrac * msr + (Float32(1.0) - landfrac) * fp[unsafe_offset=F_MSRWIND] * \
                  sqrt(u * u + v * v + Float32(1.0)) / Float32(10000.0)
        var pwcColumn = met[unsafe_offset=mb + qpw]
        var cwcLayer: Float32
        var pwcLayer: Float32
        var cwcAB: Float32
        var pwcAB: Float32
        var pwcAT: Float32
        var rainy = True
        if pwcColumn > 1.0e-25:
            cwcLayer = cwc_layer
            cwcAB = met[unsafe_offset=o + qcw]
            pwcAB = met[unsafe_offset=o + qpw]
            if L < nz - 1:
                pwcAT = met[unsafe_offset=o + nmet + qpw]
            else:
                pwcAT = 0.0
            pwcLayer = pwcAB - pwcAT
        else:
            var cwcColumn = precip * Float32(3600.0)
            cwcAB = cwcColumn * frac_cwc_above(fP)
            cwcLayer = 0.0
            pwcLayer = 0.0
            pwcAT = 0.0
            pwcAB = 0.0
            if cwcAB < Float32(1.0e-20) * cwcColumn:
                rainy = False
            else:
                var ftmp: Float32
                if L < nz - 1:
                    ftmp = met[unsafe_offset=o + nmet + qp]
                else:
                    ftmp = met[unsafe_offset=o - nmet + qp]
                    ftmp = Float32(2.0) * fP - ftmp
                var cwcAT = cwcColumn * frac_cwc_above(ftmp)
                cwcLayer = cwcAB - cwcAT
                pwcAT = cwcAT
                pwcLayer = cwcLayer
                pwcColumn = cwcColumn
                pwcAB = cwcAB
        if rainy:
            if cwcLayer < Float32(1.0e-7) * cwcAB:
                cwcLayer = 0.0
            if pwcLayer < Float32(1.0e-7) * pwcAB:
                pwcLayer = 0.0
            if pwcAB < Float32(1.0e-7) * pwcColumn:
                rainy = False
        if rainy:
            var fTmp = precip / pwcColumn
            var deltarain = fTmp * pwcLayer
            var rain_in = fTmp * pwcAT
            var zsize = met[unsafe_offset=o + gi(ip, Q_DZ)]
            var cvol = met[unsafe_offset=mb + gi(ip, Q_DX)] * met[unsafe_offset=mb + gi(ip, Q_DY)] * zsize
            var mu = Float32(4.89032e-08) * (fT - fp[unsafe_offset=F_ZEROC]) + Float32(1.72558e-05)
            var rho = fP / (fp[unsafe_offset=F_RDRY] * fT)
            var nu = mu / rho
            var pr0 = rain_in / fCC
            var liquid: Float32
            var ds: Float32
            var dvel: Float32
            if fT > fp[unsafe_offset=F_FREEZE]:
                liquid = 1.0
                ds = max(Float32(1.0e-5), min(Float32(1.0e-2), Float32(7.0e-4) * sqrt(sqrt(pr0 * Float32(3600.0)))))
                dvel = Float32(10.0) * (Float32(1.0) - exp(Float32(-5.0e2) * ds)) * sqrt(Float32(1.2) / rho)
            else:
                liquid = 0.0
                ds = 1.0e-3
                dvel = 0.8
            var Re = dvel * ds / nu
            var lam = Float32(2.37e-5) * fT / fP
            # ---- scavenge_puff_2011 (one source)
            var szv = cvol * fCC
            var pr = rain_in / fCC
            var mbase = (c * nz + L) * nsp
            for isp0 in range(nsp):
                var isp = isp0
                if isp0 == iso2:
                    isp = nsp - 1
                if iso2 >= 0 and isp0 == nsp - 1:
                    isp = iso2
                var ma = m[unsafe_offset=mbase + isp]
                var mw = prc[isp]
                if ma + mw < ft[unsafe_offset=olm + isp]:
                    continue
                # material_properties
                var kind = Int(ft[unsafe_offset=ospf + 6 * isp])
                var wcf: Float32 = -1.0
                var eff: Float32 = 0.0
                if kind == 1:
                    var fSc = nu / ft[unsafe_offset=ospf + 6 * isp + 3]
                    eff = Float32(4.0) / (Re * fSc) * (Float32(2.0) + Float32(0.5657) * sqrt(Re) * (
                        fSc ** Float32(0.33333) + Float32(0.4) * sqrt(fSc))) * liquid
                    var H = ft[unsafe_offset=ospf + 6 * isp + 1] * exp(
                        ft[unsafe_offset=ospf + 6 * isp + 2] * ((Float32(1.0) / fT) - (Float32(1.0) / Float32(298.0))))
                    wcf = Rg * fT * H
                elif kind == 2:
                    var dw = ft[unsafe_offset=ospf + 6 * isp + 1] * ft[unsafe_offset=ospf + 6 * isp + 3]
                    var wden = ft[unsafe_offset=ospf + 6 * isp + 2]
                    var Kn = Float32(2.0) * lam / dw
                    var Cun = Float32(1.0) + Kn * (Float32(1.257) + Float32(0.4) * exp(Float32(-1.1) * Kn))
                    var Dif = fp[unsafe_offset=F_BOLTZ] * fT * Cun / (Float32(3.0) * Pi * mu * dw)
                    var fSc = nu / Dif
                    var fTau = dw * dw * wden * Cun / (Float32(18.0) * mu)
                    var phi = dw / ds
                    var st = Float32(2.0) * fTau * dvel / ds - Float32(1.0) / sqrt(Re) - Float32(0.08)
                    st = max(st, Float32(1.0e-5))
                    eff = Float32(4.0) / (Re * fSc) * (Float32(2.0) + Float32(0.5657) * sqrt(Re) * (
                        fSc ** Float32(0.33333) + Float32(0.4) * sqrt(fSc))) + \
                        Float32(4.0) * phi * (Float32(0.012) * liquid + (Float32(1.0) + Float32(2.0) * sqrt(Float32(0.5) * Re) * phi)) + \
                        exp(Float32(-1.8) / (st + sqrt(st)))
                    wcf = Rg * fT * Float32(1.0e10)
                if wcf < 0.0:
                    continue
                if isp == iso2:
                    var twz = (rain_in * dt + cwcLayer) * szv / zsize
                    var tsiv = ma * fCC + mw
                    var acid: Float32 = 0.0
                    var na = gi(ip, P_NACID)
                    var la = gi(ip, L_ACID)
                    for k in range(na):
                        acid = acid + prc[gi(ip, la + k)]
                    if inh3 >= 0:
                        acid = acid - prc[inh3]
                    if not (tsiv > 0.0):
                        if not (tsiv >= 0.0):
                            continue
                    else:
                        if twz > 0.0:
                            acid = acid / twz
                        else:
                            continue
                    if acid < 2.5e-6:
                        acid = 2.5e-6
                    var HS = Float32(1.2e-5) * exp(Float32(3000.0) * (Float32(1.0) / fT - Float32(1.0) / Float32(298.5)))
                    var Ks1 = exp(Float32(1964.1) / fT - Float32(10.91))
                    var ft2 = (Ks1 * Rg * fT * HS) / szv
                    var fB = (acid + ft2 * twz) * tsiv
                    var fC = -ft2 * tsiv
                    var eqf = Float32(2.0) * fC / (-fB - (fB * fB - Float32(4.0) * fC) ** Float32(0.5))
                    var f3 = Float32(1.0) - eqf * twz
                    if abs(f3) < 1.0e-3:
                        f3 = 1.0e-3
                    wcf = szv / twz / f3
                    if not (wcf >= 0.0):
                        bump(err, E_SCAV)
                        wcf = 1.0e-3
                if wcf < 1.0e-10:
                    continue
                var sc: Float32
                if pr > 1.0e-5:
                    var tau = Float32(1.5) * zsize * eff / (Float32(1000.0) * ds * wcf)
                    if tau > 0.01:
                        sc = (Float32(1.0) - exp(-tau)) * pr * wcf / zsize
                    elif tau >= 0.0:
                        sc = Float32(3.0) / (Float32(2.0) * Float32(1000.0)) * pr / ds * eff
                    else:
                        bump(err, E_SCAV)
                        sc = 0.0
                else:
                    sc = 0.0
                var ic = deltarain * wcf / (cwcLayer * wcf + zsize)
                if ic < 0.0:
                    bump(err, E_SCAV)
                var s = ic + sc
                if (s - s) != 0.0:
                    bump(err, E_SCAV)
                s = s * msr / (s + msr)
                var stau = s * adt
                if stau > 0.01:
                    stau = Float32(1.0) - exp(-stau)
                var unscav: Float32 = 0.0
                if sc > 0.0:
                    var A = zsize * sc / (s * pr * adt * wcf)
                    unscav = mw * A
                var amt = (ma * fCC - unscav) * stau
                ma = ma - amt
                mw = mw + amt
                if not (mw >= 0.0 and ma >= 0.0):
                    if mw < 0.0 and mw > Float32(-1.0e-4) * abs(amt):
                        mw = 0.0
                        ma = ma + mw
                    elif ma < 0.0 and ma > Float32(-1.0e-4) * abs(amt):
                        ma = 0.0
                        mw = ma + mw
                    else:
                        bump(err, E_SCAV)
                m[unsafe_offset=mbase + isp] = ma
                prc[isp] = mw
        L -= 1
    _ = cwc0


@always_inline
def frac_cwc_above(p: Float32) -> Float32:
    if p > 9.0e4:
        return 1.0
    elif p > 7.0e4:
        return (p - Float32(7.0e4)) / Float32(2.0e4)
    return 0.0


# =====================================================================================================
@always_inline
def imet4t(t: Float32) -> Int:
    """iMet4T, 1-based (nint: round half away from zero)."""
    if t < 200.0:
        return 1
    elif t > 300.0:
        return 21
    var x = (t - Float32(195.0)) / Float32(5.0)
    return Int(x + Float32(0.5)) if x >= 0.0 else -Int(-x + Float32(0.5))


def ocd_kernel(ncol: Int32, ip: IP, m: GP, met: GP, npair: Int32, psp: IP, popt: IP, nopt: Int32,
               ext: GP, emode: IP, o: GP):
    """make_optical_column_depth_map (no ones, no optical density map): per column and optical species,
    sum over levels and transport species of mass * extinction(RH or T of the level)."""
    var c = Int(global_idx.x)
    if c >= Int(ncol):
        return
    var nsp = gi(ip, P_NSP)
    var nz = gi(ip, P_NZ)
    var nmet = gi(ip, P_NMET)
    var qrh = gi(ip, Q_RH)
    var qt = gi(ip, Q_TEMP)
    var no = Int(nopt)
    var ob = c * no
    for k in range(no):
        o[unsafe_offset=ob + k] = 0.0
    for L in range(nz):
        var mo = (c * nz + L) * nmet
        var irh = imet4rh(met[unsafe_offset=mo + qrh])
        var it = imet4t(met[unsafe_offset=mo + qt])
        var cb = (c * nz + L) * nsp
        for p in range(Int(npair)):
            var k = Int(popt[unsafe_offset=p])
            var md = Int(emode[unsafe_offset=k])
            var ic = 1
            if md == 1:
                ic = irh
            elif md == 2:
                ic = it
            o[unsafe_offset=ob + k] = o[unsafe_offset=ob + k] + \
                m[unsafe_offset=cb + Int(psp[unsafe_offset=p])] * ext[unsafe_offset=k + no * (ic - 1)]
