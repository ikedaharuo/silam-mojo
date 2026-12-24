# Column records of the vertical transport built on the GPU (the column loop of
# adv_diffusion_vertical_v5_gpu): time and horizontal interpolation of the meteo and dispersion
# buffers, pressures at the dispersion layer tops, density, Courant numbers, settling meteo
# (T, RH with the vertical interpolation structure), meteo resistances and the CM relaxation
# factors (prepareDiffCMvert). The arithmetic follows the Fortran expression by expression
# (float, with the double steps where the Fortran has them); built with --fp-mode contract=off.
#
# Inputs (device):
#   hidx, hw  [ncol][nhc]      horizontal interpolation: 0-based meteo cell, weight
#   imet      [ncol]           0-based meteo cell of the column (fu_grid_index)
#   vidx, vw  [nz][ncol][nvc]  vertical interpolation for T, RH: 1-based meteo level, weight
#   cell      [2][ncol]        dx, dy of the dispersion cells
#   con       [3][nz+1]        disp_layer_top_m(0:nz), a_half_disp(1:nz+1), b_half_disp(1:nz+1)
#   abm       [2][nzm+2]       a_met(0:nzm+1), b_met(0:nzm+1)
#   met       float buffer, offsets in VF_* order: ps [2][nxym], z [2][nzm][nxym], rd [2][nzm][nxym],
#             T [2][ntl][nxym], RH [2][ntl][nxym], ps_present [nxym]  (slot 0 past, 1 future)
#   dsp       [4][2][nz][ncol] w, m, zsize (past, future), wadj (present, slot 0 only)
# Outputs: colf, cold (the column records of the vertical kernels), cm1 [ncol] (lowest-layer air
# mass for the CPU deposition path), cmax [nz] (bit patterns of the max Courant), bad [2]
# (non-monotonous pressure, dispersion top above the meteo top).

from std.math import abs
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu import global_idx
from adv.fmath import expf_glibc

comptime GP = Pointer[Float32, MutAnyOrigin]
comptime DP = Pointer[Float64, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime U32P = Pointer[UInt32, MutAnyOrigin]

comptime G_GRAV: Float32 = 9.815

comptime VF_HEIGHT = 1       # flag bits
comptime VF_SETTLE = 2
comptime VF_RH = 4
comptime VF_CMREL = 8
comptime VF_PSPRES = 16


@always_inline
def hint(met: GP, base: Int, nxym: Int, hidx: IP, hw: GP, hb: Int, nhc: Int, wp: Float32, wf: Float32) -> Float32:
    """sum_c w_c * (past * wp + future * (1 - wp)) of one meteo level (past at base, future at base + plane)."""
    var v: Float32 = 0.0
    for c in range(nhc):
        var i = Int(hidx[unsafe_offset=hb + c])
        var pa = met[unsafe_offset=base + i]
        var fu = met[unsafe_offset=base + nxym + i]
        v = v + hw[unsafe_offset=hb + c] * (pa * wp + fu * wf)
    return v


@always_inline
def rcpps(y: Float32, rtab: U32P) -> Float32:
    """x86 rcpps of a positive normal float: table of the host CPU for [1, 2), exponent applied."""
    var b = bitcast[DType.uint32](y)
    var e = Int32((b >> 23) & 0xFF)
    var t = rtab[unsafe_offset=Int(b & 0x7FFFFF)]
    var rb = UInt32(Int32(t) + ((Int32(127) - e) << 23))
    return bitcast[DType.float32](rb)


@always_inline
def pmet(abm: GP, nzm: Int, k: Int, ps: Float64) -> Float32:
    return Float32(Float64(abm[unsafe_offset=k]) + Float64(abm[unsafe_offset=nzm + 2 + k]) * ps)


def vfill_kernel(ncol64: Int64, nz32: Int32, nzm32: Int32, ncf32: Int32, nhc32: Int32, nvc32: Int32,
                 tl0_32: Int32, ntl32: Int32, nxym64: Int64, off_z: Int64, off_rd: Int64, off_t: Int64,
                 off_rh: Int64, off_psp: Int64, flags: Int32,
                 hidx: IP, hw: GP, imet: IP, vidx: IP, vw: GP, cell: GP, con: GP, abm: GP, met: GP, dsp: GP,
                 wp: Float32, sec: Float32, sec_abs: Float32, rhmiss: Float32,
                 colf: GP, cold: DP, cm1: GP, cmax: U32P, bad: IP, rtab: U32P):
    var col = Int(global_idx.x)
    var ncol = Int(ncol64)
    if col >= ncol:
        return
    var n = Int(nz32)
    var nzm = Int(nzm32)
    var nhc = Int(nhc32)
    var nvc = Int(nvc32)
    var nxym = Int(nxym64)
    var cb = col * Int(ncf32)
    var db = col * (n + 1)
    var hb = col * nhc
    var wf = Float32(1.0) - wp

    # surface pressure
    var ps32: Float32
    if (flags & VF_PSPRES) != 0:
        ps32 = 0.0
        for c in range(nhc):
            var i = Int(hidx[unsafe_offset=hb + c])
            ps32 = ps32 + hw[unsafe_offset=hb + c] * met[unsafe_offset=Int(off_psp) + i]
    else:
        ps32 = hint(met, 0, nxym, hidx, hw, hb, nhc, wp, wf)
    var ps = Float64(ps32)

    # pressures at the dispersion layer tops
    var nbadp = 0
    if (flags & VF_HEIGHT) != 0:
        cold[unsafe_offset=db] = ps
        var it = 1
        var zlo: Float32 = 0.0
        var zhi = hint(met, Int(off_z), nxym, hidx, hw, hb, nhc, wp, wf)
        for lev in range(1, n + 1):
            var ft = con[unsafe_offset=lev]
            while it <= nzm:
                if zhi > ft:
                    break
                it += 1
                zlo = zhi
                if it <= nzm:
                    zhi = hint(met, Int(off_z) + (it - 1) * 2 * nxym, nxym, hidx, hw, hb, nhc, wp, wf)
            if it > nzm:
                _ = Atomic.fetch_add(bad.unsafe_offset(1), Int32(1))
                it = nzm
            var ft1 = (ft - zhi) / (zlo - zhi)
            var pa = pmet(abm, nzm, it - 1, ps) * ft1 + pmet(abm, nzm, it, ps) * (Float32(1.0) - ft1)
            cold[unsafe_offset=db + lev] = Float64(pa)
    else:
        for lev in range(n + 1):
            cold[unsafe_offset=db + lev] = Float64(con[unsafe_offset=n + 1 + lev]) + \
                                           Float64(con[unsafe_offset=2 * (n + 1) + lev]) * ps
    for lev in range(n):
        if cold[unsafe_offset=db + lev] <= cold[unsafe_offset=db + lev + 1]:
            nbadp = 1
    if nbadp != 0:
        _ = Atomic.fetch_add(bad, Int32(1))

    # wind, air mass, density, Courant
    var dx = cell[unsafe_offset=col]
    var dy = cell[unsafe_offset=ncol + col]
    var pl = n * ncol            # one past or future field
    colf[unsafe_offset=cb] = 0.0
    for lev in range(1, n + 1):
        var j = (lev - 1) * ncol + col
        var wr = dsp[unsafe_offset=j] * wp + dsp[unsafe_offset=pl + j] * wf + dsp[unsafe_offset=6 * pl + j]
        var cm = dsp[unsafe_offset=2 * pl + j] * wp + dsp[unsafe_offset=3 * pl + j] * wf
        var zs = dsp[unsafe_offset=4 * pl + j] * wp + dsp[unsafe_offset=5 * pl + j] * wf
        var rho = cm / (dx * dy * zs)
        colf[unsafe_offset=cb + lev] = wr
        colf[unsafe_offset=cb + n + lev] = cm
        colf[unsafe_offset=cb + 2 * n + 1 + lev] = rho
        if lev == 1:
            colf[unsafe_offset=cb + 2 * n + 1] = rho
            cm1[unsafe_offset=col] = cm
        var cw = abs(sec * wr / cm)
        # non-negative floats order as their bit patterns
        _ = Atomic.max(cmax.unsafe_offset(lev - 1), bitcast[DType.uint32](cw))
        # gfortran -O3 -ffast-math: vectorised x/y = x * (2 r - y r r), r = rcpps(y); a lone tail element divides
        var gdp: Float32
        if (n % 4) % 2 == 1 and lev == n:
            gdp = dx * dy / cm
        else:
            var r = rcpps(cm, rtab)
            gdp = ((r + r) - cm * r * r) * (dx * dy)
        colf[unsafe_offset=cb + 3 * n + 1 + lev] = gdp

    # settling meteo
    if (flags & VF_SETTLE) != 0:
        for lev in range(1, n + 1):
            var vb = ((lev - 1) * ncol + col) * nvc
            var t: Float32 = 0.0
            var rh: Float32 = 0.0
            for c in range(nvc):
                var k = Int(vidx[unsafe_offset=vb + c]) - Int(tl0_32)
                var w = vw[unsafe_offset=vb + c]
                t = t + w * hint(met, Int(off_t) + k * 2 * nxym, nxym, hidx, hw, hb, nhc, wp, wf)
                if (flags & VF_RH) != 0:
                    rh = rh + w * hint(met, Int(off_rh) + k * 2 * nxym, nxym, hidx, hw, hb, nhc, wp, wf)
            colf[unsafe_offset=cb + 5 * n + 1 + lev] = t
            colf[unsafe_offset=cb + 6 * n + 1 + lev] = rh if (flags & VF_RH) != 0 else rhmiss
    else:
        for lev in range(1, n + 1):
            colf[unsafe_offset=cb + 5 * n + 1 + lev] = 0.0
            colf[unsafe_offset=cb + 6 * n + 1 + lev] = rhmiss

    # layer thicknesses of the two lowest layers
    var o = cb + 7 * n + nzm
    if (flags & VF_HEIGHT) != 0:
        colf[unsafe_offset=o + 4] = con[unsafe_offset=1] - con[unsafe_offset=0]
        colf[unsafe_offset=o + 5] = con[unsafe_offset=2] - con[unsafe_offset=1]
    else:
        var r0 = colf[unsafe_offset=cb + 2 * n + 1]
        var r1 = colf[unsafe_offset=cb + 2 * n + 2]
        var r2 = colf[unsafe_offset=cb + 2 * n + 3]
        colf[unsafe_offset=o + 4] = Float32(2.0 * (cold[unsafe_offset=db] - cold[unsafe_offset=db + 1]) /
                                            Float64((r0 + r1) * G_GRAV))
        colf[unsafe_offset=o + 5] = Float32(2.0 * (cold[unsafe_offset=db + 1] - cold[unsafe_offset=db + 2]) /
                                            Float64((r1 + r2) * G_GRAV))
    colf[unsafe_offset=o + 6] = dx * dy
    colf[unsafe_offset=o + 7] = ps32

    # meteo resistances
    var ob = cb + 7 * n + 2
    var im = Int(imet[unsafe_offset=col])
    colf[unsafe_offset=ob] = 0.0
    var rlast: Float32 = 0.0
    for k in range(1, nzm + 1):
        var base = Int(off_rd) + (k - 1) * 2 * nxym
        rlast = met[unsafe_offset=base + im] * wp + met[unsafe_offset=base + nxym + im] * wf
        colf[unsafe_offset=ob + k] = rlast
    colf[unsafe_offset=ob + nzm + 1] = rlast

    # CM relaxation (prepareDiffCMvert)
    var oc = cb + 4 * n + 1
    if (flags & VF_CMREL) != 0:
        var ilm = 1
        var frac: Float32 = 1.0
        for lev in range(1, n + 1):
            var pt = cold[unsafe_offset=db + lev]
            var r: Float32 = 0.0
            while Float64(pmet(abm, nzm, ilm, ps)) > pt:
                r = r + colf[unsafe_offset=ob + ilm] * frac
                frac = 1.0
                ilm += 1
            var p0 = pmet(abm, nzm, ilm - 1, ps)
            var p1 = pmet(abm, nzm, ilm, ps)
            var den = Float64(p1 - p0)
            frac = Float32((pt - Float64(p0)) / den)
            r = r + colf[unsafe_offset=ob + ilm] * frac
            var num = colf[unsafe_offset=cb + 2 * n + 1 + lev] * (G_GRAV * sec_abs)
            var ft = Float32(Float64(num) / (Float64(r) * (cold[unsafe_offset=db + lev - 1] - pt)))
            colf[unsafe_offset=oc + lev] = expf_glibc(-ft)
            frac = Float32((Float64(p1) - pt) / den)
    else:
        for lev in range(1, n + 1):
            colf[unsafe_offset=oc + lev] = 1.0
