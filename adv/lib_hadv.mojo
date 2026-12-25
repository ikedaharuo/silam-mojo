# SILAM EULERIAN_V5 horizontal advection (adv_euler_Galp_xy_v5 with the TRIANGLE_SLAB distributor) on GPU.
# Follows advection_eulerian_v5.silam.mod.f90 line by line: advect_cellboundaries(_fwd), get_linestuff_from_mm,
# get_linestuff_from_boundaries (Dirichlet), advect_mass_trislab and the write-back with the low-mass garbage.
# Build with  --fp-mode contract=off  (gfortran does not fuse a*b+c without -march).
#
# Mass maps live on the device in two sets (A, B) of four arrays: mass, x-, y-, z-moment, each
# (nSp, nSrc, nz, nx, ny) with species fastest, as SILAM's arM. One direction reads one set and writes the other.
# Kernels: line_kernel (thread per grid line: advected cell boundaries, Courant numbers),
#          spec_kernel (thread per line x source x species: slab redistribution),
#          reduce_kernel (deterministic per-level sums of garbage and boundary fluxes).
from std.memory import alloc, stack_allocation
from std.math import exp, log, fma
from std.time import perf_counter_ns
from std.sys import llvm_intrinsic
from std.atomic import Atomic
from std.os import getenv
from max.gpu import global_idx, block_idx, thread_idx, barrier
from max.gpu.sync import syncwarp
from max.gpu.memory import AddressSpace, async_copy, async_copy_commit_group, async_copy_wait_group, async_copy_wait_all
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer, Attribute, FuncAttribute
from std.ffi import OwnedDLHandle
from adv.fmath import cbrtf_glibc, expf_glibc, fsqrt, exp_glibc, log_glibc, XP, _f
from adv.glibc_tables import EXP_TAB, LOG_TAB, GLIBC_TAB_N
from chem.lib_cbm5_soa import (cb5_nvar, cb5_nphoto, cb5_create, cb5_set_params, cb5_host_ptr,
                               cb5_run_pinned, cb5_create_with, State as CB5State, SP as CB5SP,
                               cb5_kernel, hist_kernel, scan_kernel, scatter_kernel, gsum_kernel,
                               RBLOCK as CB5_RBLOCK)
from adv.chemcol import pass1_kernel, pass2_kernel, ocd_kernel, NERRC
from adv.vdep import vdcol_kernel, vdsp_kernel, NVDI, NVDS, NVC
from adv.cmet import cmet_kernel
from adv.emisnat import sslt_kernel, dms_kernel, sno_kernel, bvoc_kernel, wbd_kernel, nat_blend_kernel, NAT_ERR_WIND, NAT_ERR_Z, NAT_ERR_SALINITY, NAT_ERR_DMS, NAT_ERR_BVOC
from adv.vfill import vfill_kernel, U32P, VF_HEIGHT, VF_SETTLE, VF_RH, VF_CMREL, VF_PSPRES

comptime GP = Pointer[Float32, MutAnyOrigin]
comptime DP = Pointer[Float64, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]
comptime UP = Pointer[Float32, MutUntrackedOrigin]
comptime UDP = Pointer[Float64, MutUntrackedOrigin]

comptime BT_NONE = 0          # zero / periodic / MPI boundary: nothing injected
comptime BT_DIRICHLET = 1
comptime BT_POLAR = 2         # not supported here (host falls back to the CPU)

comptime NERR = 8
comptime E_NAN_MASS = 0       # "Gotcha! Wrong mass after X/Y"
comptime E_CM_FIXED = 1       # get_linestuff_from_mm: |cm| in [0.5, 0.500001) scaled by 0.9999 (message)
comptime E_CM_BAD = 2         # get_linestuff_from_mm: "Wrong center of mass"
comptime E_BND_NEG = 3        # "Negative concentration in boundary"
comptime E_SLAB_NEG = 4       # advect_mass_trislab: "non-positive slab"
comptime E_ZC_MSG = 5         # advect_mass_trislab: |fZC| >= 0.5 message (reset or scaled)
comptime E_ZC_BAD = 6         # advect_mass_trislab: "Strange mass centre" error
comptime E_CB = 7             # advect_cellboundaries: endless loop guard

comptime EV_OUT = 0          # slab leaves the domain: passengersOut(:, n+1) += passengersIn(:, ix)
comptime EV_THIN = 1         # thin slab: whole cell to ixto; a = geometry for momOut, d = dx(ixto)
comptime EV_LOOP = 2         # full piece of the slab in ixto: a = SS1, b = BL offset, c = BR_tmp - BL_tmp, d = dx
comptime EV_LEFT = 3         # leftover piece: a = SS1, b = BL offset, c = SS, d = dx
comptime EV_CAP = 3          # events per cell reserved (+8 per line); slabs of contiguous cells give < 2n+2

comptime TILE = 8             # cells per shared-memory event tile (trislab_w)
comptime SHCAP = 32            # events per tile kept in shared memory (else read from global)
comptime RING = 4              # input cells per lane in the shared ring of trislab_w
comptime PD = 3                # cells fetched ahead (cp.async) in trislab_w


@always_inline
def hwarps[T: DType]() -> Int:
    """Warps per block of the tiled spec_kernel: neighbouring memory (consecutive lines), walked in step
    (a barrier per tile) so that DRAM rows are shared. Bounded by 64K registers and 48 KB of shared memory."""
    comptime if T == DType.float32:
        return 12
    else:
        return 8
comptime NPART = 5            # per-thread partial sums: garbage, in_left, in_right, out_left, out_right
comptime BLOCK = 128

comptime DROP_FRACTION: Float64 = 1.0e-5
comptime MIN_FLOAT: Float32 = 1.1754943508222875e-38


@always_inline
def drop_mass() -> Float32:
    return Float32(Float64(MIN_FLOAT) / DROP_FRACTION)


@always_inline
def f32lit(x: Float64) -> Float64:
    """A default-real Fortran literal used in a double expression."""
    return Float64(Float32(x))


@always_inline
def flit[T: DType](x: Float64) -> Scalar[T]:
    """F32lit in the exact (double) mode, the plain value in the fast (float) mode."""
    comptime if T == DType.float64:
        return rebind[Scalar[T]](f32lit(x))
    else:
        return Scalar[T](x)


@always_inline
def fexp[T: DType](x: Scalar[T], tab: XP) -> Scalar[T]:
    comptime if T == DType.float64:
        return rebind[Scalar[T]](exp_glibc(rebind[Float64](x), tab))
    else:
        return rebind[Scalar[T]](exp(rebind[Float32](x)))


@always_inline
def flog[T: DType](x: Scalar[T], tab: XP) -> Scalar[T]:
    comptime if T == DType.float64:
        return rebind[Scalar[T]](log_glibc(rebind[Float64](x), tab))
    else:
        return rebind[Scalar[T]](log(rebind[Float32](x)))


@always_inline
def div_rn(a: Float64, b: Float64, rb: Float64) -> Float64:
    """Correctly rounded a / b from rb = RN(1/b) (Markstein: one product and two fused corrections)."""
    var q = a * rb
    var r = fma(-q, b, a)
    return fma(r, rb, q)


comptime RTHIRD: Float64 = 1.0 / 3.0


@always_inline
def fdiv[T: DType](a: Scalar[T], b: Scalar[T], rb: Scalar[T]) -> Scalar[T]:
    """Div_rn in the exact mode, a plain division in the fast mode."""
    comptime if T == DType.float64:
        return rebind[Scalar[T]](div_rn(rebind[Float64](a), rebind[Float64](b), rebind[Float64](rb)))
    else:
        return a / b


@always_inline
def set_flag(err: IP, k: Int):
    """Raise error flag k (read first: no store storm on one address)."""
    if err[unsafe_offset=k] == 0:
        err[unsafe_offset=k] = 1


@always_inline
def neg_sign(x: Float32) -> Bool:
    """Fortran SIGN(1.0, x) < 0 (signed zero honoured)."""
    return x < 0.0 or (x == 0.0 and (Float32(1.0) / x) < 0.0)


# ------------------------------------------------------------------------------- line kernel
@always_inline
def uline(wind: GP, wb: Int, i: Int, n: Int, ifloop: Bool, avg: Float32) -> Float32:
    if ifloop and (i == 0 or i == n):
        return avg
    return wind[unsafe_offset=wb + i]


@always_inline
def cb_fwd[T: DType = DType.float64](wind: GP, wb: Int, n: Int, ifloop: Bool, avg: Float32, fac: Float32, xrb: Pointer[Scalar[T], MutAnyOrigin], xout: Pointer[Scalar[T], MutAnyOrigin],
           ptime: GP, xb: Int, abs_sec: Float32, tab: XP) -> Int:
    """advect_cellboundaries_fwd with u_right = u * fac * 0.5. xrb, xout, ptime are line slices at xb."""
    comptime FT = Scalar[T]
    var nan = FT(0.0) / FT(0.0)
    for i in range(n + 1):
        xout[unsafe_offset=xb + i] = nan
        ptime[unsafe_offset=xb + i] = Float32(2.0) * abs_sec
    var ifirst = 0
    var ilast = n
    if ifloop:
        ilast = n - 1
    var nerr = 0
    for ix in range(ifirst, ilast + 1):
        var t = FT(abs_sec)
        var curix = ix
        var u_ix = (uline(wind, wb, ix, n, ifloop, avg) * fac) * Float32(0.5)
        var dir = -1 if neg_sign(u_ix) else 1
        var curpos: FT = 0.0
        var guard = 0
        while True:
            guard += 1
            if guard > 8 * (n + 2):
                nerr += 1
                break
            var nextix = curix + dir
            if nextix < 0:
                if ifloop:
                    curix = n
                    nextix = n - 1
                else:
                    var u0 = (uline(wind, wb, 0, n, ifloop, avg) * fac) * Float32(0.5)
                    xout[unsafe_offset=xb + ix] = FT(u0) * t
                    break
            if nextix > n:
                if ifloop:
                    curix = 0
                    nextix = 1
                else:
                    var un = (uline(wind, wb, n, n, ifloop, avg) * fac) * Float32(0.5)
                    xout[unsafe_offset=xb + ix] = xrb[unsafe_offset=xb + n] + FT(un) * t
                    break
            var dx = xrb[unsafe_offset=xb + nextix] - xrb[unsafe_offset=xb + curix]
            var pt = ptime[unsafe_offset=xb + curix]
            if FT(pt) < t:
                t = t - FT(pt)
                curpos = curpos + dx
                curix = nextix
                continue
            var ucur = (uline(wind, wb, curix, n, ifloop, avg) * fac) * Float32(0.5)
            var unext = (uline(wind, wb, nextix, n, ifloop, avg) * fac) * Float32(0.5)
            var alpha = FT(unext - ucur) / dx
            var alphat = alpha * t
            var incr: FT
            if abs(alphat) > 0.05:
                incr = (FT(ucur) * (fexp[T](alphat, tab) - 1.0)) / alpha
            else:
                incr = (FT(ucur) * t) * (0.999999993201951 + alphat * (0.499999996857818 +
                        alphat * (0.166688704367924 + alphat * (0.0416714248986641))))
            if abs(incr - dx) < flit[T](1.0e-8) * abs(dx):
                xout[unsafe_offset=xb + ix] = (xrb[unsafe_offset=xb + ix] + curpos) + dx
                break
            if abs(incr) > abs(dx):
                alphat = (alpha * dx) / FT(ucur)
                var ptn: FT
                if abs(alphat) > 0.03:
                    ptn = flog[T](1.0 + alphat, tab) / alpha
                else:
                    ptn = (dx / FT(ucur)) * (0.999999978838442 + alphat * (-0.499999951034358 +
                           alphat * (0.333523853000079 + alphat * (-0.250205777021259))))
                ptime[unsafe_offset=xb + curix] = Float32(ptn)
                t = t - FT(Float32(ptn))
                curpos = curpos + dx
                curix = nextix
            else:
                xout[unsafe_offset=xb + ix] = (xrb[unsafe_offset=xb + ix] + curpos) + incr
                break
    if ifloop:
        xout[unsafe_offset=xb + n] = xrb[unsafe_offset=xb + n] + xout[unsafe_offset=xb + 0]
    return nerr


@always_inline
def emit[T: DType](evk: IP, eva: Pointer[Scalar[T], MutAnyOrigin], evb: Pointer[Scalar[T], MutAnyOrigin], evc: Pointer[Scalar[T], MutAnyOrigin], evd: Pointer[Scalar[T], MutAnyOrigin], eve: Pointer[Scalar[T], MutAnyOrigin], eb: Int, mut ne: Int, cap: Int, kind: Int,
         ixto: Int, a: Float64, b: Float64, c: Float64, d: Float64):
    if ne < cap:
        eve[unsafe_offset=eb + ne] = Scalar[T](1.0 / d)
        evk[unsafe_offset=eb + ne] = Int32(ixto * 4 + kind)
        eva[unsafe_offset=eb + ne] = Scalar[T](a)
        evb[unsafe_offset=eb + ne] = Scalar[T](b)
        evc[unsafe_offset=eb + ne] = Scalar[T](c)
        evd[unsafe_offset=eb + ne] = Scalar[T](d)
    ne += 1


def make_events[T: DType](L: Int, n: Int, ifloop: Bool, xr: DP, xra: DP, xb: Int, evk: IP, eva: Pointer[Scalar[T], MutAnyOrigin], evb: Pointer[Scalar[T], MutAnyOrigin],
                evc: Pointer[Scalar[T], MutAnyOrigin], evd: Pointer[Scalar[T], MutAnyOrigin], eve: Pointer[Scalar[T], MutAnyOrigin], evo: IP) -> Bool:
    """The slab geometry of advect_mass_trislab's main loop for every source cell of the line (species-independent:
    where each slab goes and the fractions SS1, BL offsets, dx). Returns False on event overflow."""
    var cap = EV_CAP * n + 8
    var eb = L * cap
    var ob = L * (n + 2)
    var ne = 0
    var xn = xr[unsafe_offset=xb + n]
    var x0 = xr[unsafe_offset=xb + 0]
    var loopx: Float64 = 0.0
    var ixto = 0
    if ifloop and xra[unsafe_offset=xb + 0] < x0:
        loopx = xn - x0
        ixto = n
        while ixto >= 1:
            if xra[unsafe_offset=xb + 0] + loopx > xr[unsafe_offset=xb + ixto - 1]:
                break
            ixto -= 1
    for ix in range(1, n + 1):
        evo[unsafe_offset=ob + ix] = Int32(ne)
        var bl_abs = xra[unsafe_offset=xb + ix - 1]
        var br_abs = xra[unsafe_offset=xb + ix]
        var ss = br_abs - bl_abs
        if bl_abs + loopx >= xn:
            if ifloop:
                loopx = loopx - (xn - x0)
                ixto = 1
            else:
                ixto = n + 1
                emit[T](evk, eva, evb, evc, evd, eve, eb, ne, cap, EV_OUT, n + 1, 0.0, 0.0, 0.0, 0.0)
                continue
        var bl_tmp = bl_abs + loopx
        while ixto <= n:
            if bl_tmp < xr[unsafe_offset=xb + ixto]:
                break
            ixto += 1
        if not (ss > DROP_FRACTION * (xr[unsafe_offset=xb + ix] - xr[unsafe_offset=xb + ix - 1])):
            var geo: Float64 = 0.0
            var dxt: Float64 = 1.0
            if ixto >= 1 and ixto <= n:
                geo = (br_abs + bl_abs) - (xr[unsafe_offset=xb + ixto] + xr[unsafe_offset=xb + ixto - 1])
                dxt = xr[unsafe_offset=xb + ixto] - xr[unsafe_offset=xb + ixto - 1]
            emit[T](evk, eva, evb, evc, evd, eve, eb, ne, cap, EV_THIN, ixto, geo, 0.0 if ss >= 0.0 else 1.0, 0.0, dxt)
            continue
        # gfortran's unit-stride version of this loop multiplies by 1/SS (the last piece divides)
        var rss = 1.0 / ss
        while br_abs + loopx > xr[unsafe_offset=xb + ixto]:
            var br_tmp = xr[unsafe_offset=xb + ixto]
            var ss1 = (br_tmp - bl_tmp) * rss
            var fo: Float64 = 0.0
            var dxt: Float64 = 1.0
            if ixto > 0:
                fo = (bl_tmp - 0.5 * (xr[unsafe_offset=xb + ixto] + xr[unsafe_offset=xb + ixto - 1])) * rss
                dxt = xr[unsafe_offset=xb + ixto] - xr[unsafe_offset=xb + ixto - 1]
            emit[T](evk, eva, evb, evc, evd, eve, eb, ne, cap, EV_LOOP, ixto, ss1, fo, br_tmp - bl_tmp, dxt)
            bl_tmp = xr[unsafe_offset=xb + ixto]
            ixto += 1
            if ixto > n:
                if not ifloop:
                    break
                loopx = loopx - (xn - x0)
                bl_tmp = x0
                ixto = 1
        var br_tmp = br_abs + loopx
        if ss == 0.0:
            continue
        var ss1 = (br_tmp - bl_tmp) / ss
        var fo: Float64 = 0.0
        var dxt: Float64 = 1.0
        if ixto <= n and ixto > 0:
            fo = (bl_tmp - 0.5 * (xr[unsafe_offset=xb + ixto] + xr[unsafe_offset=xb + ixto - 1])) / ss
            dxt = xr[unsafe_offset=xb + ixto] - xr[unsafe_offset=xb + ixto - 1]
        emit[T](evk, eva, evb, evc, evd, eve, eb, ne, cap, EV_LEFT, ixto, ss1, fo, ss, dxt)
    evo[unsafe_offset=ob + n + 1] = Int32(ne)
    return ne <= cap


def line_kernel[T: DType = DType.float64](nl: Int32, n32: Int32, wind: GP, cmass: GP, xrb: DP, xrf: DP, xrt: DP, ptime: GP,
                abs_sec: Float32, sec: Float32, fwfac: Float32, ifloop32: Int32, lmax: GP, lsum: DP, err: IP,
                evk: IP, eva: DP, evb: DP, evc: DP, evd: DP, eve: DP, evo: IP, tab: XP, lsafe: IP):
    """advect_cellboundaries for every line: xrf = lineParams (from), xrt = lineParamsAdvected (to).
    lsafe[L] = 1: spec_kernel may write the line in place (no slab reaches beyond the next cell, the left
    inflow stays in cell 1, not periodic): every output cell it finalizes has already been read."""
    var L = Int(global_idx.x)
    if L >= Int(nl):
        return
    var n = Int(n32)
    var ifloop = ifloop32 != 0
    var wb = L * (n + 1)
    var cb = L * n
    var avg: Float32 = wind[unsafe_offset=wb]
    if ifloop:
        var w0 = wind[unsafe_offset=wb]
        var wn = wind[unsafe_offset=wb + n]
        if w0 != wn:
            avg = Float32(0.5) * (w0 + wn)
    # reference metrics
    xrb[unsafe_offset=wb] = 0.0
    for i in range(1, n + 1):
        xrb[unsafe_offset=wb + i] = xrb[unsafe_offset=wb + i - 1] + Float64(cmass[unsafe_offset=cb + i - 1])
    var nerr = 0
    if fwfac > -1.0:
        nerr += cb_fwd(wind, wb, n, ifloop, avg, fwfac + Float32(1.0), xrb, xrt, ptime, wb, abs_sec, tab)
    else:
        for i in range(n + 1):
            xrt[unsafe_offset=wb + i] = xrb[unsafe_offset=wb + i]
    if fwfac < 1.0:
        nerr += cb_fwd(wind, wb, n, ifloop, avg, fwfac - Float32(1.0), xrb, xrf, ptime, wb, abs_sec, tab)
    else:
        for i in range(n + 1):
            xrf[unsafe_offset=wb + i] = xrb[unsafe_offset=wb + i]
    if nerr > 0:
        set_flag(err, E_CB)
    if not make_events[T](L, n, ifloop, xrf, xrt, wb, evk, rebind[Pointer[Scalar[T], MutAnyOrigin]](eva), rebind[Pointer[Scalar[T], MutAnyOrigin]](evb),
                          rebind[Pointer[Scalar[T], MutAnyOrigin]](evc), rebind[Pointer[Scalar[T], MutAnyOrigin]](evd), rebind[Pointer[Scalar[T], MutAnyOrigin]](eve), evo):
        set_flag(err, E_CB)
        lsafe[unsafe_offset=L] = 0
    else:
        var safe = not ifloop
        if safe and (xrt[unsafe_offset=wb] - xrf[unsafe_offset=wb]) > 0.99 * (xrf[unsafe_offset=wb + 1] - xrf[unsafe_offset=wb]):
            safe = False
        var ob = L * (n + 2)
        var eb = L * (EV_CAP * n + 8)
        var ix = 1
        while safe and ix <= n:
            var e = Int(evo[unsafe_offset=ob + ix])
            var e1 = Int(evo[unsafe_offset=ob + ix + 1])
            while e < e1:
                var kk = Int(evk[unsafe_offset=eb + e])
                if (kk & 3) != EV_OUT and (kk >> 2) > ix + 1:
                    safe = False
                    break
                e += 1
            ix += 1
        lsafe[unsafe_offset=L] = 1 if safe else 0
    # Courant statistics (diagnostics only)
    var cmx: Float32 = 0.0
    var csm: Float64 = 0.0
    for i in range(1, n + 1):
        var w = uline(wind, wb, i, n, ifloop, avg)
        var c = abs((sec * w) / cmass[unsafe_offset=cb + i - 1])
        cmx = max(cmx, c)
        csm += Float64(c)
    lmax[unsafe_offset=L] = cmx
    lsum[unsafe_offset=L] = csm


# ------------------------------------------------------------------------------- species kernel
struct Cell(TrivialRegisterPassable):
    var m: Float32
    var cm: Float32
    var p1: Float32
    var p2: Float32

    @always_inline
    def __init__(out self, m: Float32, cm: Float32, p1: Float32, p2: Float32):
        self.m = m
        self.cm = cm
        self.p1 = p1
        self.p2 = p2


struct Line(TrivialRegisterPassable):
    """Addressing of one (line, source, species) and its input/output arrays."""
    var im: UP
    var imy: UP
    var io1: UP
    var io2: UP
    var om: UP
    var omy: UP
    var oo1: UP
    var oo2: UP
    var base: Int
    var cs: Int
    var obase: Int     # output addressing (the batch scratch): obase + (i - 1) * ocs
    var ocs: Int
    var n: Int
    var thr: Float32
    var ifmom: Bool
    var haveneg: Bool
    var b0: Cell       # boundary inflow cell 0
    var bn: Cell       # boundary inflow cell n+1
    var o0m: Float32   # passengersOut(0:2, 0)
    var o0p1: Float32
    var o0p2: Float32
    var onm: Float32   # passengersOut(0:2, n+1)
    var onp1: Float32
    var onp2: Float32
    # streaming output (non-periodic lines): target cells come in increasing order, so each output cell is
    # accumulated in registers (same rounding sequence) and written once, low-mass check included
    var stream: Bool
    var cur: Int       # cell in the accumulator (0: none)
    var hi: Int        # cells 1..hi are final in the output arrays
    var am: Float32
    var ap1: Float32
    var ap2: Float32
    var amo: Float32
    var garb: Float64
    var bad: Int32     # 1: NaN mass, 2: non-monotonic target

    @always_inline
    def __init__(out self, im: UP, imy: UP, io1: UP, io2: UP, om: UP, omy: UP, oo1: UP, oo2: UP,
                 base: Int, cs: Int, obase: Int, ocs: Int, n: Int, thr: Float32, ifmom: Bool, haveneg: Bool):
        self.im = im
        self.imy = imy
        self.io1 = io1
        self.io2 = io2
        self.om = om
        self.omy = omy
        self.oo1 = oo1
        self.oo2 = oo2
        self.base = base
        self.cs = cs
        self.obase = obase
        self.ocs = ocs
        self.n = n
        self.thr = thr
        self.ifmom = ifmom
        self.haveneg = haveneg
        self.b0 = Cell(0.0, 0.0, 0.0, 0.0)
        self.bn = Cell(0.0, 0.0, 0.0, 0.0)
        self.o0m = 0.0
        self.o0p1 = 0.0
        self.o0p2 = 0.0
        self.onm = 0.0
        self.onp1 = 0.0
        self.onp2 = 0.0
        self.stream = False
        self.cur = 0
        self.hi = 0
        self.am = 0.0
        self.ap1 = 0.0
        self.ap2 = 0.0
        self.amo = 0.0
        self.garb = 0.0
        self.bad = 0

    @always_inline
    def final(mut self, i: Int, m: Float32, mo: Float32, p1: Float32, p2: Float32):
        var k = self.oidx(i)
        if abs(m) <= self.thr:
            self.garb += Float64(m)
            self.om[unsafe_offset=k] = 0.0
            self.omy[unsafe_offset=k] = 0.0
            self.oo1[unsafe_offset=k] = 0.0
            self.oo2[unsafe_offset=k] = 0.0
        else:
            if not (abs(m) > 0.0):
                self.bad = 1
            self.om[unsafe_offset=k] = m
            self.omy[unsafe_offset=k] = mo
            self.oo1[unsafe_offset=k] = p1
            self.oo2[unsafe_offset=k] = p2

    @always_inline
    def zero(mut self, i: Int):
        """final(i, 0, 0, 0, 0): garb + 0.0 == garb (garb never is -0.0)."""
        var k = self.oidx(i)
        self.om[unsafe_offset=k] = 0.0
        self.omy[unsafe_offset=k] = 0.0
        self.oo1[unsafe_offset=k] = 0.0
        self.oo2[unsafe_offset=k] = 0.0

    @always_inline
    def goto(mut self, i: Int):
        if i == self.cur:
            return
        if i <= self.hi or i < self.cur:
            self.bad = 2
            return
        if self.cur > 0:
            self.final(self.cur, self.am, self.amo, self.ap1, self.ap2)
            self.hi = self.cur
        for j in range(self.hi + 1, i):
            self.zero(j)
        self.hi = i - 1
        self.cur = i
        self.am = 0.0
        self.ap1 = 0.0
        self.ap2 = 0.0
        self.amo = 0.0

    @always_inline
    def finish(mut self):
        if self.cur > 0:
            self.final(self.cur, self.am, self.amo, self.ap1, self.ap2)
            self.hi = self.cur
            self.cur = 0
        for j in range(self.hi + 1, self.n + 1):
            self.zero(j)
        self.hi = self.n

    @always_inline
    def idx(self, i: Int) -> Int:
        return self.base + (i - 1) * self.cs

    @always_inline
    def oidx(self, i: Int) -> Int:
        return self.obase + (i - 1) * self.ocs

    @always_inline
    def mass_in(self, i: Int) -> Float32:
        if i == 0:
            return self.b0.m
        if i == self.n + 1:
            return self.bn.m
        var m = self.im[unsafe_offset=self.idx(i)]
        if abs(m) < self.thr:
            return 0.0
        return m

    @always_inline
    def load_raw(self, i: Int) -> Cell:
        """The four input values of cell i (1..n), read together (issued ahead of their use)."""
        var k = self.idx(i)
        return Cell(self.im[unsafe_offset=k], self.imy[unsafe_offset=k], self.io1[unsafe_offset=k],
                    self.io2[unsafe_offset=k])

    @always_inline
    def fetch(self, ring: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], rbase: Int, i: Int, ilast: Int):
        """Asynchronous copy of the four input values of cell i (if i <= ilast) to its ring slot; one commit group per call."""
        if i <= ilast:
            var k = self.idx(i)
            var q = rbase + (i % RING) * 128
            async_copy[4](self.im.unsafe_offset(k).unsafe_address_space_cast[AddressSpace.GLOBAL](), ring.unsafe_offset(q))
            async_copy[4](self.imy.unsafe_offset(k).unsafe_address_space_cast[AddressSpace.GLOBAL](), ring.unsafe_offset(q + 32))
            async_copy[4](self.io1.unsafe_offset(k).unsafe_address_space_cast[AddressSpace.GLOBAL](), ring.unsafe_offset(q + 64))
            async_copy[4](self.io2.unsafe_offset(k).unsafe_address_space_cast[AddressSpace.GLOBAL](), ring.unsafe_offset(q + 96))
        async_copy_commit_group()

    @always_inline
    def fix(self, r: Cell, err: IP) -> Cell:
        """Load's processing of raw cell values."""
        var m = r.m
        if abs(m) < self.thr:
            return Cell(0.0, 0.0, 0.0, 0.0)
        var c = r.cm
        var a = r.p1
        var b = r.p2
        if self.ifmom:
            c = c / m
        else:
            a = a * m
            b = b * m
        var ft = abs(c)
        if not (ft < 0.5):
            if self.haveneg:
                c = 0.0
            else:
                set_flag(err, E_CM_FIXED)
                if ft < Float32(0.500001):
                    c = c * Float32(0.9999)
                else:
                    set_flag(err, E_CM_BAD)
        return Cell(m, c, a, b)

    @always_inline
    def load(self, i: Int, err: IP) -> Cell:
        """get_linestuff_from_mm for one cell: mass, centre of mass along the axis, the two other moments."""
        if i == 0:
            return self.b0
        if i == self.n + 1:
            return self.bn
        var k = self.idx(i)
        var m = self.im[unsafe_offset=k]
        if abs(m) < self.thr:
            return Cell(0.0, 0.0, 0.0, 0.0)
        var c = self.imy[unsafe_offset=k]
        var a = self.io1[unsafe_offset=k]
        var b = self.io2[unsafe_offset=k]
        if self.ifmom:
            c = c / m
        else:
            a = a * m
            b = b * m
        var ft = abs(c)
        if not (ft < 0.5):
            if self.haveneg:
                c = 0.0
            else:
                set_flag(err, E_CM_FIXED)
                if ft < Float32(0.500001):
                    c = c * Float32(0.9999)
                else:
                    set_flag(err, E_CM_BAD)
        return Cell(m, c, a, b)

    # passengersOut(0:2, i) = value   (assignment from a double expression)
    @always_inline
    def pset[T: DType, //](mut self, i: Int, m: Scalar[T], p1: Scalar[T], p2: Scalar[T]):
        if i == 0:
            self.o0m = Float32(m)
            self.o0p1 = Float32(p1)
            self.o0p2 = Float32(p2)
        elif i == self.n + 1:
            self.onm = Float32(m)
            self.onp1 = Float32(p1)
            self.onp2 = Float32(p2)
        elif self.stream:
            self.goto(i)
            self.am = Float32(m)
            self.ap1 = Float32(p1)
            self.ap2 = Float32(p2)
        else:
            var k = self.oidx(i)
            self.om[unsafe_offset=k] = Float32(m)
            self.oo1[unsafe_offset=k] = Float32(p1)
            self.oo2[unsafe_offset=k] = Float32(p2)

    # passengersOut(0:2, i) = passengersOut(0:2, i) + double expression
    @always_inline
    def padd[T: DType, //](mut self, i: Int, m: Scalar[T], p1: Scalar[T], p2: Scalar[T]):
        if i == 0:
            self.o0m = Float32(Scalar[T](self.o0m) + m)
            self.o0p1 = Float32(Scalar[T](self.o0p1) + p1)
            self.o0p2 = Float32(Scalar[T](self.o0p2) + p2)
        elif i == self.n + 1:
            self.onm = Float32(Scalar[T](self.onm) + m)
            self.onp1 = Float32(Scalar[T](self.onp1) + p1)
            self.onp2 = Float32(Scalar[T](self.onp2) + p2)
        elif self.stream:
            self.goto(i)
            self.am = Float32(Scalar[T](self.am) + m)
            self.ap1 = Float32(Scalar[T](self.ap1) + p1)
            self.ap2 = Float32(Scalar[T](self.ap2) + p2)
        else:
            var k = self.oidx(i)
            self.om[unsafe_offset=k] = Float32(Scalar[T](self.om[unsafe_offset=k]) + m)
            self.oo1[unsafe_offset=k] = Float32(Scalar[T](self.oo1[unsafe_offset=k]) + p1)
            self.oo2[unsafe_offset=k] = Float32(Scalar[T](self.oo2[unsafe_offset=k]) + p2)

    # passengersOut(0:2, i) = passengersOut(0:2, i) + passengersIn(0:2, ix)   (single precision)
    @always_inline
    def padd32(mut self, i: Int, c: Cell):
        if i == 0:
            self.o0m = self.o0m + c.m
            self.o0p1 = self.o0p1 + c.p1
            self.o0p2 = self.o0p2 + c.p2
        elif i == self.n + 1:
            self.onm = self.onm + c.m
            self.onp1 = self.onp1 + c.p1
            self.onp2 = self.onp2 + c.p2
        elif self.stream:
            self.goto(i)
            self.am = self.am + c.m
            self.ap1 = self.ap1 + c.p1
            self.ap2 = self.ap2 + c.p2
        else:
            var k = self.oidx(i)
            self.om[unsafe_offset=k] = self.om[unsafe_offset=k] + c.m
            self.oo1[unsafe_offset=k] = self.oo1[unsafe_offset=k] + c.p1
            self.oo2[unsafe_offset=k] = self.oo2[unsafe_offset=k] + c.p2

    @always_inline
    def pmass(self, i: Int) -> Float32:
        if i == 0:
            return self.o0m
        if i == self.n + 1:
            return self.onm
        if self.stream:
            return self.am
        return self.om[unsafe_offset=self.oidx(i)]

    # momOut(i) = momOut(i) + double expression; momOut(i) = value  (i in 1..n only)
    @always_inline
    def madd[T: DType, //](mut self, i: Int, v: Scalar[T]):
        if i >= 1 and i <= self.n:
            if self.stream:
                self.goto(i)
                self.amo = Float32(Scalar[T](self.amo) + v)
                return
            var k = self.oidx(i)
            self.omy[unsafe_offset=k] = Float32(Scalar[T](self.omy[unsafe_offset=k]) + v)

    @always_inline
    def mset[T: DType, //](mut self, i: Int, v: Scalar[T]):
        if i >= 1 and i <= self.n:
            if self.stream:
                self.goto(i)
                self.amo = Float32(v)
                return
            self.omy[unsafe_offset=self.oidx(i)] = Float32(v)


@always_inline
def trislab[T: DType](mut ln: Line, xr: DP, xra: DP, xb: Int, ifloop: Bool, cmrelax: Float32, err: IP, L: Int,
            evk: IP, eva: Pointer[Scalar[T], MutAnyOrigin], evb: Pointer[Scalar[T], MutAnyOrigin], evc: Pointer[Scalar[T], MutAnyOrigin], evd: Pointer[Scalar[T], MutAnyOrigin], eve: Pointer[Scalar[T], MutAnyOrigin], evo: IP):
    """advect_mass_trislab with ifCMout = .false., nPass = 2 (the two cross moments), iCellStart = 0,
    iCellEnd = n+1 (equivalent to SILAM's line-wide values: empty boundary cells are skipped anyway)."""
    comptime FT = Scalar[T]
    var n = ln.n
    var fzc_max: FT = 1.0 / 6.0
    var dm = drop_mass()
    # zero the output line
    ln.stream = not ifloop
    if not ln.stream:
        for i in range(1, n + 1):
            var k = ln.oidx(i)
            ln.om[unsafe_offset=k] = 0.0
            ln.omy[unsafe_offset=k] = 0.0
            ln.oo1[unsafe_offset=k] = 0.0
            ln.oo2[unsafe_offset=k] = 0.0
    var istart = 1 if ifloop else 0
    var iend = n if ifloop else n + 1
    # first advectable mass
    var ix = istart
    while ix <= iend:
        if abs(ln.mass_in(ix)) < dm:
            ix += 1
            continue
        break
    if ix > iend:
        if ln.stream:
            ln.finish()
        return

    var eb = L * (EV_CAP * n + 8)
    var ixto = 0
    if ix == 0:
        var c0 = ln.b0
        var ss = FT(xra[unsafe_offset=xb + 0]) - FT(xr[unsafe_offset=xb + 0])
        ixto = 1
        while ixto <= n and ss > FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + 0]):
            var dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
            var f = dxt / ss
            ln.pset(ixto, f * FT(c0.m), f * FT(c0.p1), f * FT(c0.p2))
            ixto += 1
        var ft = FT(xra[unsafe_offset=xb + 0]) - FT(xr[unsafe_offset=xb + ixto - 1])
        var f = ft / ss
        ln.pset(ixto, f * FT(c0.m), f * FT(c0.p1), f * FT(c0.p2))
        var dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
        ln.mset(ixto, (flit[T](-0.5) * (1.0 - ft / dxt)) * FT(ln.pmass(ixto)))
        ix = 1

    # main distribution loop: the species-independent geometry comes from make_events
    var ilast = min(iend, n)
    var ob = L * (n + 2)
    var raw = Cell(0.0, 0.0, 0.0, 0.0)
    if ix <= ilast:
        raw = ln.load_raw(ix)
    while ix <= ilast:
        var cur = raw
        if ix + 1 <= ilast:
            raw = ln.load_raw(ix + 1)      # prefetch the next cell
        var c = ln.fix(cur, err)
        if c.m == 0.0:
            ix += 1
            continue
        var fzc = FT(c.cm * cmrelax)
        if abs(fzc) >= 0.5:
            set_flag(err, E_ZC_MSG)
            if ln.haveneg:
                fzc = 0.0
            else:
                if abs(fzc) < 0.5001:
                    fzc = flit[T](0.999) * fzc
                else:
                    set_flag(err, E_ZC_BAD)
                    if ln.stream:
                        ln.finish()
                    return
        if not (abs(fzc) < fzc_max):
            fzc = -fzc_max if fzc < 0.0 else fzc_max
        var mmrl = 1.0 - 6.0 * fzc
        var alpha = 12.0 * fzc
        var e1 = Int(evo[unsafe_offset=ob + ix + 1])
        var e = Int(evo[unsafe_offset=ob + ix])
        while e < e1:
            var kk = Int(evk[unsafe_offset=eb + e])
            var kind = kk & 3
            var ixto = kk >> 2
            if kind == EV_OUT:
                ln.padd32(n + 1, c)
            elif kind == EV_THIN:
                if evb[unsafe_offset=eb + e] != 0.0:
                    set_flag(err, E_SLAB_NEG)
                ln.padd32(ixto, c)
                if ixto >= 1 and ixto <= n:
                    ln.madd(ixto, (FT(c.m * Float32(0.5)) * eva[unsafe_offset=eb + e]) / evd[unsafe_offset=eb + e])
            else:
                var ss1 = eva[unsafe_offset=eb + e]
                var fo = evb[unsafe_offset=eb + e]
                var ft = (mmrl + (flit[T](0.5) * alpha) * ss1) * ss1
                ln.padd(ixto, FT(c.m) * ft, FT(c.p1) * ft, FT(c.p2) * ft)
                if kind == EV_LOOP:
                    if ixto > 0:
                        var inner = (((flit[T](0.5) * mmrl + (alpha * ss1) * FT(RTHIRD)) + (flit[T](0.5) * alpha) * fo) * ss1 +
                                     mmrl * fo)
                        ln.madd(ixto, fdiv[T]((FT(c.m) * evc[unsafe_offset=eb + e]) * inner,
                                             evd[unsafe_offset=eb + e], eve[unsafe_offset=eb + e]))
                    mmrl = mmrl + alpha * ss1
                elif ixto <= n and ixto > 0:
                    var inner = (((ss1 * alpha) * FT(RTHIRD) + 0.5 * (alpha * fo + mmrl)) * ss1 + mmrl * fo) * ss1
                    ln.madd(ixto, fdiv[T](inner * (FT(c.m) * evc[unsafe_offset=eb + e]),
                                         evd[unsafe_offset=eb + e], eve[unsafe_offset=eb + e]))
            e += 1
        ix += 1

    # right boundary injection
    if not ifloop and ln.bn.m != 0.0:
        var cn = ln.bn
        var ss = FT(xr[unsafe_offset=xb + n]) - FT(xra[unsafe_offset=xb + n])
        ixto = 0
        while ixto <= n:
            if FT(xra[unsafe_offset=xb + n]) < FT(xr[unsafe_offset=xb + ixto]):
                break
            ixto += 1
        var ft = FT(xr[unsafe_offset=xb + ixto]) - FT(xra[unsafe_offset=xb + n])
        var f = ft / ss
        ln.padd(ixto, f * FT(cn.m), f * FT(cn.p1), f * FT(cn.p2))
        var dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
        ln.madd(ixto, (((flit[T](0.5) * (1.0 - ft / dxt)) * ft) / ss) * FT(cn.m))
        ixto += 1
        while ixto <= n:
            dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
            var g = dxt / ss
            ln.pset(ixto, g * FT(cn.m), g * FT(cn.p1), g * FT(cn.p2))
            ixto += 1
    if ln.stream:
        ln.finish()


@always_inline
def trislab_w[T: DType](mut ln: Line, alive_in: Bool, walk_in: Bool, fmi: Int, xr: DP, xra: DP, xb: Int, ifloop: Bool, cmrelax: Float32, err: IP, L: Int,
            evk: IP, eva: Pointer[Scalar[T], MutAnyOrigin], evb: Pointer[Scalar[T], MutAnyOrigin], evc: Pointer[Scalar[T], MutAnyOrigin], evd: Pointer[Scalar[T], MutAnyOrigin], eve: Pointer[Scalar[T], MutAnyOrigin], evo: IP):
    """trislab with the cells of a line walked by the whole warp together (all lanes of one line, species
    in the lanes): the events of TILE cells are staged in shared memory. Lanes that are not alive (padding,
    species without advection) only take part in the staging. Same arithmetic as trislab.
    Walking lanes (stream mode; walk_in: every species lane of a warp with some advection) go through the
    events of every cell, a cell without mass adding zeros (no change: the accumulators start at +0.0 and
    are never -0.0), so that the output cells of all lanes are finalized together (coalesced stores)."""
    comptime FT = Scalar[T]
    var n = ln.n
    var fzc_max: FT = 1.0 / 6.0
    var dm = drop_mass()
    # zero the output line
    ln.stream = not ifloop
    var live = alive_in
    var walk = walk_in and ln.stream
    if live and not ln.stream:
        for i in range(1, n + 1):
            var k = ln.oidx(i)
            ln.om[unsafe_offset=k] = 0.0
            ln.omy[unsafe_offset=k] = 0.0
            ln.oo1[unsafe_offset=k] = 0.0
            ln.oo2[unsafe_offset=k] = 0.0
    var istart = 1 if ifloop else 0
    var iend = n if ifloop else n + 1
    # first advectable mass
    var ix = istart
    if live:
        # = the search over mass_in(istart..iend); fmi: the first cell 1..n found by the prepass
        if istart == 0 and not (abs(ln.b0.m) < dm):
            ix = 0
        elif fmi <= n:
            ix = fmi
        elif iend == n + 1 and not (abs(ln.bn.m) < dm):
            ix = n + 1
        else:
            ix = iend + 1
        if ix > iend:
            if ln.stream and not walk:
                ln.finish()
            live = False

    var eb = L * (EV_CAP * n + 8)
    var ixto = 0
    if live and ix == 0:
        var c0 = ln.b0
        var ss = FT(xra[unsafe_offset=xb + 0]) - FT(xr[unsafe_offset=xb + 0])
        ixto = 1
        while ixto <= n and ss > FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + 0]):
            var dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
            var f = dxt / ss
            ln.pset(ixto, f * FT(c0.m), f * FT(c0.p1), f * FT(c0.p2))
            ixto += 1
        var ft = FT(xra[unsafe_offset=xb + 0]) - FT(xr[unsafe_offset=xb + ixto - 1])
        var f = ft / ss
        ln.pset(ixto, f * FT(c0.m), f * FT(c0.p1), f * FT(c0.p2))
        var dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
        ln.mset(ixto, (flit[T](-0.5) * (1.0 - ft / dxt)) * FT(ln.pmass(ixto)))
        ix = 1

    # main distribution loop: the species-independent geometry comes from make_events
    var ilast = min(iend, n)
    var ob = L * (n + 2)
    var lane = Int(thread_idx.x) % 32
    var shb = (Int(thread_idx.x) // 32) * SHCAP
    var sob = (Int(thread_idx.x) // 32) * (TILE + 1)
    var sk = stack_allocation[hwarps[T]() * SHCAP, Int32, address_space=AddressSpace.SHARED]()
    var sa = stack_allocation[hwarps[T]() * SHCAP, Scalar[T], address_space=AddressSpace.SHARED]()
    var sb = stack_allocation[hwarps[T]() * SHCAP, Scalar[T], address_space=AddressSpace.SHARED]()
    var sc = stack_allocation[hwarps[T]() * SHCAP, Scalar[T], address_space=AddressSpace.SHARED]()
    var sd = stack_allocation[hwarps[T]() * SHCAP, Scalar[T], address_space=AddressSpace.SHARED]()
    var se = stack_allocation[hwarps[T]() * SHCAP, Scalar[T], address_space=AddressSpace.SHARED]()
    var so = stack_allocation[hwarps[T]() * (TILE + 1), Int32, address_space=AddressSpace.SHARED]()
    var lstart = ix
    # input cells come through a per-lane ring in shared memory, PD cells ahead (cp.async)
    var ring = stack_allocation[hwarps[T]() * RING * 128, Float32, address_space=AddressSpace.SHARED]()
    var rbase = (Int(thread_idx.x) // 32) * (RING * 128) + lane
    if live:
        for q in range(PD):
            ln.fetch(ring, rbase, lstart + q, ilast)
    var t0 = 1
    while t0 <= ilast:
        var t1 = min(t0 + TILE - 1, ilast)
        var e0 = Int(evo[unsafe_offset=ob + t0])
        var cnt = Int(evo[unsafe_offset=ob + t1 + 1]) - e0
        var use_sh = cnt <= SHCAP
        var q = lane
        while q <= t1 - t0 + 1:
            so[sob + q] = evo[unsafe_offset=ob + t0 + q]
            q += 32
        if use_sh:
            q = lane
            while q < cnt:
                var g = eb + e0 + q
                sk[shb + q] = evk[unsafe_offset=g]
                sa[shb + q] = eva[unsafe_offset=g]
                sb[shb + q] = evb[unsafe_offset=g]
                sc[shb + q] = evc[unsafe_offset=g]
                sd[shb + q] = evd[unsafe_offset=g]
                se[shb + q] = eve[unsafe_offset=g]
                q += 32
        barrier()
        for cx in range(t0, t1 + 1):
            var part = live and cx >= lstart
            if not part and not walk:
                continue
            var c = Cell(0.0, 0.0, 0.0, 0.0)
            if part:
                ln.fetch(ring, rbase, cx + PD, ilast)
                async_copy_wait_group(PD)
                var rq = rbase + (cx % RING) * 128
                c = ln.fix(Cell(ring[rq], ring[rq + 32], ring[rq + 64], ring[rq + 96]), err)
                if c.m == 0.0:
                    if not walk:
                        continue
                    c = Cell(0.0, 0.0, 0.0, 0.0)
            var fzc = FT(c.cm * cmrelax)
            if abs(fzc) >= 0.5:
                set_flag(err, E_ZC_MSG)
                if ln.haveneg:
                    fzc = 0.0
                else:
                    if abs(fzc) < 0.5001:
                        fzc = flit[T](0.999) * fzc
                    else:
                        set_flag(err, E_ZC_BAD)
                        if ln.stream:
                            ln.finish()
                        live = False
                        walk = False
                        continue
            if not (abs(fzc) < fzc_max):
                fzc = -fzc_max if fzc < 0.0 else fzc_max
            var mmrl = 1.0 - 6.0 * fzc
            var alpha = 12.0 * fzc
            var e1 = Int(so[sob + cx - t0 + 1])
            var e = Int(so[sob + cx - t0])
            while e < e1:
                var qe = shb + e - e0
                var kk = Int(sk[qe]) if use_sh else Int(evk[unsafe_offset=eb + e])
                var kind = kk & 3
                var ixto = kk >> 2
                if kind == EV_OUT:
                    ln.padd32(n + 1, c)
                elif kind == EV_THIN:
                    var vb = sb[qe] if use_sh else evb[unsafe_offset=eb + e]
                    if vb != 0.0 and c.m != 0.0:
                        set_flag(err, E_SLAB_NEG)
                    ln.padd32(ixto, c)
                    if ixto >= 1 and ixto <= n:
                        var va = sa[qe] if use_sh else eva[unsafe_offset=eb + e]
                        var vd = sd[qe] if use_sh else evd[unsafe_offset=eb + e]
                        ln.madd(ixto, (FT(c.m * Float32(0.5)) * va) / vd)
                else:
                    var ss1 = sa[qe] if use_sh else eva[unsafe_offset=eb + e]
                    var fo = sb[qe] if use_sh else evb[unsafe_offset=eb + e]
                    var vc = sc[qe] if use_sh else evc[unsafe_offset=eb + e]
                    var vd = sd[qe] if use_sh else evd[unsafe_offset=eb + e]
                    var ve = se[qe] if use_sh else eve[unsafe_offset=eb + e]
                    var ft = (mmrl + (flit[T](0.5) * alpha) * ss1) * ss1
                    ln.padd(ixto, FT(c.m) * ft, FT(c.p1) * ft, FT(c.p2) * ft)
                    if kind == EV_LOOP:
                        if ixto > 0:
                            var inner = (((flit[T](0.5) * mmrl + (alpha * ss1) * FT(RTHIRD)) + (flit[T](0.5) * alpha) * fo) * ss1 +
                                         mmrl * fo)
                            ln.madd(ixto, fdiv[T]((FT(c.m) * vc) * inner, vd, ve))
                        mmrl = mmrl + alpha * ss1
                    elif ixto <= n and ixto > 0:
                        var inner = (((ss1 * alpha) * FT(RTHIRD) + 0.5 * (alpha * fo + mmrl)) * ss1 + mmrl * fo) * ss1
                        ln.madd(ixto, fdiv[T](inner * (FT(c.m) * vc), vd, ve))
                e += 1
        barrier()
        t0 = t1 + 1
    async_copy_wait_all()

    # right boundary injection
    if live and not ifloop and ln.bn.m != 0.0:
        var cn = ln.bn
        var ss = FT(xr[unsafe_offset=xb + n]) - FT(xra[unsafe_offset=xb + n])
        ixto = 0
        while ixto <= n:
            if FT(xra[unsafe_offset=xb + n]) < FT(xr[unsafe_offset=xb + ixto]):
                break
            ixto += 1
        var ft = FT(xr[unsafe_offset=xb + ixto]) - FT(xra[unsafe_offset=xb + n])
        var f = ft / ss
        ln.padd(ixto, f * FT(cn.m), f * FT(cn.p1), f * FT(cn.p2))
        var dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
        ln.madd(ixto, (((flit[T](0.5) * (1.0 - ft / dxt)) * ft) / ss) * FT(cn.m))
        ixto += 1
        while ixto <= n:
            dxt = FT(xr[unsafe_offset=xb + ixto]) - FT(xr[unsafe_offset=xb + ixto - 1])
            var g = dxt / ss
            ln.pset(ixto, g * FT(cn.m), g * FT(cn.p1), g * FT(cn.p2))
            ixto += 1
    if (live or walk) and ln.stream:
        ln.finish()


def spec_kernel[T: DType = DType.float64, MODE: Int = 0](nt: Int64, ntp: Int64, nssp32: Int32, nsp32: Int32, nsrc32: Int32, n32: Int32, nother32: Int32, levfast32: Int32, tiled32: Int32,
                sj: Int64, slev: Int64, cs: Int64,
                im: GP, imy: GP, io1: GP, io2: GP, om: GP, omy: GP, oo1: GP, oo2: GP,
                xrf: DP, xrt: DP, wind: GP, bndl: GP, bndr: GP, nbl: Int32, nbr: Int32, bspl: IP, bspr: IP,
                btl: Int32, btr: Int32, ione: Int32, thr: GP, abs_sec: Float32, sec: Float32,
                ifmom: Int32, haveneg: Int32, cmrelax: Float32, ifloop32: Int32, part: DP, err: IP,
                evk: IP, eva: DP, evb: DP, evc: DP, evd: DP, eve: DP, evo: IP,
                prof: Pointer[Int64, MutAnyOrigin], profon: Int32, lt0: Int64, lt1: Int64,
                imode: Int32, lsafe: IP, slot: IP):
    # threads come in lines of nssp >= nsp*nsrc (padded so that a warp does not straddle two lines);
    # this launch does the launch lines lt0..lt1-1 (a batch) and writes them to the batch scratch
    # (om..oo2: line lt-lt0, cell i, species/source q at ((lt - lt0) * n + i - 1) * nss + q)
    var tend = Int(lt1) * Int(nssp32)
    var tidp = Int(global_idx.x) + Int(lt0) * Int(nssp32)
    var over = tidp >= tend
    if over and tiled32 == 0:
        return
    if over:
        tidp = tend - 1    # padding warp of the last block: takes part in the barriers only
    var nsp = Int(nsp32)
    var nsrc = Int(nsrc32)
    var n = Int(n32)
    var nother = Int(nother32)
    var nssp = Int(nssp32)
    var spp = tidp % nssp
    var act = spp < nsp * nsrc and not over
    var tiled = tiled32 != 0
    if not act and not tiled:
        return
    var L = tidp // nssp
    var obase = ((L - Int(lt0)) * n) * (nsp * nsrc) + min(spp, nsp * nsrc - 1)
    if levfast32 > 0:
        # launch order: the levels of one line position together, so that the warps writing one map cell
        # (all levels and species) run at the same time; L keeps its meaning (j + nother * lev)
        var nzl = Int(levfast32)
        L = (L // nzl) + nother * (L % nzl)
    var tid = spp + nsp * nsrc * L
    var sp = spp % nsp
    var src = min(spp // nsp, nsrc - 1)
    var j = L % nother
    var lev = L // nother
    var base = sp + nsp * src + j * Int(sj) + lev * Int(slev)
    var ifloop = ifloop32 != 0
    var thrv = thr[unsafe_offset=sp]
    var ocs = nsp * nsrc
    var pom = om
    var pomy = omy
    var poo1 = oo1
    var poo2 = oo2
    if imode != 0:
        # lines flagged safe: in place; the others: their scratch slot
        if lsafe[unsafe_offset=L] != 0:
            pom = im
            pomy = imy
            poo1 = io1
            poo2 = io2
            obase = base
            ocs = Int(cs)
        else:
            obase = Int(slot[unsafe_offset=L]) * n * (nsp * nsrc) + min(spp, nsp * nsrc - 1)
    var ln = Line(rebind[UP](im), rebind[UP](imy), rebind[UP](io1), rebind[UP](io2), rebind[UP](pom),
                  rebind[UP](pomy), rebind[UP](poo1), rebind[UP](poo2), base, Int(cs), obase, ocs, n, thrv,
                  ifmom != 0, haveneg != 0)
    var garb: Float64 = 0.0
    var in0: Float64 = 0.0
    var inm: Float64 = 0.0
    var out0: Float64 = 0.0
    var outm: Float64 = 0.0

    # get_linestuff_from_mm: low-mass cells to garbage; does the species need advection?
    var skip = True
    var fmi = n + 1    # first cell (1..n) with an advectable mass (trislab_w's first-mass search)
    if act:
        var dmp = drop_mass()
        var i = 1
        while i <= n:
            # PF cells read together (independent loads in flight), summed in order
            comptime PF = 8
            if i + PF - 1 <= n:
                var v = SIMD[DType.float32, PF](0.0)
                comptime for u in range(PF):
                    v[u] = im[unsafe_offset=ln.idx(i + u)]
                comptime for u in range(PF):
                    var m = v[u]
                    if abs(m) < thrv:
                        garb += Float64(m)
                    else:
                        skip = False
                        if fmi > n and not (abs(m) < dmp):
                            fmi = i + u
                i += PF
            else:
                var m = im[unsafe_offset=ln.idx(i)]
                if abs(m) < thrv:
                    garb += Float64(m)
                else:
                    skip = False
                    if fmi > n and not (abs(m) < dmp):
                        fmi = i
                i += 1
        if not ifloop:
            if btl == BT_DIRICHLET and src == 0 and bspl[unsafe_offset=sp] >= 0:
                skip = False
            if btr == BT_DIRICHLET and src == 0 and bspr[unsafe_offset=sp] >= 0:
                skip = False
            # get_linestuff_from_boundaries (Dirichlet)
            var wb = L * (n + 1)
            var air_l = wind[unsafe_offset=wb] * abs_sec
            var air_r = (-wind[unsafe_offset=wb + n]) * abs_sec
            if air_l > 0.0 and btl == BT_DIRICHLET:
                if sec > 0.0:
                    var it = Int(bspl[unsafe_offset=sp])
                    if it >= 0:
                        var fm = bndl[unsafe_offset=it + Int(nbl) * L] * air_l
                        if fm > 0.0:
                            ln.b0 = Cell(fm, 0.0, 0.0, 0.0)
                            in0 += Float64(fm)
                        elif fm > -thrv:
                            if src == 0:
                                garb += Float64(fm)
                        else:
                            set_flag(err, E_BND_NEG)
                if Int(ione) == sp:
                    ln.b0 = Cell(air_l, 0.0, 0.0, 0.0)
                    in0 += Float64(air_l)
            if air_r > 0.0 and btr == BT_DIRICHLET:
                if sec > 0.0:
                    var it = Int(bspr[unsafe_offset=sp])
                    if it >= 0:
                        var fm = bndr[unsafe_offset=it + Int(nbr) * L] * air_r
                        if fm > 0.0:
                            ln.bn = Cell(fm, 0.0, 0.0, 0.0)
                            inm += Float64(fm)
                        elif fm > -thrv:
                            if src == 0:
                                garb += Float64(fm)
                        else:
                            set_flag(err, E_BND_NEG)
                if Int(ione) == sp:
                    ln.bn = Cell(air_r, 0.0, 0.0, 0.0)
                    inm += Float64(air_r)

    comptime if MODE == 1:
        part[unsafe_offset=tid] = garb
        return
    comptime if MODE == 2:
        skip = True
    if tiled:
        # does any lane of the warp advect? (then its species lanes walk the line together)
        var wfl = stack_allocation[hwarps[T](), Int32, address_space=AddressSpace.SHARED]()
        var wq = Int(thread_idx.x) // 32
        if Int(thread_idx.x) % 32 == 0:
            wfl[wq] = 0
        syncwarp()
        if act and not skip:
            wfl[wq] = 1
        syncwarp()
        # (fast mode only: in the exact mode the zero-mass lanes' double arithmetic would cost more than the stores)
        var walk = act and wfl[wq] != 0 and not ifloop and T == DType.float32
        if act and skip and not walk:
            for i in range(1, n + 1):
                var k = ln.oidx(i)
                pom[unsafe_offset=k] = 0.0
                pomy[unsafe_offset=k] = 0.0
                poo1[unsafe_offset=k] = 0.0
                poo2[unsafe_offset=k] = 0.0
        trislab_w[T](ln, act and not skip, walk, fmi, xrf, xrt, L * (n + 1), ifloop, cmrelax, err, L, evk,
                     rebind[Pointer[Scalar[T], MutAnyOrigin]](eva), rebind[Pointer[Scalar[T], MutAnyOrigin]](evb),
                     rebind[Pointer[Scalar[T], MutAnyOrigin]](evc), rebind[Pointer[Scalar[T], MutAnyOrigin]](evd),
                     rebind[Pointer[Scalar[T], MutAnyOrigin]](eve), evo)
        if not act:
            return
        if not skip:
            garb += ln.garb
            if ln.bad == 1:
                set_flag(err, E_NAN_MASS)
            elif ln.bad == 2:
                set_flag(err, E_CB)
            for i in range(1, n + 1 if not ln.stream else 1):
                var k = ln.oidx(i)
                var fm = pom[unsafe_offset=k]
                if abs(fm) <= thrv:
                    garb += Float64(fm)
                    pom[unsafe_offset=k] = 0.0
                    pomy[unsafe_offset=k] = 0.0
                    poo1[unsafe_offset=k] = 0.0
                    poo2[unsafe_offset=k] = 0.0
                elif not (abs(fm) > 0.0):
                    set_flag(err, E_NAN_MASS)
            if not ifloop:
                out0 += Float64(ln.o0m)
                outm += Float64(ln.onm)
    elif skip:
        for i in range(1, n + 1):
            var k = ln.oidx(i)
            pom[unsafe_offset=k] = 0.0
            pomy[unsafe_offset=k] = 0.0
            poo1[unsafe_offset=k] = 0.0
            poo2[unsafe_offset=k] = 0.0
    else:
        trislab[T](ln, xrf, xrt, L * (n + 1), ifloop, cmrelax, err, L, evk, rebind[Pointer[Scalar[T], MutAnyOrigin]](eva), rebind[Pointer[Scalar[T], MutAnyOrigin]](evb),
                   rebind[Pointer[Scalar[T], MutAnyOrigin]](evc), rebind[Pointer[Scalar[T], MutAnyOrigin]](evd), rebind[Pointer[Scalar[T], MutAnyOrigin]](eve), evo)
        garb += ln.garb
        if ln.bad == 1:
            set_flag(err, E_NAN_MASS)
        elif ln.bad == 2:
            set_flag(err, E_CB)
        # return masses and moments; small masses to garbage
        for i in range(1, n + 1 if not ln.stream else 1):
            var k = ln.oidx(i)
            var fm = pom[unsafe_offset=k]
            if abs(fm) <= thrv:
                garb += Float64(fm)
                pom[unsafe_offset=k] = 0.0
                pomy[unsafe_offset=k] = 0.0
                poo1[unsafe_offset=k] = 0.0
                poo2[unsafe_offset=k] = 0.0
            elif not (abs(fm) > 0.0):
                set_flag(err, E_NAN_MASS)
        if not ifloop:
            out0 += Float64(ln.o0m)
            outm += Float64(ln.onm)
    var nT = Int(nt)
    part[unsafe_offset=tid] = garb
    part[unsafe_offset=nT + tid] = in0
    part[unsafe_offset=2 * nT + tid] = inm
    part[unsafe_offset=3 * nT + tid] = out0
    part[unsafe_offset=4 * nT + tid] = outm


def lmem_report(c: DeviceContext) raises:
    print("lmem bytes/thread: emis", c.compile_function[emis_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "vfill", c.compile_function[vfill_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "vkernel32", c.compile_function[vkernel[0, DType.float32]]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "vkernel64", c.compile_function[vkernel[0, DType.float64]]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "vcol32", c.compile_function[vcol_kernel[DType.float32]]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "line32", c.compile_function[line_kernel[DType.float32]]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "spec32", c.compile_function[spec_kernel[DType.float32]]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "pass1", c.compile_function[pass1_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "pass2", c.compile_function[pass2_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "cb5", c.compile_function[cb5_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "cmet", c.compile_function[cmet_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "vdcol", c.compile_function[vdcol_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "vdsp", c.compile_function[vdsp_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "ocd", c.compile_function[ocd_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES),
          "bvoc", c.compile_function[bvoc_kernel]().get_attribute(Attribute.LOCAL_SIZE_BYTES))


def slot_kernel(nl: Int32, lsafe: IP, slot: IP, ulist: IP, cnt: IP):
    """Scratch slots of the unsafe lines (one thread; nl is a few thousand)."""
    if Int(global_idx.x) != 0:
        return
    var k = 0
    for L in range(Int(nl)):
        if lsafe[unsafe_offset=L] == 0:
            slot[unsafe_offset=L] = Int32(k)
            ulist[unsafe_offset=k] = Int32(L)
            k += 1
        else:
            slot[unsafe_offset=L] = -1
    cnt[unsafe_offset=0] = Int32(k)


def hcopyl_kernel(ne: Int64, n32: Int32, nss32: Int32, nother32: Int32, sj: Int64, slev: Int64, cs: Int64, ulist: IP,
                  sm: GP, smy: GP, so1: GP, so2: GP, dm: GP, dmy: GP, do1: GP, do2: GP):
    """Scratch slots of the unsafe lines -> map set."""
    var e = Int(global_idx.x)
    if e >= Int(ne):
        return
    var n = Int(n32)
    var nss = Int(nss32)
    var nother = Int(nother32)
    var q = e % nss
    var r = e // nss
    var i = r % n
    var L = Int(ulist[unsafe_offset=r // n])
    var k = q + (L % nother) * Int(sj) + (L // nother) * Int(slev) + i * Int(cs)
    dm[unsafe_offset=k] = sm[unsafe_offset=e]
    dmy[unsafe_offset=k] = smy[unsafe_offset=e]
    do1[unsafe_offset=k] = so1[unsafe_offset=e]
    do2[unsafe_offset=k] = so2[unsafe_offset=e]


def hcopy_kernel(ne: Int64, lt0: Int64, n32: Int32, nss32: Int32, nother32: Int32, levfast32: Int32,
                 sj: Int64, slev: Int64, cs: Int64, sm: GP, smy: GP, so1: GP, so2: GP,
                 dm: GP, dmy: GP, do1: GP, do2: GP):
    """Batch scratch -> map set (see spec_kernel's batch layout)."""
    var e = Int(global_idx.x)
    if e >= Int(ne):
        return
    var n = Int(n32)
    var nss = Int(nss32)
    var nother = Int(nother32)
    var q = e % nss
    var r = e // nss
    var i = r % n
    var L = Int(lt0) + r // n
    if levfast32 > 0:
        var nzl = Int(levfast32)
        L = (L // nzl) + nother * (L % nzl)
    var k = q + (L % nother) * Int(sj) + (L // nother) * Int(slev) + i * Int(cs)
    dm[unsafe_offset=k] = sm[unsafe_offset=e]
    dmy[unsafe_offset=k] = smy[unsafe_offset=e]
    do1[unsafe_offset=k] = so1[unsafe_offset=e]
    do2[unsafe_offset=k] = so2[unsafe_offset=e]


def reduce_kernel(nz32: Int32, nother32: Int32, nss32: Int32, part: DP, nt: Int64, lmax: GP, lsum: DP,
                  res: DP):
    """res[k][lev][ss] = sum over lines of level lev (fixed order); res[NPART*nz*nss + lev] = max Courant,
    res[NPART*nz*nss + nz + lev] = sum of Courant numbers."""
    var t = Int(global_idx.x)
    var nz = Int(nz32)
    var nss = Int(nss32)
    var nother = Int(nother32)
    if t >= nz * nss:
        return
    var lev = t // nss
    var ss = t % nss
    var nT = Int(nt)
    for k in range(NPART):
        var acc: Float64 = 0.0
        for j in range(nother):
            acc += part[unsafe_offset=k * nT + ss + nss * (j + nother * lev)]
        res[unsafe_offset=(k * nz + lev) * nss + ss] = acc
    if ss == 0:
        var cmx: Float32 = 0.0
        var csm: Float64 = 0.0
        for j in range(nother):
            cmx = max(cmx, lmax[unsafe_offset=j + nother * lev])
            csm += lsum[unsafe_offset=j + nother * lev]
        res[unsafe_offset=NPART * nz * nss + lev] = Float64(cmx)
        res[unsafe_offset=NPART * nz * nss + nz + lev] = csm


# ------------------------------------------------------------------------------------ host side
# pinned host layout (float32 slots); see hadv_host_ptr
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


struct VCol[T: DType](TrivialRegisterPassable):
    """Thread-local column arrays."""
    var pin: UP      # [3][NZ2] passengers in: mass, x moment, y moment (levels 0..nz+1)
    var pout: UP     # [3][NZ2]
    var cm: UP       # [NZ2] z centre of mass in (cm_line), levels 1..nz
    var mo: UP       # [NZ2] z moment/CM out (moment_line_out)
    var w: UP        # [NZ2] windRightTmp 0..nz
    var pt: UP       # [NZ2] passtime scratch for cb_fwd
    var rr: UP       # [NZ2] rho_over_R 0..nz
    var xr: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [NZ2] cell boundaries
    var xa: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [NZ2] advected boundaries
    var da: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [NZ2] A
    var db: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [NZ2] B
    var dc: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [NZ2] C
    var dp: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [NZ2] P
    var dq: Pointer[Scalar[Self.T], MutUntrackedOrigin]       # [3][NZ2] Q

    @always_inline
    def __init__(out self, pin: UP, pout: UP, cm: UP, mo: UP, w: UP, pt: UP, rr: UP, xr: Pointer[Scalar[Self.T], MutUntrackedOrigin], xa: Pointer[Scalar[Self.T], MutUntrackedOrigin],
                 da: Pointer[Scalar[Self.T], MutUntrackedOrigin], db: Pointer[Scalar[Self.T], MutUntrackedOrigin], dc: Pointer[Scalar[Self.T], MutUntrackedOrigin], dp: Pointer[Scalar[Self.T], MutUntrackedOrigin], dq: Pointer[Scalar[Self.T], MutUntrackedOrigin]):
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
    if err[unsafe_offset=k] == 0:     # read first: no store storm on one address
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
def vtrislab[T: DType = DType.float64](v: VCol[T], n: Int, istart: Int, iend: Int, haveneg: Bool, thr: Float32, err: IP):
    """advect_mass_trislab, ifLoop = .false., nPass = 2, cmrelax = 1, ifCMout = .true.
    pin/cm -> pout/mo with v.xr (lineParams) and v.xa (lineParamsAdvected)."""
    comptime FT = Scalar[T]
    var fzc_max: FT = 1.0 / 6.0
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
                v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(f * FT(v.pin[unsafe_offset=r * NZ2]))
            ixto += 1
        var ft = xa[unsafe_offset=0] - xr[unsafe_offset=ixto - 1]
        var f = ft / ss
        for r in range(3):
            v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(f * FT(v.pin[unsafe_offset=r * NZ2]))
        var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
        v.mo[unsafe_offset=ixto] = Float32((flit[T](-0.5) * (1.0 - ft / dxt)) * FT(v.pout[unsafe_offset=ixto]))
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
        var fzc = FT(v.cm[unsafe_offset=ix] * Float32(1.0))
        if abs(fzc) >= 0.5:
            vset_flag(err, VE_ZC_MSG)
            if haveneg:
                fzc = 0.0
            else:
                if abs(fzc) < 0.5001:
                    fzc = flit[T](0.999) * fzc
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
        if not (ss > FT(DROP_FRACTION) * (xr[unsafe_offset=ix] - xr[unsafe_offset=ix - 1])):
            if not (ss >= 0.0):
                vset_flag(err, VE_SLAB_NEG)
            v.pout[unsafe_offset=ixto] = v.pout[unsafe_offset=ixto] + m
            v.pout[unsafe_offset=NZ2 + ixto] = v.pout[unsafe_offset=NZ2 + ixto] + p1
            v.pout[unsafe_offset=2 * NZ2 + ixto] = v.pout[unsafe_offset=2 * NZ2 + ixto] + p2
            if ixto >= 1 and ixto <= n:
                var geo = (br_abs + bl_abs) - (xr[unsafe_offset=ixto] + xr[unsafe_offset=ixto - 1])
                var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
                v.mo[unsafe_offset=ixto] = Float32(FT(v.mo[unsafe_offset=ixto]) +
                                                   (FT(m * Float32(0.5)) * geo) / dxt)
            ix += 1
            continue
        # gfortran's unit-stride version of this loop multiplies by 1/SS (the last piece divides)
        var rss = 1.0 / ss
        var halpha = flit[T](0.5) * alpha
        while br_abs > xr[unsafe_offset=ixto]:
            var br_tmp = xr[unsafe_offset=ixto]
            var ss1 = (br_tmp - bl_tmp) * rss
            var ft = (mmrl + (flit[T](0.5) * alpha) * ss1) * ss1
            v.pout[unsafe_offset=ixto] = Float32(FT(v.pout[unsafe_offset=ixto]) + FT(m) * ft)
            v.pout[unsafe_offset=NZ2 + ixto] = Float32(FT(v.pout[unsafe_offset=NZ2 + ixto]) + FT(p1) * ft)
            v.pout[unsafe_offset=2 * NZ2 + ixto] = Float32(FT(v.pout[unsafe_offset=2 * NZ2 + ixto]) +
                                                           FT(p2) * ft)
            if ixto > 0:
                var fo = (bl_tmp - 0.5 * (xr[unsafe_offset=ixto] + xr[unsafe_offset=ixto - 1])) * rss
                var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
                var inner = (((flit[T](0.5) * mmrl + (alpha * ss1) * FT(RTHIRD)) + halpha * fo) * ss1 + mmrl * fo)
                v.mo[unsafe_offset=ixto] = Float32(FT(v.mo[unsafe_offset=ixto]) +
                                                   ((FT(m) * (br_tmp - bl_tmp)) * inner) / dxt)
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
        var ft = (mmrl + (flit[T](0.5) * alpha) * ss1) * ss1
        v.pout[unsafe_offset=ixto] = Float32(FT(v.pout[unsafe_offset=ixto]) + FT(m) * ft)
        v.pout[unsafe_offset=NZ2 + ixto] = Float32(FT(v.pout[unsafe_offset=NZ2 + ixto]) + FT(p1) * ft)
        v.pout[unsafe_offset=2 * NZ2 + ixto] = Float32(FT(v.pout[unsafe_offset=2 * NZ2 + ixto]) +
                                                       FT(p2) * ft)
        if ixto <= n and ixto > 0:
            var fo = (bl_tmp - 0.5 * (xr[unsafe_offset=ixto] + xr[unsafe_offset=ixto - 1])) / ss
            var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
            var inner = (((ss1 * alpha) * FT(RTHIRD) + 0.5 * (alpha * fo + mmrl)) * ss1 + mmrl * fo) * ss1
            v.mo[unsafe_offset=ixto] = Float32(FT(v.mo[unsafe_offset=ixto]) + (inner * (FT(m) * ss)) / dxt)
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
                v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(FT(v.pout[unsafe_offset=r * NZ2 + ixto]) +
                                                               f * FT(v.pin[unsafe_offset=r * NZ2 + n + 1]))
            var dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
            v.mo[unsafe_offset=ixto] = Float32(FT(v.mo[unsafe_offset=ixto]) +
                                               (((flit[T](0.5) * (1.0 - ft / dxt)) * ft) / ss) *
                                               FT(v.pin[unsafe_offset=n + 1]))
            ixto += 1
            while ixto <= n:
                dxt = xr[unsafe_offset=ixto] - xr[unsafe_offset=ixto - 1]
                var g = dxt / ss
                for r in range(3):
                    v.pout[unsafe_offset=r * NZ2 + ixto] = Float32(g * FT(v.pin[unsafe_offset=r * NZ2 + n + 1]))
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
def vcellbounds[T: DType = DType.float64](v: VCol[T], colf: GP, cb: Int, n: Int, tsign: Float32, vs: UP, settle: Bool, fwfac: Float32,
                abs_sec: Float32, err: IP, tab: XP):
    """advect_cellboundaries for the column: w = timeSign*(wind_right + vSettling)."""
    comptime FT = Scalar[T]
    v.xr[unsafe_offset=0] = 0.0
    for i in range(1, n + 1):
        v.xr[unsafe_offset=i] = v.xr[unsafe_offset=i - 1] + FT(colf[unsafe_offset=cb + n + i])
    for i in range(n + 1):
        var wr = colf[unsafe_offset=cb + i]
        if settle:
            wr = wr + vs[unsafe_offset=i]
        v.w[unsafe_offset=i] = tsign * wr
    var wg = rebind[GP](v.w)
    var pg = rebind[GP](v.pt)
    if fwfac > -1.0:
        if cb_fwd[T](wg, 0, n, False, Float32(0.0), fwfac + Float32(1.0), rebind[Pointer[Scalar[T], MutAnyOrigin]](v.xr), rebind[Pointer[Scalar[T], MutAnyOrigin]](v.xa), pg, 0, abs_sec, tab) != 0:
            vset_flag(err, VE_CB)
    else:
        for i in range(n + 1):
            v.xa[unsafe_offset=i] = v.xr[unsafe_offset=i]
    # fwfac < 1 would need xr_from /= xr (not supported: the host refuses it)


@always_inline
def vdiffuse[T: DType = DType.float64](v: VCol[T], prow: UP, cmd: UP, colf: GP, cold: DP, cb: Int, db: Int, n: Int, nzm: Int,
             pm: UP, sec_abs: Float32, vd: Float32, cmrel: Bool, err: IP, dbg: DP, dbgon: Bool) -> Float32:
    """Vertical diffusion of the 3 passenger rows prow[r*NZ2 + 0..nz] (mass and the x, y moments) with the
    z centres of mass cmd (relaxed here if cmrel). vd < -0.5: no dry deposition. Returns passDiff(0,0)."""
    comptime FT = Scalar[T]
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
    var pprev = FT(pm[unsafe_offset=0])
    var frac: Float32 = 1.0
    var rhoprev = colf[unsafe_offset=cb + o_rho + 1]
    for il in range(1, n + 1):
        var c = cmd[unsafe_offset=il]
        var pcm = FT(cold[unsafe_offset=db + il]) * FT(c + Float32(0.5)) + \
                  FT(cold[unsafe_offset=db + il - 1]) * FT(Float32(0.5) - c)
        while FT(pm[unsafe_offset=ilm]) > pcm:
            rs = rs + colf[unsafe_offset=cb + o_rd + ilm] * frac
            pprev = FT(pm[unsafe_offset=ilm])
            frac = 1.0
            ilm += 1
            if ilm > nzm + 1:
                vset_flag(err, VE_LEVMET)
                ilm = nzm + 1
                break
        frac = Float32((pcm - pprev) / FT(pm[unsafe_offset=ilm] - pm[unsafe_offset=ilm - 1]))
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
        frac = Float32((FT(pm[unsafe_offset=ilm]) - pcm) / FT(pm[unsafe_offset=ilm] - pm[unsafe_offset=ilm - 1]))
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
    var vdl = vd
    if vd >= Float32(-0.5):
        ilmin = 0
    else:
        vdl = 0.0
    rr[unsafe_offset=0] = vdl * colf[unsafe_offset=cb + o_rho]
    rr[unsafe_offset=n] = 0.0
    # ---- make_diffusion_passengers
    var tau = FT(sec_abs / Float32(max(1, nst)))
    if dbgon:
        dbg[unsafe_offset=0] = Float64(nst)
        dbg[unsafe_offset=180] = Float64(tau)
        dbg[unsafe_offset=181] = Float64(vdl)
        for i in range(n + 2):
            dbg[unsafe_offset=1 + i] = Float64(rr[unsafe_offset=i])
            dbg[unsafe_offset=20 + i] = Float64(prow[unsafe_offset=i])
            dbg[unsafe_offset=140 + i] = Float64(prow[unsafe_offset=NZ2 + i])
            dbg[unsafe_offset=200 + i] = Float64(cmd[unsafe_offset=i])
    var xmc: FT = 0.0
    var xpp: FT = 0.0
    for il in range(ilmin, n):
        var t = FT(rr[unsafe_offset=il]) * tau
        var g0 = FT(colf[unsafe_offset=cb + o_gdp + il - 1]) if il >= 1 else 0.0
        var g1 = FT(colf[unsafe_offset=cb + o_gdp + il])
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
    var mb: FT = 0.0
    var mba: FT = 0.0
    for il in range(ilmin, n + 1):
        mb += FT(prow[unsafe_offset=il])
        mba += FT(abs(prow[unsafe_offset=il]))
    # the matrix is the same in every sweep: factorize once (same operations, same results);
    # db(i+1) is replaced by 1/den after its use
    var rb: FT = 0.0
    var rl: FT = 0.0
    if nst > 0:
        rb = 1.0 / v.db[unsafe_offset=ilmin]
        v.dp[unsafe_offset=ilmin] = -(v.dc[unsafe_offset=ilmin] / v.db[unsafe_offset=ilmin])
        for i in range(ilmin, n - 1):
            var den = v.dp[unsafe_offset=i] * v.da[unsafe_offset=i + 1] + v.db[unsafe_offset=i + 1]
            v.dp[unsafe_offset=i + 1] = -(v.dc[unsafe_offset=i + 1] / den)
            v.db[unsafe_offset=i + 1] = 1.0 / den
        rl = 1.0 / (v.dp[unsafe_offset=n - 1] * v.da[unsafe_offset=n] + v.db[unsafe_offset=n])
    for _ in range(nst):
        for r in range(3):
            v.dq[unsafe_offset=r * NZ2 + ilmin] = FT(prow[unsafe_offset=r * NZ2 + ilmin]) * rb
        for i in range(ilmin, n - 1):
            var rd = v.db[unsafe_offset=i + 1]
            for r in range(3):
                v.dq[unsafe_offset=r * NZ2 + i + 1] = (FT(prow[unsafe_offset=r * NZ2 + i + 1]) -
                                                      v.dq[unsafe_offset=r * NZ2 + i] * v.da[unsafe_offset=i + 1]) * rd
        for r in range(3):
            v.dq[unsafe_offset=r * NZ2 + n] = (FT(prow[unsafe_offset=r * NZ2 + n]) -
                                              v.dq[unsafe_offset=r * NZ2 + n - 1] * v.da[unsafe_offset=n]) * rl
            prow[unsafe_offset=r * NZ2 + n] = Float32(v.dq[unsafe_offset=r * NZ2 + n])
        var i = n - 1
        while i >= ilmin:
            for r in range(3):
                prow[unsafe_offset=r * NZ2 + i] = Float32(v.dq[unsafe_offset=r * NZ2 + i] + v.dp[unsafe_offset=i] *
                                                          FT(prow[unsafe_offset=r * NZ2 + i + 1]))
            i -= 1
    var ma: FT = 0.0
    for il in range(ilmin, n + 1):
        ma += FT(prow[unsafe_offset=il])
    if not (abs(ma - mb) <= mba * 1.0e-4):
        vset_flag(err, VE_DIFF_MASS)
    if dbgon:
        for i in range(n + 2):
            dbg[unsafe_offset=40 + i] = Float64(prow[unsafe_offset=i])
            dbg[unsafe_offset=160 + i] = Float64(prow[unsafe_offset=NZ2 + i])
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


@always_inline
def vbounds[T: DType](v: VCol[T], colf: GP, cb: Int, n: Int, tsign: Float32, vs: UP, settle: Bool, fwfac: Float32,
            abs_sec: Float32, err: IP, tab: XP, xcb: DP, col: Int):
    """Cell boundaries: settling species compute their own, the others take the column's (vcol_kernel)."""
    if settle:
        vcellbounds[T](v, colf, cb, n, tsign, vs, settle, fwfac, abs_sec, err, tab)
        return
    var b = col * 2 * (n + 1)
    for i in range(n + 1):
        v.xr[unsafe_offset=i] = Scalar[T](xcb[unsafe_offset=b + i])
        v.xa[unsafe_offset=i] = Scalar[T](xcb[unsafe_offset=b + n + 1 + i])


def vcol_kernel[T: DType = DType.float64](ncol: Int64, nsrc32: Int32, nz32: Int32, nzm32: Int32, colf: GP, abm: GP, cv: IP,
                tsign: Float32, fwfac: Float32, abs_sec: Float32, err: IP, tab: XP, xcb: DP, pmc: GP):
    """Per column: the meteo pressures a + b*ps and the cell boundaries of the non-settling species."""
    var col = Int(global_idx.x)
    if col >= Int(ncol):
        return
    var n = Int(nz32)
    var nzm = Int(nzm32)
    var nsrc = Int(nsrc32)
    var ncf = 7 * n + nzm + 8
    var cb = col * ncf
    var psd = Float64(colf[unsafe_offset=cb + 7 * n + nzm + 7])
    var pb = col * (nzm + 2)
    for k in range(nzm + 2):
        pmc[unsafe_offset=pb + k] = Float32(Float64(abm[unsafe_offset=k]) + Float64(abm[unsafe_offset=nzm + 2 + k]) * psd)
    if cv[unsafe_offset=(nsrc + 1) * col + nsrc] == 0:
        return
    var wv = rebind[UP](stack_allocation[NZ2, Float32]())
    var ptv = rebind[UP](stack_allocation[NZ2, Float32]())
    var vsv = rebind[UP](stack_allocation[NZ2, Float32]())
    comptime UT = Pointer[Scalar[T], MutUntrackedOrigin]
    var d = rebind[UT](stack_allocation[NZ2, Scalar[T]]())
    var v = VCol[T](wv, wv, wv, wv, wv, ptv, wv,
                    rebind[UT](stack_allocation[NZ2, Scalar[T]]()), rebind[UT](stack_allocation[NZ2, Scalar[T]]()),
                    d, d, d, d, d)
    vcellbounds[T](v, colf, cb, n, tsign, vsv, False, fwfac, abs_sec, err, tab)
    var b = col * 2 * (n + 1)
    for i in range(n + 1):
        xcb[unsafe_offset=b + i] = Float64(v.xr[unsafe_offset=i])
        xcb[unsafe_offset=b + n + 1 + i] = Float64(v.xa[unsafe_offset=i])


def vkernel[MODE: Int = 0, T: DType = DType.float64](phase32: Int32, nthr: Int64, nsp32: Int32, nsrc32: Int32, nz32: Int32, nzm32: Int32, ncol: Int64,
            im: GP, ix_: GP, iy_: GP, iz_: GP, om: GP, ox: GP, oy: GP, oz: GP,
            colf: GP, cold: DP, abm: GP, spi: IP, spf: GP, bnd: GP, nbt32: Int32, cv: IP,
            m1: GP, zref: GP, vdv: GP, ddep: GP, ngas32: Int32, ndep32: Int32,
            part: DP, err: IP, sec: Float32, tsign: Float32, advfirst32: Int32, ifmom32: Int32, haveneg32: Int32,
            fwfac: Float32, cmrel32: Int32, settle32: Int32, humdep32: Int32, defrh: Float32, topdir32: Int32,
            ione32: Int32, dbg: DP, dbgcol: Int64, dbgsp: Int32, tab: XP, xcb: DP, pmc: GP):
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
    comptime UT = Pointer[Scalar[T], MutUntrackedOrigin]
    var v = VCol[T](pin, pout, cmv, mov, wv, ptv, rrv,
                    rebind[UT](stack_allocation[NZ2, Scalar[T]]()), rebind[UT](stack_allocation[NZ2, Scalar[T]]()),
                    rebind[UT](stack_allocation[NZ2, Scalar[T]]()), rebind[UT](stack_allocation[NZ2, Scalar[T]]()),
                    rebind[UT](stack_allocation[NZ2, Scalar[T]]()), rebind[UT](stack_allocation[NZ2, Scalar[T]]()),
                    rebind[UT](stack_allocation[3 * NZ2, Scalar[T]]()))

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
        var dbgon = col == Int(dbgcol) and sp == Int(dbgsp) and src == 0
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
                vbounds[T](v, colf, cb, n, tsign, vsv, settle, fwfac, abs_sec, err, tab, xcb, col)
                vtrislab[T](v, n, istart, iend, haveneg, thr, err)
                if abs(pout[unsafe_offset=0]) > thr:
                    vset_flag(err, VE_BOTTOM)
                bout += Float64(pout[unsafe_offset=0])
                tout += Float64(pout[unsafe_offset=n + 1])
                # stash (in place; not for an invalid source, whose input phase 2 still reads)
                for lev in range(1, n + 1):
                    if not srcok:
                        break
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
        var pmv = rebind[UP](pmc.unsafe_offset(col * (nzm + 2)))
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
            comptime if MODE & 1 == 0:
                ddv = vdiffuse[T](v, pout, mov, colf, cold, cb, db, n, nzm, pmv, abs_sec, vd, cmrel, err, dbg, dbgon)
        else:
            comptime if MODE & 1 == 0:
                ddv = vdiffuse[T](v, pin, cmv, colf, cold, cb, db, n, nzm, pmv, abs_sec, vd, cmrel, err, dbg, dbgon)
            comptime if MODE & 2 == 0:
                vbounds[T](v, colf, cb, n, tsign, vsv, settle, fwfac, abs_sec, err, tab, xcb, col)
                vtrislab[T](v, n, istart, iend, haveneg, thr, err)
            else:
                for i in range(3 * NZ2):
                    pout[unsafe_offset=i] = pin[unsafe_offset=i]
            if dbgon:
                for i in range(n + 2):
                    dbg[unsafe_offset=60 + i] = Float64(v.xr[unsafe_offset=i])
                    dbg[unsafe_offset=80 + i] = Float64(v.xa[unsafe_offset=i])
                    dbg[unsafe_offset=100 + i] = Float64(pout[unsafe_offset=i])
                    dbg[unsafe_offset=120 + i] = Float64(mov[unsafe_offset=i])
                    dbg[unsafe_offset=220 + i] = Float64(v.w[unsafe_offset=i])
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


# =============================================================================================== HOST
comptime H_WINDX = 0
comptime H_WINDY = 1
comptime H_CMX = 2
comptime H_CMY = 3
comptime H_BNDW = 4
comptime H_BNDE = 5
comptime H_BNDS = 6
comptime H_BNDN = 7
comptime H_THR = 8
comptime H_BSP = 9      # int32 [4][nsp]: W, E, S, N
comptime H_NIN = 10     # end of the input region
comptime H_RES = 10     # float64 [2 dirs][NPART*nz*nss + 2*nz]
comptime H_ERR = 11     # int32 [NERR]
comptime H_N = 12


struct State(Movable):
    var ctx: DeviceContext
    var nsp: Int
    var nsrc: Int
    var nz: Int
    var nx: Int
    var ny: Int
    var nbmax: Int
    var nmap: Int
    var maps: DeviceBuffer[DType.float32]   # 4 * nmap: m, mx, my, mz (one set: the advection writes in place)
    var cur: Int                            # always 0 (one map set)
    var hscr: DeviceBuffer[DType.float32]   # horizontal advection batch scratch: 4 * hscap
    var hscap: Int
    var hnb: Int                            # horizontal advection batches (HADV_NB, default 8)
    var lsafe: DeviceBuffer[DType.int32]    # per line: 1 = may be written in place (line_kernel)
    var lslot: DeviceBuffer[DType.int32]    # scratch slot of an unsafe line
    var ulist: DeviceBuffer[DType.int32]    # unsafe lines by slot
    var hcnt: DeviceBuffer[DType.int32]
    var hcnth: HostBuffer[DType.int32]
    var hinpl: Bool                         # in-place mode for safe lines (HADV_INPLACE != 0)
    var xrb: DeviceBuffer[DType.float64]
    var xrf: DeviceBuffer[DType.float64]
    var xrt: DeviceBuffer[DType.float64]
    var ptime: DeviceBuffer[DType.float32]
    var lmax: DeviceBuffer[DType.float32]
    var lsum: DeviceBuffer[DType.float64]
    var part: DeviceBuffer[DType.float64]
    var evk: DeviceBuffer[DType.int32]
    var evo: DeviceBuffer[DType.int32]
    var eva: DeviceBuffer[DType.float64]
    var evb: DeviceBuffer[DType.float64]
    var evc: DeviceBuffer[DType.float64]
    var evd: DeviceBuffer[DType.float64]
    var eve: DeviceBuffer[DType.float64]
    var res: DeviceBuffer[DType.float64]
    var err: DeviceBuffer[DType.int32]
    var gtab: DeviceBuffer[DType.uint64]  # glibc exp/log tables
    var din: DeviceBuffer[DType.float32]
    var h: HostBuffer[DType.float32]
    var off: List[Int]
    var fast: Bool
    var verbose: Bool
    var prof: DeviceBuffer[DType.int64]
    var profon: Bool
    var hwk: Int       # warps per block of the tiled spec_kernel (0: not yet known)
    var block: Int

    def __init__(out self, nsp: Int, nsrc: Int, nz: Int, nx: Int, ny: Int, nbmax: Int) raises:
        self.ctx = DeviceContext()
        self.nsp = nsp
        self.nsrc = nsrc
        self.nz = nz
        self.nx = nx
        self.ny = ny
        self.nbmax = max(nbmax, 1)
        self.nmap = nsp * nsrc * nz * nx * ny
        self.cur = 0
        var nlx = nz * ny
        var nly = nz * nx
        var nxr = max(nlx * (nx + 1), nly * (ny + 1))
        var nss = nsp * nsrc
        if getenv("SADV_LMEM_REPORT") == "1":
            lmem_report(self.ctx)
        self.maps = self.ctx.enqueue_create_buffer[DType.float32](4 * self.nmap)
        self.hscr = self.ctx.enqueue_create_buffer[DType.float32](4)
        self.hscap = 1
        var nbs = getenv("HADV_NB")
        self.hnb = max(Int(nbs), 1) if nbs != "" else 8
        var nlm = max(nz * nx, nz * ny)
        self.lsafe = self.ctx.enqueue_create_buffer[DType.int32](nlm)
        self.lslot = self.ctx.enqueue_create_buffer[DType.int32](nlm)
        self.ulist = self.ctx.enqueue_create_buffer[DType.int32](nlm)
        self.hcnt = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.hcnth = self.ctx.enqueue_create_host_buffer[DType.int32](1)
        self.hinpl = getenv("HADV_INPLACE") != "0"
        self.xrb = self.ctx.enqueue_create_buffer[DType.float64](nxr)
        self.xrf = self.ctx.enqueue_create_buffer[DType.float64](nxr)
        self.xrt = self.ctx.enqueue_create_buffer[DType.float64](nxr)
        self.ptime = self.ctx.enqueue_create_buffer[DType.float32](nxr)
        self.lmax = self.ctx.enqueue_create_buffer[DType.float32](max(nlx, nly))
        self.lsum = self.ctx.enqueue_create_buffer[DType.float64](max(nlx, nly))
        self.part = self.ctx.enqueue_create_buffer[DType.float64](NPART * nss * max(nlx, nly))
        var nev = max(nlx * (EV_CAP * nx + 8), nly * (EV_CAP * ny + 8))
        self.evk = self.ctx.enqueue_create_buffer[DType.int32](nev)
        self.eva = self.ctx.enqueue_create_buffer[DType.float64](nev)
        self.evb = self.ctx.enqueue_create_buffer[DType.float64](nev)
        self.evc = self.ctx.enqueue_create_buffer[DType.float64](nev)
        self.evd = self.ctx.enqueue_create_buffer[DType.float64](nev)
        self.eve = self.ctx.enqueue_create_buffer[DType.float64](nev)
        self.evo = self.ctx.enqueue_create_buffer[DType.int32](max(nlx * (nx + 2), nly * (ny + 2)))
        var nres = NPART * nz * nss + 2 * nz
        self.res = self.ctx.enqueue_create_buffer[DType.float64](2 * nres)
        self.err = self.ctx.enqueue_create_buffer[DType.int32](NERR)
        self.gtab = self.ctx.enqueue_create_buffer[DType.uint64](GLIBC_TAB_N)
        var ht = self.ctx.enqueue_create_host_buffer[DType.uint64](GLIBC_TAB_N)
        self.ctx.synchronize()
        for i in range(256):
            ht[i] = EXP_TAB[i]
            ht[256 + i] = LOG_TAB[i]
        self.ctx.enqueue_copy(dst_buf=self.gtab, src_buf=ht)
        self.ctx.synchronize()
        # pinned layout
        var sizes = List[Int]()
        sizes.append(nlx * (nx + 1))
        sizes.append(nly * (ny + 1))
        sizes.append(nlx * nx)
        sizes.append(nly * ny)
        sizes.append(self.nbmax * nlx)
        sizes.append(self.nbmax * nlx)
        sizes.append(self.nbmax * nly)
        sizes.append(self.nbmax * nly)
        sizes.append(nsp)
        sizes.append(4 * nsp)
        self.off = List[Int]()
        var o = 0
        for i in range(H_NIN):
            self.off.append(o)
            o += sizes[i]
        o = (o + 1) // 2 * 2
        self.off.append(o)          # H_RES (float64 aligned)
        o += 2 * 2 * nres
        self.off.append(o)          # H_ERR
        o += NERR
        self.off.append(o)          # total
        self.din = self.ctx.enqueue_create_buffer[DType.float32](self.off[H_NIN])
        self.h = self.ctx.enqueue_create_host_buffer[DType.float32](o)
        self.ctx.synchronize()
        self.verbose = getenv("SADV_VERBOSE") == "1"
        self.fast = getenv("SILAM_GPU_FAST") == "1"
        var b = getenv("HADV_BLOCK")
        self.prof = self.ctx.enqueue_create_buffer[DType.int64](16 + 2 * 65536)
        self.profon = getenv("HADV_PROF") == "1"
        self.hwk = 0
        self.block = Int(b) if b != "" else BLOCK

    def map(self, set: Int, a: Int) raises -> DeviceBuffer[DType.float32]:
        return self.maps.create_sub_buffer[DType.float32]((4 * set + a) * self.nmap, self.nmap)


comptime SP = Pointer[State, MutAnyOrigin]


@export
def hadv_create(nsp: Int32, nsrc: Int32, nz: Int32, nx: Int32, ny: Int32, nbmax: Int32) abi("C") -> Int64:  # address; 0 = failure
    try:
        var p = rebind[SP](alloc[State](1))
        p.unsafe_write(State(Int(nsp), Int(nsrc), Int(nz), Int(nx), Int(ny), Int(nbmax)))
        return Int64(Int(p))
    except e:
        print("hadv_create:", e)
        return 0


@export
def hadv_host_ptr(hs: SP, which: Int32) abi("C") -> GP:
    """Pinned host arrays (Fortran shapes):
    0 windx (0:nx, ny, nz), 1 windy (0:ny, nx, nz): timesign*(past*wp + future*(1-wp) + adj), kg/s;
    2 cellmass_x (nx, ny, nz), 3 cellmass_y (ny, nx, nz): past*wp + future*(1-wp);
    4..7 Dirichlet boundaries W, E (nbW, ny, nz) and S, N (nbS, nx, nz): mixing ratios, as bWest etc.;
    8 low-mass threshold (nsp); 9 int32 boundary index of each species (nsp, 4: W,E,S,N), 0-based, -1 none;
    10 float64 results (NPART*nz*nsrc*nsp + 2*nz, 2 directions: x, y); 11 int32 error flags (NERR)."""
    ref s = hs[]
    return rebind[GP](s.h.unsafe_ptr()).unsafe_offset(s.off[Int(which)])


@export
def hadv_nmap(hs: SP) abi("C") -> Int64:
    return Int64(hs[].nmap)


@export
def hadv_register_host(hs: SP, p: GP, nbytes: Int64) abi("C") -> Int32:
    """Page-lock an existing host array (cuMemHostRegister, portable) so that copies run at full speed."""
    try:
        var cu = OwnedDLHandle("libcuda.so.1")
        var dev = Int32(0)
        var r = cu.get_function[Int32]("cuDeviceGet")(Pointer(to=dev), Int32(0))
        var ctx = Int(0)
        if r == 0:
            r = cu.get_function[Int32]("cuDevicePrimaryCtxRetain")(Pointer(to=ctx), dev)
        if r == 0:
            r = cu.get_function[Int32]("cuCtxPushCurrent_v2")(ctx)
        if r == 0:
            r = cu.get_function[Int32]("cuMemHostRegister_v2")(p, Int(nbytes), UInt32(1))
            var old = Int(0)
            _ = cu.get_function[Int32]("cuCtxPopCurrent_v2")(Pointer(to=old))
        if r != 0:
            print("hadv_register_host: CUDA error", r)
        return r
    except e:
        print("hadv_register_host:", e)
        return -1


@export
def hadv_put_maps(hs: SP, m: GP, mx: GP, my: GP, mz: GP) abi("C") -> Int32:
    """Copy SILAM's mass and moment maps (arM, contiguous, no borders) to the device."""
    try:
        ref s = hs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        c.enqueue_copy(dst_buf=s.map(s.cur, 0), src_ptr=m)
        c.enqueue_copy(dst_buf=s.map(s.cur, 1), src_ptr=mx)
        c.enqueue_copy(dst_buf=s.map(s.cur, 2), src_ptr=my)
        c.enqueue_copy(dst_buf=s.map(s.cur, 3), src_ptr=mz)
        c.synchronize()
        if s.verbose:
            print("hadv_put_maps ms", Float64(perf_counter_ns() - t0) / 1.0e6)
        return 0
    except e:
        print("hadv_put_maps:", e)
        return 1


@export
def hadv_get_maps(hs: SP, m: GP, mx: GP, my: GP, mz: GP) abi("C") -> Int32:
    try:
        ref s = hs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        c.enqueue_copy(dst_ptr=m, src_buf=s.map(s.cur, 0))
        c.enqueue_copy(dst_ptr=mx, src_buf=s.map(s.cur, 1))
        c.enqueue_copy(dst_ptr=my, src_buf=s.map(s.cur, 2))
        c.enqueue_copy(dst_ptr=mz, src_buf=s.map(s.cur, 3))
        c.synchronize()
        if s.verbose:
            print("hadv_get_maps ms", Float64(perf_counter_ns() - t0) / 1.0e6)
        return 0
    except e:
        print("hadv_get_maps:", e)
        return 1



def flip_cm_kernel(n: Int64, m: GP, px: GP, py: GP, pz: GP, hn: Int32):
    """advect_eulerian_cloud flip_cm: moments -> centres of mass (have_negatives clamps as SILAM: 0.5)."""
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var c = m[unsafe_offset=i]
    if abs(c) > 0.0:
        if hn != 0:
            px[unsafe_offset=i] = 0.5
            py[unsafe_offset=i] = 0.5
            pz[unsafe_offset=i] = 0.5
        else:
            px[unsafe_offset=i] = px[unsafe_offset=i] / c
            py[unsafe_offset=i] = py[unsafe_offset=i] / c
            pz[unsafe_offset=i] = pz[unsafe_offset=i] / c
    else:
        px[unsafe_offset=i] = 0.0
        py[unsafe_offset=i] = 0.0
        pz[unsafe_offset=i] = 0.0


@export
def hadv_flip_cm(hs: SP, hn: Int32) abi("C") -> Int32:
    """flip_cm on the device maps of the current set."""
    try:
        ref s = hs[]
        var b = rebind[GP](s.maps.unsafe_ptr())
        var o = 4 * s.cur * s.nmap
        s.ctx.enqueue_function[flip_cm_kernel](
            Int64(s.nmap), b.unsafe_offset(o), b.unsafe_offset(o + s.nmap), b.unsafe_offset(o + 2 * s.nmap),
            b.unsafe_offset(o + 3 * s.nmap), hn, grid_dim=(s.nmap + 255) // 256, block_dim=256)
        s.ctx.synchronize()
        return 0
    except e:
        print("hadv_flip_cm:", e)
        return 1


def lev_gather_kernel(n: Int64, nspc: Int32, nz: Int32, lev: Int32, m: GP, o: GP):
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var ns = Int(nspc)
    var col = i // ns
    o[unsafe_offset=i] = m[unsafe_offset=(col * Int(nz) + Int(lev)) * ns + (i - col * ns)]


@export
def hadv_get_level(hs: SP, lev: Int32, dst: GP) abi("C") -> Int32:
    """One level (0-based) of the device mass map, all species and sources: dst(nsp*nsrc, nx*ny)."""
    try:
        ref s = hs[]
        var nspc = s.nsp * s.nsrc
        var n = nspc * s.nx * s.ny
        var t0 = perf_counter_ns()
        var tmp = s.ctx.enqueue_create_buffer[DType.float32](n)
        var b = rebind[GP](s.maps.unsafe_ptr())
        s.ctx.enqueue_function[lev_gather_kernel](
            Int64(n), Int32(nspc), Int32(s.nz), lev, b.unsafe_offset(4 * s.cur * s.nmap),
            rebind[GP](tmp.unsafe_ptr()), grid_dim=(n + 255) // 256, block_dim=256)
        s.ctx.enqueue_copy(dst_ptr=dst, src_buf=tmp)
        s.ctx.synchronize()
        if s.verbose:
            print("hadv_get_level ms", Float64(perf_counter_ns() - t0) / 1.0e6)
        return 0
    except e:
        print("hadv_get_level:", e)
        return 1


def run_dir(mut s: State, dirn: Int, sec: Float32, ifmom: Bool, haveneg: Bool, cmrelax: Float32,
            fwfac: Float32, btl: Int32, btr: Int32, nbl: Int32, nbr: Int32, ione: Int32, ifloop: Bool) raises:
    """One direction (1 = x, 2 = y), in place on the map set (by batches through a scratch)."""
    var c = s.ctx
    var nsp = s.nsp
    var nsrc = s.nsrc
    var nz = s.nz
    var nss = nsp * nsrc
    var n: Int
    var nother: Int
    var sj: Int
    var cs: Int
    var wind: GP
    var cm: GP
    var bl: GP
    var br: GP
    var bspl: IP
    var bspr: IP
    var din = rebind[GP](s.din.unsafe_ptr())
    var bsp0 = din.unsafe_offset(s.off[H_BSP]).unsafe_bitcast[Int32]()
    var a_my: Int
    var a_o1: Int
    if dirn == 1:
        n = s.nx
        nother = s.ny
        sj = nss * nz * s.nx
        cs = nss * nz
        wind = din.unsafe_offset(s.off[H_WINDX])
        cm = din.unsafe_offset(s.off[H_CMX])
        bl = din.unsafe_offset(s.off[H_BNDW])
        br = din.unsafe_offset(s.off[H_BNDE])
        bspl = bsp0
        bspr = bsp0.unsafe_offset(nsp)
        a_my = 1
        a_o1 = 2
    else:
        n = s.ny
        nother = s.nx
        sj = nss * nz
        cs = nss * nz * s.nx
        wind = din.unsafe_offset(s.off[H_WINDY])
        cm = din.unsafe_offset(s.off[H_CMY])
        bl = din.unsafe_offset(s.off[H_BNDS])
        br = din.unsafe_offset(s.off[H_BNDN])
        bspl = bsp0.unsafe_offset(2 * nsp)
        bspr = bsp0.unsafe_offset(3 * nsp)
        a_my = 2
        a_o1 = 1
    var nl = nz * nother
    var abs_sec = abs(sec)
    var tlk = perf_counter_ns()
    if s.fast:
        c.enqueue_function[line_kernel[DType.float32]](
            Int32(nl), Int32(n), wind, cm, rebind[DP](s.xrb.unsafe_ptr()), rebind[DP](s.xrf.unsafe_ptr()),
            rebind[DP](s.xrt.unsafe_ptr()), rebind[GP](s.ptime.unsafe_ptr()), abs_sec, sec, fwfac,
            Int32(1 if ifloop else 0), rebind[GP](s.lmax.unsafe_ptr()), rebind[DP](s.lsum.unsafe_ptr()),
            rebind[IP](s.err.unsafe_ptr()), rebind[IP](s.evk.unsafe_ptr()), rebind[DP](s.eva.unsafe_ptr()), rebind[DP](s.evb.unsafe_ptr()),
            rebind[DP](s.evc.unsafe_ptr()), rebind[DP](s.evd.unsafe_ptr()),
            rebind[DP](s.eve.unsafe_ptr()), rebind[IP](s.evo.unsafe_ptr()), rebind[XP](s.gtab.unsafe_ptr()), rebind[IP](s.lsafe.unsafe_ptr()), grid_dim=(nl + 63) // 64, block_dim=64)
    else:
        c.enqueue_function[line_kernel[DType.float64]](
            Int32(nl), Int32(n), wind, cm, rebind[DP](s.xrb.unsafe_ptr()), rebind[DP](s.xrf.unsafe_ptr()),
            rebind[DP](s.xrt.unsafe_ptr()), rebind[GP](s.ptime.unsafe_ptr()), abs_sec, sec, fwfac,
            Int32(1 if ifloop else 0), rebind[GP](s.lmax.unsafe_ptr()), rebind[DP](s.lsum.unsafe_ptr()),
            rebind[IP](s.err.unsafe_ptr()), rebind[IP](s.evk.unsafe_ptr()), rebind[DP](s.eva.unsafe_ptr()), rebind[DP](s.evb.unsafe_ptr()),
            rebind[DP](s.evc.unsafe_ptr()), rebind[DP](s.evd.unsafe_ptr()),
            rebind[DP](s.eve.unsafe_ptr()), rebind[IP](s.evo.unsafe_ptr()), rebind[XP](s.gtab.unsafe_ptr()), rebind[IP](s.lsafe.unsafe_ptr()), grid_dim=(nl + 63) // 64, block_dim=64)
    var tl0 = perf_counter_ns()
    if s.verbose:
        c.synchronize()
        tl0 = perf_counter_ns()
        print("  dir", dirn, "line_kernel ms", Float64(tl0 - tlk) / 1.0e6)
    var nt = nss * nl
    var nssp = nss
    if nss >= 24 and getenv("HADV_PAD") != "0":
        nssp = ((nss + 31) // 32) * 32
    var ntp = nssp * nl
    var levfast = nz if getenv("HADV_ORDER") != "0" else 0
    # tiled kernel: lines aligned to warps, blocks of hwarps warps
    var tiled = 1 if (nssp % 32 == 0 and getenv("HADV_TILE") != "0") else 0
    if tiled == 1 and s.hwk == 0:
        # warps per block: hwarps, fewer if the kernel's registers do not allow (the driver's limit)
        var maxthr: Int
        var wmax: Int
        if s.fast:
            maxthr = Int(c.compile_function[spec_kernel[DType.float32]]().get_attribute(Attribute.MAX_THREADS_PER_BLOCK))
            wmax = hwarps[DType.float32]()
        else:
            maxthr = Int(c.compile_function[spec_kernel[DType.float64]]().get_attribute(Attribute.MAX_THREADS_PER_BLOCK))
            wmax = hwarps[DType.float64]()
        s.hwk = max(1, min(wmax, maxthr // 32))
        if s.verbose:
            print("  spec_kernel max threads per block", maxthr, "warps per block", s.hwk)
    var hblk = 32 * s.hwk if tiled == 1 else s.block
    var maps = rebind[GP](s.maps.unsafe_ptr())
    var nm = s.nmap
    # in-place update by batches of launch lines: each batch goes to the scratch, then back to the maps
    # (a line only reads and writes its own cells, so the batches are independent)
    var gl = 1
    if tiled == 1:
        while (gl * nssp) % hblk != 0:
            gl += 1
    var lb = (nl + s.hnb - 1) // s.hnb
    lb = ((lb + gl - 1) // gl) * gl
    var need = lb * n * nss
    if need > s.hscap:
        c.synchronize()
        s.hscr = c.enqueue_create_buffer[DType.float32](4 * need)
        s.hscap = need
        if s.verbose:
            print("  hadv batch scratch MB", Float64(16 * need) / 1.0e6, "lines per batch", lb)
    var scr = rebind[GP](s.hscr.unsafe_ptr())
    var cap = s.hscap
    var tpk = perf_counter_ns()
    if s.profon:
        s.prof.enqueue_fill(0)
        c.synchronize()
        tpk = perf_counter_ns()
    # safe lines in place, unsafe lines through scratch slots (if they fit), else batches through the scratch
    var imode = 0
    var nun = 0
    if s.hinpl:
        c.enqueue_function[slot_kernel](Int32(nl), rebind[IP](s.lsafe.unsafe_ptr()), rebind[IP](s.lslot.unsafe_ptr()),
                                        rebind[IP](s.ulist.unsafe_ptr()), rebind[IP](s.hcnt.unsafe_ptr()), grid_dim=1, block_dim=32)
        c.enqueue_copy(dst_buf=s.hcnth, src_buf=s.hcnt)
        c.synchronize()
        nun = Int(s.hcnth[0])
        if nun * n * nss > cap and 4 * nun <= nl:
            # grow the scratch to the unsafe lines (+10%) rather than fall back to batches
            var need2 = (nun + nun // 10 + 1) * n * nss
            s.hscr = c.enqueue_create_buffer[DType.float32](4 * need2)
            s.hscap = need2
            scr = rebind[GP](s.hscr.unsafe_ptr())
            cap = need2
            if s.verbose:
                print("  hadv scratch grown MB", Float64(16 * need2) / 1.0e6, "for unsafe lines", nun)
        if nun * n * nss <= cap:
            imode = 1
    if s.verbose:
        print("  dir", dirn, "unsafe lines", nun, "of", nl, "mode", imode)
    var lt0 = 0
    var lbx = lb if imode == 0 else nl
    while lt0 < nl:
        var lt1 = min(lt0 + lbx, nl)
        var nthb = (lt1 - lt0) * nssp
        var grid = (nthb + hblk - 1) // hblk
        if s.fast:
            c.enqueue_function[spec_kernel[DType.float32]](
                Int64(nt), Int64(ntp), Int32(nssp), Int32(nsp), Int32(nsrc), Int32(n), Int32(nother), Int32(levfast), Int32(tiled), Int64(sj), Int64(nss), Int64(cs),
                maps, maps.unsafe_offset(a_my * nm), maps.unsafe_offset(a_o1 * nm), maps.unsafe_offset(3 * nm),
                scr, scr.unsafe_offset(cap), scr.unsafe_offset(2 * cap), scr.unsafe_offset(3 * cap),
                rebind[DP](s.xrf.unsafe_ptr()), rebind[DP](s.xrt.unsafe_ptr()), wind, bl, br, nbl, nbr, bspl, bspr,
                btl, btr, ione, din.unsafe_offset(s.off[H_THR]), abs_sec, sec, Int32(1 if ifmom else 0),
                Int32(1 if haveneg else 0), cmrelax, Int32(1 if ifloop else 0), rebind[DP](s.part.unsafe_ptr()),
                rebind[IP](s.err.unsafe_ptr()), rebind[IP](s.evk.unsafe_ptr()), rebind[DP](s.eva.unsafe_ptr()), rebind[DP](s.evb.unsafe_ptr()),
                rebind[DP](s.evc.unsafe_ptr()), rebind[DP](s.evd.unsafe_ptr()),
                rebind[DP](s.eve.unsafe_ptr()), rebind[IP](s.evo.unsafe_ptr()), rebind[Pointer[Int64, MutAnyOrigin]](s.prof.unsafe_ptr()),
                Int32(1 if s.profon else 0), Int64(lt0), Int64(lt1), Int32(imode), rebind[IP](s.lsafe.unsafe_ptr()),
                rebind[IP](s.lslot.unsafe_ptr()), grid_dim=grid, block_dim=hblk)
        else:
            c.enqueue_function[spec_kernel[DType.float64]](
                Int64(nt), Int64(ntp), Int32(nssp), Int32(nsp), Int32(nsrc), Int32(n), Int32(nother), Int32(levfast), Int32(tiled), Int64(sj), Int64(nss), Int64(cs),
                maps, maps.unsafe_offset(a_my * nm), maps.unsafe_offset(a_o1 * nm), maps.unsafe_offset(3 * nm),
                scr, scr.unsafe_offset(cap), scr.unsafe_offset(2 * cap), scr.unsafe_offset(3 * cap),
                rebind[DP](s.xrf.unsafe_ptr()), rebind[DP](s.xrt.unsafe_ptr()), wind, bl, br, nbl, nbr, bspl, bspr,
                btl, btr, ione, din.unsafe_offset(s.off[H_THR]), abs_sec, sec, Int32(1 if ifmom else 0),
                Int32(1 if haveneg else 0), cmrelax, Int32(1 if ifloop else 0), rebind[DP](s.part.unsafe_ptr()),
                rebind[IP](s.err.unsafe_ptr()), rebind[IP](s.evk.unsafe_ptr()), rebind[DP](s.eva.unsafe_ptr()), rebind[DP](s.evb.unsafe_ptr()),
                rebind[DP](s.evc.unsafe_ptr()), rebind[DP](s.evd.unsafe_ptr()),
                rebind[DP](s.eve.unsafe_ptr()), rebind[IP](s.evo.unsafe_ptr()), rebind[Pointer[Int64, MutAnyOrigin]](s.prof.unsafe_ptr()),
                Int32(1 if s.profon else 0), Int64(lt0), Int64(lt1), Int32(imode), rebind[IP](s.lsafe.unsafe_ptr()),
                rebind[IP](s.lslot.unsafe_ptr()), grid_dim=grid, block_dim=hblk)
        if imode == 1:
            if nun > 0:
                var nel = nun * n * nss
                c.enqueue_function[hcopyl_kernel](
                    Int64(nel), Int32(n), Int32(nss), Int32(nother), Int64(sj), Int64(nss), Int64(cs), rebind[IP](s.ulist.unsafe_ptr()),
                    scr, scr.unsafe_offset(cap), scr.unsafe_offset(2 * cap), scr.unsafe_offset(3 * cap),
                    maps, maps.unsafe_offset(a_my * nm), maps.unsafe_offset(a_o1 * nm), maps.unsafe_offset(3 * nm),
                    grid_dim=(nel + 255) // 256, block_dim=256)
            lt0 = lt1
            continue
        var ne = (lt1 - lt0) * n * nss
        c.enqueue_function[hcopy_kernel](
            Int64(ne), Int64(lt0), Int32(n), Int32(nss), Int32(nother), Int32(levfast), Int64(sj), Int64(nss), Int64(cs),
            scr, scr.unsafe_offset(cap), scr.unsafe_offset(2 * cap), scr.unsafe_offset(3 * cap),
            maps, maps.unsafe_offset(a_my * nm), maps.unsafe_offset(a_o1 * nm), maps.unsafe_offset(3 * nm),
            grid_dim=(ne + 255) // 256, block_dim=256)
        lt0 = lt1
    if s.profon:
        c.synchronize()
        print("  hprof dir", dirn, "spec_kernel ms", Float64(perf_counter_ns() - tpk) / 1.0e6, "warps per block", s.hwk)
    if s.verbose:
        c.synchronize()
        print("  dir", dirn, "spec_kernel ms", Float64(perf_counter_ns() - tl0) / 1.0e6)
    var nres = NPART * nz * nss + 2 * nz
    var res = rebind[DP](s.res.unsafe_ptr()).unsafe_offset((dirn - 1) * nres)
    c.enqueue_function[reduce_kernel](
        Int32(nz), Int32(nother), Int32(nss), rebind[DP](s.part.unsafe_ptr()), Int64(nt),
        rebind[GP](s.lmax.unsafe_ptr()), rebind[DP](s.lsum.unsafe_ptr()), res,
        grid_dim=(nz * nss + 127) // 128, block_dim=128)


@export
def hadv_run_xy(hs: SP, sec: Float32, ifxfirst: Int32, ifmom: Int32, haveneg: Int32, cmrelax: Float32,
                fwfac: Float32, btw: Int32, bte: Int32, bts: Int32, btn: Int32, nbw: Int32, nbe: Int32,
                nbs: Int32, nbn: Int32, ione: Int32, loopx: Int32, loopy: Int32) abi("C") -> Int32:
    """x and y advection (order by ifxfirst) of the maps on the device; inputs from the pinned region.
    Boundary types: 0 none, 1 Dirichlet. ione: 0-based index of the 'ones' species or -1.
    Results (fluxes, garbage, Courant) and error flags are copied back to the pinned region."""
    try:
        ref s = hs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        var hp = rebind[GP](s.h.unsafe_ptr())
        c.enqueue_copy(dst_buf=s.din, src_ptr=hp)
        s.err.enqueue_fill(0)
        var mom = ifmom != 0
        for k in range(2):
            var dox = (k == 0) == (ifxfirst != 0)
            if dox:
                run_dir(s, 1, sec, mom, haveneg != 0, cmrelax, fwfac, btw, bte, nbw, nbe, ione, loopx != 0)
            else:
                run_dir(s, 2, sec, mom, haveneg != 0, cmrelax, fwfac, bts, btn, nbs, nbn, ione, loopy != 0)
            mom = True
        var nres = NPART * s.nz * s.nsp * s.nsrc + 2 * s.nz
        c.enqueue_copy(dst_ptr=hp.unsafe_offset(s.off[H_RES]).unsafe_bitcast[Float64](), src_buf=s.res)
        c.enqueue_copy(dst_ptr=hp.unsafe_offset(s.off[H_ERR]).unsafe_bitcast[Int32](), src_buf=s.err)
        c.synchronize()
        if s.verbose:
            print("hadv_run_xy ms", Float64(perf_counter_ns() - t0) / 1.0e6)
        _ = nres
        var e = hp.unsafe_offset(s.off[H_ERR]).unsafe_bitcast[Int32]()
        var bad = 0
        for i in range(NERR):
            if i != E_CM_FIXED and i != E_ZC_MSG and e[unsafe_offset=i] != 0:
                bad += 1
        return Int32(bad)
    except e:
        print("hadv_run_xy:", e)
        return -1


@export
def hadv_kernel_info(hs: SP) abi("C") -> Int32:
    from max.gpu.host import Attribute
    try:
        ref s = hs[]
        var k1 = s.ctx.compile_function[spec_kernel[DType.float64]]()
        print("spec_kernel regs", k1.get_attribute(Attribute.NUM_REGS), "local bytes",
              k1.get_attribute(Attribute.LOCAL_SIZE_BYTES))
        var k2 = s.ctx.compile_function[line_kernel[DType.float64]]()
        print("line_kernel regs", k2.get_attribute(Attribute.NUM_REGS), "local bytes",
              k2.get_attribute(Attribute.LOCAL_SIZE_BYTES))
        var k3 = s.ctx.compile_function[spec_kernel[DType.float32]]()
        print("spec_kernel f32 regs", k3.get_attribute(Attribute.NUM_REGS), "local bytes",
              k3.get_attribute(Attribute.LOCAL_SIZE_BYTES))
        var k4 = s.ctx.compile_function[vkernel[0, DType.float32]]()
        print("vkernel f32 regs", k4.get_attribute(Attribute.NUM_REGS), "local bytes",
              k4.get_attribute(Attribute.LOCAL_SIZE_BYTES))
        return 0
    except e:
        print(e)
        return 1


# =============================================================================================== VERTICAL HOST
# Column records come from SILAM (pageable host arrays, Fortran order):
#   colf (NCF = 7*nz + nzm + 8 floats per column): W(0:nz), CM(1:nz), RHO(0:nz), GDP(1:nz), CMR(1:nz), T(1:nz),
#        RH(1:nz), RD(0:nzm+1), dh1, dh2, area, ps
#   cold (nz+1 doubles per column): PAbove(0:nz)
#   abm  (2*(nzm+2) floats): a_met(0:nzm+1), b_met(0:nzm+1)
#   spi  (NSPI int32 per species): top boundary species (0-based, -1), deposition index (0-based, -1),
#        gas index for the lowest-layer mass (0-based, -1), settles, aerosol possible
#   spf  (NSPF floats per species): low-mass threshold, massmean_d, deliquescence RH, dry density, alpha, beta
#   bnd  (nbt floats per column): top Dirichlet boundary (mixing ratios)
# Outputs per column: m1 (ngas, nsrc), zref (ndep, nsrc; -1 = not computed), cv (nsrc + 1), ddep (ndep, nsrc)
# and res (NVP, nsp, nsrc): garbage, bottom in, top in, bottom out, top out.

struct VState(Movable):
    var nzm: Int
    var ngas: Int
    var ndep: Int
    var nbt: Int
    var ncol: Int
    var ncf: Int
    var ngrp: Int
    var colf: DeviceBuffer[DType.float32]
    var cold: DeviceBuffer[DType.float64]
    var abm: DeviceBuffer[DType.float32]
    var spi: DeviceBuffer[DType.int32]
    var spf: DeviceBuffer[DType.float32]
    var bnd: DeviceBuffer[DType.float32]
    var cv: DeviceBuffer[DType.int32]
    var m1: DeviceBuffer[DType.float32]
    var zref: DeviceBuffer[DType.float32]
    var vd: DeviceBuffer[DType.float32]
    var ddep: DeviceBuffer[DType.float32]
    var part: DeviceBuffer[DType.float64]
    var res: DeviceBuffer[DType.float64]
    var xcb: DeviceBuffer[DType.float64]     # [ncol][2][nz+1] column cell boundaries (from, advected)
    var vdin: DeviceBuffer[DType.float32]    # [ncol][NVDI] deposition meteo (fast mode, GPU vd)
    var vdc: DeviceBuffer[DType.float32]     # [ncol][NVC]
    var vdsp: DeviceBuffer[DType.float32]    # [ndep][NVDS]
    var pmc: DeviceBuffer[DType.float32]     # [ncol][nzm+2] meteo pressures
    # column records built on the GPU (vfill.mojo)
    var fhidx: DeviceBuffer[DType.int32]
    var fhw: DeviceBuffer[DType.float32]
    var fimet: DeviceBuffer[DType.int32]
    var fvidx: DeviceBuffer[DType.int32]
    var fvw: DeviceBuffer[DType.float32]
    var fcell: DeviceBuffer[DType.float32]
    var fcon: DeviceBuffer[DType.float32]
    var fmet: DeviceBuffer[DType.float32]
    var fdsp: DeviceBuffer[DType.float32]
    var fcm1: DeviceBuffer[DType.float32]
    var fcmax: DeviceBuffer[DType.uint32]
    var fbad: DeviceBuffer[DType.int32]
    var frcp: DeviceBuffer[DType.uint32]     # [2^23] rcpps of [1, 2) on the host CPU
    var fnxym: Int
    var fnhc: Int
    var fnvc: Int
    var ftl0: Int
    var fntl: Int
    var fflags: Int
    var foff: List[Int]            # met offsets: ps, z, rd, T, RH, ps_present
    var err: DeviceBuffer[DType.int32]
    var dbg: DeviceBuffer[DType.float64]
    var dbgcol: Int
    var dbgsp: Int
    # parameters of the current step (phase 1 -> phase 2)
    var sec: Float32
    var tsign: Float32
    var advfirst: Int32
    var ifmom: Int32
    var haveneg: Int32
    var fwfac: Float32
    var cmrel: Int32
    var settle: Int32
    var humdep: Int32
    var defrh: Float32
    var topdir: Int32
    var ione: Int32
    var block: Int
    var fast: Bool        # SILAM_GPU_FAST=1: float arithmetic in the column advection and diffusion

    def __init__(out self, s: State, nzm: Int, ngas: Int, ndep: Int, nbt: Int) raises:
        var c = s.ctx
        self.nzm = nzm
        self.ngas = max(ngas, 1)
        self.ndep = max(ndep, 1)
        self.nbt = max(nbt, 1)
        self.ncol = s.nx * s.ny
        self.ncf = 7 * s.nz + nzm + 8
        self.ngrp = (self.ncol + VG - 1) // VG
        var nss = s.nsp * s.nsrc
        self.colf = c.enqueue_create_buffer[DType.float32](self.ncol * self.ncf)
        self.cold = c.enqueue_create_buffer[DType.float64](self.ncol * (s.nz + 1))
        self.abm = c.enqueue_create_buffer[DType.float32](2 * (nzm + 2))
        self.spi = c.enqueue_create_buffer[DType.int32](s.nsp * NSPI)
        self.spf = c.enqueue_create_buffer[DType.float32](s.nsp * NSPF)
        self.bnd = c.enqueue_create_buffer[DType.float32](self.ncol * self.nbt)
        self.cv = c.enqueue_create_buffer[DType.int32](self.ncol * (s.nsrc + 1))
        self.m1 = c.enqueue_create_buffer[DType.float32](self.ncol * self.ngas * s.nsrc)
        self.zref = c.enqueue_create_buffer[DType.float32](self.ncol * self.ndep * s.nsrc)
        self.vd = c.enqueue_create_buffer[DType.float32](self.ncol * self.ndep * s.nsrc)
        self.ddep = c.enqueue_create_buffer[DType.float32](self.ncol * self.ndep * s.nsrc)
        self.part = c.enqueue_create_buffer[DType.float64](self.ngrp * NVP * nss)
        self.xcb = c.enqueue_create_buffer[DType.float64](self.ncol * 2 * (s.nz + 1))
        self.vdin = c.enqueue_create_buffer[DType.float32](1)
        self.vdc = c.enqueue_create_buffer[DType.float32](1)
        self.vdsp = c.enqueue_create_buffer[DType.float32](1)
        self.pmc = c.enqueue_create_buffer[DType.float32](self.ncol * (nzm + 2))
        self.fhidx = c.enqueue_create_buffer[DType.int32](1)
        self.fhw = c.enqueue_create_buffer[DType.float32](1)
        self.fimet = c.enqueue_create_buffer[DType.int32](1)
        self.fvidx = c.enqueue_create_buffer[DType.int32](1)
        self.fvw = c.enqueue_create_buffer[DType.float32](1)
        self.fcell = c.enqueue_create_buffer[DType.float32](1)
        self.fcon = c.enqueue_create_buffer[DType.float32](1)
        self.fmet = c.enqueue_create_buffer[DType.float32](1)
        self.fdsp = c.enqueue_create_buffer[DType.float32](1)
        self.fcm1 = c.enqueue_create_buffer[DType.float32](1)
        self.fcmax = c.enqueue_create_buffer[DType.uint32](s.nz)
        self.fbad = c.enqueue_create_buffer[DType.int32](2)
        self.frcp = c.enqueue_create_buffer[DType.uint32](1)
        self.fnxym = 0
        self.fnhc = 0
        self.fnvc = 0
        self.ftl0 = 1
        self.fntl = 0
        self.fflags = 0
        self.foff = [0, 0, 0, 0, 0, 0]
        self.res = c.enqueue_create_buffer[DType.float64](NVP * nss)
        self.err = c.enqueue_create_buffer[DType.int32](NVERR)
        self.dbg = c.enqueue_create_buffer[DType.float64](256)
        c.synchronize()
        self.dbgcol = -1
        self.dbgsp = -1
        var dv = getenv("VADV_DEBUG")     # "sp ix iy" (1-based)
        if dv != "":
            var parts = dv.split(" ")
            if len(parts) == 3:
                self.dbgsp = Int(parts[0]) - 1
                self.dbgcol = (Int(parts[1]) - 1) + s.nx * (Int(parts[2]) - 1)
        self.sec = 0.0
        self.tsign = 1.0
        self.advfirst = 0
        self.ifmom = 0
        self.haveneg = 0
        self.fwfac = 0.0
        self.cmrel = 0
        self.settle = 0
        self.humdep = 0
        self.defrh = 0.0
        self.topdir = 0
        self.ione = -1
        var b = getenv("VADV_BLOCK")
        self.block = Int(b) if b != "" else 64
        self.fast = getenv("SILAM_GPU_FAST") == "1"
        if self.fast:
            print("GPU vertical advection: fast (float) arithmetic")


comptime VSP = Pointer[VState, MutAnyOrigin]


@export
def vadv_create(hs: SP, nzm: Int32, ngas: Int32, ndep: Int32, nbt: Int32) abi("C") -> Int64:  # address; 0 = failure
    try:
        if hs[].nz > NZMAX or Int(nzm) + 2 > 96:
            print("vadv_create: nz or nz_meteo too large", hs[].nz, nzm)
            return 0
        var p = rebind[VSP](alloc[VState](1))
        p.unsafe_write(VState(hs[], Int(nzm), Int(ngas), Int(ndep), Int(nbt)))
        return Int64(Int(p))
    except e:
        print("vadv_create:", e)
        return 0


def launch_v[MODE: Int = 0](mut s: State, mut v: VState, phase: Int) raises:
    if v.fast:
        launch_vt[MODE, DType.float32](s, v, phase)
    else:
        launch_vt[MODE, DType.float64](s, v, phase)


def launch_vt[MODE: Int, T: DType](mut s: State, mut v: VState, phase: Int) raises:
    var c = s.ctx
    var nss = s.nsp * s.nsrc
    var nthr = nss * v.ngrp
    var maps = rebind[GP](s.maps.unsafe_ptr())
    var nm = s.nmap
    var si = s.cur
    var so = s.cur    # in place: each column is read whole before it is written
    c.enqueue_function[vkernel[MODE, T]](
        Int32(phase), Int64(nthr), Int32(s.nsp), Int32(s.nsrc), Int32(s.nz), Int32(v.nzm), Int64(v.ncol),
        maps.unsafe_offset((4 * si) * nm), maps.unsafe_offset((4 * si + 1) * nm),
        maps.unsafe_offset((4 * si + 2) * nm), maps.unsafe_offset((4 * si + 3) * nm),
        maps.unsafe_offset((4 * so) * nm), maps.unsafe_offset((4 * so + 1) * nm),
        maps.unsafe_offset((4 * so + 2) * nm), maps.unsafe_offset((4 * so + 3) * nm),
        rebind[GP](v.colf.unsafe_ptr()), rebind[DP](v.cold.unsafe_ptr()), rebind[GP](v.abm.unsafe_ptr()),
        rebind[IP](v.spi.unsafe_ptr()), rebind[GP](v.spf.unsafe_ptr()), rebind[GP](v.bnd.unsafe_ptr()),
        Int32(v.nbt), rebind[IP](v.cv.unsafe_ptr()), rebind[GP](v.m1.unsafe_ptr()),
        rebind[GP](v.zref.unsafe_ptr()), rebind[GP](v.vd.unsafe_ptr()), rebind[GP](v.ddep.unsafe_ptr()),
        Int32(v.ngas), Int32(v.ndep), rebind[DP](v.part.unsafe_ptr()), rebind[IP](v.err.unsafe_ptr()),
        v.sec, v.tsign, v.advfirst, v.ifmom, v.haveneg, v.fwfac, v.cmrel, v.settle, v.humdep, v.defrh,
        v.topdir, v.ione, rebind[DP](v.dbg.unsafe_ptr()), Int64(v.dbgcol), Int32(v.dbgsp), rebind[XP](s.gtab.unsafe_ptr()),
        rebind[DP](v.xcb.unsafe_ptr()), rebind[GP](v.pmc.unsafe_ptr()),
        grid_dim=(nthr + v.block - 1) // v.block, block_dim=v.block)


def launch_vcol[T: DType](mut s: State, mut v: VState) raises:
    s.ctx.enqueue_function[vcol_kernel[T]](
        Int64(v.ncol), Int32(s.nsrc), Int32(s.nz), Int32(v.nzm), rebind[GP](v.colf.unsafe_ptr()),
        rebind[GP](v.abm.unsafe_ptr()), rebind[IP](v.cv.unsafe_ptr()), v.tsign, v.fwfac, abs(v.sec),
        rebind[IP](v.err.unsafe_ptr()), rebind[XP](s.gtab.unsafe_ptr()), rebind[DP](v.xcb.unsafe_ptr()),
        rebind[GP](v.pmc.unsafe_ptr()), grid_dim=(v.ncol + 127) // 128, block_dim=128)


@export
def vadv_phase1(hs: SP, vs: VSP, colf: GP, cold: DP, abm: GP, spi: IP, spf: GP, bnd: GP,
                sec: Float32, tsign: Float32, advfirst: Int32, ifmom: Int32, haveneg: Int32, fwfac: Float32,
                cmrel: Int32, settle: Int32, humdep: Int32, defrh: Float32, topdir: Int32, ione: Int32,
                m1: GP, zref: GP, cv: IP) abi("C") -> Int32:
    """Upload the column data, run phase 1 on the current map set; download m1, zref, cv."""
    try:
        ref s = hs[]
        ref v = vs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        v.sec = sec
        v.tsign = tsign
        v.advfirst = advfirst
        v.ifmom = ifmom
        v.haveneg = haveneg
        v.fwfac = fwfac
        v.cmrel = cmrel
        v.settle = settle
        v.humdep = humdep
        v.defrh = defrh
        v.topdir = topdir
        v.ione = ione
        if Int(colf) != 0:      # null: built on the device by vfill_run
            c.enqueue_copy(dst_buf=v.colf, src_ptr=colf)
            c.enqueue_copy(dst_buf=v.cold, src_ptr=cold)
        c.enqueue_copy(dst_buf=v.abm, src_ptr=abm)
        c.enqueue_copy(dst_buf=v.spi, src_ptr=spi)
        c.enqueue_copy(dst_buf=v.spf, src_ptr=spf)
        if topdir != 0:
            c.enqueue_copy(dst_buf=v.bnd, src_ptr=bnd)
        v.err.enqueue_fill(0)
        v.part.enqueue_fill(0.0)
        v.m1.enqueue_fill(0.0)
        v.zref.enqueue_fill(-1.0)
        v.cv.enqueue_fill(0)
        var t1 = perf_counter_ns()
        if s.verbose:
            c.synchronize()
            t1 = perf_counter_ns()
            print("  vadv upload ms", Float64(t1 - t0) / 1.0e6)
        var nt = s.nsp * s.nsrc * v.ncol
        var maps = rebind[GP](s.maps.unsafe_ptr())
        c.enqueue_function[vcv_kernel](
            Int64(nt), Int32(s.nsp), Int32(s.nsrc), Int32(s.nz), maps.unsafe_offset((4 * s.cur) * s.nmap),
            rebind[GP](v.spf.unsafe_ptr()), rebind[IP](v.cv.unsafe_ptr()),
            grid_dim=(nt + 255) // 256, block_dim=256)
        if v.fast:
            launch_vcol[DType.float32](s, v)
        else:
            launch_vcol[DType.float64](s, v)
        launch_v(s, v, 1)
        var t2 = perf_counter_ns()
        if s.verbose:
            c.synchronize()
            t2 = perf_counter_ns()
            print("  vadv phase1 kernels ms", Float64(t2 - t1) / 1.0e6)
        c.enqueue_copy(dst_ptr=m1, src_buf=v.m1)
        c.enqueue_copy(dst_ptr=zref, src_buf=v.zref)
        c.enqueue_copy(dst_ptr=cv, src_buf=v.cv)
        c.synchronize()
        if s.verbose:
            print("  vadv phase1 download ms", Float64(perf_counter_ns() - t2) / 1.0e6)
        return 0
    except e:
        print("vadv_phase1:", e)
        return -1


def vbench(mut s: State, mut v: VState) raises:
    """Timing of phase-2 variants (results are overwritten by the real launch; the partials are restored)."""
    var c = s.ctx
    var nss = s.nsp * s.nsrc
    var keep = c.enqueue_create_buffer[DType.float64](v.ngrp * NVP * nss)
    var keepe = c.enqueue_create_buffer[DType.int32](NVERR)
    c.enqueue_copy(dst_buf=keep, src_buf=v.part)
    c.enqueue_copy(dst_buf=keepe, src_buf=v.err)
    c.synchronize()
    _ = vadv_kernel_info(rebind[SP](Pointer(to=s)))
    var names = ["full", "no_diff", "no_adv", "load_store"]
    for rep in range(2):
        for m in range(4):
            var t0 = perf_counter_ns()
            if m == 0:
                launch_v[0](s, v, 2)
            elif m == 1:
                launch_v[1](s, v, 2)
            elif m == 2:
                launch_v[2](s, v, 2)
            else:
                launch_v[3](s, v, 2)
            c.synchronize()
            if rep == 1:
                print("  vbench", names[m], "ms", Float64(perf_counter_ns() - t0) / 1.0e6)
    var t0 = perf_counter_ns()
    c.enqueue_function[vreduce_kernel](
        Int32(nss), Int64(v.ngrp), rebind[DP](v.part.unsafe_ptr()), rebind[DP](v.res.unsafe_ptr()),
        grid_dim=(NVP * nss + 127) // 128, block_dim=128)
    c.synchronize()
    print("  vbench reduce ms", Float64(perf_counter_ns() - t0) / 1.0e6)
    c.enqueue_copy(dst_buf=v.part, src_buf=keep)
    c.enqueue_copy(dst_buf=v.err, src_buf=keepe)
    c.synchronize()


@export
def vadv_phase2(hs: SP, vs: VSP, vd: GP, ddep: GP, res: DP, err: IP) abi("C") -> Int32:
    """Upload the deposition velocities (-1 = none), run phase 2 into the other map set and make it current.
    Downloads ddep, res (NVP, nsp, nsrc) and the error flags; returns the number of serious flags."""
    try:
        ref s = hs[]
        ref v = vs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        if Int(vd) != 0:            # else: computed on the device by vadv_vd_run
            c.enqueue_copy(dst_buf=v.vd, src_ptr=vd)
        if getenv("VADV_BENCH") == "1":
            vbench(s, v)
            t0 = perf_counter_ns()
        v.ddep.enqueue_fill(0.0)
        launch_v(s, v, 2)
        var nss = s.nsp * s.nsrc
        c.enqueue_function[vreduce_kernel](
            Int32(nss), Int64(v.ngrp), rebind[DP](v.part.unsafe_ptr()), rebind[DP](v.res.unsafe_ptr()),
            grid_dim=(NVP * nss + 127) // 128, block_dim=128)
        var t1 = perf_counter_ns()
        if s.verbose:
            c.synchronize()
            t1 = perf_counter_ns()
            print("  vadv phase2 kernels ms", Float64(t1 - t0) / 1.0e6)
        c.enqueue_copy(dst_ptr=ddep, src_buf=v.ddep)
        c.enqueue_copy(dst_ptr=res, src_buf=v.res)
        c.enqueue_copy(dst_ptr=err, src_buf=v.err)
        c.synchronize()
        if v.dbgcol >= 0:
            var hb = c.enqueue_create_host_buffer[DType.float64](256)
            c.enqueue_copy(dst_buf=hb, src_buf=v.dbg)
            c.synchronize()
            var names = ["rr", "m_before", "m_after", "xr", "xa", "pout", "mo", "x_before", "x_after", "cm_in", "w"]
            var offs = [1, 20, 40, 60, 80, 100, 120, 140, 160, 200, 220]
            print("GPUDBG nst", hb[0], "tau", hb[180], "vd", hb[181])
            for k in range(len(names)):
                var line = String("GPUDBG ") + names[k]
                for i in range(s.nz + 2):
                    line += " " + String(hb[offs[k] + i])
                print(line)
        if s.verbose:
            print("  vadv phase2 download ms", Float64(perf_counter_ns() - t1) / 1.0e6)
        var bad = 0
        for i in range(NVERR):
            if i != VE_CM_FIXED and i != VE_ZC_MSG and i != VE_STRANGE_CM and err[unsafe_offset=i] != 0:
                bad += 1
        return Int32(bad)
    except e:
        print("vadv_phase2:", e)
        return -1


@export
def vadv_vd_setup(hs: SP, vs: VSP, sp: GP) abi("C") -> Int32:
    """Fast mode: allocate the deposition buffers and upload the species table [ndep][NVDS]."""
    try:
        ref s = hs[]
        ref v = vs[]
        var c = s.ctx
        v.vdin = c.enqueue_create_buffer[DType.float32](v.ncol * NVDI)
        v.vdc = c.enqueue_create_buffer[DType.float32](v.ncol * NVC)
        v.vdsp = c.enqueue_create_buffer[DType.float32](v.ndep * NVDS)
        c.enqueue_copy(dst_buf=v.vdsp, src_ptr=sp)
        c.synchronize()
        if s.verbose:
            _ = hadv_kernel_info(hs)
            _ = vadv_kernel_info(hs)
        return 0
    except e:
        print("vadv_vd_setup:", e)
        return -1


@export
def vadv_vd_run(hs: SP, vs: VSP, vin: GP, julian_day: Int32, tf: Int32, tsign: Float32) abi("C") -> Int32:
    """Fast mode: Rs and vd of every (column, depositing species, source) into the device vd (after phase 1)."""
    try:
        ref s = hs[]
        ref v = vs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        c.enqueue_copy(dst_buf=v.vdin, src_ptr=vin)
        c.enqueue_function[vdcol_kernel](
            Int64(v.ncol), rebind[GP](v.vdin.unsafe_ptr()), rebind[GP](v.vdc.unsafe_ptr()), julian_day,
            grid_dim=(v.ncol + 127) // 128, block_dim=128)
        var nt = v.ncol * v.ndep * s.nsrc
        c.enqueue_function[vdsp_kernel](
            Int64(nt), Int32(s.nsrc), Int32(v.ndep), Int32(s.nz), Int32(v.ncf), rebind[GP](v.vdin.unsafe_ptr()),
            rebind[GP](v.vdc.unsafe_ptr()), rebind[GP](v.vdsp.unsafe_ptr()), rebind[GP](v.colf.unsafe_ptr()),
            rebind[GP](v.m1.unsafe_ptr()), rebind[GP](v.zref.unsafe_ptr()), rebind[GP](v.vd.unsafe_ptr()),
            tf, tsign, grid_dim=(nt + 127) // 128, block_dim=128)
        if s.verbose:
            c.synchronize()
            print("  vadv vd ms", Float64(perf_counter_ns() - t0) / 1.0e6)
        return 0
    except e:
        print("vadv_vd_run:", e)
        return -1


def rcp_table(c: DeviceContext, buf: DeviceBuffer[DType.uint32]) raises -> Int:
    """Fill buf with the host rcpps of every float in [1, 2); return the samples where rcpps(x 2^k) is not
    rcpps(x) 2^-k (the device scales the table by the exponent)."""
    from std.sys import llvm_intrinsic
    from std.memory import bitcast
    comptime V4 = SIMD[DType.float32, 4]
    var n = 1 << 23
    var h = c.enqueue_create_host_buffer[DType.uint32](n)
    c.synchronize()
    var hp = h.unsafe_ptr()
    for i in range(0, n, 4):
        var u = SIMD[DType.uint32, 4](UInt32(i), UInt32(i + 1), UInt32(i + 2), UInt32(i + 3)) | UInt32(127 << 23)
        var r = llvm_intrinsic["llvm.x86.sse.rcp.ps", V4](bitcast[DType.float32](u))
        var rb = bitcast[DType.uint32](r)
        for j in range(4):
            hp[i + j] = rebind[UInt32](rb[j])
    var nmis = 0
    for i in range(0, n, 4099):
        for k in range(-60, 61, 7):
            var x = bitcast[DType.float32](UInt32(i) | UInt32((127 + k) << 23))
            var r = llvm_intrinsic["llvm.x86.sse.rcp.ps", V4](V4(x))[0]
            var t = bitcast[DType.float32](UInt32(Int32(hp[i]) - Int32(k << 23)))
            if r != t:
                nmis += 1
    c.enqueue_copy(dst_buf=buf, src_buf=h)
    c.synchronize()
    return nmis


@export
def vfill_setup(hs: SP, vs: VSP, nxym: Int64, nhc: Int32, nvc: Int32, tl0: Int32, ntl: Int32, flags: Int32,
                hidx: IP, hw: GP, imet: IP, cell: GP, con: GP) abi("C") -> Int32:
    """Allocate the GPU column fill and upload the static tables (horizontal interpolation [ncol][nhc],
    meteo cell [ncol], cell sizes [2][ncol], constants [3][nz+1]). flags: VF_HEIGHT, VF_SETTLE, VF_RH."""
    try:
        ref s = hs[]
        ref v = vs[]
        var c = s.ctx
        var n = s.nz
        var ncol = v.ncol
        v.fnxym = Int(nxym)
        v.fnhc = Int(nhc)
        v.fnvc = max(Int(nvc), 1)
        v.ftl0 = Int(tl0)
        v.fntl = Int(ntl) if (Int(flags) & VF_SETTLE) != 0 else 0
        v.fflags = Int(flags)
        var nz2 = 2 * Int(nxym) * v.nzm
        v.foff[0] = 0
        v.foff[1] = 2 * Int(nxym)
        v.foff[2] = v.foff[1] + (nz2 if (Int(flags) & VF_HEIGHT) != 0 else 0)
        v.foff[3] = v.foff[2] + nz2
        v.foff[4] = v.foff[3] + 2 * Int(nxym) * v.fntl
        v.foff[5] = v.foff[4] + (2 * Int(nxym) * v.fntl if (Int(flags) & VF_RH) != 0 else 0)
        var nmet = v.foff[5] + Int(nxym)
        v.fhidx = c.enqueue_create_buffer[DType.int32](ncol * Int(nhc))
        v.fhw = c.enqueue_create_buffer[DType.float32](ncol * Int(nhc))
        v.fimet = c.enqueue_create_buffer[DType.int32](ncol)
        v.fvidx = c.enqueue_create_buffer[DType.int32](max(n * ncol * v.fnvc if v.fntl > 0 else 1, 1))
        v.fvw = c.enqueue_create_buffer[DType.float32](max(n * ncol * v.fnvc if v.fntl > 0 else 1, 1))
        v.fcell = c.enqueue_create_buffer[DType.float32](2 * ncol)
        v.fcon = c.enqueue_create_buffer[DType.float32](3 * (n + 1))
        v.fmet = c.enqueue_create_buffer[DType.float32](nmet)
        v.fdsp = c.enqueue_create_buffer[DType.float32](7 * n * ncol)
        v.fcm1 = c.enqueue_create_buffer[DType.float32](ncol)
        c.enqueue_copy(dst_buf=v.fhidx, src_ptr=hidx)
        c.enqueue_copy(dst_buf=v.fhw, src_ptr=hw)
        c.enqueue_copy(dst_buf=v.fimet, src_ptr=imet)
        c.enqueue_copy(dst_buf=v.fcell, src_ptr=cell)
        c.enqueue_copy(dst_buf=v.fcon, src_ptr=con)
        v.frcp = c.enqueue_create_buffer[DType.uint32](1 << 23)
        var nmis = rcp_table(c, v.frcp)
        if nmis != 0:
            print("vfill_setup: rcpps does not scale with the exponent on this CPU (", nmis,
                  "cases): the exact mode will differ from the CPU in GDP")
        c.synchronize()
        if s.verbose:
            print("vfill_setup: meteo cells", nxym, "coefs", nhc, nvc, "T levels", tl0, ntl, "flags", flags,
                  "MB", Float64(nmet + 7 * n * ncol + ncol * (2 * Int(nhc) + 4)) * 4.0 / 1.0e6)
        return 0
    except e:
        print("vfill_setup:", e)
        return -1


@export
def vfill_put_vert(hs: SP, vs: VSP, vidx: IP, vw: GP) abi("C") -> Int32:
    """Vertical interpolation of T, RH: [nz][ncol][nvc] meteo level (1-based) and weight."""
    try:
        ref s = hs[]
        ref v = vs[]
        if v.fntl > 0:
            s.ctx.enqueue_copy(dst_buf=v.fvidx, src_ptr=vidx)
            s.ctx.enqueue_copy(dst_buf=v.fvw, src_ptr=vw)
            s.ctx.synchronize()
        return 0
    except e:
        print("vfill_put_vert:", e)
        return -1


@export
def vfill_put(hs: SP, vs: VSP, fld: Int32, slot: Int32, lev: Int32, src: GP) abi("C") -> Int32:
    """One horizontal field: fld 0 ps, 1 z, 2 r_down, 3 T, 4 RH (meteo grid; lev 1-based meteo level),
    5 ps present, 6 w, 7 air mass, 8 zsize, 9 w adjustment (dispersion grid; lev 1-based); slot 0 past, 1 future."""
    try:
        ref s = hs[]
        ref v = vs[]
        var f = Int(fld)
        var sl = Int(slot)
        var l = Int(lev)
        var off: Int
        var sz: Int
        if f <= 5:
            sz = v.fnxym
            if f == 0:
                off = sl * sz
            elif f == 5:
                off = v.foff[5]
            else:
                var k = l - (v.ftl0 if f >= 3 else 1)
                var nk = v.fntl if f >= 3 else v.nzm
                if k < 0 or k >= nk:
                    return 0
                off = v.foff[f] + (k * 2 + sl) * sz
        else:
            sz = v.ncol
            var pl = s.nz * v.ncol
            var fi = (f - 6) * 2 + sl if f < 9 else 6
            off = fi * pl + (l - 1) * v.ncol
        var dst = v.fmet.create_sub_buffer[DType.float32](off, sz) if f <= 5 else \
                  v.fdsp.create_sub_buffer[DType.float32](off, sz)
        s.ctx.enqueue_copy(dst_buf=dst, src_ptr=src)
        return 0
    except e:
        print("vfill_put:", e)
        return -1


@export
def vfill_run(hs: SP, vs: VSP, abm: GP, wp: Float32, sec: Float32, cmrel: Int32, pspres: Int32, rhmiss: Float32,
              cm1: GP, cmax: GP, bad: IP) abi("C") -> Int32:
    """Build colf, cold on the device; download cm1 [ncol] (if not null), cmax [nz] and bad [2]."""
    try:
        ref s = hs[]
        ref v = vs[]
        var c = s.ctx
        var t0 = perf_counter_ns()
        var flags = v.fflags
        if cmrel != 0:
            flags |= VF_CMREL
        if pspres != 0:
            flags |= VF_PSPRES
        c.enqueue_copy(dst_buf=v.abm, src_ptr=abm)
        v.fcmax.enqueue_fill(0)
        v.fbad.enqueue_fill(0)
        c.enqueue_function[vfill_kernel](
            Int64(v.ncol), Int32(s.nz), Int32(v.nzm), Int32(v.ncf), Int32(v.fnhc), Int32(v.fnvc),
            Int32(v.ftl0), Int32(v.fntl), Int64(v.fnxym), Int64(v.foff[1]), Int64(v.foff[2]), Int64(v.foff[3]),
            Int64(v.foff[4]), Int64(v.foff[5]), Int32(flags),
            rebind[IP](v.fhidx.unsafe_ptr()), rebind[GP](v.fhw.unsafe_ptr()), rebind[IP](v.fimet.unsafe_ptr()),
            rebind[IP](v.fvidx.unsafe_ptr()), rebind[GP](v.fvw.unsafe_ptr()), rebind[GP](v.fcell.unsafe_ptr()),
            rebind[GP](v.fcon.unsafe_ptr()), rebind[GP](v.abm.unsafe_ptr()), rebind[GP](v.fmet.unsafe_ptr()),
            rebind[GP](v.fdsp.unsafe_ptr()), wp, sec, abs(sec), rhmiss,
            rebind[GP](v.colf.unsafe_ptr()), rebind[DP](v.cold.unsafe_ptr()), rebind[GP](v.fcm1.unsafe_ptr()),
            rebind[U32P](v.fcmax.unsafe_ptr()), rebind[IP](v.fbad.unsafe_ptr()), rebind[U32P](v.frcp.unsafe_ptr()),
            grid_dim=(v.ncol + 127) // 128, block_dim=128)
        if Int(cm1) != 0:
            c.enqueue_copy(dst_ptr=cm1, src_buf=v.fcm1)
        c.enqueue_copy(dst_ptr=rebind[Pointer[UInt32, MutAnyOrigin]](cmax), src_buf=v.fcmax)
        c.enqueue_copy(dst_ptr=bad, src_buf=v.fbad)
        c.synchronize()
        if s.verbose:
            print("  vfill ms", Float64(perf_counter_ns() - t0) / 1.0e6)
        return 0
    except e:
        print("vfill_run:", e)
        return -1


@export
def vfill_get(hs: SP, vs: VSP, colf: GP, cold: DP) abi("C") -> Int32:
    """Check mode: download the device column records."""
    try:
        ref s = hs[]
        ref v = vs[]
        s.ctx.enqueue_copy(dst_ptr=colf, src_buf=v.colf)
        s.ctx.enqueue_copy(dst_ptr=cold, src_buf=v.cold)
        s.ctx.synchronize()
        return 0
    except e:
        print("vfill_get:", e)
        return -1


@export
def vadv_kernel_info(hs: SP) abi("C") -> Int32:
    from max.gpu.host import Attribute
    try:
        ref s = hs[]
        var k1 = s.ctx.compile_function[vkernel[0, DType.float64]]()
        print("vkernel regs", k1.get_attribute(Attribute.NUM_REGS), "local bytes",
              k1.get_attribute(Attribute.LOCAL_SIZE_BYTES))
        return 0
    except e:
        print(e)
        return 1


# =============================================================================================
# EMISSION: area sources given as cell lists (inject_emission_area_source_cellist for every
# source, in source order) plus the contributions of the other sources (computed by SILAM on
# the CPU, packed per column and level), merged into the transport maps of the current set as
# emis2transpMap_Euler_speciesMmt does. One thread per (column, level): the sources hitting a
# cell are visited in the CPU order, so every map element gets the same additions in the same
# order. Floating-point order mirrors gfortran -O3 -ffast-math (see the disassembly notes).
# =============================================================================================
comptime NSPE_MAX = 128       # emission species
comptime EBLOCK = 128
comptime NDT = 43             # per descriptor: indHour(24), indDay(7), indMonth(12)


def emis_kernel(nthr: Int64, nz32: Int32, nsp32: Int32, nspe32: Int32, mon32: Int32,
                colstart: IP, entsrc: IP, entval: IP, enttz: IP, entp: GP, cellval: GP,
                srci: IP, srcf: GP, srclev: GP, dsci: IP, dsct: GP, dspi: IP, dspf: GP,
                refstart: IP, refsp: IP, reffr: GP,
                srcs: IP, dscm: GP, tzs: IP, tday: GP, othstart: IP, othsp: IP, othv: GP,
                mm: GP, mx: GP, my: GP, mz: GP, part: DP,
                nnat: Int32, ninfo: IP, nslotsp: IP, natv: GP, natf: IP, ncolm32: Int32):
    var tid = Int(global_idx.x)
    var t = Int(thread_idx.x)
    var nz = Int(nz32)
    var nspe = Int(nspe32)
    var acc = stack_allocation[4 * NSPE_MAX, Float32]()
    var fmi = stack_allocation[NSPE_MAX, Float64]()
    for i in range(nspe):
        acc[4 * i] = 0.0
        acc[4 * i + 1] = 0.0
        acc[4 * i + 2] = 0.0
        acc[4 * i + 3] = 0.0
        fmi[i] = 0.0
    if tid < Int(nthr):
        var col = tid // nz
        var L = tid - col * nz
        var mon = Int(mon32)
        var e1 = Int(colstart[unsafe_offset=col + 1])
        for e in range(Int(colstart[unsafe_offset=col]), e1):
            var s = Int(entsrc[unsafe_offset=e])
            if srcs[unsafe_offset=3 * s] == 0:
                continue
            var lfr = srclev[unsafe_offset=2 * (s * nz + L)]
            if abs(lfr) < Float32(1.0e-5):
                continue                                   # nothing for this dispersion layer
            var flags = Int(srci[unsafe_offset=4 * s + 2])
            var fmet: Float32 = 1.0
            if (flags & 4) != 0:                           # fu_meteodep_emis_scaling (heating vs T)
                var fmin = srcf[unsafe_offset=3 * s + 2]
                var d = srcf[unsafe_offset=3 * s] - tday[unsafe_offset=col]
                if not (d > Float32(0.0)):                 # maxss: NaN -> 0
                    d = 0.0
                fmet = fmin + ((Float32(1.0) - fmin) * srcf[unsafe_offset=3 * s + 1]) * d
            var x6 = lfr * fmet
            var p1 = entp[unsafe_offset=2 * e]
            var p2 = entp[unsafe_offset=2 * e + 1]
            var p3 = srclev[unsafe_offset=2 * (s * nz + L) + 1]
            var h = 0
            var wd = 0
            var tv = (flags & 1) != 0
            if tv:
                if (flags & 2) != 0:
                    var tz = Int(enttz[unsafe_offset=e])
                    h = Int(tzs[unsafe_offset=2 * tz])
                    wd = Int(tzs[unsafe_offset=2 * tz + 1])
                else:
                    h = Int(srcs[unsafe_offset=3 * s + 1])
                    wd = Int(srcs[unsafe_offset=3 * s + 2])
            var db = Int(srci[unsafe_offset=4 * s])
            var nd = Int(srci[unsafe_offset=4 * s + 1])
            var vb = Int(entval[unsafe_offset=e])
            for d in range(nd):
                var dg = db + d
                var x = cellval[unsafe_offset=vb + d] * dscm[unsafe_offset=dg]
                if tv:
                    var tb = dg * NDT
                    var hd = dsct[unsafe_offset=tb + h] * dsct[unsafe_offset=tb + 24 + wd]
                    x = (x * dsct[unsafe_offset=tb + 31 + mon]) * hd
                x = x * x6
                var sb = Int(dsci[unsafe_offset=2 * dg])
                for k in range(Int(dsci[unsafe_offset=2 * dg + 1])):
                    var sp = Int(dspi[unsafe_offset=sb + k])
                    var ft = dspf[unsafe_offset=sb + k] * x
                    acc[4 * sp] = acc[4 * sp] + ft
                    fmi[sp] = fmi[sp] + Float64(ft)
                    acc[4 * sp + 1] = acc[4 * sp + 1] + ft * p1
                    acc[4 * sp + 2] = acc[4 * sp + 2] + ft * p2
                    acc[4 * sp + 3] = acc[4 * sp + 3] + ft * p3
        # the other sources (one packed layer, CPU order)
        var o1 = Int(othstart[unsafe_offset=tid + 1])
        for o in range(Int(othstart[unsafe_offset=tid]), o1):
            var sp = Int(othsp[unsafe_offset=o])
            acc[4 * sp] = acc[4 * sp] + othv[unsafe_offset=4 * o]
            acc[4 * sp + 1] = acc[4 * sp + 1] + othv[unsafe_offset=4 * o + 1]
            acc[4 * sp + 2] = acc[4 * sp + 2] + othv[unsafe_offset=4 * o + 2]
            acc[4 * sp + 3] = acc[4 * sp + 3] + othv[unsafe_offset=4 * o + 3]
        # natural sources computed on the device (adv/emisnat.mojo), in the CPU source order
        var ncolm = Int(ncolm32)
        for ns in range(Int(nnat)):
            var nlv = Int(ninfo[unsafe_offset=NAT_INFO * ns + 2])
            if L >= nlv:
                continue
            if ((Int(ninfo[unsafe_offset=NAT_INFO * ns + 3]) >> L) & 1) == 0:
                continue                                   # nothing for this dispersion layer
            if natf[unsafe_offset=ns * ncolm + col] == 0:
                continue
            var q0 = Int(ninfo[unsafe_offset=NAT_INFO * ns])
            var off = Int(ninfo[unsafe_offset=NAT_INFO * ns + 4])
            var nst = ncolm * nlv
            for q in range(Int(ninfo[unsafe_offset=NAT_INFO * ns + 1])):
                var sp = Int(nslotsp[unsafe_offset=q0 + q])
                var b = off + (q * 4 * ncolm + col) * nlv + L
                var vm = natv[unsafe_offset=b]
                var vx = natv[unsafe_offset=b + nst]
                var vy = natv[unsafe_offset=b + 2 * nst]
                var vz = natv[unsafe_offset=b + 3 * nst]
                if vm == 0.0 and vx == 0.0 and vy == 0.0 and vz == 0.0:
                    continue                               # as the packing of mapEmis skips it
                acc[4 * sp] = acc[4 * sp] + vm
                fmi[sp] = fmi[sp] + Float64(vm)
                acc[4 * sp + 1] = acc[4 * sp + 1] + vx
                acc[4 * sp + 2] = acc[4 * sp + 2] + vy
                acc[4 * sp + 3] = acc[4 * sp + 3] + vz
        # emis2transpMap_Euler_speciesMmt (one source)
        var nsp = Int(nsp32)
        var base = nsp * (L + nz * col)
        for sp in range(nspe):
            var em = acc[4 * sp]
            if em == 0.0:
                continue
            for r in range(Int(refstart[unsafe_offset=sp]), Int(refstart[unsafe_offset=sp + 1])):
                var idx = base + Int(refsp[unsafe_offset=r])
                var fr = reffr[unsafe_offset=r]
                var mc = mm[unsafe_offset=idx]
                var mn = em * fr + mc
                mm[unsafe_offset=idx] = mn
                var rinv = Float32(1.0) / mn
                mx[unsafe_offset=idx] = (mx[unsafe_offset=idx] * mc + acc[4 * sp + 1] * fr) * rinv
                my[unsafe_offset=idx] = (my[unsafe_offset=idx] * mc + acc[4 * sp + 2] * fr) * rinv
                mz[unsafe_offset=idx] = (mz[unsafe_offset=idx] * mc + fr * acc[4 * sp + 3]) * rinv
    # injected mass per emission species: block sums (fixed order)
    var sh = stack_allocation[EBLOCK, Float64, address_space=AddressSpace.SHARED]()
    for sp in range(nspe):
        sh[t] = fmi[sp]
        barrier()
        var w = EBLOCK // 2
        while w > 0:
            if t < w:
                sh[t] = sh[t] + sh[t + w]
            barrier()
            w //= 2
        if t == 0:
            part[unsafe_offset=Int(block_idx.x) * nspe + sp] = sh[0]
        barrier()


def emis_sum_kernel(nblk: Int32, nspe: Int32, part: DP, res: DP):
    var sp = Int(global_idx.x)
    if sp < Int(nspe):
        var a: Float64 = 0.0
        for b in range(Int(nblk)):
            a += part[unsafe_offset=b * Int(nspe) + sp]
        res[unsafe_offset=sp] = a


@fieldwise_init
struct EState(Movable):
    var nthr: Int
    var nspe: Int
    var nsrc: Int
    var ndescr: Int
    var ntz: Int
    var colstart: DeviceBuffer[DType.int32]
    var entsrc: DeviceBuffer[DType.int32]
    var entval: DeviceBuffer[DType.int32]
    var enttz: DeviceBuffer[DType.int32]
    var entp: DeviceBuffer[DType.float32]
    var cellval: DeviceBuffer[DType.float32]
    var srci: DeviceBuffer[DType.int32]
    var srcf: DeviceBuffer[DType.float32]
    var srclev: DeviceBuffer[DType.float32]
    var dsci: DeviceBuffer[DType.int32]
    var dsct: DeviceBuffer[DType.float32]
    var dspi: DeviceBuffer[DType.int32]
    var dspf: DeviceBuffer[DType.float32]
    var refstart: DeviceBuffer[DType.int32]
    var refsp: DeviceBuffer[DType.int32]
    var reffr: DeviceBuffer[DType.float32]
    var srcs: DeviceBuffer[DType.int32]
    var dscm: DeviceBuffer[DType.float32]
    var tzs: DeviceBuffer[DType.int32]
    var tday: DeviceBuffer[DType.float32]
    var othstart: DeviceBuffer[DType.int32]
    var othsp: DeviceBuffer[DType.int32]
    var othv: DeviceBuffer[DType.float32]
    var othcap: Int
    var part: DeviceBuffer[DType.float64]
    var fmi: DeviceBuffer[DType.float64]
    var nblk: Int


comptime ESP = Pointer[EState, MutAnyOrigin]


def _up_i(c: DeviceContext, p: IP, n: Int) raises -> DeviceBuffer[DType.int32]:
    var b = c.enqueue_create_buffer[DType.int32](max(n, 1))
    if n > 0:
        c.enqueue_copy(dst_buf=b.create_sub_buffer[DType.int32](0, n), src_ptr=p)
    return b^


def _up_f(c: DeviceContext, p: GP, n: Int) raises -> DeviceBuffer[DType.float32]:
    var b = c.enqueue_create_buffer[DType.float32](max(n, 1))
    if n > 0:
        c.enqueue_copy(dst_buf=b.create_sub_buffer[DType.float32](0, n), src_ptr=p)
    return b^


@export
def emis_create(hs: SP, nent: Int64, nval: Int64, nsrc: Int32, ndescr: Int32, ndsp: Int32, nspe: Int32,
                nref: Int32, ntz: Int32,
                colstart: IP, entsrc: IP, entval: IP, enttz: IP, entp: GP, cellval: GP,
                srci: IP, srcf: GP, srclev: GP, dsci: IP, dsct: GP, dspi: IP, dspf: GP,
                refstart: IP, refsp: IP, reffr: GP) abi("C") -> Int64:  # address; 0 = failure
    """Static emission data (arrays as described in emis_kernel), uploaded once."""
    try:
        ref s = hs[]
        var c = s.ctx
        if Int(nspe) > NSPE_MAX:
            print("emis_create: too many emission species", nspe)
            return 0
        var ncol = s.nx * s.ny
        var nthr = ncol * s.nz
        var ne = Int(nent)
        var p = rebind[ESP](alloc[EState](1))
        var nblk = (nthr + EBLOCK - 1) // EBLOCK
        p.unsafe_write(EState(
            nthr, Int(nspe), Int(nsrc), Int(ndescr), Int(ntz),
            _up_i(c, colstart, ncol + 1), _up_i(c, entsrc, ne), _up_i(c, entval, ne), _up_i(c, enttz, ne),
            _up_f(c, entp, 2 * ne), _up_f(c, cellval, Int(nval)),
            _up_i(c, srci, 4 * Int(nsrc)), _up_f(c, srcf, 3 * Int(nsrc)), _up_f(c, srclev, 2 * Int(nsrc) * s.nz),
            _up_i(c, dsci, 2 * Int(ndescr)), _up_f(c, dsct, NDT * Int(ndescr)),
            _up_i(c, dspi, Int(ndsp)), _up_f(c, dspf, Int(ndsp)),
            _up_i(c, refstart, Int(nspe) + 1), _up_i(c, refsp, Int(nref)), _up_f(c, reffr, Int(nref)),
            c.enqueue_create_buffer[DType.int32](3 * max(Int(nsrc), 1)),
            c.enqueue_create_buffer[DType.float32](max(Int(ndescr), 1)),
            c.enqueue_create_buffer[DType.int32](2 * max(Int(ntz), 1)),
            c.enqueue_create_buffer[DType.float32](ncol),
            c.enqueue_create_buffer[DType.int32](nthr + 1),
            c.enqueue_create_buffer[DType.int32](1), c.enqueue_create_buffer[DType.float32](4), 1,
            c.enqueue_create_buffer[DType.float64](nblk * max(Int(nspe), 1)),
            c.enqueue_create_buffer[DType.float64](max(Int(nspe), 1)), nblk))
        c.synchronize()
        return Int64(Int(p))
    except e:
        print("emis_create:", e)
        return 0


@export
def emis_run(hs: SP, es: ESP, mon: Int32, srcs: IP, dscm: GP, tzs: IP, tday: GP,
             noth: Int64, othstart: IP, othsp: IP, othv: GP, fmi: DP, nsh: NSP) abi("C") -> Int32:
    """One emission step into the current map set. srcs[3*nsrc] = (active, hour0, weekday0),
    dscm[ndescr] = fMassTimeCommon, tzs[2*ntz] = (hour0, weekday0) per time zone, tday[ncol] =
    daily mean 2 m temperature, other sources: othstart[nthr+1] (per column*nz+level), othsp, othv
    [4 per entry: m, x, y, z moments]. fmi[nspe]: injected mass of the area sources (out)."""
    try:
        ref s = hs[]
        ref e = es[]
        var c = s.ctx
        if s.verbose:
            c.synchronize()
        var t0 = perf_counter_ns()
        var ncol = s.nx * s.ny
        if e.nsrc > 0:
            c.enqueue_copy(dst_buf=e.srcs.create_sub_buffer[DType.int32](0, 3 * e.nsrc), src_ptr=srcs)
        if e.ndescr > 0:
            c.enqueue_copy(dst_buf=e.dscm.create_sub_buffer[DType.float32](0, e.ndescr), src_ptr=dscm)
        if e.ntz > 0:
            c.enqueue_copy(dst_buf=e.tzs.create_sub_buffer[DType.int32](0, 2 * e.ntz), src_ptr=tzs)
        c.enqueue_copy(dst_buf=e.tday, src_ptr=tday)
        c.enqueue_copy(dst_buf=e.othstart, src_ptr=othstart)
        var no = Int(noth)
        if no > e.othcap:
            e.othcap = no + no // 4 + 1024
            e.othsp = c.enqueue_create_buffer[DType.int32](e.othcap)
            e.othv = c.enqueue_create_buffer[DType.float32](4 * e.othcap)
        if no > 0:
            c.enqueue_copy(dst_buf=e.othsp.create_sub_buffer[DType.int32](0, no), src_ptr=othsp)
            c.enqueue_copy(dst_buf=e.othv.create_sub_buffer[DType.float32](0, 4 * no), src_ptr=othv)
        var maps = rebind[GP](s.maps.unsafe_ptr())
        var nm = s.nmap
        var k = 4 * s.cur
        var nnat = 0
        var ninfo = rebind[IP](e.srcs.unsafe_ptr())
        var nslotsp = ninfo
        var natv = rebind[GP](e.dscm.unsafe_ptr())
        var natf = ninfo
        var ncolm = 0
        if Int(nsh) != 0:
            ref n = nsh[]
            nnat = n.nsrc
            ninfo = rebind[IP](n.info.unsafe_ptr())
            nslotsp = rebind[IP](n.slotsp.unsafe_ptr())
            natv = rebind[GP](n.val.unsafe_ptr())
            natf = rebind[IP](n.flag.unsafe_ptr())
            ncolm = n.ncol
        c.enqueue_function[emis_kernel](
            Int64(e.nthr), Int32(s.nz), Int32(s.nsp), Int32(e.nspe), mon,
            rebind[IP](e.colstart.unsafe_ptr()), rebind[IP](e.entsrc.unsafe_ptr()), rebind[IP](e.entval.unsafe_ptr()),
            rebind[IP](e.enttz.unsafe_ptr()), rebind[GP](e.entp.unsafe_ptr()), rebind[GP](e.cellval.unsafe_ptr()),
            rebind[IP](e.srci.unsafe_ptr()), rebind[GP](e.srcf.unsafe_ptr()), rebind[GP](e.srclev.unsafe_ptr()),
            rebind[IP](e.dsci.unsafe_ptr()), rebind[GP](e.dsct.unsafe_ptr()), rebind[IP](e.dspi.unsafe_ptr()),
            rebind[GP](e.dspf.unsafe_ptr()), rebind[IP](e.refstart.unsafe_ptr()), rebind[IP](e.refsp.unsafe_ptr()),
            rebind[GP](e.reffr.unsafe_ptr()), rebind[IP](e.srcs.unsafe_ptr()), rebind[GP](e.dscm.unsafe_ptr()),
            rebind[IP](e.tzs.unsafe_ptr()), rebind[GP](e.tday.unsafe_ptr()), rebind[IP](e.othstart.unsafe_ptr()),
            rebind[IP](e.othsp.unsafe_ptr()), rebind[GP](e.othv.unsafe_ptr()),
            maps.unsafe_offset(k * nm), maps.unsafe_offset((k + 1) * nm), maps.unsafe_offset((k + 2) * nm),
            maps.unsafe_offset((k + 3) * nm), rebind[DP](e.part.unsafe_ptr()),
            Int32(nnat), ninfo, nslotsp, natv, natf, Int32(ncolm),
            grid_dim=e.nblk, block_dim=EBLOCK)
        if s.verbose:
            c.synchronize()
            print("emis_kernel ms (with uploads)", Float64(perf_counter_ns() - t0) / 1.0e6, "nthr", e.nthr,
                  "nspe", e.nspe, "nblk", e.nblk)
        c.enqueue_function[emis_sum_kernel](Int32(e.nblk), Int32(e.nspe), rebind[DP](e.part.unsafe_ptr()),
                                            rebind[DP](e.fmi.unsafe_ptr()), grid_dim=1, block_dim=NSPE_MAX)
        c.enqueue_copy(dst_ptr=fmi, src_buf=e.fmi.create_sub_buffer[DType.float64](0, e.nspe))
        var ner = 0
        if Int(nsh) != 0:
            ref n = nsh[]
            c.enqueue_copy(dst_ptr=n.herr.unsafe_ptr(), src_buf=n.err)
            n.err.enqueue_fill(0)
            c.synchronize()
            ner = Int(n.herr[0])
        c.synchronize()
        if s.verbose:
            print("emis_run ms", Float64(perf_counter_ns() - t0) / 1.0e6, "other entries", no)
        if ner != 0:
            if ner == NAT_ERR_WIND:
                print("emis_run: natural source: very strong wind (fu_effective_wind_pwr_gust)")
            elif ner == NAT_ERR_Z:
                print("emis_run: natural source: very high z/z0 (fu_effective_wind_pwr_gust)")
            elif ner == NAT_ERR_SALINITY:
                print("emis_run: sea salt: strange salinity")
            elif ner == NAT_ERR_DMS:
                print("emis_run: DMS: bad cnc_dms or fract_water")
            elif ner == NAT_ERR_BVOC:
                print("emis_run: bio VOC: negative isoprene or monoterpene emission")
            else:
                print("emis_run: natural source error", ner)
            return 2
        return 0
    except e:
        print("emis_run:", e)
        return 1



# =============================================================================================
# Natural sources on the device (adv/emisnat.mojo). Each source owns consecutive slots (one per
# emission species it emits); its kernel writes the 4 values of every slot and level of a column
# that emits (flag) and emis_kernel adds them. info per source: slot0, nslot, nlev, level bits.
# =============================================================================================
comptime NAT_SRC_MAX = 8
comptime NAT_INFO = 5           # per source: slot0, nslot, nlev, level bits, value offset
comptime NAT_MET = 19           # meteo field slots: sea salt 0..3, DMS 4..5, soil NO 6..10, bio VOC 11..13,
                                # wind-blown dust 14..18
comptime NAT_DSP = 4            # dispersion-grid field slots: soil NO 0, bio VOC 1, wind-blown dust 2


struct NState(Movable):
    var ncol: Int
    var nmet: Int
    var ncoef: Int
    var nval: Int
    var nsrc: Int
    var nslot: Int
    var hinfo: List[Int32]
    var hslotsp: List[Int32]
    var info: DeviceBuffer[DType.int32]
    var slotsp: DeviceBuffer[DType.int32]
    var val: DeviceBuffer[DType.float32]
    var flag: DeviceBuffer[DType.int32]
    var gidx: DeviceBuffer[DType.int32]
    var cidx: DeviceBuffer[DType.int32]
    var cw: DeviceBuffer[DType.float32]
    var dx: DeviceBuffer[DType.float32]
    var dy: DeviceBuffer[DType.float32]
    var met: DeviceBuffer[DType.float32]
    var tmp: DeviceBuffer[DType.float32]
    var err: DeviceBuffer[DType.int32]
    var herr: HostBuffer[DType.int32]
    # sea salt
    var ss: Int
    var ssi: List[Int]          # nsp, nlev, nt, ns, nw, nzt, spume, itfix, isfix
    var ssh: Float32
    var ss_levfr: DeviceBuffer[DType.float32]
    var ss_fz: DeviceBuffer[DType.float32]
    var ss_isnum: DeviceBuffer[DType.int32]
    var ss_fm: DeviceBuffer[DType.float32]
    var ss_fn: DeviceBuffer[DType.float32]
    var ss_sm: DeviceBuffer[DType.float32]
    var ss_sn: DeviceBuffer[DType.float32]
    var ss_gw: DeviceBuffer[DType.float32]
    var ss_gz: DeviceBuffer[DType.float32]
    var ss_gv: DeviceBuffer[DType.float32]
    var ss_mask: DeviceBuffer[DType.float32]
    var dsp: DeviceBuffer[DType.float32]
    # DMS
    var dm: Int
    var dm_nlev: Int
    var dm_yield: Float32
    var dm_sstmin: Float32
    var dm_levfr: DeviceBuffer[DType.float32]
    var dm_fz: DeviceBuffer[DType.float32]
    var dm_map: DeviceBuffer[DType.float32]
    var dm_wmask: DeviceBuffer[DType.float32]
    # soil NO
    var sn: Int
    var sn_nsp: Int
    var sn_nlev: Int
    var sn_levfr: DeviceBuffer[DType.float32]
    var sn_fz: DeviceBuffer[DType.float32]
    # bio VOC
    var bv: Int
    var bv_nlev: Int
    var bv_ifcc: Int32
    var bv_iso: Int32
    var bv_mono: Int32
    var bv_fiso: Float32
    var bv_fmono: Float32
    var bv_levfr: DeviceBuffer[DType.float32]
    var bv_fz: DeviceBuffer[DType.float32]
    var bv_ef: DeviceBuffer[DType.float32]
    # wind-blown dust
    var wd: Int
    var wd_nsp: Int
    var wd_nlev: Int
    var wd_levfr: DeviceBuffer[DType.float32]
    var wd_fz: DeviceBuffer[DType.float32]
    var wd_spf: DeviceBuffer[DType.float32]

    def __init__(out self, c: DeviceContext, ncol: Int, nmet: Int, ncoef: Int, gidx: IP, cidx: IP,
                 cw: GP, dx: GP, dy: GP) raises:
        self.ncol = ncol
        self.nmet = nmet
        self.ncoef = ncoef
        self.nval = 0
        self.nsrc = 0
        self.nslot = 0
        self.hinfo = List[Int32]()
        self.hslotsp = List[Int32]()
        self.info = c.enqueue_create_buffer[DType.int32](NAT_INFO * NAT_SRC_MAX)
        self.slotsp = c.enqueue_create_buffer[DType.int32](NSPE_MAX)
        self.val = c.enqueue_create_buffer[DType.float32](1)
        self.flag = c.enqueue_create_buffer[DType.int32](NAT_SRC_MAX * ncol)
        self.gidx = _up_i(c, gidx, ncol)
        self.cidx = _up_i(c, cidx, ncol)
        self.cw = _up_f(c, cw, ncol if ncoef > 0 else 0)
        self.dx = _up_f(c, dx, ncol)
        self.dy = _up_f(c, dy, ncol)
        self.met = c.enqueue_create_buffer[DType.float32](NAT_MET * nmet)
        self.tmp = c.enqueue_create_buffer[DType.float32](2 * nmet)
        self.err = c.enqueue_create_buffer[DType.int32](4)
        self.err.enqueue_fill(0)
        self.herr = c.enqueue_create_host_buffer[DType.int32](4)
        self.ss = -1
        self.ssi = List[Int]()
        self.ssh = 0.0
        self.ss_levfr = c.enqueue_create_buffer[DType.float32](1)
        self.ss_fz = c.enqueue_create_buffer[DType.float32](1)
        self.ss_isnum = c.enqueue_create_buffer[DType.int32](1)
        self.ss_fm = c.enqueue_create_buffer[DType.float32](1)
        self.ss_fn = c.enqueue_create_buffer[DType.float32](1)
        self.ss_sm = c.enqueue_create_buffer[DType.float32](1)
        self.ss_sn = c.enqueue_create_buffer[DType.float32](1)
        self.ss_gw = c.enqueue_create_buffer[DType.float32](1)
        self.ss_gz = c.enqueue_create_buffer[DType.float32](1)
        self.ss_gv = c.enqueue_create_buffer[DType.float32](1)
        self.ss_mask = c.enqueue_create_buffer[DType.float32](1)
        self.dsp = c.enqueue_create_buffer[DType.float32](NAT_DSP * ncol)
        self.dm = -1
        self.dm_nlev = 0
        self.dm_yield = 0.0
        self.dm_sstmin = 0.0
        self.dm_levfr = c.enqueue_create_buffer[DType.float32](1)
        self.dm_fz = c.enqueue_create_buffer[DType.float32](1)
        self.dm_map = c.enqueue_create_buffer[DType.float32](1)
        self.dm_wmask = c.enqueue_create_buffer[DType.float32](1)
        self.sn = -1
        self.sn_nsp = 0
        self.sn_nlev = 0
        self.sn_levfr = c.enqueue_create_buffer[DType.float32](1)
        self.sn_fz = c.enqueue_create_buffer[DType.float32](1)
        self.bv = -1
        self.bv_nlev = 0
        self.bv_ifcc = 0
        self.bv_iso = 0
        self.bv_mono = 0
        self.bv_fiso = 0.0
        self.bv_fmono = 0.0
        self.bv_levfr = c.enqueue_create_buffer[DType.float32](1)
        self.bv_fz = c.enqueue_create_buffer[DType.float32](1)
        self.bv_ef = c.enqueue_create_buffer[DType.float32](4 * ncol)
        self.wd = -1
        self.wd_nsp = 0
        self.wd_nlev = 0
        self.wd_levfr = c.enqueue_create_buffer[DType.float32](1)
        self.wd_fz = c.enqueue_create_buffer[DType.float32](1)
        self.wd_spf = c.enqueue_create_buffer[DType.float32](1)


comptime NSP = Pointer[NState, MutAnyOrigin]


def _nat_add_src(c: DeviceContext, mut n: NState, nsp: Int, slotsp: IP, nlev: Int, levfr: GP,
                 rule: Int) raises -> Int:
    """Registers a source: its slots and the levels it fills (rule: the source's skip test, 0
    abs(f) < 1e-5, 1 f < 1e-5, 2 abs(f) < 1e-15, 3 f == 0, 4 abs(f) < 1e-6); returns the source index."""
    if n.nsrc >= NAT_SRC_MAX or n.nslot + nsp > NSPE_MAX or nlev > 31:
        raise Error("natural sources: too many sources, slots or levels")
    var lev = 0
    for L in range(nlev):
        var f = levfr[unsafe_offset=L]
        var skip: Bool
        if rule == 0:
            skip = abs(f) < _f(0x3727C5AC)
        elif rule == 1:
            skip = f < _f(0x3727C5AC)
        elif rule == 3:
            skip = f == Float32(0.0)
        elif rule == 4:
            skip = _f(0x358637BD) > abs(f)
        else:
            skip = abs(f) < _f(0x26901D7D)
        if not skip:
            lev |= 1 << L
    n.hinfo.append(Int32(n.nslot))
    n.hinfo.append(Int32(nsp))
    n.hinfo.append(Int32(nlev))
    n.hinfo.append(Int32(lev))
    n.hinfo.append(Int32(n.nval))
    for q in range(nsp):
        n.hslotsp.append(slotsp[unsafe_offset=q])
    n.nslot += nsp
    n.nsrc += 1
    # own value block (slot, k, col, level) after the earlier sources, whose values are kept:
    # their kernels may already have run in this time step
    var nv = n.nval + 4 * nsp * n.ncol * nlev
    if n.nval + 4 * nsp * n.ncol * nlev > 2147483647:
        raise Error("natural sources: value buffer too large")
    var nb = c.enqueue_create_buffer[DType.float32](nv)
    if n.nval > 0:
        c.enqueue_copy(dst_buf=nb.create_sub_buffer[DType.float32](0, n.nval),
                       src_buf=n.val.create_sub_buffer[DType.float32](0, n.nval))
    n.val = nb^
    n.nval = nv
    c.enqueue_copy(dst_buf=n.info.create_sub_buffer[DType.int32](0, len(n.hinfo)), src_ptr=n.hinfo.unsafe_ptr())
    c.enqueue_copy(dst_buf=n.slotsp.create_sub_buffer[DType.int32](0, len(n.hslotsp)), src_ptr=n.hslotsp.unsafe_ptr())
    c.synchronize()
    return n.nsrc - 1


def _nat_met(c: DeviceContext, n: NState, slot: Int, mode: Int32, a: GP, b: GP, wp: Float32) raises:
    """Meteo field into its slot: mode 0 the field a (present), 1 a*wp + b*(1-wp) (past, future)."""
    var dst = n.met.create_sub_buffer[DType.float32](slot * n.nmet, n.nmet)
    if mode == 0:
        c.enqueue_copy(dst_buf=dst, src_ptr=a)
    else:
        c.enqueue_copy(dst_buf=n.tmp.create_sub_buffer[DType.float32](0, n.nmet), src_ptr=a)
        c.enqueue_copy(dst_buf=n.tmp.create_sub_buffer[DType.float32](n.nmet, n.nmet), src_ptr=b)
        var tp = rebind[GP](n.tmp.unsafe_ptr())
        c.enqueue_function[nat_blend_kernel](Int64(n.nmet), tp, tp.unsafe_offset(n.nmet), wp, Float32(1.0) - wp,
                                             rebind[GP](dst.unsafe_ptr()),
                                             grid_dim=(n.nmet + 255) // 256, block_dim=256)


@export
def nat_create(hs: SP, nmet: Int64, ncoef: Int32, gidx: IP, cidx: IP, cw: GP, dx: GP,
               dy: GP) abi("C") -> Int64:  # address; 0 = failure
    """Common data of the natural sources: per dispersion cell the meteo cell of fu_grid_index (gidx,
    0-based), the one-coefficient interpolation (cidx 0-based, cw; ncoef 0 = same grid) and the
    cell sizes."""
    try:
        ref s = hs[]
        if Int(ncoef) > 1:
            print("nat_create: more than one interpolation coefficient is not supported")
            return 0
        var p = rebind[NSP](alloc[NState](1))
        p.unsafe_write(NState(s.ctx, s.nx * s.ny, Int(nmet), Int(ncoef), gidx, cidx, cw, dx, dy))
        s.ctx.synchronize()
        return Int64(Int(p))
    except err:
        print("nat_create:", err)
        return 0


@export
def nat_sslt_add(hs: SP, nsh: NSP, nsp: Int32, slotsp: IP, nlev: Int32, levfr: GP, fz: GP, nt: Int32,
                 ns: Int32, fm: GP, fnb: GP, sm: GP, snb: GP, isnum: IP, spume: Int32, itfix: Int32,
                 isfix: Int32, nw: Int32, nzt: Int32, gw: GP, gz: GP, gv: GP, mask: GP,
                 height: Float32) abi("C") -> Int32:
    """The sea salt source (see sslt_kernel); slotsp: 0-based emission species of its species."""
    try:
        ref s = hs[]
        ref n = nsh[]
        if n.ss >= 0:
            print("nat_sslt_add: one sea salt source only")
            return 1
        var c = s.ctx
        var k = Int(nsp)
        n.ss = _nat_add_src(c, n, k, slotsp, Int(nlev), levfr, 0)
        n.ssi = [k, Int(nlev), Int(nt), Int(ns), Int(nw), Int(nzt), Int(spume), Int(itfix), Int(isfix)]
        n.ssh = height
        n.ss_levfr = _up_f(c, levfr, Int(nlev))
        n.ss_fz = _up_f(c, fz, Int(nlev))
        n.ss_isnum = _up_i(c, isnum, k)
        n.ss_fm = _up_f(c, fm, k * Int(nt) * Int(ns))
        n.ss_fn = _up_f(c, fnb, k * Int(nt) * Int(ns))
        n.ss_sm = _up_f(c, sm, k * Int(ns))
        n.ss_sn = _up_f(c, snb, k * Int(ns))
        n.ss_gw = _up_f(c, gw, Int(nw))
        n.ss_gz = _up_f(c, gz, Int(nzt))
        n.ss_gv = _up_f(c, gv, Int(nw) * Int(nzt))
        n.ss_mask = _up_f(c, mask, n.ncol)
        c.synchronize()
        return 0
    except err:
        print("nat_sslt_add:", err)
        return 1


@export
def nat_sslt_run(hs: SP, nsh: NSP, ts: Float32, w10a: GP, w10b: GP, w10mode: Int32, w10wp: Float32,
                 z0a: GP, z0b: GP, z0mode: Int32, z0wp: Float32, sst: GP, sal: GP) abi("C") -> Int32:
    """One time step of the sea salt source: meteo fields (meteo grid) and the kernel."""
    try:
        ref s = hs[]
        ref n = nsh[]
        var c = s.ctx
        _nat_met(c, n, 0, w10mode, w10a, w10b, w10wp)
        _nat_met(c, n, 1, z0mode, z0a, z0b, z0wp)
        if n.ssi[7] < 1:
            _nat_met(c, n, 2, 0, sst, sst, 1.0)
        if n.ssi[8] < 1:
            _nat_met(c, n, 3, 0, sal, sal, 1.0)
        var mp = rebind[GP](n.met.unsafe_ptr())
        var nm = n.nmet
        c.enqueue_function[sslt_kernel](
            Int32(n.ncol), Int32(n.ssi[1]), Int32(0), Int32(n.ssi[0]), Int32(n.ssi[1]),
            Int32(n.ssi[2]), Int32(n.ssi[3]), Int32(n.ssi[4]), Int32(n.ssi[5]), Int32(n.ssi[6]),
            Int32(n.ssi[7]), Int32(n.ssi[8]), Int32(n.ncoef), ts, n.ssh,
            rebind[GP](n.ss_mask.unsafe_ptr()), rebind[GP](n.dx.unsafe_ptr()), rebind[GP](n.dy.unsafe_ptr()),
            rebind[IP](n.gidx.unsafe_ptr()), rebind[IP](n.cidx.unsafe_ptr()), rebind[GP](n.cw.unsafe_ptr()),
            mp, mp.unsafe_offset(nm), mp.unsafe_offset(2 * nm), mp.unsafe_offset(3 * nm),
            rebind[GP](n.ss_levfr.unsafe_ptr()), rebind[GP](n.ss_fz.unsafe_ptr()),
            rebind[IP](n.ss_isnum.unsafe_ptr()), rebind[GP](n.ss_fm.unsafe_ptr()),
            rebind[GP](n.ss_fn.unsafe_ptr()), rebind[GP](n.ss_sm.unsafe_ptr()),
            rebind[GP](n.ss_sn.unsafe_ptr()), rebind[GP](n.ss_gw.unsafe_ptr()),
            rebind[GP](n.ss_gz.unsafe_ptr()), rebind[GP](n.ss_gv.unsafe_ptr()),
            rebind[GP](n.val.unsafe_ptr()).unsafe_offset(Int(n.hinfo[NAT_INFO * n.ss + 4])),
            rebind[IP](n.flag.unsafe_ptr()).unsafe_offset(n.ss * n.ncol),
            rebind[IP](n.err.unsafe_ptr()),
            grid_dim=(n.ncol + 127) // 128, block_dim=128)
        return 0
    except err:
        print("nat_sslt_run:", err)
        return 1


@export
def nat_dms_add(hs: SP, nsh: NSP, slotsp: IP, nlev: Int32, levfr: GP, fz: GP, mapd: GP, wmask: GP,
                yld: Float32, sstmin: Float32) abi("C") -> Int32:
    """The DMS source (dms_kernel): one emission species, map_dms(12, ncol), water_mask(ncol)."""
    try:
        ref s = hs[]
        ref n = nsh[]
        if n.dm >= 0:
            print("nat_dms_add: one DMS source only")
            return 1
        var c = s.ctx
        n.dm = _nat_add_src(c, n, 1, slotsp, Int(nlev), levfr, 1)
        n.dm_nlev = Int(nlev)
        n.dm_yield = yld
        n.dm_sstmin = sstmin
        n.dm_levfr = _up_f(c, levfr, Int(nlev))
        n.dm_fz = _up_f(c, fz, Int(nlev))
        n.dm_map = _up_f(c, mapd, 12 * n.ncol)
        n.dm_wmask = _up_f(c, wmask, n.ncol)
        c.synchronize()
        return 0
    except err:
        print("nat_dms_add:", err)
        return 1


@export
def nat_dms_run(hs: SP, nsh: NSP, ts: Float32, mon0: Int32, w10a: GP, w10b: GP, w10mode: Int32,
                w10wp: Float32, ssta: GP, sstb: GP, sstmode: Int32, sstwp: Float32) abi("C") -> Int32:
    try:
        ref s = hs[]
        ref n = nsh[]
        var c = s.ctx
        _nat_met(c, n, 4, w10mode, w10a, w10b, w10wp)
        _nat_met(c, n, 5, sstmode, ssta, sstb, sstwp)
        var mp = rebind[GP](n.met.unsafe_ptr())
        var nm = n.nmet
        c.enqueue_function[dms_kernel](
            Int32(n.ncol), Int32(n.dm_nlev), Int32(0), Int32(n.dm_nlev), mon0, Int32(n.ncoef), ts,
            n.dm_yield, n.dm_sstmin, rebind[GP](n.dx.unsafe_ptr()), rebind[GP](n.dy.unsafe_ptr()),
            rebind[IP](n.cidx.unsafe_ptr()), rebind[GP](n.cw.unsafe_ptr()),
            mp.unsafe_offset(4 * nm), mp.unsafe_offset(5 * nm), rebind[GP](n.dm_map.unsafe_ptr()),
            rebind[GP](n.dm_wmask.unsafe_ptr()), rebind[GP](n.dm_levfr.unsafe_ptr()),
            rebind[GP](n.dm_fz.unsafe_ptr()),
            rebind[GP](n.val.unsafe_ptr()).unsafe_offset(Int(n.hinfo[NAT_INFO * n.dm + 4])),
            rebind[IP](n.flag.unsafe_ptr()).unsafe_offset(n.dm * n.ncol), rebind[IP](n.err.unsafe_ptr()),
            grid_dim=(n.ncol + 127) // 128, block_dim=128)
        return 0
    except err:
        print("nat_dms_run:", err)
        return 1


@export
def nat_sno_add(hs: SP, nsh: NSP, nsp: Int32, slotsp: IP, nlev: Int32, levfr: GP, fz: GP) abi("C") -> Int32:
    """The soil NO source (sno_kernel)."""
    try:
        ref s = hs[]
        ref n = nsh[]
        if n.sn >= 0:
            print("nat_sno_add: one soil NO source only")
            return 1
        var c = s.ctx
        n.sn = _nat_add_src(c, n, Int(nsp), slotsp, Int(nlev), levfr, 2)
        n.sn_nsp = Int(nsp)
        n.sn_nlev = Int(nlev)
        n.sn_levfr = _up_f(c, levfr, Int(nlev))
        n.sn_fz = _up_f(c, fz, Int(nlev))
        c.synchronize()
        return 0
    except err:
        print("nat_sno_add:", err)
        return 1


@export
def nat_sno_run(hs: SP, nsh: NSP, ts: Float32, sm: GP, snow: GP, landfr: GP, t2m: GP, rh: GP,
                n0: GP) abi("C") -> Int32:
    """Soil NO time step: present meteo fields (meteo grid) and the basic map n0 (dispersion grid)."""
    try:
        ref s = hs[]
        ref n = nsh[]
        var c = s.ctx
        _nat_met(c, n, 6, 0, sm, sm, 1.0)
        _nat_met(c, n, 7, 0, snow, snow, 1.0)
        _nat_met(c, n, 8, 0, landfr, landfr, 1.0)
        _nat_met(c, n, 9, 0, t2m, t2m, 1.0)
        _nat_met(c, n, 10, 0, rh, rh, 1.0)
        c.enqueue_copy(dst_buf=n.dsp.create_sub_buffer[DType.float32](0, n.ncol), src_ptr=n0)
        var mp = rebind[GP](n.met.unsafe_ptr())
        var nm = n.nmet
        c.enqueue_function[sno_kernel](
            Int32(n.ncol), Int32(n.sn_nlev), Int32(0), Int32(n.sn_nsp), Int32(n.sn_nlev), ts,
            rebind[GP](n.dx.unsafe_ptr()), rebind[GP](n.dy.unsafe_ptr()), rebind[IP](n.gidx.unsafe_ptr()),
            mp.unsafe_offset(6 * nm), mp.unsafe_offset(7 * nm), mp.unsafe_offset(8 * nm),
            mp.unsafe_offset(9 * nm), mp.unsafe_offset(10 * nm), rebind[GP](n.dsp.unsafe_ptr()),
            rebind[GP](n.sn_levfr.unsafe_ptr()), rebind[GP](n.sn_fz.unsafe_ptr()),
            rebind[GP](n.val.unsafe_ptr()).unsafe_offset(Int(n.hinfo[NAT_INFO * n.sn + 4])),
            rebind[IP](n.flag.unsafe_ptr()).unsafe_offset(n.sn * n.ncol),
            grid_dim=(n.ncol + 127) // 128, block_dim=128)
        return 0
    except err:
        print("nat_sno_run:", err)
        return 1


@export
def nat_bvoc_add(hs: SP, nsh: NSP, nsp: Int32, slotsp: IP, nlev: Int32, levfr: GP, fz: GP, ifcc: Int32,
                 hasiso: Int32, hasmono: Int32, fiso: Float32, fmono: Float32) abi("C") -> Int32:
    """The bio VOC source (bvoc_kernel): slots isoprene (if hasiso), then monoterpene (if hasmono);
    ifcc: SWR from the total cloud cover and the surface pressure."""
    try:
        ref s = hs[]
        ref n = nsh[]
        if n.bv >= 0:
            print("nat_bvoc_add: one bio VOC source only")
            return 1
        if Int(nsp) != Int(hasiso != 0) + Int(hasmono != 0):
            print("nat_bvoc_add: slots and species differ")
            return 1
        var c = s.ctx
        n.bv = _nat_add_src(c, n, Int(nsp), slotsp, Int(nlev), levfr, 3)
        n.bv_nlev = Int(nlev)
        n.bv_ifcc = ifcc
        n.bv_iso = hasiso
        n.bv_mono = hasmono
        n.bv_fiso = fiso
        n.bv_fmono = fmono
        n.bv_levfr = _up_f(c, levfr, Int(nlev))
        n.bv_fz = _up_f(c, fz, Int(nlev))
        c.synchronize()
        return 0
    except err:
        print("nat_bvoc_add:", err)
        return 1


@export
def nat_bvoc_ef(hs: SP, nsh: NSP, ef: GP) abi("C") -> Int32:
    """The month's emission factors, (column, 4): totBiomass, isoprene, T- and T+light monoterpene."""
    try:
        ref s = hs[]
        ref n = nsh[]
        var c = s.ctx
        c.enqueue_copy(dst_buf=n.bv_ef, src_ptr=ef)
        c.synchronize()
        return 0
    except err:
        print("nat_bvoc_ef:", err)
        return 1


@export
def nat_bvoc_run(hs: SP, nsh: NSP, ts: Float32, sha: Float32, shb: Float32, t2m: GP, sw: GP, ps: GP,
                 cosz: GP) abi("C") -> Int32:
    """Bio VOC time step: present meteo fields (meteo grid); cosz = max(cos(zenith), 0) per column."""
    try:
        ref s = hs[]
        ref n = nsh[]
        var c = s.ctx
        _nat_met(c, n, 11, 0, t2m, t2m, 1.0)
        _nat_met(c, n, 12, 0, sw, sw, 1.0)
        if n.bv_ifcc != 0:
            _nat_met(c, n, 13, 0, ps, ps, 1.0)
            c.enqueue_copy(dst_buf=n.dsp.create_sub_buffer[DType.float32](n.ncol, n.ncol), src_ptr=cosz)
        var mp = rebind[GP](n.met.unsafe_ptr())
        var nm = n.nmet
        c.enqueue_function[bvoc_kernel](
            Int32(n.ncol), Int32(n.bv_nlev), Int32(n.bv_nlev), ts, n.bv_ifcc, n.bv_iso, n.bv_mono,
            n.bv_fiso, n.bv_fmono, sha, shb, rebind[IP](n.gidx.unsafe_ptr()),
            mp.unsafe_offset(11 * nm), mp.unsafe_offset(12 * nm), mp.unsafe_offset(13 * nm),
            rebind[GP](n.dsp.unsafe_ptr()).unsafe_offset(n.ncol), rebind[GP](n.bv_ef.unsafe_ptr()),
            rebind[GP](n.bv_levfr.unsafe_ptr()), rebind[GP](n.bv_fz.unsafe_ptr()),
            rebind[GP](n.val.unsafe_ptr()).unsafe_offset(Int(n.hinfo[NAT_INFO * n.bv + 4])),
            rebind[IP](n.flag.unsafe_ptr()).unsafe_offset(n.bv * n.ncol), rebind[IP](n.err.unsafe_ptr()),
            grid_dim=(n.ncol + 127) // 128, block_dim=128)
        return 0
    except err:
        print("nat_bvoc_run:", err)
        return 1


@export
def nat_wbd_add(hs: SP, nsh: NSP, nsp: Int32, slotsp: IP, nlev: Int32, levfr: GP, fz: GP, spf: GP) abi("C") -> Int32:
    """The wind-blown dust source, SIMPLE_DUST (wbd_kernel); spf: per species the flux factor."""
    try:
        ref s = hs[]
        ref n = nsh[]
        if n.wd >= 0:
            print("nat_wbd_add: one wind-blown dust source only")
            return 1
        var c = s.ctx
        n.wd = _nat_add_src(c, n, Int(nsp), slotsp, Int(nlev), levfr, 4)
        n.wd_nsp = Int(nsp)
        n.wd_nlev = Int(nlev)
        n.wd_levfr = _up_f(c, levfr, Int(nlev))
        n.wd_fz = _up_f(c, fz, Int(nlev))
        n.wd_spf = _up_f(c, spf, Int(nsp))
        c.synchronize()
        return 0
    except err:
        print("nat_wbd_add:", err)
        return 1


@export
def nat_wbd_run(hs: SP, nsh: NSP, ts: Float32, sm: GP, w10: GP, snow: GP, lai: GP, landfr: GP,
                e0: GP) abi("C") -> Int32:
    """Wind-blown dust time step: present meteo fields (meteo grid), the basic map e0 (dispersion grid)."""
    try:
        ref s = hs[]
        ref n = nsh[]
        var c = s.ctx
        _nat_met(c, n, 14, 0, sm, sm, 1.0)
        _nat_met(c, n, 15, 0, w10, w10, 1.0)
        _nat_met(c, n, 16, 0, snow, snow, 1.0)
        _nat_met(c, n, 17, 0, lai, lai, 1.0)
        _nat_met(c, n, 18, 0, landfr, landfr, 1.0)
        c.enqueue_copy(dst_buf=n.dsp.create_sub_buffer[DType.float32](2 * n.ncol, n.ncol), src_ptr=e0)
        var mp = rebind[GP](n.met.unsafe_ptr())
        var nm = n.nmet
        c.enqueue_function[wbd_kernel](
            Int32(n.ncol), Int32(n.wd_nlev), Int32(n.wd_nlev), Int32(n.wd_nsp), ts,
            rebind[GP](n.dx.unsafe_ptr()), rebind[GP](n.dy.unsafe_ptr()), rebind[IP](n.gidx.unsafe_ptr()),
            mp.unsafe_offset(14 * nm), mp.unsafe_offset(15 * nm), mp.unsafe_offset(16 * nm),
            mp.unsafe_offset(17 * nm), mp.unsafe_offset(18 * nm),
            rebind[GP](n.dsp.unsafe_ptr()).unsafe_offset(2 * n.ncol), rebind[GP](n.wd_spf.unsafe_ptr()),
            rebind[GP](n.wd_levfr.unsafe_ptr()), rebind[GP](n.wd_fz.unsafe_ptr()),
            rebind[GP](n.val.unsafe_ptr()).unsafe_offset(Int(n.hinfo[NAT_INFO * n.wd + 4])),
            rebind[IP](n.flag.unsafe_ptr()).unsafe_offset(n.wd * n.ncol),
            grid_dim=(n.ncol + 127) // 128, block_dim=128)
        return 0
    except err:
        print("nat_wbd_run:", err)
        return 1


# =============================================================================================
# One library for the transport, the emission and the chemistry: the CB5 C API lives in the
# chem module, whose exports are kept only when referenced (gpu_keep_exports never runs them).
# =============================================================================================

@export
def gpu_keep_exports(x: Int32) abi("C") -> Int64:
    if x != -987654321:
        return 0
    var f = rebind[GP](alloc[Float32](4))
    var h = rebind[CB5SP](alloc[CB5State](1))
    var r: Int64 = Int64(cb5_nvar()) + Int64(cb5_nphoto()) + cb5_create(1)
    r += Int64(cb5_set_params(h, f, f, 0.0, 0.0, 0.0, 0.0, 0.0))
    r += Int64(Int(cb5_host_ptr(h, 0)))
    r += Int64(cb5_run_pinned(h, 0, 0.0))
    var hh = rebind[SP](alloc[State](1))
    var cc = rebind[CSP](alloc[CCState](1))
    var ii = rebind[IP](alloc[Int32](4))
    r += ccol_create(hh, h, 0, 0, 0, 0, 0, 0, ii, 0, f, 0, f)
    r += Int64(Int(ccol_host_ptr(cc, 0)))
    r += Int64(ccol_put(hh, cc, 0)) + Int64(ccol_sl(hh, cc, f, 0))
    r += Int64(ccol_run(hh, cc, h, 0, 0.0, 0.0, 0.0, 0)) + Int64(ccol_get_dev(hh, cc, h, 0, f))
    r += Int64(ccol_map(hh, f, 0))
    r += Int64(ccol_ocd_setup(hh, cc, 0, 0, ii, ii, 0, f, ii)) + Int64(ccol_ocd(hh, cc, f))
    return r


@export
def cb5_create_shared(hs: SP, nmax: Int64) abi("C") -> Int64:
    """The CB5 solver on the transport's device context (shared device memory, one stream)."""
    ref s = hs[]
    return cb5_create_with(nmax, s.ctx)


# =============================================================================================
# Column chemistry on resident maps (chemcol.mojo): pass 1 -> CB5 solver -> pass 2, per chunk
# =============================================================================================
comptime CBLOCK = 64

struct CCState(Movable):
    var nsp: Int
    var nz: Int
    var ncol: Int
    var nmet: Int
    var nsl: Int
    var ip: DeviceBuffer[DType.int32]
    var fp: DeviceBuffer[DType.float32]
    var ft: DeviceBuffer[DType.float32]
    var met: DeviceBuffer[DType.float32]
    var colf: DeviceBuffer[DType.float32]
    var vol: DeviceBuffer[DType.float32]
    var cv: DeviceBuffer[DType.int32]
    var hst: DeviceBuffer[DType.float32]
    var att: DeviceBuffer[DType.float32]
    var sl: DeviceBuffer[DType.float32]
    var gcol: DeviceBuffer[DType.float32]
    var wd: DeviceBuffer[DType.float32]
    var gsum: DeviceBuffer[DType.float64]
    var err: DeviceBuffer[DType.int32]
    var h: HostBuffer[DType.float32]      # pinned: met | colf | vol | cv | att | wd | gsum(2 nsp f64) | err | hst
    var onopt: Int                        # optical column depth (ccol_ocd_setup)
    var onpair: Int
    var opsp: DeviceBuffer[DType.int32]
    var opopt: DeviceBuffer[DType.int32]
    var oext: DeviceBuffer[DType.float32]
    var omode: DeviceBuffer[DType.int32]
    var oout: DeviceBuffer[DType.float32]
    var hp: UP
    var off: List[Int]
    var verbose: Bool
    # meteo columns on the device (cmet.mojo)
    var mn3: Int
    var mnd: Int
    var mn2: Int
    var mnhc: Int
    var mnvc: Int
    var mq: DeviceBuffer[DType.int32]
    var mwh: DeviceBuffer[DType.float32]
    var mwv: DeviceBuffer[DType.float32]
    var mg: DeviceBuffer[DType.float32]
    var md: DeviceBuffer[DType.float32]
    var mv2: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, ncol: Int, nz: Int, nsp: Int, nmet: Int, nsl: Int, chcols: Int,
                 nip: Int, ip: IP, nfp: Int, fp: GP, nft: Int, ft: GP) raises:
        self.nsp = nsp
        self.nz = nz
        self.ncol = ncol
        self.nmet = nmet
        self.nsl = max(nsl, 1)
        var nc = ncol * nz
        self.ip = ctx.enqueue_create_buffer[DType.int32](nip)
        self.fp = ctx.enqueue_create_buffer[DType.float32](nfp)
        self.ft = ctx.enqueue_create_buffer[DType.float32](max(nft, 1))
        self.met = ctx.enqueue_create_buffer[DType.float32](nc * nmet)
        self.colf = ctx.enqueue_create_buffer[DType.float32](3 * ncol)
        self.vol = ctx.enqueue_create_buffer[DType.float32](nc)
        self.cv = ctx.enqueue_create_buffer[DType.int32](ncol)
        self.hst = ctx.enqueue_create_buffer[DType.float32](nc)
        self.att = ctx.enqueue_create_buffer[DType.float32](4 * ncol)
        self.sl = ctx.enqueue_create_buffer[DType.float32](nc * self.nsl)
        self.gcol = ctx.enqueue_create_buffer[DType.float32](nsp * chcols)
        self.wd = ctx.enqueue_create_buffer[DType.float32](ncol * nsp)
        self.gsum = ctx.enqueue_create_buffer[DType.float64](nsp)
        self.err = ctx.enqueue_create_buffer[DType.int32](NERRC)
        self.onopt = 0
        self.onpair = 0
        self.opsp = ctx.enqueue_create_buffer[DType.int32](1)
        self.opopt = ctx.enqueue_create_buffer[DType.int32](1)
        self.oext = ctx.enqueue_create_buffer[DType.float32](1)
        self.omode = ctx.enqueue_create_buffer[DType.int32](1)
        self.oout = ctx.enqueue_create_buffer[DType.float32](1)
        self.hst.enqueue_fill(0.0)
        self.att.enqueue_fill(0.0)
        self.sl.enqueue_fill(0.0)
        # pinned host arrays
        var sizes: List[Int] = [nc * nmet, 3 * ncol, nc, ncol, 4 * ncol, ncol * nsp, 4 * nsp + 2, NERRC, nc]
        self.off = List[Int]()
        var o = 0
        for i in range(len(sizes)):
            o = (o + 1) // 2 * 2
            self.off.append(o)
            o += sizes[i]
        self.off.append(o)
        self.h = ctx.enqueue_create_host_buffer[DType.float32](o)
        ctx.synchronize()
        self.hp = rebind[UP](self.h.unsafe_ptr())
        # parameters
        var hip = ctx.enqueue_create_host_buffer[DType.int32](nip)
        var hfp = ctx.enqueue_create_host_buffer[DType.float32](nfp)
        var hft = ctx.enqueue_create_host_buffer[DType.float32](max(nft, 1))
        ctx.synchronize()
        for i in range(nip):
            hip[i] = ip[unsafe_offset=i]
        for i in range(nfp):
            hfp[i] = fp[unsafe_offset=i]
        for i in range(nft):
            hft[i] = ft[unsafe_offset=i]
        ctx.enqueue_copy(dst_buf=self.ip, src_buf=hip)
        ctx.enqueue_copy(dst_buf=self.fp, src_buf=hfp)
        ctx.enqueue_copy(dst_buf=self.ft, src_buf=hft)
        ctx.synchronize()
        self.verbose = getenv("CCOL_VERBOSE") == "1"
        self.mn3 = 0
        self.mnd = 0
        self.mn2 = 0
        self.mnhc = 1
        self.mnvc = 1
        self.mq = ctx.enqueue_create_buffer[DType.int32](1)
        self.mwh = ctx.enqueue_create_buffer[DType.float32](1)
        self.mwv = ctx.enqueue_create_buffer[DType.float32](1)
        self.mg = ctx.enqueue_create_buffer[DType.float32](1)
        self.md = ctx.enqueue_create_buffer[DType.float32](1)
        self.mv2 = ctx.enqueue_create_buffer[DType.float32](1)

    def hptr(self, which: Int) -> GP:
        return rebind[GP](self.hp.unsafe_offset(self.off[which]))


comptime CSP = Pointer[CCState, MutAnyOrigin]


@export
def ccol_create(hs: SP, cbh: CB5SP, ncol: Int64, nz: Int32, nsp: Int32, nmet: Int32, nsl: Int32,
                nip: Int32, ip: IP, nfp: Int32, fp: GP, nft: Int64, ft: GP) abi("C") -> Int64:
    try:
        ref s = hs[]
        ref cb = cbh[]
        var chcols = cb.ch // Int(nz)
        if chcols < 1:
            print("ccol_create: CB5 chunk smaller than a column")
            return 0
        var p = rebind[CSP](alloc[CCState](1))
        p.unsafe_write(CCState(s.ctx, Int(ncol), Int(nz), Int(nsp), Int(nmet), Int(nsl), chcols,
                               Int(nip), ip, Int(nfp), fp, Int(nft), ft))
        return Int64(Int(p))
    except e:
        print("ccol_create:", e)
        return 0


@export
def ccol_host_ptr(cs: CSP, which: Int32) abi("C") -> GP:
    """Pinned host arrays: 0 met (nmet, nz, ncol), 1 colf (lat, zenith cos, cell area; ncol), 2 cell volume
    (nz, ncol), 3 column valid (int32, ncol), 4 att (aer_att_surf, cld_att_surf, aer_att_0, cld_att_0; ncol),
    5 wet deposition increment (nsp, ncol), 6 garbage sums (float64: integrator nsp | pass 2 nsp),
    7 error counters (int32), 8 h_start (nz, ncol)."""
    ref c = cs[]
    return c.hptr(Int(which))


@export
def ccol_put(hs: SP, cs: CSP, what: Int32) abi("C") -> Int32:
    """Host -> device: 0 met+colf+vol+cv (each step), 1 att, 2 h_start, 3 SL map from pointer 8? (see ccol_put_sl)."""
    try:
        ref s = hs[]
        ref c = cs[]
        var x = s.ctx
        var nc = c.ncol * c.nz
        if what == 0:
            x.enqueue_copy(dst_buf=c.met, src_ptr=c.hptr(0))
            x.enqueue_copy(dst_buf=c.colf, src_ptr=c.hptr(1))
            x.enqueue_copy(dst_buf=c.vol, src_ptr=c.hptr(2))
            x.enqueue_copy(dst_buf=c.cv, src_ptr=rebind[IP](c.hptr(3)))
        elif what == 4:        # meteo columns built on the device (cmet_run)
            x.enqueue_copy(dst_buf=c.colf, src_ptr=c.hptr(1))
            x.enqueue_copy(dst_buf=c.vol, src_ptr=c.hptr(2))
            x.enqueue_copy(dst_buf=c.cv, src_ptr=rebind[IP](c.hptr(3)))
        elif what == 1:
            x.enqueue_copy(dst_buf=c.att, src_ptr=c.hptr(4))
        elif what == 2:
            x.enqueue_copy(dst_buf=c.hst, src_ptr=c.hptr(8))
        x.synchronize()
        _ = nc
        return 0
    except e:
        print("ccol_put:", e)
        return 1


@export
def cmet_setup(hs: SP, cs: CSP, n3: Int32, nd: Int32, n2: Int32, nhc: Int32, nvc: Int32, q: IP, wh: GP) abi("C") -> Int32:
    """Meteo columns on the device: n3 interpolated meteo 3D, nd dispersion 3D and n2 host quantities;
    q [n3 + nd + n2] their positions in the met record, wh [ncol][nhc] horizontal weights."""
    try:
        ref s = hs[]
        ref c = cs[]
        var x = s.ctx
        c.mn3 = Int(n3)
        c.mnd = Int(nd)
        c.mn2 = Int(n2)
        c.mnhc = Int(nhc)
        c.mnvc = Int(nvc)
        var nq = c.mn3 + c.mnd + c.mn2
        var nc = c.ncol * c.nz
        c.mq = x.enqueue_create_buffer[DType.int32](max(nq, 1))
        c.mwh = x.enqueue_create_buffer[DType.float32](c.ncol * c.mnhc)
        c.mwv = x.enqueue_create_buffer[DType.float32](nc * c.mnvc)
        c.mg = x.enqueue_create_buffer[DType.float32](max(c.mn3 * nc * c.mnvc * c.mnhc * 2, 1))
        c.md = x.enqueue_create_buffer[DType.float32](max(c.mnd * nc * 2, 1))
        c.mv2 = x.enqueue_create_buffer[DType.float32](max(c.mn2 * c.ncol, 1))
        if nq > 0:
            x.enqueue_copy(dst_buf=c.mq.create_sub_buffer[DType.int32](0, nq), src_ptr=q)
        x.enqueue_copy(dst_buf=c.mwh, src_ptr=wh)
        x.synchronize()
        print("GPU meteo columns: MB", Float64(c.mn3 * nc * c.mnvc * c.mnhc * 2 + c.mnd * nc * 2 +
              nc * c.mnvc + c.mn2 * c.ncol) * 4.0 / 1.0e6)
        return 0
    except e:
        print("cmet_setup:", e)
        return 1


@export
def cmet_put(hs: SP, cs: CSP, which: Int32, src: GP) abi("C") -> Int32:
    """Host -> device: 0 g (gathered meteo), 1 d (dispersion), 2 wv (vertical weights), 3 v2 (host values)."""
    try:
        ref s = hs[]
        ref c = cs[]
        var x = s.ctx
        var w = Int(which)
        if w == 0:
            if c.mn3 > 0:
                x.enqueue_copy(dst_buf=c.mg, src_ptr=src)
        elif w == 1:
            if c.mnd > 0:
                x.enqueue_copy(dst_buf=c.md, src_ptr=src)
        elif w == 2:
            x.enqueue_copy(dst_buf=c.mwv, src_ptr=src)
        else:
            if c.mn2 > 0:
                x.enqueue_copy(dst_buf=c.mv2, src_ptr=src)
        x.synchronize()
        return 0
    except e:
        print("cmet_put:", e)
        return 1


@export
def cmet_run(hs: SP, cs: CSP, wpm: Float32, wpd: Float32) abi("C") -> Int32:
    """The met record [ncol][nz][nmet] of this step on the device."""
    try:
        ref s = hs[]
        ref c = cs[]
        var x = s.ctx
        var nt = c.ncol * c.nz
        x.enqueue_function[cmet_kernel](
            Int64(c.ncol), Int32(c.nz), Int32(c.nmet), Int32(c.mn3), Int32(c.mnd), Int32(c.mn2), Int32(c.mnhc),
            Int32(c.mnvc), rebind[IP](c.mq.unsafe_ptr()), rebind[GP](c.mwh.unsafe_ptr()),
            rebind[GP](c.mwv.unsafe_ptr()), rebind[GP](c.mg.unsafe_ptr()), rebind[GP](c.md.unsafe_ptr()),
            rebind[GP](c.mv2.unsafe_ptr()), wpm, wpd, rebind[GP](c.met.unsafe_ptr()),
            grid_dim=(nt + 127) // 128, block_dim=128)
        x.synchronize()
        return 0
    except e:
        print("cmet_run:", e)
        return 1


@export
def cmet_get(hs: SP, cs: CSP, dst: GP) abi("C") -> Int32:
    """Check mode: the device met record to the host."""
    try:
        ref s = hs[]
        ref c = cs[]
        s.ctx.enqueue_copy(dst_ptr=dst, src_buf=c.met)
        s.ctx.synchronize()
        return 0
    except e:
        print("cmet_get:", e)
        return 1


@export
def ccol_sl(hs: SP, cs: CSP, buf: GP, up: Int32) abi("C") -> Int32:
    """The short-lived map (nsl, nz, ncol) between the host and the device (up != 0: to the device)."""
    try:
        ref s = hs[]
        ref c = cs[]
        if up != 0:
            s.ctx.enqueue_copy(dst_buf=c.sl, src_ptr=buf)
        else:
            s.ctx.enqueue_copy(dst_ptr=buf, src_buf=c.sl)
        s.ctx.synchronize()
        return 0
    except e:
        print("ccol_sl:", e)
        return 1


def _p1(s: State, c: CCState, cb: CB5State, col0: Int, ncc: Int, dt: Float32, ch4b: Float32, toa: Float32,
        season: Int32) raises:
    var m = rebind[GP](s.maps.unsafe_ptr()).unsafe_offset((4 * s.cur) * s.nmap)
    s.ctx.enqueue_function[pass1_kernel](
        Int32(ncc), Int32(col0), Int32(cb.ch), rebind[IP](c.ip.unsafe_ptr()), rebind[GP](c.fp.unsafe_ptr()),
        rebind[GP](c.ft.unsafe_ptr()), m, rebind[GP](c.sl.unsafe_ptr()), rebind[GP](c.met.unsafe_ptr()),
        rebind[GP](c.colf.unsafe_ptr()), rebind[GP](c.vol.unsafe_ptr()), rebind[GP](c.hst.unsafe_ptr()),
        rebind[GP](c.att.unsafe_ptr()), rebind[GP](cb.conc.unsafe_ptr()), rebind[GP](cb.fix.unsafe_ptr()),
        rebind[GP](cb.met.unsafe_ptr()), rebind[GP](cb.photo.unsafe_ptr()), rebind[GP](cb.hst.unsafe_ptr()),
        rebind[GP](cb.vol.unsafe_ptr()), rebind[IP](c.err.unsafe_ptr()), dt, ch4b, toa, season,
        grid_dim=(ncc + CBLOCK - 1) // CBLOCK, block_dim=CBLOCK)


def _solve(s: State, cb: CB5State, cell0: Int, ln: Int, dt: Float32) raises:
    var x = s.ctx
    var pi = rebind[IP](cb.perm.unsafe_ptr())
    var si = rebind[IP](cb.steps.unsafe_ptr()).unsafe_offset(cell0)
    var nb = (ln + 255) // 256
    x.enqueue_function[hist_kernel](Int32(ln), si, rebind[IP](cb.bcount.unsafe_ptr()), grid_dim=nb, block_dim=256)
    x.enqueue_function[scan_kernel](rebind[IP](cb.bcount.unsafe_ptr()), rebind[IP](cb.boffs.unsafe_ptr()),
                                    grid_dim=1, block_dim=32)
    x.enqueue_function[scatter_kernel](Int32(ln), si, rebind[IP](cb.boffs.unsafe_ptr()), pi, grid_dim=nb, block_dim=256)
    x.enqueue_function[cb5_kernel](
        Int32(ln), Int32(cb.ch), rebind[GP](cb.conc.unsafe_ptr()), rebind[GP](cb.fix.unsafe_ptr()),
        rebind[GP](cb.met.unsafe_ptr()), rebind[GP](cb.photo.unsafe_ptr()), rebind[GP](cb.hst.unsafe_ptr()),
        rebind[GP](cb.garb.unsafe_ptr()), rebind[IP](cb.stat.unsafe_ptr()), rebind[GP](cb.tol.unsafe_ptr()),
        cb.hmin, dt, cb.asoa, cb.bsoa, cb.ivoc, cb.ifmt, rebind[GP](cb.garb.unsafe_ptr()), Int32(0),
        rebind[GP](cb.vol.unsafe_ptr()), rebind[DP](cb.gsum.unsafe_ptr()), Int32(1), pi, si, Int32(1),
        grid_dim=(ln + cb.block - 1) // cb.block, block_dim=cb.block, shared_mem_bytes=cb.smem,
        func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(UInt32(cb.smem)))
    x.enqueue_function[gsum_kernel](Int32(ln), Int32(cb.ch), rebind[GP](cb.garb.unsafe_ptr()),
                                    rebind[DP](cb.gsum.unsafe_ptr()), Int32(1 if cell0 > 0 else 0),
                                    grid_dim=Int(cb5_nvar()), block_dim=CB5_RBLOCK)


def _p2(s: State, c: CCState, cb: CB5State, col0: Int, ncc: Int, dt: Float32) raises:
    var m = rebind[GP](s.maps.unsafe_ptr()).unsafe_offset((4 * s.cur) * s.nmap)
    s.ctx.enqueue_function[pass2_kernel](
        Int32(ncc), Int32(col0), Int32(cb.ch), rebind[IP](c.ip.unsafe_ptr()), rebind[GP](c.fp.unsafe_ptr()),
        rebind[GP](c.ft.unsafe_ptr()), m, rebind[GP](c.sl.unsafe_ptr()), rebind[GP](c.met.unsafe_ptr()),
        rebind[GP](c.vol.unsafe_ptr()), rebind[IP](c.cv.unsafe_ptr()), rebind[GP](c.hst.unsafe_ptr()),
        rebind[GP](cb.conc.unsafe_ptr()), rebind[GP](cb.hst.unsafe_ptr()), rebind[IP](cb.stat.unsafe_ptr()),
        rebind[GP](c.gcol.unsafe_ptr()), rebind[GP](c.wd.unsafe_ptr()), rebind[IP](c.err.unsafe_ptr()), dt,
        grid_dim=(ncc + CBLOCK - 1) // CBLOCK, block_dim=CBLOCK)
    s.ctx.enqueue_function[gsum_kernel](Int32(ncc), Int32(ncc), rebind[GP](c.gcol.unsafe_ptr()),
                                        rebind[DP](c.gsum.unsafe_ptr()), Int32(1 if col0 > 0 else 0),
                                        grid_dim=c.nsp, block_dim=CB5_RBLOCK)


def _get(s: State, c: CCState, cb: CB5State) raises:
    var x = s.ctx
    x.enqueue_copy(dst_ptr=c.hptr(4), src_buf=c.att)
    x.enqueue_copy(dst_ptr=c.hptr(5), src_buf=c.wd)
    var g = rebind[DP](c.hptr(6))
    x.enqueue_copy(dst_ptr=g, src_buf=cb.gsum)
    x.enqueue_copy(dst_ptr=g.unsafe_offset(c.nsp), src_buf=c.gsum)
    x.enqueue_copy(dst_ptr=rebind[IP](c.hptr(7)), src_buf=c.err)


@export
def ccol_run(hs: SP, cs: CSP, cbh: CB5SP, mode: Int32, dt: Float32, ch4b: Float32, toa: Float32,
             season: Int32) abi("C") -> Int32:
    """mode 0: the whole chain (pass 1, CB5, pass 2) per chunk of columns, then the results to the host.
    mode 1: pass 1 only (one chunk must hold all cells); mode 2: pass 2 only, on the CB5 buffers of the
    last cb5_run_pinned (check mode), then the results to the host."""
    try:
        ref s = hs[]
        ref c = cs[]
        ref cb = cbh[]
        var x = s.ctx
        var t0 = perf_counter_ns()
        var chc = cb.ch // c.nz
        if mode != 0 and chc < c.ncol:
            print("ccol_run: check modes need one CB5 chunk for all cells (CB5_CHUNK=0)")
            return 2
        if mode != 2:
            x.enqueue_function[zero_i32](rebind[IP](c.err.unsafe_ptr()), Int32(NERRC), grid_dim=1, block_dim=32)
        var col0 = 0
        var tp = SIMD[DType.float64, 4](0.0)    # verbose: pass 1, solver, pass 2 (with a sync after each)
        if c.verbose:
            x.synchronize()
        var tl = perf_counter_ns()
        while col0 < c.ncol:
            var ncc = min(chc, c.ncol - col0)
            if mode != 2:
                _p1(s, c, cb, col0, ncc, dt, ch4b, toa, season)
                if c.verbose:
                    x.synchronize()
                    tp[0] += Float64(perf_counter_ns() - tl) / 1.0e6
                    tl = perf_counter_ns()
            if mode == 0:
                _solve(s, cb, col0 * c.nz, ncc * c.nz, dt)
                if c.verbose:
                    x.synchronize()
                    tp[1] += Float64(perf_counter_ns() - tl) / 1.0e6
                    tl = perf_counter_ns()
            if mode != 1:
                _p2(s, c, cb, col0, ncc, dt)
                if c.verbose:
                    x.synchronize()
                    tp[2] += Float64(perf_counter_ns() - tl) / 1.0e6
                    tl = perf_counter_ns()
            col0 += ncc
        if mode != 1:
            _get(s, c, cb)
        else:
            x.enqueue_copy(dst_ptr=c.hptr(4), src_buf=c.att)
            x.enqueue_copy(dst_ptr=rebind[IP](c.hptr(7)), src_buf=c.err)
        x.synchronize()
        if c.verbose:
            print("ccol_run mode", mode, "ms", Float64(perf_counter_ns() - t0) / 1.0e6, "pass1", tp[0], "solve", tp[1],
                  "pass2", tp[2], "get", Float64(perf_counter_ns() - tl) / 1.0e6)
        return 0
    except e:
        print("ccol_run:", e)
        return 1


@export
def ccol_get_dev(hs: SP, cs: CSP, cbh: CB5SP, which: Int32, dst: GP) abi("C") -> Int32:
    """Debug copies of device arrays (check mode), host layouts [k][ncells]:
    0 conc NVAR, 1 fix NFIX, 2 met NMET, 3 photo NPHOTO, 4 hst, 5 vol (CB5 chunk buffers, one chunk),
    6 mass map (current set)."""
    try:
        ref s = hs[]
        ref c = cs[]
        ref cb = cbh[]
        var x = s.ctx
        var nc = c.ncol * c.nz
        var w = Int(which)
        if w == 6:
            x.enqueue_copy(dst_ptr=dst, src_buf=s.map(s.cur, 0))
        else:
            var nk = 1
            var buf = cb.hst
            if w == 0:
                nk = Int(cb5_nvar())
                buf = cb.conc
            elif w == 1:
                nk = 5
                buf = cb.fix
            elif w == 2:
                nk = 5
                buf = cb.met
            elif w == 3:
                nk = Int(cb5_nphoto())
                buf = cb.photo
            elif w == 5:
                buf = cb.vol
            for k in range(nk):
                x.enqueue_copy(dst_ptr=dst.unsafe_offset(k * nc), src_buf=buf.create_sub_buffer[DType.float32](k * cb.ch, nc))
        x.synchronize()
        return 0
    except e:
        print("ccol_get_dev:", e)
        return 1



@export
def ccol_ocd_setup(hs: SP, cs: CSP, nopt: Int32, npair: Int32, psp: IP, popt: IP, ncoef: Int32, ext: GP,
                   emode: IP) abi("C") -> Int32:
    """Optical column depth tables: pairs (transport species, optical species) 0-based in the CPU order,
    extinction ext(nopt, ncoef), emode per optical species (0 constant, 1 RH, 2 temperature)."""
    try:
        ref s = hs[]
        ref c = cs[]
        var x = s.ctx
        var np = max(Int(npair), 1)
        var no = Int(nopt)
        var nc = Int(ncoef)
        var hi = x.enqueue_create_host_buffer[DType.int32](2 * np + no)
        var hf = x.enqueue_create_host_buffer[DType.float32](no * nc)
        x.synchronize()
        for i in range(Int(npair)):
            hi[i] = psp[unsafe_offset=i]
            hi[np + i] = popt[unsafe_offset=i]
        for i in range(no):
            hi[2 * np + i] = emode[unsafe_offset=i]
        for i in range(no * nc):
            hf[i] = ext[unsafe_offset=i]
        c.opsp = x.enqueue_create_buffer[DType.int32](np)
        c.opopt = x.enqueue_create_buffer[DType.int32](np)
        c.omode = x.enqueue_create_buffer[DType.int32](no)
        c.oext = x.enqueue_create_buffer[DType.float32](no * nc)
        c.oout = x.enqueue_create_buffer[DType.float32](no * c.ncol)
        x.enqueue_copy(dst_buf=c.opsp, src_buf=hi.create_sub_buffer[DType.int32](0, np))
        x.enqueue_copy(dst_buf=c.opopt, src_buf=hi.create_sub_buffer[DType.int32](np, np))
        x.enqueue_copy(dst_buf=c.omode, src_buf=hi.create_sub_buffer[DType.int32](2 * np, no))
        x.enqueue_copy(dst_buf=c.oext, src_buf=hf)
        x.synchronize()
        c.onopt = no
        c.onpair = Int(npair)
        return 0
    except e:
        print("ccol_ocd_setup:", e)
        return 1


@export
def ccol_ocd(hs: SP, cs: CSP, dst: GP) abi("C") -> Int32:
    """Optical column depth of the device mass map (current set) with the meteo of the last ccol_put:
    dst(nopt, ncol)."""
    try:
        ref s = hs[]
        ref c = cs[]
        var m = rebind[GP](s.maps.unsafe_ptr()).unsafe_offset((4 * s.cur) * s.nmap)
        s.ctx.enqueue_function[ocd_kernel](
            Int32(c.ncol), rebind[IP](c.ip.unsafe_ptr()), m, rebind[GP](c.met.unsafe_ptr()), Int32(c.onpair),
            rebind[IP](c.opsp.unsafe_ptr()), rebind[IP](c.opopt.unsafe_ptr()), Int32(c.onopt),
            rebind[GP](c.oext.unsafe_ptr()), rebind[IP](c.omode.unsafe_ptr()), rebind[GP](c.oout.unsafe_ptr()),
            grid_dim=(c.ncol + CBLOCK - 1) // CBLOCK, block_dim=CBLOCK)
        s.ctx.enqueue_copy(dst_ptr=dst, src_buf=c.oout)
        s.ctx.synchronize()
        return 0
    except e:
        print("ccol_ocd:", e)
        return 1


def zero_i32(p: IP, n: Int32):
    var i = Int(global_idx.x)
    if i < Int(n):
        p[unsafe_offset=i] = 0


@export
def ccol_map(hs: SP, buf: GP, up: Int32) abi("C") -> Int32:
    """The mass map (current set) between the host and the device (up != 0: to the device)."""
    try:
        ref s = hs[]
        if up != 0:
            s.ctx.enqueue_copy(dst_buf=s.map(s.cur, 0), src_ptr=buf)
        else:
            s.ctx.enqueue_copy(dst_ptr=buf, src_buf=s.map(s.cur, 0))
        s.ctx.synchronize()
        return 0
    except e:
        print("ccol_map:", e)
        return 1
