# SILAM CB5_SOA gas-phase chemistry on GPU: KPP Rosenbrock (Rodas3) integrator, one thread per cell.
# Follows cbm5_SOA_Integrator.f90 (SILAM's KPP integrator with garbage sweeping) step by step.
# C ABI for Fortran (iso_c_binding) and Python (ctypes).
from std.memory import stack_allocation, alloc
from std.math import sqrt
from std.atomic import Atomic
from std.time import perf_counter_ns
from std.os import getenv
from max.gpu import global_idx, block_idx, thread_idx, barrier
from max.gpu.memory import AddressSpace
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer, FuncAttribute
from kpp_cbm5_soa import *

comptime IP = Pointer[Int32, MutAnyOrigin]
comptime DP = Pointer[Float64, MutAnyOrigin]

# Rodas3 (ros_S = 4); index (istage-1)*(istage-2)/2 + j as in KPP
comptime ROS_GAMMA1: Float32 = 0.5
comptime ROS_ELO: Float32 = 3.0
comptime ROUNDOFF: Float32 = 5.96046448e-08
comptime DELTAMIN: Float32 = 1.0e-5
comptime FACMIN: Float32 = 0.2
comptime FACMAX: Float32 = 6.0
comptime FACREJ: Float32 = 0.1
comptime FACSAFE: Float32 = 0.9
comptime MAX_NO_STEPS = 200000
comptime BIG_REAL: Float32 = 1.0e30
comptime NMET = 5          # temp, cair, press, ch2o, soa_b
comptime BLOCK = 128
comptime HOST_PER_CELL = NVAR + NFIX + NMET + NPHOTO + 3


@always_inline
def lp[n: Int]() -> LP:
    return rebind[LP](stack_allocation[n, Float32]())


def cb5_kernel(n: Int32, stride: Int32, conc: GP, fixg: GP, met: GP, photo: GP, hst: GP, garb: GP,
               stat: IP, tol: GP, hmin: Float32, tend: Float32, asoa: Float32, bsoa: Float32, ivoc: Float32,
               ifmt: Float32, rct_io: GP, rct_mode: Int32, vol: GP, gsum: DP, gmode: Int32,
               perm: IP, steps: IP, use_perm: Int32):
    """Arrays are [k][stride], cells 0..n-1.
    rct_mode: 0 compute rates; 1 read rates from rct_io; 2 compute and write to rct_io.
    gmode: 0 write the per-cell garbage to garb; 1 accumulate sum(garbage * vol) per species into gsum."""
    var tid = Int(global_idx.x)
    if tid >= Int(n):
        return
    var cell = tid
    if use_perm != 0:      # cells ordered by their step count in the previous call (warp divergence)
        cell = Int(perm[unsafe_offset=tid])
    var nn = Int(stride)
    var y = lp[NVAR]()
    var ynew = lp[NVAR]()
    var fcn0 = lp[NVAR]()
    var fcn = lp[NVAR]()
    var k = lp[4 * NVAR]()
    var jvs = lp[LU_NONZERO]()
    var rct = lp[NREACT]()
    var f = lp[NFIX]()
    var g = lp[NVAR]()
    for i in range(NVAR):
        y[unsafe_offset=i] = conc[unsafe_offset=i * nn + cell]
        g[unsafe_offset=i] = 0.0
    for i in range(NFIX):
        f[unsafe_offset=i] = fixg[unsafe_offset=i * nn + cell]
    if rct_mode == 1:
        for i in range(NREACT):
            rct[unsafe_offset=i] = rct_io[unsafe_offset=i * nn + cell]
    else:
        update_rconst(rct, photo, cell, nn, met[unsafe_offset=cell], met[unsafe_offset=nn + cell],
                      met[unsafe_offset=2 * nn + cell], met[unsafe_offset=3 * nn + cell],
                      met[unsafe_offset=4 * nn + cell], asoa, bsoa, ivoc, ifmt)
        if rct_mode == 2:
            for i in range(NREACT):
                rct_io[unsafe_offset=i * nn + cell] = rct[unsafe_offset=i]

    # --- Rosenbrock(): defaults for ICNTRL = (1 autonomous, 0, 0 -> Rodas3, 0 ...)
    var hmax = abs(tend)
    var h_in = hst[unsafe_offset=cell]
    var hstart: Float32
    if h_in > 0.0:
        hstart = min(abs(h_in), abs(tend))
    else:
        hstart = max(hmin, DELTAMIN)

    # --- ros_Integrator
    var t: Float32 = 0.0
    var h = min(max(abs(hmin), abs(hstart)), abs(hmax))
    if abs(h) <= Float32(10.0) * ROUNDOFF:
        h = DELTAMIN
    var reject_last = False
    var reject_more = False
    var nstp: Int32 = 0
    var ierr: Int32 = 1
    var hnew_out: Float32 = 0.0
    while (t - tend) <= -ROUNDOFF:
        if Int(nstp) > MAX_NO_STEPS:
            ierr = -6
            break
        if (t + Float32(0.1) * h) == t or h <= ROUNDOFF:
            ierr = -7
            break
        h = min(h, abs(tend - t))
        fun(y, f, rct, fcn0)
        var failed = False
        while True:   # UntilAccepted
            # ros_PrepareMatrix: Jac0 is not stored; it is recomputed from the same y (same values)
            var nconsec = 0
            var singular = True
            while singular:
                # (jac_ghimj, the fused form, measured 40% slower: register pressure)
                jac_sp(y, f, rct, jvs)
                var ghinv = Float32(1.0) / (h * ROS_GAMMA1)
                prepare_matrix(jvs, ghinv)
                if kpp_decomp(jvs) == 0:
                    singular = False
                else:
                    nconsec += 1
                    if nconsec <= 5:
                        h = h * Float32(0.5)
                    else:
                        break
            if singular:
                ierr = -8
                failed = True
                break
            # Stage 1: K1 = Fcn0
            for i in range(NVAR):
                k[unsafe_offset=i] = fcn0[unsafe_offset=i]
            kpp_solve(jvs, k)
            # Stage 2 (NewF false): K2 = Fcn0 + C(1)/H*K1
            var hc = Float32(4.0) / h
            for i in range(NVAR):
                k[unsafe_offset=NVAR + i] = fcn0[unsafe_offset=i] + hc * k[unsafe_offset=i]
            kpp_solve(jvs, k.unsafe_offset(NVAR))
            # Stage 3: Ynew = Y + A(2)*K1 (+ A(3)=0 * K2); K3 = Fcn + C(2)/H*K1 + C(3)/H*K2
            for i in range(NVAR):
                ynew[unsafe_offset=i] = y[unsafe_offset=i] + Float32(2.0) * k[unsafe_offset=i]
            fun(ynew, f, rct, fcn)
            var hc1 = Float32(1.0) / h
            var hc2 = Float32(-1.0) / h
            for i in range(NVAR):
                var s = fcn[unsafe_offset=i] + hc1 * k[unsafe_offset=i]
                k[unsafe_offset=2 * NVAR + i] = s + hc2 * k[unsafe_offset=NVAR + i]
            kpp_solve(jvs, k.unsafe_offset(2 * NVAR))
            # Stage 4: Ynew = Y + 2*K1 (+0*K2) + 1*K3; K4 = Fcn + C(4)/H*K1 + C(5)/H*K2 + C(6)/H*K3
            for i in range(NVAR):
                var s = y[unsafe_offset=i] + Float32(2.0) * k[unsafe_offset=i]
                ynew[unsafe_offset=i] = s + Float32(1.0) * k[unsafe_offset=2 * NVAR + i]
            fun(ynew, f, rct, fcn)
            var hc4 = Float32(1.0) / h
            var hc5 = Float32(-1.0) / h
            var hc6 = Float32(-(8.0 / 3.0)) / h
            for i in range(NVAR):
                var s = fcn[unsafe_offset=i] + hc4 * k[unsafe_offset=i]
                s = s + hc5 * k[unsafe_offset=NVAR + i]
                k[unsafe_offset=3 * NVAR + i] = s + hc6 * k[unsafe_offset=2 * NVAR + i]
            kpp_solve(jvs, k.unsafe_offset(3 * NVAR))
            # Ynew = Y + M1 K1 + M3 K3 + M4 K4 (M = 2, 0, 1, 1);  Yerr = E4 K4 (E = 0, 0, 0, 1)
            var err: Float32 = 0.0
            var big = False
            var all_non_neg = True
            for i in range(NVAR):
                var s = y[unsafe_offset=i] + Float32(2.0) * k[unsafe_offset=i]
                s = s + Float32(1.0) * k[unsafe_offset=2 * NVAR + i]
                s = s + Float32(1.0) * k[unsafe_offset=3 * NVAR + i]
                ynew[unsafe_offset=i] = s
                var yerr = Float32(1.0) * k[unsafe_offset=3 * NVAR + i]
                if abs(s) > BIG_REAL or abs(yerr) > BIG_REAL:
                    big = True
                var scale = tol[unsafe_offset=i] + tol[unsafe_offset=NVAR + i] * abs(s)
                var q = yerr / scale
                err = err + q * q
                if not (s > -tol[unsafe_offset=i]):
                    all_non_neg = False
            err = sqrt(err / Float32(NVAR))
            err = max(err, Float32(1.0e-10))
            if big:
                err = BIG_REAL
            var fac: Float32
            if all_non_neg:
                fac = min(FACMAX, max(FACMIN, FACSAFE / err ** (Float32(1.0) / ROS_ELO)))
            else:
                fac = FACMIN
            var hnew = h * fac
            nstp += 1
            if (err <= 1.0 and all_non_neg) or h <= hmin:   # accept
                for i in range(NVAR):
                    var v = ynew[unsafe_offset=i]
                    if v < 0.0 and v > -tol[unsafe_offset=i]:
                        g[unsafe_offset=i] = g[unsafe_offset=i] + v
                        v = 0.0
                    y[unsafe_offset=i] = v
                t = t + h
                hnew = max(hmin, min(hnew, hmax))
                if reject_last:
                    hnew = min(hnew, h)
                hnew_out = hnew
                reject_last = False
                reject_more = False
                h = hnew
                break
            else:                                            # reject
                if reject_more:
                    hnew = h * FACREJ
                reject_more = reject_last
                reject_last = True
                h = hnew
        if failed:
            break

    for i in range(NVAR):
        conc[unsafe_offset=i * nn + cell] = y[unsafe_offset=i]
    if gmode == 0:
        for i in range(NVAR):
            garb[unsafe_offset=i * nn + cell] = g[unsafe_offset=i]
        stat[unsafe_offset=nn + cell] = nstp
    else:   # garbage * cell volume, summed per species by gsum_kernel
        var v = vol[unsafe_offset=cell]
        for i in range(NVAR):
            garb[unsafe_offset=i * nn + cell] = g[unsafe_offset=i] * v
    hst[unsafe_offset=cell] = hnew_out
    stat[unsafe_offset=cell] = ierr
    if use_perm != 0:
        steps[unsafe_offset=cell] = nstp


comptime RBLOCK = 512
comptime NBUCKET = 32


def hist_kernel(n: Int32, steps: IP, counts: IP):
    var cell = Int(global_idx.x)
    if cell < Int(n):
        var b = min(Int(steps[unsafe_offset=cell]), NBUCKET - 1)
        _ = Atomic.fetch_add(counts.unsafe_offset(b), Int32(1))


def scan_kernel(counts: IP, offs: IP):
    """Bucket offsets, most steps first."""
    if Int(global_idx.x) == 0:
        var acc: Int32 = 0
        for b in range(NBUCKET - 1, -1, -1):
            offs[unsafe_offset=b] = acc
            acc += counts[unsafe_offset=b]
            counts[unsafe_offset=b] = 0


def scatter_kernel(n: Int32, steps: IP, offs: IP, perm: IP):
    var cell = Int(global_idx.x)
    if cell < Int(n):
        var b = min(Int(steps[unsafe_offset=cell]), NBUCKET - 1)
        var pos = Atomic.fetch_add(offs.unsafe_offset(b), Int32(1))
        perm[unsafe_offset=Int(pos)] = Int32(cell)


def gsum_kernel(n: Int32, stride: Int32, garb: GP, gsum: DP):
    """gsum[i] = sum over cells of garb[i][cell]; one block per species, fixed order (deterministic)."""
    var sh = stack_allocation[RBLOCK, Float64, address_space=AddressSpace.SHARED]()
    var i = Int(block_idx.x)
    var t = Int(thread_idx.x)
    var acc: Float64 = 0.0
    var c = t
    while c < Int(n):
        acc += Float64(garb[unsafe_offset=i * Int(stride) + c])
        c += RBLOCK
    sh[t] = acc
    barrier()
    var w = RBLOCK // 2
    while w > 0:
        if t < w:
            sh[t] = sh[t] + sh[t + w]
        barrier()
        w //= 2
    if t == 0:
        gsum[unsafe_offset=i] = sh[0]


# ------------------------------------------------------------------------------------ host side
struct State(Movable):
    var ctx: DeviceContext
    var nmax: Int
    var conc: DeviceBuffer[DType.float32]
    var fix: DeviceBuffer[DType.float32]
    var met: DeviceBuffer[DType.float32]
    var photo: DeviceBuffer[DType.float32]
    var hst: DeviceBuffer[DType.float32]
    var garb: DeviceBuffer[DType.float32]
    var stat: DeviceBuffer[DType.int32]
    var tol: DeviceBuffer[DType.float32]
    var vol: DeviceBuffer[DType.float32]
    var gsum: DeviceBuffer[DType.float64]
    var perm: DeviceBuffer[DType.int32]
    var steps: DeviceBuffer[DType.int32]
    var bcount: DeviceBuffer[DType.int32]
    var boffs: DeviceBuffer[DType.int32]
    # One pinned host allocation (each cudaHostAlloc costs ~0.7 s under WSL), carved into
    # [conc NVAR | fix NFIX | met NMET | photo NPHOTO | hst | vol | stat] x nmax, then gsum (float64 NVAR)
    var h_all: HostBuffer[DType.float32]
    var hmin: Float32
    var verbose: Bool
    var block: Int
    var smem: Int
    var asoa: Float32
    var bsoa: Float32
    var ivoc: Float32
    var ifmt: Float32

    def __init__(out self, nmax: Int) raises:
        self.ctx = DeviceContext()
        self.nmax = nmax
        self.conc = self.ctx.enqueue_create_buffer[DType.float32](NVAR * nmax)
        self.fix = self.ctx.enqueue_create_buffer[DType.float32](NFIX * nmax)
        self.met = self.ctx.enqueue_create_buffer[DType.float32](NMET * nmax)
        self.photo = self.ctx.enqueue_create_buffer[DType.float32](NPHOTO * nmax)
        self.hst = self.ctx.enqueue_create_buffer[DType.float32](nmax)
        self.garb = self.ctx.enqueue_create_buffer[DType.float32](NVAR * nmax)
        self.stat = self.ctx.enqueue_create_buffer[DType.int32](2 * nmax)
        self.tol = self.ctx.enqueue_create_buffer[DType.float32](2 * NVAR)
        self.vol = self.ctx.enqueue_create_buffer[DType.float32](nmax)
        self.gsum = self.ctx.enqueue_create_buffer[DType.float64](NVAR)
        self.perm = self.ctx.enqueue_create_buffer[DType.int32](nmax)
        self.steps = self.ctx.enqueue_create_buffer[DType.int32](nmax)
        self.bcount = self.ctx.enqueue_create_buffer[DType.int32](NBUCKET)
        self.boffs = self.ctx.enqueue_create_buffer[DType.int32](NBUCKET)
        self.steps.enqueue_fill(0)
        self.bcount.enqueue_fill(0)
        self.h_all = self.ctx.enqueue_create_host_buffer[DType.float32](HOST_PER_CELL * nmax + 2 * NVAR + 1)
        self.ctx.synchronize()
        self.verbose = getenv("CB5_VERBOSE") == "1"
        var b = getenv("CB5_BLOCK")
        self.block = Int(b) if b != "" else BLOCK
        var sm = getenv("CB5_SMEM")
        self.smem = Int(sm) if sm != "" else 0
        self.hmin = 0.0
        self.asoa = 0.0
        self.bsoa = 0.0
        self.ivoc = 0.0
        self.ifmt = 0.0


comptime SP = Pointer[State, MutAnyOrigin]


@export
def cb5_nvar() abi("C") -> Int32:
    return NVAR


@export
def cb5_nphoto() abi("C") -> Int32:
    return NPHOTO


@export
def cb5_create(nmax: Int64) abi("C") -> SP:
    try:
        var p = rebind[SP](alloc[State](1))
        p.unsafe_write(State(Int(nmax)))
        return p
    except e:
        print("cb5_create:", e)
        return rebind[SP](alloc[State](0))


@export
def cb5_set_params(hs: SP, atol: GP, rtol: GP, hmin: Float32, asoa: Float32, bsoa: Float32,
                   ivoc: Float32, ifmt: Float32) abi("C") -> Int32:
    try:
        ref s = hs[]
        var tmp = s.ctx.enqueue_create_host_buffer[DType.float32](2 * NVAR)
        s.ctx.synchronize()
        for i in range(NVAR):
            tmp[i] = atol[unsafe_offset=i]
            tmp[NVAR + i] = rtol[unsafe_offset=i]
        s.ctx.enqueue_copy(dst_buf=s.tol, src_buf=tmp)
        s.ctx.synchronize()
        s.hmin = hmin
        s.asoa = asoa
        s.bsoa = bsoa
        s.ivoc = ivoc
        s.ifmt = ifmt
        return 0
    except e:
        print("cb5_set_params:", e)
        return 1


@export
def cb5_run(hs: SP, n: Int64, dt: Float32, conc: GP, fix: GP, met: GP, photo: GP, hst: GP, garb: GP,
            stat: IP) abi("C") -> Int32:
    """Integrate n cells over dt seconds. Arrays are [species][n] (cell index fastest)."""
    return cb5_run_dbg(hs, n, dt, conc, fix, met, photo, hst, garb, stat, conc, 0)


@export
def cb5_run_dbg(hs: SP, n: Int64, dt: Float32, conc: GP, fix: GP, met: GP, photo: GP, hst: GP, garb: GP,
                stat: IP, rct: GP, rct_mode: Int32) abi("C") -> Int32:
    try:
        ref s = hs[]
        var nn = Int(n)
        if nn > s.nmax:
            print("cb5_run: n > nmax", nn, s.nmax)
            return 2
        if nn == 0:
            return 0
        var c = s.ctx
        c.enqueue_copy(dst_buf=s.conc.create_sub_buffer[DType.float32](0, NVAR * nn), src_ptr=conc)
        c.enqueue_copy(dst_buf=s.fix.create_sub_buffer[DType.float32](0, NFIX * nn), src_ptr=fix)
        c.enqueue_copy(dst_buf=s.met.create_sub_buffer[DType.float32](0, NMET * nn), src_ptr=met)
        c.enqueue_copy(dst_buf=s.photo.create_sub_buffer[DType.float32](0, NPHOTO * nn), src_ptr=photo)
        c.enqueue_copy(dst_buf=s.hst.create_sub_buffer[DType.float32](0, nn), src_ptr=hst)
        var rbuf = c.enqueue_create_buffer[DType.float32](NREACT * nn if rct_mode != 0 else 1)
        if rct_mode == 1:
            c.enqueue_copy(dst_buf=rbuf, src_ptr=rct)
        c.enqueue_function[cb5_kernel](
            Int32(nn), Int32(nn), rebind[GP](s.conc.unsafe_ptr()), rebind[GP](s.fix.unsafe_ptr()),
            rebind[GP](s.met.unsafe_ptr()), rebind[GP](s.photo.unsafe_ptr()), rebind[GP](s.hst.unsafe_ptr()),
            rebind[GP](s.garb.unsafe_ptr()), rebind[IP](s.stat.unsafe_ptr()), rebind[GP](s.tol.unsafe_ptr()),
            s.hmin, dt, s.asoa, s.bsoa, s.ivoc, s.ifmt, rebind[GP](rbuf.unsafe_ptr()), rct_mode,
            rebind[GP](s.vol.unsafe_ptr()), rebind[DP](s.gsum.unsafe_ptr()), Int32(0),
            rebind[IP](s.perm.unsafe_ptr()), rebind[IP](s.steps.unsafe_ptr()), Int32(0),
            grid_dim=(nn + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        c.enqueue_copy(dst_ptr=conc, src_buf=s.conc.create_sub_buffer[DType.float32](0, NVAR * nn))
        c.enqueue_copy(dst_ptr=garb, src_buf=s.garb.create_sub_buffer[DType.float32](0, NVAR * nn))
        c.enqueue_copy(dst_ptr=hst, src_buf=s.hst.create_sub_buffer[DType.float32](0, nn))
        c.enqueue_copy(dst_ptr=stat, src_buf=s.stat.create_sub_buffer[DType.int32](0, 2 * nn))
        if rct_mode == 2:
            c.enqueue_copy(dst_ptr=rct, src_buf=rbuf)
        c.synchronize()
        return 0
    except e:
        print("cb5_run:", e)
        return 1


@export
def cb5_bench(hs: SP, n: Int64, dt: Float32, reps: Int32) abi("C") -> Float64:
    """Kernel-only timing (ms per call) on the data left on the device by the last cb5_run.
    Concentrations are integrated again each repetition (state advances)."""
    from std.time import perf_counter_ns
    try:
        ref s = hs[]
        var nn = Int(n)
        var c = s.ctx
        c.synchronize()
        var t0 = perf_counter_ns()
        for _ in range(Int(reps)):
            c.enqueue_function[cb5_kernel](
                Int32(nn), Int32(nn), rebind[GP](s.conc.unsafe_ptr()), rebind[GP](s.fix.unsafe_ptr()),
                rebind[GP](s.met.unsafe_ptr()), rebind[GP](s.photo.unsafe_ptr()), rebind[GP](s.hst.unsafe_ptr()),
                rebind[GP](s.garb.unsafe_ptr()), rebind[IP](s.stat.unsafe_ptr()), rebind[GP](s.tol.unsafe_ptr()),
                s.hmin, dt, s.asoa, s.bsoa, s.ivoc, s.ifmt, rebind[GP](s.garb.unsafe_ptr()), Int32(0),
                rebind[GP](s.vol.unsafe_ptr()), rebind[DP](s.gsum.unsafe_ptr()), Int32(0),
                rebind[IP](s.perm.unsafe_ptr()), rebind[IP](s.steps.unsafe_ptr()), Int32(0),
                grid_dim=(nn + BLOCK - 1) // BLOCK, block_dim=BLOCK)
        c.synchronize()
        return Float64(perf_counter_ns() - t0) / 1.0e6 / Float64(Int(reps))
    except e:
        print("cb5_bench:", e)
        return -1.0


# ------------------------------------------------------------------ pinned-buffer API (SILAM coupling)
@always_inline
def host_off(which: Int, nmax: Int) -> Int:
    """Offset (in floats) of pinned array `which` (see cb5_host_ptr)."""
    var sizes: List[Int] = [NVAR, NFIX, NMET, NPHOTO, 1, 1, 1]
    var off = 0
    for i in range(min(which, 7)):
        off += sizes[i] * nmax
    if which >= 7:
        off = (off + 1) // 2 * 2   # float64 alignment of the garbage sums
    return off


@export
def cb5_host_ptr(hs: SP, which: Int32) abi("C") -> GP:
    """Pinned host arrays, all [k][nmax] (Fortran: a(nmax, k)).
    0 conc[NVAR] (in/out, molec/cm3), 1 fix[NFIX], 2 met[NMET] (temp, cair, press, ch2o, soa_b),
    3 photo[NPHOTO], 4 hstart[1] (in/out), 5 cell volume[1], 6 status[1] (int32 ierr), 7 garbage sum[NVAR] (float64)."""
    ref s = hs[]
    return rebind[GP](s.h_all.unsafe_ptr()).unsafe_offset(host_off(Int(which), s.nmax))


@export
def cb5_run_pinned(hs: SP, n: Int64, dt: Float32) abi("C") -> Int32:
    """Integrate cells 0..n-1 of the pinned arrays over dt seconds. The garbage of the integrator,
    times the cell volume, is summed per species into the garbage-sum array (float64)."""
    try:
        ref s = hs[]
        var nn = Int(n)
        if nn > s.nmax:
            print("cb5_run_pinned: n > nmax", nn, s.nmax)
            return 2
        if nn == 0:
            return 0
        var c = s.ctx
        var m = s.nmax
        var hp = rebind[GP](s.h_all.unsafe_ptr())
        var t0 = perf_counter_ns()
        c.enqueue_copy(dst_buf=s.conc, src_ptr=hp.unsafe_offset(host_off(0, m)))
        c.enqueue_copy(dst_buf=s.fix, src_ptr=hp.unsafe_offset(host_off(1, m)))
        c.enqueue_copy(dst_buf=s.met, src_ptr=hp.unsafe_offset(host_off(2, m)))
        c.enqueue_copy(dst_buf=s.photo, src_ptr=hp.unsafe_offset(host_off(3, m)))
        c.enqueue_copy(dst_buf=s.hst, src_ptr=hp.unsafe_offset(host_off(4, m)))
        c.enqueue_copy(dst_buf=s.vol, src_ptr=hp.unsafe_offset(host_off(5, m)))
        if s.verbose:
            c.synchronize()
        var t1 = perf_counter_ns()
        var pi = rebind[IP](s.perm.unsafe_ptr())
        var si = rebind[IP](s.steps.unsafe_ptr())
        var nb = (nn + 255) // 256
        c.enqueue_function[hist_kernel](Int32(nn), si, rebind[IP](s.bcount.unsafe_ptr()), grid_dim=nb, block_dim=256)
        c.enqueue_function[scan_kernel](rebind[IP](s.bcount.unsafe_ptr()), rebind[IP](s.boffs.unsafe_ptr()),
                                        grid_dim=1, block_dim=32)
        c.enqueue_function[scatter_kernel](Int32(nn), si, rebind[IP](s.boffs.unsafe_ptr()), pi,
                                           grid_dim=nb, block_dim=256)
        c.enqueue_function[cb5_kernel](
            Int32(nn), Int32(m), rebind[GP](s.conc.unsafe_ptr()), rebind[GP](s.fix.unsafe_ptr()),
            rebind[GP](s.met.unsafe_ptr()), rebind[GP](s.photo.unsafe_ptr()), rebind[GP](s.hst.unsafe_ptr()),
            rebind[GP](s.garb.unsafe_ptr()), rebind[IP](s.stat.unsafe_ptr()), rebind[GP](s.tol.unsafe_ptr()),
            s.hmin, dt, s.asoa, s.bsoa, s.ivoc, s.ifmt, rebind[GP](s.garb.unsafe_ptr()), Int32(0),
            rebind[GP](s.vol.unsafe_ptr()), rebind[DP](s.gsum.unsafe_ptr()), Int32(1), pi, si, Int32(1),
            grid_dim=(nn + s.block - 1) // s.block, block_dim=s.block, shared_mem_bytes=s.smem,
            func_attribute=FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(UInt32(s.smem)))
        c.enqueue_function[gsum_kernel](Int32(nn), Int32(m), rebind[GP](s.garb.unsafe_ptr()),
                                        rebind[DP](s.gsum.unsafe_ptr()), grid_dim=NVAR, block_dim=RBLOCK)
        if s.verbose:
            c.synchronize()
        var t2 = perf_counter_ns()
        c.enqueue_copy(dst_ptr=hp.unsafe_offset(host_off(0, m)), src_buf=s.conc)
        c.enqueue_copy(dst_ptr=hp.unsafe_offset(host_off(4, m)), src_buf=s.hst)
        c.enqueue_copy(dst_ptr=rebind[IP](hp.unsafe_offset(host_off(6, m))),
                       src_buf=s.stat.create_sub_buffer[DType.int32](0, m))
        c.enqueue_copy(dst_ptr=rebind[DP](hp.unsafe_offset(host_off(7, m))), src_buf=s.gsum)
        c.synchronize()
        var t3 = perf_counter_ns()
        if s.verbose:
            print("cb5_run_pinned cells", nn, "H2D ms", Float64(t1 - t0) / 1e6, "kernel ms", Float64(t2 - t1) / 1e6,
                  "D2H ms", Float64(t3 - t2) / 1e6)
        return 0
    except e:
        print("cb5_run_pinned:", e)
        return 1


@export
def cb5_kernel_info(hs: SP) abi("C") -> Int32:
    from max.gpu.host import Attribute
    try:
        ref s = hs[]
        var kf = s.ctx.compile_function[cb5_kernel]()
        print("cb5_kernel regs", kf.get_attribute(Attribute.NUM_REGS), "local bytes",
              kf.get_attribute(Attribute.LOCAL_SIZE_BYTES))
        return 0
    except e:
        print(e)
        return 1
