# GPU glibc exp/log (double) vs host libm (__exp_fma / __log_fma via ifunc).
from std.ffi import external_call
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from adv.fmath import exp_glibc, log_glibc, XP
from adv.glibc_tables import EXP_TAB, LOG_TAB

comptime DP = Pointer[Float64, MutAnyOrigin]


def kern(n: Int64, x: DP, o: DP, which: Int32, tab: XP):
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var v = x[unsafe_offset=i]
    o[unsafe_offset=i] = exp_glibc(v, tab) if which == 0 else log_glibc(v, tab)


def main() raises:
    var ctx = DeviceContext()
    var n = 1 << 24
    var hx = ctx.enqueue_create_host_buffer[DType.float64](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float64](n)
    var dx = ctx.enqueue_create_buffer[DType.float64](n)
    var do = ctx.enqueue_create_buffer[DType.float64](n)
    var ht = ctx.enqueue_create_host_buffer[DType.uint64](512)
    var dt = ctx.enqueue_create_buffer[DType.uint64](512)
    ctx.synchronize()
    for i in range(256):
        ht[i] = EXP_TAB[i]
        ht[256 + i] = LOG_TAB[i]
    ctx.enqueue_copy(dst_buf=dt, src_buf=ht)
    var seed: UInt64 = 88172645463325252
    for w in range(4):
        # 0: exp on [-1, 1] (bits), 1: exp on [-750, 720], 2: log on (0, 4) near-1 heavy, 3: log on wide range
        for i in range(n):
            seed ^= seed << 13
            seed ^= seed >> 7
            seed ^= seed << 17
            var u = Float64(seed >> 11) / 9007199254740992.0
            var v: Float64
            if w == 0:
                v = (u * 2.0 - 1.0) * (0.05 + Float64(i % 7))
            elif w == 1:
                v = u * 1470.0 - 750.0
            elif w == 2:
                v = 0.8 + u * 0.45 if (i & 1) == 0 else u * 4.0
            else:
                v = bitcast[DType.float64](UInt64(0x0000000000000001) + (seed >> 1) % 0x7FEFFFFFFFFFFFFF)
            hx[i] = v
        ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
        ctx.enqueue_function[kern](Int64(n), rebind[DP](dx.unsafe_ptr()), rebind[DP](do.unsafe_ptr()),
                                   Int32(0 if w < 2 else 1), rebind[XP](dt.unsafe_ptr()),
                                   grid_dim=(n + 255) // 256, block_dim=256)
        ctx.enqueue_copy(dst_buf=ho, src_buf=do)
        ctx.synchronize()
        var bad = 0
        for i in range(n):
            var v = hx[i]
            var rv = external_call["exp", Float64](v) if w < 2 else external_call["log", Float64](v)
            var g = ho[i]
            if bitcast[DType.uint64](rv) != bitcast[DType.uint64](g) and not (rv != rv and g != g):
                if bad < 5:
                    print("  mismatch x", v, "host", rv, "gpu", g)
                bad += 1
        print("set", w, "mismatches", bad, "of", n)
