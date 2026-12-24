# GPU glibc ports vs host libm: cbrtf, atanf, expf, logf, powf over sampled float ranges.
from std.ffi import external_call
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from adv.fmath import cbrtf_glibc, atanf_glibc, expf_glibc, logf_glibc, powf_glibc, _f, _u

comptime GP = Pointer[Float32, MutAnyOrigin]


def kern(n: Int64, x: GP, o: GP, which: Int32):
    var i = Int(global_idx.x)
    if i >= Int(n):
        return
    var v = x[unsafe_offset=i]
    var r: Float32
    if which == 0:
        r = cbrtf_glibc(v)
    elif which == 1:
        r = atanf_glibc(v)
    elif which == 2:
        r = expf_glibc(v)
    elif which == 3:
        r = logf_glibc(v)
    else:
        r = powf_glibc(v, Float32(0.6666667))
    o[unsafe_offset=i] = r


def main() raises:
    var ctx = DeviceContext()
    var n = 1 << 24
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n)
    var ho = ctx.enqueue_create_host_buffer[DType.float32](n)
    var dx = ctx.enqueue_create_buffer[DType.float32](n)
    var do = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.synchronize()
    var names: List[String] = ["cbrtf", "atanf", "expf", "logf", "powf(x,2/3)"]
    for w in range(5):
        # positive floats from 1e-30 to 1e30 (step in bits), and negatives for cbrtf/atanf
        var lo = _u(Float32(1.0e-30))
        var hi = _u(Float32(1.0e30))
        if w == 2:
            lo = _u(Float32(1.0e-6))
            hi = _u(Float32(87.0))
        var step = Int((hi - lo)) // n + 1
        for i in range(n):
            var v = _f(lo + UInt32(i * step))
            if (w == 0 or w == 1 or w == 2) and (i & 1) == 1:
                v = -v
            hx[i] = v
        ctx.enqueue_copy(dst_buf=dx, src_buf=hx)
        ctx.enqueue_function[kern](Int64(n), rebind[GP](dx.unsafe_ptr()), rebind[GP](do.unsafe_ptr()),
                                       Int32(w), grid_dim=(n + 255) // 256, block_dim=256)
        ctx.enqueue_copy(dst_buf=ho, src_buf=do)
        ctx.synchronize()
        var bad = 0
        for i in range(n):
            var v = hx[i]
            var rv: Float32
            if w == 0:
                rv = external_call["cbrtf", Float32](v)
            elif w == 1:
                rv = external_call["atanf", Float32](v)
            elif w == 2:
                rv = external_call["expf", Float32](v)
            elif w == 3:
                rv = external_call["logf", Float32](v)
            else:
                rv = external_call["powf", Float32](v, Float32(0.6666667))
            if _u(rv) != _u(ho[i]):
                if bad < 3:
                    print("  mismatch", names[w], v, rv, ho[i])
                bad += 1
        print(names[w], "mismatches:", bad, "of", n)
