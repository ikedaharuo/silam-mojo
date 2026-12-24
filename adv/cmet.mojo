# Meteo columns of the GPU column chemistry (fill_in_meteo_input_column on the device).
# The host gathers, whenever the meteo buffers move on, the past and future source values each
# dispersion cell needs (per vertical and horizontal interpolation coefficient); every step this
# kernel applies the time weight and the interpolation exactly as fu_get_value_from_bfr_interp4d
# does (float, same order; contract=off). Quantities without 3D past/future fields are computed
# on the host (v2) and broadcast over the levels as the Fortran does.
#
#   q   [n3 + nd + n2]               position of the quantity in the met record
#   wh  [ncol][nhc]                  horizontal weights
#   wv  [nz][ncol][nvc]              vertical weights (1 when not interpolated)
#   g   [n3][nz][ncol][nvc][nhc][2]  meteo past, future source values
#   d   [nd][nz][ncol][2]            dispersion past, future
#   v2  [n2][ncol]                   host values
#   met [ncol][nz][nmet]

from max.gpu import global_idx

comptime GP = Pointer[Float32, MutAnyOrigin]
comptime IP = Pointer[Int32, MutAnyOrigin]


def cmet_kernel(ncol64: Int64, nz32: Int32, nmet32: Int32, n3_32: Int32, nd32: Int32, n2_32: Int32,
                nhc32: Int32, nvc32: Int32, q: IP, wh: GP, wv: GP, g: GP, d: GP, v2: GP,
                wpm: Float32, wpd: Float32, met: GP):
    var ncol = Int(ncol64)
    var nz = Int(nz32)
    var t = Int(global_idx.x)
    if t >= ncol * nz:
        return
    var lev = t // ncol
    var col = t - lev * ncol
    var nmet = Int(nmet32)
    var n3 = Int(n3_32)
    var nd = Int(nd32)
    var n2 = Int(n2_32)
    var nhc = Int(nhc32)
    var nvc = Int(nvc32)
    var mo = (col * nz + lev) * nmet
    var wfm = Float32(1.0) - wpm
    var wfd = Float32(1.0) - wpd
    var vb = (lev * ncol + col) * nvc
    for i in range(n3):
        var gb = ((i * nz + lev) * ncol + col) * nvc * nhc * 2
        var v: Float32 = 0.0
        for cv in range(nvc):
            var tt: Float32 = 0.0
            for ch in range(nhc):
                var o = gb + (cv * nhc + ch) * 2
                tt = tt + wh[unsafe_offset=col * nhc + ch] * (g[unsafe_offset=o] * wpm + g[unsafe_offset=o + 1] * wfm)
            v = v + wv[unsafe_offset=vb + cv] * tt
        met[unsafe_offset=mo + Int(q[unsafe_offset=i])] = v
    for i in range(nd):
        var o = ((i * nz + lev) * ncol + col) * 2
        met[unsafe_offset=mo + Int(q[unsafe_offset=n3 + i])] = d[unsafe_offset=o] * wpd + d[unsafe_offset=o + 1] * wfd
    for i in range(n2):
        met[unsafe_offset=mo + Int(q[unsafe_offset=n3 + nd + i])] = v2[unsafe_offset=i * ncol + col]
