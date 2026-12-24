"""glibc 2.39 float32 libm ports (bit-exact against the host libm.so.6) for GPU kernels.
Copied from mini-wrf wrf/fmath.mojo: expf (__expf_fma), logf (__logf_fma), powf (__powf_fma), atanf (fdlibm),
plus cbrtf (s_cbrtf.c). SILAM's gfortran build calls these scalar functions in the deposition code.
"""
from std.memory import bitcast
from std.sys import inlined_assembly

@always_inline
def _f(u: UInt32) -> Float32:
    return bitcast[DType.float32](u)


@always_inline
def _u(x: Float32) -> UInt32:
    return bitcast[DType.uint32](x)



# ---------------------------------------------------------------------------------------------
# powf из glibc 2.39 (sysdeps/ieee754/flt-32/e_powf.c, вариант __powf_fma для x86-64 с FMA)
# ---------------------------------------------------------------------------------------------
# Fortran-сборка WRF зовёт powf из libm; на CPU с FMA ifunc выбирает __powf_fma — тот же код,
# собранный с -mfma: GCC сливает a·b + c в fma везде, где произведение больше нигде не нужно.
# Здесь те же операции во float64 с явными fma.rn.f64. Таблицы — битовые образы double.
# Ошибка glibc ≤ 0.82 ulp, т. е. результат не всегда корректно округлён: поэтому переносится
# именно этот алгоритм, а не «точный» pow.

comptime _PL_INVC = SIMD[DType.uint64, 16](
    0x3FF661EC79F8F3BE, 0x3FF571ED4AAF883D, 0x3FF49539F0F010B0, 0x3FF3C995B0B80385,
    0x3FF30D190C8864A5, 0x3FF25E227B0B8EA0, 0x3FF1BB4A4A1A343F, 0x3FF12358F08AE5BA,
    0x3FF0953F419900A7, 0x3FF0000000000000, 0x3FEE608CFD9A47AC, 0x3FECA4B31F026AA0,
    0x3FEB2036576AFCE6, 0x3FE9C2D163A1AA2D, 0x3FE886E6037841ED, 0x3FE767DCF5534862,
)
comptime _PL_LOGC = SIMD[DType.uint64, 16](
    0xBFDEFEC65B963019, 0xBFDB0B6832D4FCA4, 0xBFD7418B0A1FB77B, 0xBFD39DE91A6DCF7B,
    0xBFD01D9BF3F2B631, 0xBFC97C1D1B3B7AF0, 0xBFC2F9E393AF3C9F, 0xBFB960CBBF788D5C,
    0xBFAA6F9DB6475FCE, 0x0000000000000000, 0x3FB338CA9F24F53D, 0x3FC476A9543891BA,
    0x3FCE840B4AC4E4D2, 0x3FD40645F0C6651C, 0x3FD88E9C2C1B9FF8, 0x3FDCE0A44EB17BCC,
)
comptime _EXP2_T = SIMD[DType.uint64, 32](
    0x3FF0000000000000, 0x3FEFD9B0D3158574, 0x3FEFB5586CF9890F, 0x3FEF9301D0125B51,
    0x3FEF72B83C7D517B, 0x3FEF54873168B9AA, 0x3FEF387A6E756238, 0x3FEF1E9DF51FDEE1,
    0x3FEF06FE0A31B715, 0x3FEEF1A7373AA9CB, 0x3FEEDEA64C123422, 0x3FEECE086061892D,
    0x3FEEBFDAD5362A27, 0x3FEEB42B569D4F82, 0x3FEEAB07DD485429, 0x3FEEA47EB03A5585,
    0x3FEEA09E667F3BCD, 0x3FEE9F75E8EC5F74, 0x3FEEA11473EB0187, 0x3FEEA589994CCE13,
    0x3FEEACE5422AA0DB, 0x3FEEB737B0CDC5E5, 0x3FEEC49182A3F090, 0x3FEED503B23E255D,
    0x3FEEE89F995AD3AD, 0x3FEEFF76F2FB5E47, 0x3FEF199BDD85529C, 0x3FEF3720DCEF9069,
    0x3FEF5818DCFBA487, 0x3FEF7C97337B9B5F, 0x3FEFA4AFA2A490DA, 0x3FEFD0765B6E4540,
)

comptime _PA0 = 0x3FD27616C9496E0B
comptime _PA1 = 0xBFD71969A075C67A
comptime _PA2 = 0x3FDEC70A6CA7BADD
comptime _PA3 = 0xBFE7154748BEF6C8
comptime _PA4 = 0x3FF71547652AB82B
comptime _PC0 = 0x3FAC6AF84B912394
comptime _PC1 = 0x3FCEBFCE50FAC4F3
comptime _PC2 = 0x3FE62E42FF0C52D6


@always_inline
def _d(u: UInt64) -> Float64:
    return bitcast[DType.float64](u)


@always_inline
def _ud(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


@always_inline
def fma64(a: Float64, b: Float64, c: Float64) -> Float64:
    return inlined_assembly["fma.rn.f64 $0, $1, $2, $3;", Float64, constraints="=d,d,d,d", has_side_effect=False](
        a, b, c)


@always_inline
def _lut16(t: SIMD[DType.uint64, 16], i: Int) -> UInt64:
    """t[i] без индексации переменным индексом (она идёт через локальную память): дерево
    выборок по битам i."""
    var a = t.deinterleave()
    var v8 = a[1] if (i & 1) != 0 else a[0]
    var b = v8.deinterleave()
    var v4 = b[1] if (i & 2) != 0 else b[0]
    var c = v4.deinterleave()
    var v2 = c[1] if (i & 4) != 0 else c[0]
    return v2[1] if (i & 8) != 0 else v2[0]


@always_inline
def _lut32(t: SIMD[DType.uint64, 32], i: Int) -> UInt64:
    var a = t.deinterleave()
    return _lut16(a[1] if (i & 1) != 0 else a[0], i >> 1)


@always_inline
def _checkint(iy: UInt32) -> Int:
    """0 — не целое, 1 — нечётное целое, 2 — чётное."""
    var e = Int((iy >> 23) & 0xFF)
    if e < 0x7F:
        return 0
    if e > 0x7F + 23:
        return 2
    if (iy & ((UInt32(1) << UInt32(0x7F + 23 - e)) - 1)) != 0:
        return 0
    if (iy & (UInt32(1) << UInt32(0x7F + 23 - e))) != 0:
        return 1
    return 2


@always_inline
def _zeroinfnan(ix: UInt32) -> Bool:
    return UInt32(2) * ix - 1 >= UInt32(2) * 0x7F800000 - 1


@always_inline
def powf_glibc(x: Float32, y: Float32) -> Float32:
    """powf glibc 2.39 (__powf_fma). Особые случаи — как в glibc (errno не ставится)."""
    var sign_bias = UInt64(0)
    var ix = _u(x)
    var iy = _u(y)
    if ix - 0x00800000 >= 0x7F800000 - 0x00800000 or _zeroinfnan(iy):
        if _zeroinfnan(iy):
            if UInt32(2) * iy == 0:
                return 1.0
            if ix == 0x3F800000:
                return 1.0
            if UInt32(2) * ix > UInt32(2) * 0x7F800000 or UInt32(2) * iy > UInt32(2) * 0x7F800000:
                return x + y
            if UInt32(2) * ix == UInt32(2) * 0x3F800000:
                return 1.0
            if (UInt32(2) * ix < UInt32(2) * 0x3F800000) == ((iy & 0x80000000) == 0):
                return 0.0
            return y * y
        if _zeroinfnan(ix):
            var x2 = x * x
            if (ix & 0x80000000) != 0 and _checkint(iy) == 1:
                x2 = -x2
            return Float32(1.0) / x2 if (iy & 0x80000000) != 0 else x2
        if (ix & 0x80000000) != 0:
            var yint = _checkint(iy)
            if yint == 0:
                return _f(0x7FC00000)
            if yint == 1:
                sign_bias = UInt64(1) << 16  # SIGN_BIAS = 1 << (EXP2F_TABLE_BITS + 11)
            ix = ix & 0x7FFFFFFF
        if ix < 0x00800000:
            ix = _u(x * _f(0x4B000000)) & 0x7FFFFFFF  # x · 2^23
            ix = ix - (UInt32(23) << 23)
    # log2_inline
    var tmp = ix - 0x3F330000
    var i = Int((tmp >> 19) % 16)
    var top = tmp & 0xFF800000
    var iz = ix - top
    var k = Int(bitcast[DType.int32](top) >> 23)
    var invc = _d(_lut16(_PL_INVC, i))
    var logc = _d(_lut16(_PL_LOGC, i))
    var z = Float64(_f(iz))
    var r = fma64(z, invc, -1.0)
    var y0 = logc + Float64(k)
    var r2 = r * r
    var yy = fma64(_d(_PA0), r, _d(_PA1))
    var p = fma64(_d(_PA2), r, _d(_PA3))
    var r4 = r2 * r2
    var q = fma64(_d(_PA4), r, y0)
    q = fma64(p, r2, q)
    var logx = fma64(yy, r4, q)
    var ylogx = Float64(y) * logx
    if ((_ud(ylogx) >> 47) & 0xFFFF) >= (_ud(Float64(126.0)) >> 47):
        if ylogx > _d(0x405FFFFFFFD1D571):  # 0x1.fffffffd1d571p+6
            return -_f(0x7F800000) if sign_bias != 0 else _f(0x7F800000)
        if ylogx <= -150.0:
            return -Float32(0.0) if sign_bias != 0 else Float32(0.0)
    # exp2_inline (TOINT_INTRINSICS = 0)
    comptime SHIFT = Float64(6755399441055744.0) / 32.0  # 0x1.8p+52 / N
    var kd = ylogx + SHIFT
    var ki = _ud(kd)
    kd = kd - SHIFT
    var rr = ylogx - kd
    var t = _lut32(_EXP2_T, Int(ki % 32))
    var ski = ki + sign_bias
    t = t + (ski << 47)
    var s = _d(t)
    var zz = fma64(_d(_PC0), rr, _d(_PC1))
    var rr2 = rr * rr
    var y1 = fma64(_d(_PC2), rr, 1.0)
    y1 = fma64(zz, rr2, y1)
    y1 = y1 * s
    return Float32(y1)

# ---------------------------------------------------------------------------------------------
# logf из glibc 2.39 (sysdeps/ieee754/flt-32/e_logf.c, вариант __logf_fma). Таблица (invc, logc)
# и полином извлечены из libm.so.6 хоста (__logf_data); invc совпадает с _PL_INVC.
# ---------------------------------------------------------------------------------------------

comptime _LF_LOGC = SIMD[DType.uint64, 16](
    0xBFD57BF7808CAADE, 0xBFD2BEF0A7C06DDB, 0xBFD01EAE7F513A67, 0xBFCB31D8A68224E9,
    0xBFC6574F0AC07758, 0xBFC1AA2BC79C8100, 0xBFBA4E76CE8C0E5E, 0xBFB1973C5A611CCC,
    0xBFA252F438E10C1E, 0x0000000000000000, 0x3FAAA5AA5DF25984, 0x3FBC5E53AA362EB4,
    0x3FC526E57720DB08, 0x3FCBC2860D224770, 0x3FD1058BC8A07EE1, 0x3FD4043057B6EE09,
)
comptime _LF_LN2 = 0x3FE62E42FEFA39EF
comptime _LF_A0 = 0xBFD00EA348B88334
comptime _LF_A1 = 0x3FD5575B0BE00B6A
comptime _LF_A2 = 0xBFDFFFFEF20A4123


@always_inline
def logf_glibc(x: Float32) -> Float32:
    """logf glibc 2.39 (__logf_fma), x > 0 конечное; x ≤ 0 → nan/−inf, inf/nan → x."""
    var ix = _u(x)
    if ix == 0x3F800000:
        return 0.0
    if ix - 0x00800000 >= 0x7F800000 - 0x00800000:
        if ix * 2 == 0:
            return _f(0xFF800000)
        if ix == 0x7F800000:
            return x
        if (ix & 0x80000000) != 0 or ix * 2 >= 0xFF000000:
            return _f(0x7FC00000) if ix * 2 > 0xFF000000 or (ix & 0x80000000) != 0 else x
        ix = _u(x * _f(0x4B000000))  # денормал: x · 2^23
        ix = ix - (UInt32(23) << 23)
    var tmp = ix - 0x3F330000
    var i = Int((tmp >> 19) % 16)
    var k = Int(bitcast[DType.int32](tmp) >> 23)
    var iz = ix - (tmp & 0xFF800000)
    var invc = _d(_lut16(_PL_INVC, i))
    var logc = _d(_lut16(_LF_LOGC, i))
    var z = Float64(_f(iz))
    var r = fma64(z, invc, -1.0)
    var y0 = fma64(Float64(k), _d(_LF_LN2), logc)
    var r2 = r * r
    var y = fma64(_d(_LF_A1), r, _d(_LF_A2))
    y = fma64(_d(_LF_A0), r2, y)
    y = fma64(y, r2, y0 + r)
    return Float32(y)


# ---------------------------------------------------------------------------------------------
# expf из glibc 2.39 (sysdeps/ieee754/flt-32/e_expf.c, вариант __expf_fma). Таблица — _EXP2_T,
# константы из __exp2f_data в libm.so.6 хоста.
# ---------------------------------------------------------------------------------------------

comptime _EF_SHIFT = 0x4338000000000000   # 0x1.8p+52
comptime _EF_INVLN2N = 0x40471547652B82FE  # 0x1.71547652b82fep+5 = 32/ln2
comptime _EF_C0 = 0x3EBC6AF84B912394
comptime _EF_C1 = 0x3F2EBFCE50FAC4F3
comptime _EF_C2 = 0x3F962E42FF0C52D6


@always_inline
def expf_glibc[fuse_z: Bool = True](x: Float32) -> Float32:
    """expf glibc 2.39 (__expf_fma). fuse_z: GCC сливает z = InvLn2N·x с обоими сложениями
    (z + SHIFT и z − kd) в fma."""
    var abstop = (_u(x) >> 20) & 0x7FF
    if abstop >= (_u(Float32(88.0)) >> 20):
        if _u(x) == 0xFF800000:
            return 0.0
        if abstop >= (UInt32(0x7F800000) >> 20):
            return x + x
        if x > _f(0x42B17217):  # 0x1.62e42ep6
            return _f(0x7F800000)
        if x < _f(0xC2CFF1B4):  # -0x1.9fe368p6
            return 0.0
    var xd = Float64(x)
    var kd: Float64
    var r: Float64
    comptime if fuse_z:
        kd = fma64(_d(_EF_INVLN2N), xd, _d(_EF_SHIFT))
        var ki0 = _ud(kd)
        kd = kd - _d(_EF_SHIFT)
        r = fma64(_d(_EF_INVLN2N), xd, -kd)
        return _expf_tail(ki0, r)
    else:
        var z = _d(_EF_INVLN2N) * xd
        kd = z + _d(_EF_SHIFT)
        var ki1 = _ud(kd)
        kd = kd - _d(_EF_SHIFT)
        r = z - kd
        return _expf_tail(ki1, r)


@always_inline
def _expf_tail(ki: UInt64, r: Float64) -> Float32:
    var t = _lut32(_EXP2_T, Int(ki % 32))
    t = t + (ki << 47)
    var s = _d(t)
    var z = fma64(_d(_EF_C0), r, _d(_EF_C1))
    var r2 = r * r
    var y = fma64(_d(_EF_C2), r, 1.0)
    y = fma64(z, r2, y)
    y = y * s
    return Float32(y)


# ---------------------------------------------------------------------------------------------
# sinf, cosf glibc 2.39 (__sinf_fma, __cosf_fma; sysdeps/ieee754/flt-32/s_sinf.c, s_cosf.c).
# Таблица __sincosf_table из libm.so.6 (0xb8120, 2 × 14 double): sign[4], hpi_inv·2^24, hpi,
# c0, c1, s1, c2, s2, c3, s3, c4. Схема слияний fma — по дизассемблеру __*_fma.
# |x| ≥ 120 (редукция Пейна–Хэнека) не перенесена: там sin/cos Mojo (не побитово с glibc).
# ---------------------------------------------------------------------------------------------

# atanf glibc 2.39 (fdlibm s_atanf.c, без FMA; константы сняты с libm.so.6): в glibc 2.39 он не
# корректно округлён — float64 atan отличался от него в 1,6 % точек. tests/test_mvec.mojo.
# ---------------------------------------------------------------------------------------------

comptime _AT_HI = SIMD[DType.uint32, 4](0x3EED6338, 0x3F490FDA, 0x3F7B985E, 0x3FC90FDA)
comptime _AT_LO = SIMD[DType.uint32, 4](0x31AC3769, 0x33222168, 0x33140FB4, 0x33A22168)


@always_inline
def atanf_glibc(x_in: Float32) -> Float32:
    var hx = _u(x_in)
    var ix = hx & 0x7FFFFFFF
    var neg = (hx >> 31) != 0
    if ix >= 0x4C000000:
        if ix > 0x7F800000:
            return x_in + x_in
        return -(_f(_AT_HI[3]) + _f(_AT_LO[3])) if neg else _f(_AT_HI[3]) + _f(_AT_LO[3])
    var x = x_in
    var id = -1
    if ix < 0x3EE00000:
        if ix < 0x31000000:
            return x_in
    else:
        x = _f(ix)
        if ix < 0x3F980000:
            if ix < 0x3F300000:
                id = 0
                x = (Float32(2.0) * x - Float32(1.0)) / (Float32(2.0) + x)
            else:
                id = 1
                x = (x - Float32(1.0)) / (x + Float32(1.0))
        else:
            if ix < 0x401C0000:
                id = 2
                x = (x - Float32(1.5)) / (Float32(1.0) + Float32(1.5) * x)
            else:
                id = 3
                x = Float32(-1.0) / x
    var z = x * x
    var w = z * z
    var s1 = _f(0x3C8569D7) * w + _f(0x3D4BDA59)
    s1 = s1 * w + _f(0x3D886B35)
    s1 = s1 * w + _f(0x3DBA2E6E)
    s1 = s1 * w + _f(0x3E124925)
    s1 = s1 * w + _f(0x3EAAAAAB)
    s1 = s1 * z
    var s2 = _f(0xBD15A221) * w - _f(0x3D6EF16B)
    s2 = s2 * w - _f(0x3D9D8795)
    s2 = s2 * w - _f(0x3DE38E38)
    s2 = s2 * w - _f(0x3E4CCCCD)
    s2 = s2 * w
    var t = x * (s1 + s2)
    if id < 0:
        return x - t
    var r = _f(_AT_HI[id]) - ((t - _f(_AT_LO[id])) - x)
    return -r if neg else r




# ---------------------------------------------------------------------------------------------
# cbrtf glibc 2.39 (sysdeps/ieee754/flt-32/s_cbrtf.c, no FMA; constants read from libm.so.6).
# gfortran -ffast-math turns x**0.333333333333 into cbrtf.
# ---------------------------------------------------------------------------------------------

comptime _CB_F = SIMD[DType.uint64, 8](0x3FE428A2F98D728A, 0x3FE965FEA53D6E3C, 0x3FF0000000000000,
                                       0x3FF428A2F98D728B, 0x3FF965FEA53D6E3D, 0, 0, 0)


@always_inline
def _ldexpf(y: Float32, n: Int) -> Float32:
    if n >= -126 and n <= 127:
        return y * _f(UInt32((n + 127) << 23))
    var h = n // 2
    return (y * _f(UInt32((h + 127) << 23))) * _f(UInt32((n - h + 127) << 23))


@always_inline
def cbrtf_glibc(x: Float32) -> Float32:
    var ix = _u(x) & 0x7FFFFFFF
    if ix == 0 or ix >= 0x7F800000:
        return x + x
    var ax = _f(ix)
    var e = 0
    if ix < 0x00800000:            # subnormal: frexpf scales by 2^25 first
        ax = ax * Float32(33554432.0)
        ix = _u(ax)
        e = -25
    e += Int(ix >> 23) - 126
    var xm = _f((ix & 0x007FFFFF) | 0x3F000000)
    var xmd = Float64(xm)
    var u = Float32((Float64(0.6975704602079228) - Float64(0.19150216167871906) * xmd) * xmd +
                    Float64(0.49265962052896956))
    var t2 = (u * u) * u
    var ud = Float64(u)
    var t2d = Float64(t2)
    var num = ((xmd + xmd) + t2d) * ud
    var den = (t2d + t2d) + xmd
    var q = e // 3 if e >= 0 else -((-e) // 3)
    var r = e - 3 * q
    var fac = bitcast[DType.float64](_CB_F[0])
    if r == -1:
        fac = bitcast[DType.float64](_CB_F[1])
    elif r == 0:
        fac = bitcast[DType.float64](_CB_F[2])
    elif r == 1:
        fac = bitcast[DType.float64](_CB_F[3])
    elif r == 2:
        fac = bitcast[DType.float64](_CB_F[4])
    var ym = Float32((num / den) * fac)
    if not (x > 0.0):
        ym = -ym
    return _ldexpf(ym, q)


@always_inline
def fsqrt(x: Float32) -> Float32:
    """IEEE sqrt float32 (correctly rounded, as sqrtss on the CPU)."""
    return inlined_assembly["sqrt.rn.f32 $0, $1;", Float32, constraints="=f,f", has_side_effect=False](x)


# ---------------------------------------------------------------------------------------------
# exp и log (double) из glibc 2.39 (sysdeps/ieee754/dbl-64/e_exp.c, e_log.c), варианты __exp_fma и
# __log_fma (x86-64 с FMA): порядок fma — по дизассемблеру libm.so.6. SILAM (gfortran) зовёт их в
# advect_cellboundaries. Таблицы (256 + 256 слов) лежат в памяти устройства: tab = glibc_tables.
# ---------------------------------------------------------------------------------------------
comptime XP = Pointer[UInt64, MutAnyOrigin]

comptime _E_INVLN2N = 0x40671547652B82FE
comptime _E_SHIFT = 0x4338000000000000
comptime _E_NLN2HI = 0xBF762E42FEFA0000
comptime _E_NLN2LO = 0xBD0CF79ABC9E3B3A
comptime _E_C2 = 0x3FDFFFFFFFFFFDBD
comptime _E_C3 = 0x3FC555555555543C
comptime _E_C4 = 0x3FA55555CF172B91
comptime _E_C5 = 0x3F81111167A4D017


def exp_glibc(x: Float64, tab: XP) -> Float64:
    var ix = _ud(x)
    var abstop = Int((ix >> 52) & 0x7FF)
    var a = abstop - 0x3C9
    if a < 0 or a >= 0x3F:
        if a < 0:
            return x + 1.0                        # tiny |x| (and 0)
        if abstop > 0x408:
            if ix == 0xFFF0000000000000:
                return 0.0
            if abstop == 0x7FF:
                return x + 1.0                    # inf, nan
            if (ix >> 63) != 0:
                return 0.0                        # underflow
            return _d(0x7FF0000000000000)         # overflow
        abstop = 0                                # 512 <= |x| < 1024: special case below
    var kd = fma64(x, _d(_E_INVLN2N), _d(_E_SHIFT))
    var ki = _ud(kd)
    kd = kd - _d(_E_SHIFT)
    var r = fma64(kd, _d(_E_NLN2HI), x)
    r = fma64(kd, _d(_E_NLN2LO), r)
    var idx = Int(2 * (ki & 0x7F))
    var top = ki << 45
    var p23 = fma64(r, _d(_E_C3), _d(_E_C2))
    var tr = r + _d(tab[unsafe_offset=idx])
    var sbits = tab[unsafe_offset=idx + 1] + top
    var r2 = r * r
    var p45 = fma64(r, _d(_E_C5), _d(_E_C4))
    var t1 = fma64(p23, r2, tr)
    var r4 = r2 * r2
    var tmp = fma64(r4, p45, t1)
    if abstop == 0:
        if (ki & 0x80000000) == 0:
            # k > 0: the exponent of scale might have overflowed
            var sc = _d(sbits - (UInt64(1009) << 52))
            return fma64(sc, tmp, sc) * _d(0x7F00000000000000)
        var scale = _d(sbits + (UInt64(1022) << 52))
        var st = tmp * scale
        var y = scale + st
        if 1.0 > y:
            var hi = y + 1.0
            var lo = (scale - y) + st
            var y2 = ((1.0 - hi) + y) + lo
            y = (y2 + hi) - 1.0
            if y == 0.0:
                y = 0.0
        return y * _d(0x0010000000000000)
    var scale = _d(sbits)
    return fma64(scale, tmp, scale)


comptime _L_LN2HI = 0x3FE62E42FEFA3800
comptime _L_LN2LO = 0x3D2EF35793C76730
comptime _L_A0 = 0xBFE0000000000001
comptime _L_A1 = 0x3FD555555551305B
comptime _L_A2 = 0xBFCFFFFFFFEB4590
comptime _L_A3 = 0x3FC999B324F10111
comptime _L_A4 = 0xBFC55575E506C89F
comptime _L_B0 = 0xBFE0000000000000
comptime _L_B1 = 0x3FD5555555555577
comptime _L_B2 = 0xBFCFFFFFFFFFFDCB
comptime _L_B3 = 0x3FC999999995DD0C
comptime _L_B4 = 0xBFC55555556745A7
comptime _L_B5 = 0x3FC24924A344DE30
comptime _L_B6 = 0xBFBFFFFFA4423D65
comptime _L_B7 = 0x3FBC7184282AD6CA
comptime _L_B8 = 0xBFB999EB43B068FF
comptime _L_B9 = 0x3FB78182F7AFD085
comptime _L_B10 = 0xBFB5521375D145CD


def log_glibc(x: Float64, tab: XP) -> Float64:
    """tab: the exp/log table buffer (log pairs at 256)."""
    var ix = _ud(x)
    var top = Int(ix >> 48)
    if ix - 0x3FEE000000000000 < 0x0003090000000000:
        if ix == 0x3FF0000000000000:
            return 0.0
        var r = x - 1.0
        var t1 = fma64(r * r, _d(_L_B3), fma64(r, _d(_L_B2), _d(_L_B1)))
        var t4 = fma64(r * r, _d(_L_B6), fma64(r, _d(_L_B5), _d(_L_B4)))
        var r2 = r * r
        var r3 = r * r2
        var t7 = fma64(r2, _d(_L_B9), fma64(r, _d(_L_B8), _d(_L_B7)))
        var u7 = fma64(r3, _d(_L_B10), t7)
        var u4 = fma64(u7, r3, t4)
        var u1 = fma64(u4, r3, t1)
        var rw = fma64(r, 134217728.0, r)
        var rhi = fma64(-134217728.0, r, rw)
        var rlo = r - rhi
        var rhi2 = rhi * rhi
        var hi = fma64(rhi2, _d(_L_B0), r)
        var lo = fma64(rhi2, _d(_L_B0), r - hi)
        lo = fma64(_d(_L_B0) * rlo, r + rhi, lo)
        var y = fma64(u1, r3, lo)
        return hi + y
    if top < 0x0010 or top - 0x0010 >= 0x7FF0 - 0x0010:
        if ix * 2 == 0:
            return _d(0xFFF0000000000000)         # -inf
        if ix == 0x7FF0000000000000:
            return x
        if (top & 0x8000) != 0 or (top & 0x7FF0) == 0x7FF0:
            return _d(0x7FF8000000000000)         # nan
        ix = _ud(x * 4503599627370496.0) - (UInt64(52) << 52)
    var tmp = ix - 0x3FE6000000000000
    var i = Int((tmp >> 45) & 0x7F)
    var k = Int(Int64(bitcast[DType.int64](tmp)) >> 52)
    var iz = ix - (tmp & 0xFFF0000000000000)
    var invc = _d(tab[unsafe_offset=256 + 2 * i])
    var logc = _d(tab[unsafe_offset=256 + 2 * i + 1])
    var z = _d(iz)
    var kd = Float64(k)
    var w = fma64(kd, _d(_L_LN2HI), logc)
    var r = fma64(z, invc, -1.0)
    var p12 = fma64(r, _d(_L_A2), _d(_L_A1))
    var hi = r + w
    var r2 = r * r
    var lo = fma64(kd, _d(_L_LN2LO), (w - hi) + r)
    var r3 = r * r2
    var p34 = fma64(r, _d(_L_A4), _d(_L_A3))
    var l2 = fma64(r2, _d(_L_A0), lo)
    var q = fma64(p34, r2, p12)
    return fma64(r3, q, l2) + hi
