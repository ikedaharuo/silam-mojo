#!/usr/bin/env python3
"""Translate a SILAM KPP mechanism (KPP-generated Fortran + SILAM rate interface) to Mojo.

Inputs (SILAM source dir, mechanism name e.g. cbm5_SOA):
  <m>_Parameters.f90      NVAR, NFIX, NREACT, LU_NONZERO
  <m>_Function.f90        Fun: A(i)=..., Vdot(i)=...
  <m>_Jacobian.f90        Jac_SP: B(i)=..., JVS(i)=...
  <m>_JacobianSP.f90      LU_ICOL, LU_CROW, LU_DIAG (sparse LU structure, incl. fill-in)
  <m>_LinearAlgebra.f90   KppSolve: X(i)=... (straight-line)
  <m>_interface.mod.f90   set_rates_<m>: RCONST(i)=(...) and set_const_rates
Output: one Mojo module with straight-line fun / jac_sp / kpp_decomp / kpp_solve / update_rconst.

The arithmetic follows the Fortran statement by statement (same operand order); KppDecomp,
an indirect loop over the sparse structure in Fortran, is unrolled here into the same sequence
of operations acting in place on JVS.
"""
import re
import sys
from pathlib import Path

FLT_MIN = 1.17549435e-38


def read_stmt_lines(text):
    """Join Fortran '&' continuation lines, drop comments and blank lines."""
    out, cur = [], ''
    for raw in text.splitlines():
        line = raw.split('!')[0].rstrip()
        if not line.strip():
            continue
        s = line.strip()
        if cur:
            s = s.lstrip('&').strip()
        if s.endswith('&'):
            cur += s[:-1]
            continue
        out.append(cur + s)
        cur = ''
    return out


def body_of(text, sub):
    m = re.search(r'^\s*SUBROUTINE\s+%s\s*\(.*?$(.*?)^\s*END\s+SUBROUTINE\s+%s\b' % (sub, sub),
                  text, re.S | re.M | re.I)
    if not m:
        raise SystemExit('subroutine %s not found' % sub)
    return m.group(1)


def int_param(text, name):
    m = re.search(r'::\s*%s\s*=\s*(\d+)' % name, text, re.I)
    return int(m.group(1))


def int_array(text, name):
    """INTEGER, PARAMETER :: NAME = (/ ... /) possibly concatenated from NAME_0, NAME_1..."""
    m = re.search(r'::\s*%s\s*=\s*\(/(.*?)/\)' % name, text, re.S | re.I)
    body = m.group(1).replace('&', ' ')
    vals = []
    for tok in body.split(','):
        tok = tok.strip()
        if not tok:
            continue
        if re.fullmatch(r'\d+', tok):
            vals.append(int(tok))
        else:
            vals.extend(int_array(text, tok))
    return vals


NUM = r'(?<![A-Za-z_0-9.])(\d+\.?\d*(?:[eEdD][+-]?\d+)?|\.\d+(?:[eEdD][+-]?\d+)?)(_dp|_r8k|_sp)?(?![A-Za-z_0-9])'


def f32_literal(tok):
    """A default-real (single) Fortran literal in Float32 arithmetic."""
    v = float(tok.lower().replace('d', 'e'))
    if v != 0.0 and abs(v) < FLT_MIN:
        # Single-precision denormal literal: keep the exact denormal value.
        return 'Float32(%r)' % v
    return tok.lower().replace('d', 'e') if ('.' in tok or 'e' in tok.lower()) else tok


ARR_RE = {}


def conv_sp_expr(expr, arrays, scalars=None):
    """Convert a single-precision KPP statement RHS. arrays: {'V': 'v', 'A': ('a',)...}"""
    def rep_arr(m):
        name, idx = m.group(1).upper(), int(m.group(2))
        tgt = arrays[name]
        if isinstance(tgt, tuple):       # local scalar variables a1, a2...
            return '%s%d' % (tgt[0], idx)
        return '%s[unsafe_offset=%d]' % (tgt, idx - 1)
    # protect arrays first by replacing with placeholders
    names = '|'.join(arrays.keys())
    placeholders = []

    def ph(m):
        placeholders.append(rep_arr(m))
        return chr(0xE000 + len(placeholders) - 1)
    e = re.sub(r'\b(%s)\((\d+)\)' % names, ph, expr, flags=re.I)
    e = re.sub(NUM, lambda m: f32_literal(m.group(1)), e)
    e = re.sub('[\uE000-\uF8FF]', lambda m: placeholders[ord(m.group(0)) - 0xE000], e)
    return e


def pow_to_xpow(e):
    """'(base)**Float64(...)' -> 'xpow((base), Float64(...))' with balanced parentheses."""
    while '**' in e:
        i = e.index('**')
        assert e[i - 1] == ')', e
        depth, j = 0, i - 1
        while True:
            depth += {')': 1, '(': -1}.get(e[j], 0)
            if depth == 0:
                break
            j -= 1
        k, depth = i + 2, 0
        while True:
            depth += {'(': 1, ')': -1}.get(e[k], 0)
            if depth == 0 and e[k] == ')':
                break
            k += 1
        e = e[:j] + 'xpow(' + e[j:i] + ', ' + e[i + 2:k + 1] + ')' + e[k + 1:]
    return e


def parse_assignments(lines, lhs_name):
    out = []
    for l in lines:
        m = re.match(r'\s*%s\((\d+)\)\s*=\s*(.*)$' % lhs_name, l, re.I)
        if m:
            out.append((int(m.group(1)), m.group(2).strip()))
    return out


# ------------------------------------------------------------------ rates (double precision)
HELPERS = {
    'arrz': 't', 'k0_pow': 't, cair', 'k3rd_iup_pow': 't, cair', 'k3rd_iup_exp': 't, cair',
    'k3rd_jpl_pow': 't, cair', 'ksum': 't, cair', 'kwtf': 't, ch2o',
}
RATE_VARS = {'temp_dp': 't', 'temp': 't', 'cair': 'cair', 'ch2o': 'ch2o', 'press': 'press',
             'soa_b': 'soa_b', 'asoa_aging': 'asoa', 'bsoa_aging': 'bsoa', 'ivoc_aging': 'ivoc',
             'ifmtprods': 'ifmt'}


def conv_rate_expr(expr, photo_names):
    e = expr.strip()
    placeholders = []

    def hold(s):
        placeholders.append(s)
        return chr(0xE000 + len(placeholders) - 1)

    def photo(m):
        nm = m.group(1).lower()
        if nm not in photo_names:
            photo_names.append(nm)
        return hold('Float64(photo[unsafe_offset=%d * n + cell])' % photo_names.index(nm))
    e = re.sub(r'photoarr\(\s*(pd_\w+)\s*\)', photo, e, flags=re.I)

    def num(m):
        tok, kind = m.group(1), m.group(2)
        low = tok.lower()
        if 'd' in low or kind in ('_dp', '_r8k'):
            return hold('Float64(%r)' % float(low.replace('d', 'e')))
        if '.' in low or 'e' in low:      # default real literal: single precision value
            return hold('Float64(Float32(%s))' % low)
        return hold('Float64(%s)' % low)
    e = re.sub(NUM, num, e)

    def ident(m):
        w, paren = m.group(1), m.group(2)
        lw = w.lower()
        if paren:
            if lw in HELPERS:
                return hold(lw + '(' + HELPERS[lw] + ', ')
            if lw in ('exp', 'log10'):
                return hold('x' + lw + '(')
            if lw in ('log', 'sqrt'):
                return hold(lw + '(')
        elif lw in RATE_VARS:
            return hold(RATE_VARS[lw])
        raise SystemExit('unknown identifier in rate expression: %s  [%s]' % (w, expr))
    e = re.sub(r'([A-Za-z_]\w*)(\s*\()?', ident, e)
    e = re.sub('[\uE000-\uF8FF]', lambda m: placeholders[ord(m.group(0)) - 0xE000], e)
    return e


def main():
    src, mech, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    P = (src / ('%s_Parameters.f90' % mech)).read_text()
    nvar, nfix, nreact = int_param(P, 'NVAR'), int_param(P, 'NFIX'), int_param(P, 'NREACT')
    nonzero = int_param(P, 'LU_NONZERO')
    SP = (src / ('%s_JacobianSP.f90' % mech)).read_text()
    icol, crow, diag = int_array(SP, 'LU_ICOL'), int_array(SP, 'LU_CROW'), int_array(SP, 'LU_DIAG')
    assert len(icol) == nonzero and len(crow) == nvar + 1 and len(diag) == nvar + 1

    fun = read_stmt_lines(body_of((src / ('%s_Function.f90' % mech)).read_text(), 'Fun'))
    jac = read_stmt_lines(body_of((src / ('%s_Jacobian.f90' % mech)).read_text(), 'Jac_SP'))
    sol = read_stmt_lines(body_of((src / ('%s_LinearAlgebra.f90' % mech)).read_text(), 'KppSolve'))
    itf = (src / ('%s_interface.mod.f90' % mech)).read_text()

    L = []
    w = L.append
    w('# GENERATED by silam-gpu/gen/kpp2mojo.py from SILAM %s KPP sources. Do not edit.' % mech)
    w('from std.math import exp, log10')
    w('from std.sys import is_defined')
    w('')
    w('comptime NVAR = %d' % nvar)
    w('comptime NFIX = %d' % nfix)
    w('comptime NREACT = %d' % nreact)
    w('comptime LU_NONZERO = %d' % nonzero)
    w('comptime LP = Pointer[Float32, MutUntrackedOrigin]')
    w('comptime GP = Pointer[Float32, MutAnyOrigin]')
    w('')

    # ---- Fun
    w('@always_inline')
    w('def fun(v: LP, f: LP, rct: LP, vdot: LP):')
    arrs = {'V': 'v', 'F': 'f', 'RCT': 'rct', 'A': ('a',)}
    for i, rhs in parse_assignments(fun, 'A'):
        w('    var a%d: Float32 = %s' % (i, conv_sp_expr(rhs, arrs)))
    for i, rhs in parse_assignments(fun, 'Vdot'):
        w('    vdot[unsafe_offset=%d] = %s' % (i - 1, conv_sp_expr(rhs, arrs)))
    w('')

    # ---- Jac_SP
    w('@always_inline')
    w('def jac_sp(v: LP, f: LP, rct: LP, jvs: LP):')
    arrs = {'V': 'v', 'F': 'f', 'RCT': 'rct', 'B': ('b',)}
    for i, rhs in parse_assignments(jac, 'B'):
        w('    var b%d: Float32 = %s' % (i, conv_sp_expr(rhs, arrs)))
    njvs = 0
    for i, rhs in parse_assignments(jac, 'JVS'):
        w('    jvs[unsafe_offset=%d] = %s' % (i - 1, conv_sp_expr(rhs, arrs)))
        njvs += 1
    assert njvs == nonzero, (njvs, nonzero)
    w('')

    # ---- Ghimj = -Jac_SP + diag(ghinv) in one pass (same arithmetic as jac_sp + prepare_matrix)
    diagset = {diag[k] - 1 for k in range(nvar)}
    w('@always_inline')
    w('def jac_ghimj(v: LP, f: LP, rct: LP, jvs: LP, ghinv: Float32):')
    arrs = {'V': 'v', 'F': 'f', 'RCT': 'rct', 'B': ('b',)}
    for i, rhs in parse_assignments(jac, 'B'):
        w('    var b%d: Float32 = %s' % (i, conv_sp_expr(rhs, arrs)))
    for i, rhs in parse_assignments(jac, 'JVS'):
        e = '-(%s)' % conv_sp_expr(rhs, arrs)
        if (i - 1) in diagset:
            e = 'Float32(%s) + ghinv' % e
        w('    jvs[unsafe_offset=%d] = %s' % (i - 1, e))
    w('')

    # ---- KppDecomp unrolled (in place; W(col) of row k == JVS(pos_k[col]))
    w('@always_inline')
    w('def kpp_decomp(jvs: LP) -> Int32:')
    w('    """Sparse LU without pivoting; returns 0 or the 1-based row with a tiny pivot."""')
    w('    var a: Float32')
    nops = 0
    for k in range(1, nvar + 1):
        rows = range(crow[k - 1], crow[k])          # 1-based positions in JVS
        pos = {icol[p - 1]: p for p in rows}
        w('    if abs(jvs[unsafe_offset=%d]) < Float32(1.17549435e-38):' % (diag[k - 1] - 1))
        w('        return %d' % k)
        for kk in range(crow[k - 1], diag[k - 1]):
            j = icol[kk - 1]
            w('    a = -jvs[unsafe_offset=%d] / jvs[unsafe_offset=%d]' % (pos[j] - 1, diag[j - 1] - 1))
            w('    jvs[unsafe_offset=%d] = -a' % (pos[j] - 1))
            for jj in range(diag[j - 1] + 1, crow[j]):
                c = icol[jj - 1]
                w('    jvs[unsafe_offset=%d] = jvs[unsafe_offset=%d] + a * jvs[unsafe_offset=%d]'
                  % (pos[c] - 1, pos[c] - 1, jj - 1))
                nops += 1
    w('    return 0')
    w('')

    # ---- Ghimj = -Jac0 + diag(ghinv)  (ros_PrepareMatrix, sparse branch)
    w('@always_inline')
    w('def prepare_matrix(jvs: LP, ghinv: Float32):')
    w('    for i in range(LU_NONZERO):')
    w('        jvs[unsafe_offset=i] = -jvs[unsafe_offset=i]')
    for k in range(1, nvar + 1):
        w('    jvs[unsafe_offset=%d] = jvs[unsafe_offset=%d] + ghinv' % (diag[k - 1] - 1, diag[k - 1] - 1))
    w('')

    # ---- KppSolve
    w('@always_inline')
    w('def kpp_solve(jvs: LP, x: LP):')
    arrs = {'JVS': 'jvs', 'X': 'x'}
    for i, rhs in parse_assignments(sol, 'X'):
        w('    x[unsafe_offset=%d] = %s' % (i - 1, conv_sp_expr(rhs, arrs)))
    w('')

    # ---- rate constants
    rates_body = re.search(r'subroutine\s+set_rates_%s\b(.*?)\n\s*contains' % mech, itf, re.S | re.I).group(1)
    const_body = re.search(r'subroutine\s+set_const_rates_%s\b(.*?)end\s+subroutine' % mech, itf, re.S | re.I).group(1)
    photo_names = []
    rate_lines = []
    for l in read_stmt_lines(rates_body):
        m = re.match(r'\s*RCONST\((\d+)\)\s*=\s*(.*)$', l, re.I)
        if m:
            e = conv_rate_expr(m.group(2), photo_names)
            e = pow_to_xpow(e)
            assert '**' not in e, e
            rate_lines.append((int(m.group(1)), e))
    for l in read_stmt_lines(const_body):
        m = re.match(r'\s*RCONST\((\d+)\)\s*=\s*(.*)$', l, re.I)
        if m:
            rate_lines.append((int(m.group(1)), 'Float64(Float32(%s))' % m.group(2).strip().lower().replace('d', 'e')))
    rate_lines.sort()
    assert [i for i, _ in rate_lines] == list(range(1, nreact + 1)), 'rates incomplete'
    w('comptime NPHOTO = %d' % len(photo_names))
    w('comptime PHOTO_NAMES = "%s"' % ','.join(photo_names))
    w('')
    w(HELPER_CODE)
    w('@always_inline')
    w('def update_rconst(rct: LP, photo: GP, cell: Int, n: Int, temp: Float32, cair_: Float32, press_: Float32,')
    w('                  ch2o_: Float32, soa_b_: Float32, asoa_: Float32, bsoa_: Float32, ivoc_: Float32,')
    w('                  ifmt_: Float32):')
    w('    var t = Float64(temp)')
    w('    var cair = Float64(cair_)')
    w('    var press = Float64(press_)')
    w('    var ch2o = Float64(ch2o_)')
    w('    var soa_b = Float64(soa_b_)')
    w('    var asoa = Float64(asoa_)')
    w('    var bsoa = Float64(bsoa_)')
    w('    var ivoc = Float64(ivoc_)')
    w('    var ifmt = Float64(ifmt_)')
    for i, e in rate_lines:
        w('    rct[unsafe_offset=%d] = Float32(%s)' % (i - 1, e))
    w('')
    out.write_text('\n'.join(L) + '\n')
    (out.with_suffix('.photo.txt')).write_text('\n'.join(photo_names) + '\n')
    print('%s: NVAR=%d NFIX=%d NREACT=%d LU_NONZERO=%d decomp_updates=%d photo=%d -> %s'
          % (mech, nvar, nfix, nreact, nonzero, nops, len(photo_names), out))


HELPER_CODE = '''
comptime FAST_RATES = is_defined["CB5_FAST_RATES"]()


@always_inline
def xexp(x: Float64) -> Float64:
    """exp for the rate constants: float64 as in SILAM; -D CB5_FAST_RATES for float32 (no measurable gain so far)."""
    comptime if FAST_RATES:
        return Float64(exp(Float32(x)))
    else:
        return exp(x)


@always_inline
def xlog10(x: Float64) -> Float64:
    comptime if FAST_RATES:
        return Float64(log10(Float32(x)))
    else:
        return log10(x)


@always_inline
def xpow(x: Float64, y: Float64) -> Float64:
    comptime if FAST_RATES:
        return Float64(Float32(x) ** Float32(y))
    else:
        return x ** y

@always_inline
def r32(x: Float64) -> Float64:
    """Round to single precision (the Fortran helpers return real(kind=sp))."""
    return Float64(Float32(x))


@always_inline
def arrz(t: Float64, a: Float64, b: Float64) -> Float64:
    return r32(a * xexp(-b / t))


@always_inline
def k0_pow(t: Float64, cair: Float64, k0: Float64, n: Float64) -> Float64:
    var zt = Float64(300.0) / t
    return r32(k0 * xpow(zt, n) * cair)


@always_inline
def k3rd_iup_pow(t: Float64, cair: Float64, k0: Float64, n: Float64, kinf: Float64, m: Float64,
                 fc: Float64) -> Float64:
    var zt = Float64(300.0) / t
    var k0t = k0 * xpow(zt, n) * cair
    var kinft = kinf * xpow(zt, m)
    var kr = k0t / kinft
    var nbig = Float64(0.75) - Float64(1.27) * xlog10(fc)
    var lr = xlog10(kr) / nbig
    var z = Float64(1.0) + lr * lr
    return r32(k0t / (Float64(1.0) + kr) * xpow(fc, Float64(1.0) / z))


@always_inline
def k3rd_iup_exp(t: Float64, cair: Float64, k0: Float64, n: Float64, b1: Float64, kinf: Float64,
                 m: Float64, b2: Float64, fc: Float64) -> Float64:
    var zt = Float64(300.0) / t
    var k0t = k0 * xpow(zt, n) * cair * xexp(-b1 / t)
    var kinft = kinf * xpow(zt, m) * xexp(-b2 / t)
    var kr = k0t / kinft
    var nbig = Float64(0.75) - Float64(1.27) * xlog10(fc)
    var lr = xlog10(kr) / nbig
    var z = Float64(1.0) + lr * lr
    return r32(k0t / (Float64(1.0) + kr) * xpow(fc, Float64(1.0) / z))


@always_inline
def k3rd_jpl_pow(t: Float64, cair: Float64, k0: Float64, n: Float64, kinf: Float64, m: Float64) -> Float64:
    var fc = Float64(Float32(0.6))
    var zt = Float64(300.0) / t
    var k0t = k0 * xpow(zt, n) * cair
    var kinft = kinf * xpow(zt, m)
    var kr = k0t / kinft
    var lr = xlog10(kr)
    return r32(k0t / (Float64(1.0) + kr) * xpow(fc, Float64(1.0) / (Float64(1.0) + lr * lr)))


@always_inline
def ksum(t: Float64, cair: Float64, a1: Float64, b1: Float64, a3: Float64, b3: Float64, a4: Float64,
         b4: Float64) -> Float64:
    var k1 = arrz(t, a1, b1)
    var k3 = arrz(t, a3, b3)
    var k4 = arrz(t, a4, b4)
    var k2 = k3 * cair / (Float64(1.0) + k3 * cair / k4)
    return r32(k1 + k2)


@always_inline
def kwtf(t: Float64, ch2o: Float64, a: Float64, b: Float64, a_wet: Float64, b_wet: Float64) -> Float64:
    var k_wet = arrz(t, a_wet, b_wet)
    return r32(arrz(t, a, b) * (Float64(1.0) + ch2o * k_wet))
'''



def write_fortran_photo_include(photo_txt, inc_path):
    names = Path(photo_txt).read_text().split()
    lines = ['! GENERATED by silam-gpu/gen/kpp2mojo.py: photolysis rates packed for the GPU solver']
    for k, nm in enumerate(names, 1):
        lines.append('      g_photo(icell, %d) = photo(%s)' % (k, nm))
    Path(inc_path).write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
    if len(sys.argv) > 4:
        write_fortran_photo_include(Path(sys.argv[3]).with_suffix('.photo.txt'), sys.argv[4])
