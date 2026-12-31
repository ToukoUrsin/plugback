"""Numbers for trees: one table of special functions, compiled functions, Taylor jets, random data.

    table(ctx)              SPEC name -> function, arguments in the order of SPEC section 1; ctx is mpmath.mp (any precision) or mpmath.fp (doubles)
    lam(args, e), flam      compile a tree or a list of trees (heads of lang.py, both sets) for mp and for doubles
    jet(e, env, n, memo)    n Taylor coefficients of a tree; env: symbol -> its jet; Bad: a pole, a parameter that moves, no value; Skip: awkward point
    draws, points, rnd      random parameters and points
Special functions enter a jet through their value, their first derivative and their differential equation (DLMF), so a test with jets also proves the
conventions of the parameters; the others through the rules of lang.py."""
import random

import mpmath as mp
import sympy as sp
from sympy import S
from sympy.printing.pycode import MpmathPrinter

from . import lang
from .lang import SF
from .signs import sign



def _guards():
    """GMP ends the whole process when a number does not fit into memory: exp(exp(1e9)), sin(exp(1e9)). mpmath's functions say OverflowError before that"""
    from mpmath import libmp
    from mpmath.libmp import libelefun as le, libmpc as lc
    if getattr(le, '_guarded', False):
        return
    le._guarded = True

    def guard(f, most):
        def g(x, *a, **k):
            if x[1] and x[2] + x[3] > most:
                if x[0] and f.__name__ == 'mpf_exp':
                    return libmp.fzero
                raise OverflowError('a number that does not fit into memory')
            return f(x, *a, **k)
        return g
    for n, most in (('mpf_exp', 10 ** 4), ('mpf_cos_sin', 10 ** 6), ('mpf_sin', 10 ** 6), ('mpf_cos', 10 ** 6), ('mpf_tan', 10 ** 6), ('mpf_cos_sin_pi', 10 ** 6), ('mpf_sin_pi', 10 ** 6), ('mpf_cos_pi', 10 ** 6),
                    ('mpf_cosh_sinh', 10 ** 4), ('mpf_cosh', 10 ** 4), ('mpf_sinh', 10 ** 4), ('mpf_tanh', 10 ** 9)):
        f = getattr(le, n, None)
        if f is None:
            continue
        g = guard(f, most)
        import sympy.core.evalf as e1
        import sympy.core.numbers as e2
        for m in (le, lc, libmp, e1, e2):
            if getattr(m, n, None) is f:
                setattr(m, n, g)
    ctx = mp.mp
    for n in 'exp cos sin tan cosh sinh tanh cospi sinpi'.split():
        a, b = [getattr(libmp, p + {'cospi': 'cos_pi', 'sinpi': 'sin_pi'}.get(n, n), None) for p in ('mpf_', 'mpc_')]
        if a and b:
            f = ctx._wrap_libmp_function(a, b, getattr(getattr(libmp, 'MPIntervalContext', None), 'x', None))
            f.__doc__ = getattr(getattr(ctx, n), '__doc__', None)
            setattr(ctx, n, f)
            if hasattr(mp, n):
                setattr(mp, n, f)


_guards()
ERR = (ZeroDivisionError, ValueError, OverflowError, TypeError, mp.mp.NoConvergence, ArithmeticError)


# ---------------------------------------------------------------- the table
_wc = {}
def _theta(u, m):
    """sn, cn, dn in doubles by theta series (DLMF 22.2)"""
    import cmath, math
    real = not isinstance(u, complex) and not isinstance(m, complex)
    def agm(a, b):
        for _ in range(60):
            if abs(a-b) < 1e-15*abs(a): break
            c = cmath.sqrt(a*b); a = (a+b)/2; b = c if abs(a-c) <= abs(a+c) else -c
        return a
    K, L = cmath.pi/2/agm(1, cmath.sqrt(1-m)), cmath.pi/2/agm(1, cmath.sqrt(m))
    tau = 1j*L/K; q = cmath.exp(1j*cmath.pi*tau); z = cmath.pi*u/(2*K); sg = 1
    n = round(z.imag/(math.pi*tau.imag)); z -= n*cmath.pi*tau; sg = -1 if n % 2 else 1
    z -= 2*math.pi*round(z.real/(2*math.pi))
    N = range(0, 14); r = cmath.exp(1j*cmath.pi*tau/4)
    t1 = 2*r*sum((-1)**k*q**(k*k+k)*cmath.sin((2*k+1)*z) for k in N); t2 = 2*r*sum(q**(k*k+k)*cmath.cos((2*k+1)*z) for k in N)
    t3 = 1+2*sum(q**(k*k)*cmath.cos(2*k*z) for k in N if k); t4 = 1+2*sum((-1)**k*q**(k*k)*cmath.cos(2*k*z) for k in N if k)
    o2 = 2*r*sum(q**(k*k+k) for k in N); o3 = 1+2*sum(q**(k*k) for k in N if k); o4 = 1+2*sum((-1)**k*q**(k*k) for k in N if k)
    o = (o3/o2*t1/t4, sg*o4/o2*t2/t4, sg*o4/o3*t3/t4)
    return tuple(v.real for v in o) if real else o


_nomes, _last = {}, {}


def _sncndn(u, m):
    """sn, cn, dn for mpmath numbers, all three from one set of theta series (DLMF 20.2, 22.2)"""
    key = (mp.mp.prec, u, m)
    if key in _last:
        return _last[key]
    out_real = isinstance(u, mp.mpf) and isinstance(m, mp.mpf) and 0 < m < 1
    with mp.extraprec(50):
        k = (mp.mp.prec, m)
        if k not in _nomes:
            if len(_nomes) > 300:
                _nomes.clear()
            K, L = mp.ellipk(m), mp.ellipk(1 - m)
            tau = mp.mpc(0, 1) * L / K
            q = mp.expjpi(tau)
            o = None
            if abs(q) < .7:
                eps, o2, o3, o4, j = mp.mpf(2) ** -mp.mp.prec, mp.mpf(1), mp.mpf(1), mp.mpf(1), 1
                pw = []                                 # q^(j^2), q^(j^2+j)
                while True:
                    a, b = q ** (j * j), q ** (j * j + j)
                    pw.append((a, b))
                    o2, o3, o4 = o2 + b, o3 + 2 * a, o4 + 2 * (-1) ** j * a
                    if abs(a) < eps:
                        break
                    j += 1
                o = (o2, o3, o4, pw)
            _nomes[k] = K, tau, o
        K, tau, o = _nomes[k]
        if o is None:                                   # m very close to 1
            r = tuple(mp.ellipfun(n, u, m=m) for n in ('sn', 'cn', 'dn'))
        else:
            o2, o3, o4, pw = o
            z = mp.pi * u / (2 * K)
            n = int(mp.nint(mp.im(z) / (mp.pi * mp.im(tau))))
            z, sg = z - n * mp.pi * tau, -1 if n % 2 else 1
            w = mp.expj(z)
            v = 1 / w
            w2, v2 = w * w, v * v
            c1, d1, c2, d2 = w, v, mp.mpf(1), mp.mpf(1)
            t1, t2, t3, t4, g = w - v, w + v, mp.mpf(1), mp.mpf(1), 1
            for a, b in pw:
                g = -g
                c1, d1, c2, d2 = c1 * w2, d1 * v2, c2 * w2, d2 * v2
                t1, t2 = t1 + g * b * (c1 - d1), t2 + b * (c1 + d1)
                e = a * (c2 + d2)
                t3, t4 = t3 + e, t4 + g * e
            t1, t2 = t1 / mp.mpc(0, 1), t2                # both without 2 q^(1/4) / 2; theta_2(0) = 2 q^(1/4) o2
            r = (o3 / o2 * t1 / 2 / t4, sg * o4 / o2 * t2 / 2 / t4, sg * o4 / o3 * t3 / t4)
            if out_real:
                r = tuple(mp.re(t) for t in r)
    r = tuple(+t for t in r)
    if len(_last) > 200:
        _last.clear()
    _last[key] = r
    return r


def table(ctx):
    isfp = ctx is mp.fp
    def re0(z):
        return ctx.im(z) == 0
    def sncndn(u, m):
        u, m = ctx.convert(u), ctx.convert(m)
        if re0(u): u = ctx.re(u)
        if re0(m): m = ctx.re(m)
        if m == 0: return ctx.sin(u), ctx.cos(u), ctx.mpf(1)
        if m == 1: return ctx.tanh(u), 1/ctx.cosh(u), 1/ctx.cosh(u)
        if re0(u) and re0(m):
            if m > 1:                                   # DLMF 22.17(i)
                k = ctx.sqrt(m); s, c, d = sncndn(k*u, 1/m); return s/k, d, c
            if m < 0:                                   # DLMF 22.17(i)
                f = ctx.sqrt(1-m); s, c, d = sncndn(u*f, -m/(1-m)); return s/d/f, c/d, 1/d
        return _theta(u, m) if isfp else _sncndn(u, m)
    def wroots(g2, g3):
        key = (isfp, ctx.prec, g2, g3)
        if key not in _wc:
            if len(_wc) > 500: _wc.clear()
            if isfp:
                a, b = complex(g2)/4, complex(g3)/4; s = abs(a)**.5+abs(b)**(1/3); r = [s*(.4+.9j)**k for k in range(3)]
                for _ in range(200):                # Durand-Kerner for t^3-a t-b
                    o = list(r)
                    for i in range(3): r[i] -= (r[i]**3-a*r[i]-b)/((r[i]-r[i-1])*(r[i]-r[i-2]) or 1e-30)
                    if max(abs(u-v) for u, v in zip(o, r)) < 1e-15*s: break
                r = [z.real if abs(z.imag) < 1e-10*s else z for z in r]
            else: r = ctx.polyroots([4, 0, -g2, -g3], maxsteps=500, extraprec=ctx.prec+60)
            eps = 1e-9 if isfp else ctx.mpf(10)**(-ctx.dps//2)
            _wc[key] = sorted(r, key=lambda z: (bool(abs(ctx.im(z)) > eps), float(ctx.re(z))))
        return _wc[key]
    def wp(z, g2, g3, d=0):
        z, g2, g3 = map(ctx.convert, (z, g2, g3))
        if g2 == 0 and g3 == 0: return 1/z**2 if not d else -2/z**3
        e3, e2, e1 = wroots(g2, g3)
        w = ctx.sqrt(ctx.mpc(e1-e3)); s, c, dn = sncndn(z*w, (e2-e3)/(e1-e3))
        v = e3 + (e1-e3)/s**2 if not d else -2*w**3*c*dn/s**3
        return ctx.re(v) if re0(z) and re0(g2) and re0(g3) else v
    def atan2(a, b):
        a, b = ctx.convert(a), ctx.convert(b)
        if abs(ctx.im(a)) + abs(ctx.im(b)) > 1e-12 * (abs(a) + abs(b)): raise ValueError('atan2 of complex numbers')
        return ctx.atan2(ctx.re(a), ctx.re(b))
    def epi(n, *a): return ctx.ellippi(n, a[0]) if len(a) == 1 else ctx.ellippi(n, a[0], a[1])
    if isfp:
        class _Q:                                       # what fp lacks is done by mp at 17 digits
            def __getattr__(s, n):
                f = getattr(mp.fp, n, None)
                if f is not None and n not in ('ellipe', 'ellippi'): return f
                g = getattr(mp.mp, n)
                def h(*a, **k):
                    with mp.workdps(17): v = mp.mpmathify(g(*a, **k))
                    return float(v) if isinstance(v, mp.mpf) else complex(v)
                return h
        ctx = _Q()
    d = {
        'jacobisn': lambda u, m: sncndn(u, m)[0], 'jacobicn': lambda u, m: sncndn(u, m)[1], 'jacobidn': lambda u, m: sncndn(u, m)[2],
        'weierstrassp': lambda z, a, b: wp(z, a, b), 'weierstrasspprime': lambda z, a, b: wp(z, a, b, 1),
        'ellippi': epi, 'ellippiinc': epi, 'ellipf': ctx.ellipf, 'ellipe': ctx.ellipe, 'ellipeinc': ctx.ellipe, 'ellipk': ctx.ellipk,
        'hyper': lambda ap, bq, z: ctx.hyper(list(ap), list(bq), z), 'hyp2f1': ctx.hyp2f1, 'hyp1f1': ctx.hyp1f1, 'hyp0f1': ctx.hyp0f1,
        'acot': lambda z: ctx.atan(1/z) if z != 0 else ctx.pi/2, 'acoth': lambda z: ctx.atanh(1/z), 'asec': lambda z: ctx.acos(1/z),
        'acsc': lambda z: ctx.asin(1/z), 'asech': lambda z: ctx.acosh(1/z), 'acsch': lambda z: ctx.asinh(1/z),
        'whittakerm': ctx.whitm, 'whittakerw': ctx.whitw, 'hyperu': ctx.hyperu, 'pcfd': ctx.pcfd,
        'expint': ctx.expint, 'abs': abs, 'uppergamma': lambda a, z: ctx.gammainc(a, z), 'lowergamma': lambda a, z: ctx.gammainc(a, 0, z),
        'lambertw': lambda *a: ctx.lambertw(a[-1], int(ctx.re(a[0])) if len(a) > 1 else 0), 'polylog': ctx.polylog,
        'airyaiprime': lambda z: ctx.airyai(z, derivative=1), 'airybiprime': lambda z: ctx.airybi(z, derivative=1),
        'sign': ctx.sign, 're': ctx.re, 'im': ctx.im, 'conj': ctx.conj, 'floor': ctx.floor, 'ceiling': ctx.ceil,
        'sec': lambda z: 1/ctx.cos(z), 'csc': lambda z: 1/ctx.sin(z), 'cot': lambda z: ctx.cos(z)/ctx.sin(z), 'sech': lambda z: 1/ctx.cosh(z),
        'csch': lambda z: 1/ctx.sinh(z), 'coth': lambda z: ctx.cosh(z)/ctx.sinh(z), 'atan2': atan2,
        'digamma': ctx.digamma, 'polygamma': lambda n, z: ctx.psi(int(n), z), 'legendrep': ctx.legendre,
        'laguerre': ctx.laguerre, 'gegenbauer': ctx.gegenbauer, 'jacobip': ctx.jacobi, 'chebyshevt': ctx.chebyt, 'chebyshevu': ctx.chebyu,
        'legendreq': lambda n, z: legendre('legendreq', n, 0, z), 'assoclegendrep': lambda n, m, z: legendre('assoclegendrep', n, m, z),
        'assoclegendreq': lambda n, m, z: legendre('assoclegendreq', n, m, z), 'zeta': ctx.zeta, 'lerchphi': ctx.lerchphi, 'appellf1': ctx.appellf1,
        'struveh': ctx.struveh, 'struvel': ctx.struvel, 'Ei': ctx.ei, 'li': ctx.li, 'Si': ctx.si, 'Ci': ctx.ci, 'Shi': ctx.shi, 'Chi': ctx.chi,
    }
    for n in ('sqrt exp log sin cos tan sinh cosh tanh asin acos atan asinh acosh atanh gamma loggamma beta erf erfc erfi fresnels fresnelc '
              'besselj bessely besseli besselk hankel1 hankel2 airyai airybi hermite').split():
        d[n] = getattr(ctx, n)
    if ctx is mp.mp:
        d['exp'] = safe_exp
    for n in ('heung', 'heunc'):
        d[n] = lambda *a, n=n: value(n, [mp.mpmathify(t) for t in a[:-1]], mp.mpmathify(a[-1]))[0]
    for n in ('mathieuc', 'mathieus'):
        d[n] = lambda a, q, z, n=n: mathieu(n, mp.mpmathify(a), mp.mpmathify(q), [mp.mpmathify(z)], 1)[0]
    return d


def safe_exp(z):
    """exp(exp(1e9)) would end the whole process inside GMP"""
    if z and mp.isfinite(z) and mp.mag(z) > 26:
        if mp.im(z) == 0 and mp.re(z) < 0:
            return mp.mpf(0)
        raise OverflowError('exp of a huge number')
    return mp.exp(z)


def legendre(name, n, m, z):
    """Ferrers functions on the cut, the others outside (DLMF 14.3)"""
    ty = 2 if mp.im(z) == 0 and abs(mp.re(z)) < 1 else 3
    return (mp.legenp if name.endswith('p') else mp.legenq)(n, m, z, type=ty)


_zeros = {}


def roots_of(cs):
    """zeros of a polynomial, highest coefficient first; real ones are real numbers"""
    cs = [mp.mpmathify(c) for c in cs]
    while cs and cs[0] == 0:
        cs = cs[1:]
    key = (mp.mp.prec, tuple(cs))
    if key not in _zeros:
        if len(_zeros) > 300:
            _zeros.clear()
        _zeros[key] = mp.polyroots(cs, maxsteps=400, extraprec=2 * mp.mp.prec + 100)
    r = _zeros[key]
    return [mp.re(z) if abs(mp.im(z)) < mp.mpf(10) ** (-mp.mp.dps * 3 // 4) * (1 + abs(z)) else z for z in r]


def _rootsum(cs, f):
    """sum of f over the roots; a real sum is given back as a real number"""
    s = mp.fsum(f(z) for z in roots_of(cs))
    return mp.re(s) if abs(mp.im(s)) < mp.mpf(10) ** (-mp.mp.dps * 3 // 4) * abs(s) else s


def _rootsum_fp(cs, f):
    with mp.workdps(20):
        r = [float(z) if isinstance(z, mp.mpf) else complex(z) for z in roots_of(cs)]
    s = sum(f(z) for z in r)
    return s.real if isinstance(s, complex) and abs(s.imag) < 1e-13 * abs(s) else s


_seen = {}


def _rootof(cs, k):
    """order of SPEC section 1: real roots ascending, then the others by real and by imaginary part"""
    key = (mp.mp.prec, tuple(cs))
    if key not in _seen:
        if len(_seen) > 200:
            _seen.clear()
        r, eps = roots_of(cs), mp.mpf(10) ** (-mp.mp.dps // 2)
        real, rest = sorted(z for z in r if isinstance(z, mp.mpf)), sorted((z for z in r if not isinstance(z, mp.mpf)), key=lambda z: mp.re(z))
        for i in range(1, len(rest)):               # equal real parts up to rounding
            j = i
            while j and abs(mp.re(rest[j]) - mp.re(rest[j - 1])) < eps * (1 + abs(rest[j])) and mp.im(rest[j]) < mp.im(rest[j - 1]):
                rest[j], rest[j - 1] = rest[j - 1], rest[j]
                j -= 1
        _seen[key] = real + rest
    return _seen[key][k]


def _rootof_fp(cs, k):
    with mp.workdps(20):
        z = _rootof(cs, k)
        return float(z) if isinstance(z, mp.mpf) else complex(z)


def _module(ctx):
    """names for lambdify: the class names of both sets of heads"""
    T, fp = table(ctx), ctx is mp.fp
    d = {'pi': +ctx.pi if fp else ctx.pi, 'E': +ctx.e if fp else ctx.e, 'EulerGamma': ctx.euler, 'Catalan': ctx.catalan, 'I': ctx.mpc(0, 1), 'mpf': ctx.mpf,
         'mpc': ctx.mpc, 'ln': ctx.log, 'rootsum_': _rootsum_fp if fp else _rootsum, 'rootof_': _rootof_fp if fp else _rootof, 'hyperpfq': T['hyper'], 'Abs': abs, 'conjugate': T['conj'], 'legendre': T['legendrep'],
         'assoc_laguerre': T['laguerre'], 'elliptic_k': T['ellipk'], 'elliptic_f': T['ellipf'], 'elliptic_e': T['ellipe'], 'elliptic_pi': T['ellippi'],
         'LambertW': lambda z, k=0: ctx.lambertw(z, int(ctx.re(k)))}
    for n, f in T.items():
        d.setdefault(n, f)
        if n in lang.RULES:
            d['sf_' + n] = f
    return d


# ---------------------------------------------------------------- jets
class Bad(Exception):
    pass


class Skip(ValueError):
    """the point is numerically awkward, not wrong"""


# ---------- jets: list of Taylor coefficients ----------
def jmul(a, b):
    n = len(a)
    return [mp.fsum(a[j] * b[i - j] for j in range(i + 1)) for i in range(n)]


def jinv(a):
    if a[0] == 0:
        raise Bad('pole')
    n = len(a)
    r = [1 / a[0]]
    for i in range(1, n):
        r.append(-mp.fsum(a[j] * r[i - j] for j in range(1, i + 1)) / a[0])
    return r


def jexp(a, v=None):
    r = [safe_exp(a[0]) if v is None else v]
    for i in range(1, len(a)):
        r.append(mp.fsum(j * a[j] * r[i - j] for j in range(1, i + 1)) / i)
    return r


def jint(d, v):
    return [v] + [d[i] / (i + 1) for i in range(len(d) - 1)]


def jder(a):
    return [(i + 1) * a[i + 1] for i in range(len(a) - 1)] + [mp.mpf(0)]


def jlog(a):
    if a[0] == 0:
        raise Bad('log0')
    q = jmul(jder(a), jinv(a))
    return jint(q, mp.log(a[0]))


def jpow(a, e):
    n = len(a)
    if e == int(mp.re(e)) and mp.im(e) == 0 and 0 <= mp.re(e) <= 60:
        k = int(mp.re(e))
        r = [mp.mpf(1)] + [mp.mpf(0)] * (n - 1)
        b = a
        while k:
            if k & 1:
                r = jmul(r, b)
            k >>= 1
            if k:
                b = jmul(b, b)
        return r
    if a[0] == 0:
        raise Bad('pow0')
    r = [mp.power(a[0], e)]
    for i in range(1, n):
        r.append(mp.fsum((e * j - (i - j)) * a[j] * r[i - j] for j in range(1, i + 1)) / (i * a[0]))
    return r


def jsincos(a):
    s, c = [mp.sin(a[0])], [mp.cos(a[0])]
    for i in range(1, len(a)):
        s.append(mp.fsum(j * a[j] * c[i - j] for j in range(1, i + 1)) / i)
        c.append(-mp.fsum(j * a[j] * s[i - j] for j in range(1, i + 1)) / i)
    return s, c


def compose(F, g):
    """F: Taylor coefficients at g[0]."""
    n = len(g)
    h = [mp.mpf(0)] + list(g[1:])
    r = [F[n - 1]] + [mp.mpf(0)] * (n - 1)
    for k in range(n - 2, -1, -1):
        r = jmul(r, h)
        r[0] += F[k]
    return r


def ode_taylor(P, z0, f0, f1, n):
    """Taylor coefficients at z0 of the solution of P2 F''+P1 F'+P0 F=0, P = lists of coefficients in z."""
    def shift(p):
        return [mp.fsum(p[j] * mp.binomial(j, i) * z0 ** (j - i) for j in range(i, len(p))) for i in range(len(p))]
    P0, P1, P2 = [shift(p) for p in P]
    if abs(P2[0]) < mp.mpf(10) ** (-mp.mp.dps * 3 // 4):
        raise Skip('singular')
    c = [f0, f1]
    for k in range(0, n - 1):
        s = mp.mpf(0)
        for i in range(1, len(P2)):
            m = k - i + 2
            if m >= 2:
                s += P2[i] * m * (m - 1) * c[m]
        for i in range(len(P1)):
            m = k - i + 1
            if m >= 1:
                s += P1[i] * m * c[m]
        for i in range(len(P0)):
            m = k - i
            if m >= 0:
                s += P0[i] * c[m]
        c.append(-s / (P2[0] * (k + 2) * (k + 1)))
    return c[:n]


# ---------- equations and values ----------
def eq_of(name, a):
    o = mp.mpf(1)
    if name in ('besselj', 'bessely', 'hankel1', 'hankel2'):
        return [[-a[0] ** 2, 0, o], [0, o], [0, 0, o]]
    if name in ('besseli', 'besselk'):
        return [[-a[0] ** 2, 0, -o], [0, o], [0, 0, o]]
    if name in ('airyai', 'airybi'):
        return [[0, -o], [0], [o]]
    if name in ('legendrep', 'legendreq'):
        n = a[0]
        return [[n * (n + 1)], [0, -2 * o], [o, 0, -o]]
    if name in ('assoclegendrep', 'assoclegendreq'):
        n, m = a
        return [[n * (n + 1) - m * m, 0, -n * (n + 1)], [0, -2 * o, 0, 2 * o], [o, 0, -2 * o, 0, o]]
    if name == 'hyp2f1':
        A, B, C = a
        return [[-A * B], [C, -(A + B + 1)], [0, o, -o]]
    if name in ('hyp1f1', 'hyperu'):
        A, B = a
        return [[-A], [B, -o], [0, o]]
    if name == 'hyp0f1':
        return [[-o], [a[0]], [0, o]]
    if name in ('whittakerm', 'whittakerw'):
        k, m = a
        return [[mp.mpf(1) / 4 - m * m, k, -mp.mpf(1) / 4], [0], [0, 0, o]]
    if name == 'pcfd':
        return [[a[0] + mp.mpf(1) / 2, 0, -mp.mpf(1) / 4], [0], [o]]
    if name == 'heung':
        t, q, al, be, ga, de = a
        ep = al + be + 1 - ga - de
        return [[-q, al * be],
                [ga * t, -ga * (1 + t) - de * t - ep, ga + de + ep],
                [0, t, -(1 + t), o]]
    if name == 'heunc':
        q, al, ga, de, ep = a
        return [[-q, al], [-ga, ga + de - ep, ep], [0, -o, o]]
    raise Bad('no equation for ' + name)


def heun_value(P, sing, z):
    """The solution analytic at 0 with value 1, continued along a path that keeps away from singular points."""
    P0, P1, P2 = P
    N = int(mp.mp.dps * 3.4) + 20
    # Frobenius series at 0 with exponent 0
    c = [mp.mpf(1)]
    for k in range(0, 3 * N):
        s = mp.mpf(0)
        for i in range(len(P0)):
            if 0 <= k - i:
                s += P0[i] * c[k - i]
        for i in range(1, len(P1)):
            m = k + 1 - i
            if m >= 1:
                s += P1[i] * m * c[m]
        for i in range(2, len(P2)):
            m = k + 2 - i
            if m >= 2:
                s += P2[i] * m * (m - 1) * c[m]
        d = (k + 1) * (P1[0] + P2[1] * k)
        if d == 0:
            raise Bad('gamma')
        c.append(-s / d)
    rad = min(abs(s) for s in sing)

    def ev(c, h):
        f = mp.polyval(c[::-1], h)
        d = mp.polyval([i * c[i] for i in range(len(c) - 1, 0, -1)], h)
        return f, d
    if abs(z) < 0.55 * rad:
        return ev(c, z)
    z = mp.mpc(z)
    sgn = 1 if mp.im(z) >= 0 else -1
    # first step into the disc, then small steps on a bow through the half plane
    u = z / abs(z) if abs(mp.im(z)) > 0.3 * abs(z) else mp.expjpi(sgn * mp.mpf('0.3')) * (1 if mp.re(z) > 0 else -1) ** 1
    if mp.re(z) < 0 and abs(mp.im(z)) <= 0.3 * abs(z):
        u = mp.expjpi(sgn * mp.mpf('0.7'))
    cur = u * rad * mp.mpf('0.5')
    f, d = ev(c, cur)
    mid = u * abs(z)
    for target in (mid, z):
        for _ in range(400):
            if cur == target:
                break
            r = min([abs(cur)] + [abs(cur - s) for s in sing])
            h = target - cur
            if abs(h) > r / 2:
                h = h / abs(h) * r / 2
                nxt = cur + h
            else:
                nxt = target
            t = ode_taylor(P, cur, f, d, N)
            f, d = ev(t, nxt - cur)
            cur = nxt
        else:
            raise Skip('path')
    return f, d


def value(name, a, z):
    """(F(z), F'(z))"""
    if name == 'besselj':
        f = mp.besselj(a[0], z)
        return f, mp.besselj(a[0] - 1, z) - a[0] / z * f
    if name == 'bessely':
        f = mp.bessely(a[0], z)
        return f, mp.bessely(a[0] - 1, z) - a[0] / z * f
    if name == 'besseli':
        f = mp.besseli(a[0], z)
        return f, mp.besseli(a[0] - 1, z) - a[0] / z * f
    if name == 'besselk':
        f = mp.besselk(a[0], z)
        return f, -mp.besselk(a[0] - 1, z) - a[0] / z * f
    if name == 'airyai':
        return mp.airyai(z), mp.airyai(z, derivative=1)
    if name == 'airybi':
        return mp.airybi(z), mp.airybi(z, derivative=1)
    if name == 'hyp2f1':
        A, B, C = a
        return mp.hyp2f1(A, B, C, z), A * B / C * mp.hyp2f1(A + 1, B + 1, C + 1, z)
    if name == 'hyp1f1':
        A, B = a
        return mp.hyp1f1(A, B, z), A / B * mp.hyp1f1(A + 1, B + 1, z)
    if name == 'hyperu':
        A, B = a
        return mp.hyperu(A, B, z), -A * mp.hyperu(A + 1, B + 1, z)
    if name == 'hyp0f1':
        return mp.hyp0f1(a[0], z), mp.hyp0f1(a[0] + 1, z) / a[0]
    if name == 'whittakerm':
        k, m = a
        A, B = mp.mpf(1) / 2 + m - k, 1 + 2 * m
        w = mp.exp(-z / 2) * mp.power(z, mp.mpf(1) / 2 + m)
        F, F1 = value('hyp1f1', (A, B), z)
        return w * F, w * ((-mp.mpf(1) / 2 + (mp.mpf(1) / 2 + m) / z) * F + F1)
    if name == 'whittakerw':
        k, m = a
        A, B = mp.mpf(1) / 2 + m - k, 1 + 2 * m
        w = mp.exp(-z / 2) * mp.power(z, mp.mpf(1) / 2 + m)
        F, F1 = value('hyperu', (A, B), z)
        return w * F, w * ((-mp.mpf(1) / 2 + (mp.mpf(1) / 2 + m) / z) * F + F1)
    if name == 'pcfd':
        f = mp.pcfd(a[0], z)
        return f, z / 2 * f - mp.pcfd(a[0] + 1, z)
    if name in ('legendrep', 'legendreq', 'assoclegendrep', 'assoclegendreq'):
        n = a[0]
        m = a[1] if len(a) > 1 else mp.mpf(0)
        f, g = legendre(name, n, m, z), legendre(name, n - 1, m, z)
        return f, (n * z * f - (n + m) * g) / (z * z - 1)
    if name == 'heung':
        return heun_value(eq_of(name, a), [mp.mpf(1), a[0]], z)
    if name == 'heunc':
        return heun_value(eq_of(name, a), [mp.mpf(1)], z)
    raise Bad('no value for ' + name)


def mathieu(name, a, q, g, n):
    """w''+(a-2q cos 2z)w=0 from z=0, Taylor steps (DLMF 28.2)."""
    z = g[0]
    f, d = (mp.mpf(1), mp.mpf(0)) if name == 'mathieuc' else (mp.mpf(0), mp.mpf(1))
    N = int(mp.mp.dps * 1.5) + 15

    def tay(z0, f, d, N):
        w = [f, d]
        cs = [mp.mpf(0)] * N
        c0, s0 = mp.cos(2 * z0), mp.sin(2 * z0)
        for i in range(N):
            cs[i] = [c0, -s0, -c0, s0][i % 4] * mp.mpf(2) ** i / mp.factorial(i)
        for k in range(N - 2):
            s = a * w[k] - 2 * q * mp.fsum(cs[j] * w[k - j] for j in range(k + 1))
            w.append(-s / ((k + 1) * (k + 2)))
        return w
    st = max(1, int(mp.ceil(abs(z) / mp.mpf('0.6'))))
    if st > 60:
        raise Skip('far')
    h = z / st
    for i in range(st):
        w = tay(h * i, f, d, N)
        f = mp.polyval(w[::-1], h)
        d = mp.polyval([i2 * w[i2] for i2 in range(len(w) - 1, 0, -1)], h)
    return compose(tay(z, f, d, max(n, 3))[:n], g)


def jet(e, env, n, memo):
    """Taylor jet of length n of the tree e; env: symbol -> jet."""
    if e in memo:
        return memo[e]
    r = _jet(e, env, n, memo)
    for t in r:
        if not mp.isfinite(t):
            raise Bad('inf')
    memo[e] = r
    return r


def const(v, n):
    return [mp.mpmathify(v)] + [mp.mpf(0)] * (n - 1)


def _jet(e, env, n, memo):
    if e.is_Symbol:
        if e not in env:
            raise Bad('unknown symbol %s' % e)
        return env[e]
    if e.is_Number:
        if e.is_Rational:
            return const(mp.mpf(e.p) / e.q, n)
        return const(e._to_mpmath(mp.mp.prec), n)
    if e.is_NumberSymbol:
        return const(e._to_mpmath(mp.mp.prec), n)
    if e is S.ImaginaryUnit:
        return const(mp.mpc(0, 1), n)
    J = lambda t: jet(t, env, n, memo)
    if e.is_Add:
        js = [J(a) for a in e.args]
        return [mp.fsum(j[i] for j in js) for i in range(n)]
    if e.is_Mul:
        r = J(e.args[0])
        for a in e.args[1:]:
            r = jmul(r, J(a))
        return r
    if e.is_Pow:
        b, x = e.args
        if b is S.Exp1:
            return jexp(J(x))
        jx = J(x)
        if all(t == 0 for t in jx[1:]):
            jb = J(b)
            if x.is_Integer and x < 0:
                return jinv(jpow(jb, -jx[0]))
            return jpow(jb, jx[0])
        return jexp(jmul(jx, jlog(J(b))))
    f = e.func
    if f is sp.exp:
        return jexp(J(e.args[0]))
    if f is antider:
        return _antider(e, env, n, memo)
    if isinstance(e, sp.Integral) and len(e.limits) == 1 and len(e.limits[0]) == 3:
        return jquad(e, env, n, memo)
    if isinstance(e, (sp.Integral, sp.Derivative, sp.Subs)):
        raise Bad('undone')
    if not e.args:
        raise Bad('atom')
    if isinstance(e, sp.Piecewise):
        for v, c in e.args:
            if holds(c, env, n, memo):
                return J(v)
        raise Bad('piecewise')
    if f.__name__ in ('rootsum', 'rsum'):
        return jroots(e, env, n)
    if f.__name__ == 'rootof':
        cs = [J(c) for c in sp.Poly(e.args[0], e.args[1]).all_coeffs()]
        if any(v != 0 for c in cs for v in c[1:]):
            raise Bad('a root that moves')
        return const(_rootof([c[0] for c in cs], int(e.args[2])), n)
    if f in (sp.re, sp.im):
        g = J(e.args[0])
        if any(mp.im(t) != 0 for t in g[1:]):
            raise Bad('parts of a complex function')
        return const((mp.re if f is sp.re else mp.im)(g[0]), n) if all(t == 0 for t in g[1:]) else g if f is sp.re else const(0, n)
    g = J(e.args[-1])
    zero = all(t == 0 for t in g[1:])
    if f is sp.log:
        return jlog(g)
    if f is sp.sin:
        return jsincos(g)[0]
    if f is sp.cos:
        return jsincos(g)[1]
    if f is sp.tan:
        s, c = jsincos(g)
        return jmul(s, jinv(c))
    if f is sp.cot:
        s, c = jsincos(g)
        return jmul(c, jinv(s))
    if f is sp.sec:
        return jinv(jsincos(g)[1])
    if f is sp.csc:
        return jinv(jsincos(g)[0])
    if f in (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch):
        a, b = jexp(g), jexp([-t for t in g])
        s = [(u - v) / 2 for u, v in zip(a, b)]
        c = [(u + v) / 2 for u, v in zip(a, b)]
        if f is sp.sinh:
            return s
        if f is sp.cosh:
            return c
        if f is sp.tanh:
            return jmul(s, jinv(c))
        if f is sp.coth:
            return jmul(c, jinv(s))
        return jinv(c if f is sp.sech else s)
    if f is sp.Abs:
        if any(mp.im(t) != 0 for t in g):
            if zero:
                return const(abs(g[0]), n)
            raise Bad('abs complex')
        return g if mp.re(g[0]) > 0 else [-t for t in g]
    if f is sp.sign:
        if mp.im(g[0]) != 0 or g[0] == 0:
            raise Bad('sign')
        return const(1 if mp.re(g[0]) > 0 else -1, n)
    one = const(1, n)
    dg = jder(g)

    def prim(phi, v):
        return jint(jmul(phi, dg), v)
    if f in (sp.atan, sp.acot, sp.asin, sp.acos, sp.atanh, sp.acoth, sp.asinh, sp.acosh):
        g2 = jmul(g, g)
        if f in (sp.atan, sp.acot):
            q = jinv([u + v for u, v in zip(one, g2)])
            if f is sp.atan:
                return prim(q, mp.atan(g[0]))
            return prim([-t for t in q], mp.atan(1 / g[0]))
        if f in (sp.atanh, sp.acoth):
            q = jinv([u - v for u, v in zip(one, g2)])
            return prim(q, mp.atanh(g[0]) if f is sp.atanh else mp.atanh(1 / g[0]))
        if f in (sp.asin, sp.acos):
            w = jpow([u - v for u, v in zip(one, g2)], mp.mpf(1) / 2)
            v = mp.asin(g[0]) if f is sp.asin else mp.acos(g[0])
            c0 = mp.cos(v) if f is sp.asin else mp.sin(v)
            if abs(c0 + w[0]) < abs(c0 - w[0]):   # on a cut: the side of the value
                w = [-t for t in w]
            q = jinv(w)
            return prim(q if f is sp.asin else [-t for t in q], mp.asin(g[0]) if f is sp.asin else mp.acos(g[0]))
        if f is sp.asinh:
            return prim(jinv(jpow([u + v for u, v in zip(one, g2)], mp.mpf(1) / 2)), mp.asinh(g[0]))
        a = jpow([t - (1 if i == 0 else 0) for i, t in enumerate(g)], mp.mpf(1) / 2)
        b = jpow([t + (1 if i == 0 else 0) for i, t in enumerate(g)], mp.mpf(1) / 2)
        return prim(jinv(jmul(a, b)), mp.acosh(g[0]))
    name, args = lang.word(e)
    if name == 'hyper':
        pa = [J(t)[0] for t in args[0].args]
        pb = [J(t)[0] for t in args[1].args]
        F = []
        c = mp.mpf(1)
        for i in range(n):
            F.append(c * mp.hyper([t + i for t in pa], [t + i for t in pb], g[0]) / mp.factorial(i))
            for t in pa:
                c *= t + i
            for t in pb:
                c /= t + i
        return compose(F, g)
    if name in ('hyp0f1', 'hyp1f1', 'hyp2f1') and abs(g[0]) < mp.mpf('1e-3'):         # 0 is a singular point of their equation, not of the functions
        k = {'hyp0f1': 0, 'hyp1f1': 1, 'hyp2f1': 2}[name]
        pa, pb = [J(t)[0] for t in args[:k]], [J(t)[0] for t in args[k:-1]]
        F, c = [], mp.mpf(1)
        for i in range(n):
            F.append(c * mp.hyper([t + i for t in pa], [t + i for t in pb], g[0]) / mp.factorial(i))
            for t in pa:
                c *= t + i
            for t in pb:
                c /= t + i
        return compose(F, g)
    if name in RULED:
        return by_rule(e, name, args, env, n, memo)
    pr = [J(t) for t in args[:-1]]
    for p in pr:
        if any(t != 0 for t in p[1:]):
            raise Bad('parameter depends on x')
    pr = [p[0] for p in pr]
    if zero:
        # a constant
        if name in ('gamma',):
            return const(mp.gamma(g[0]), n)
    z = g[0]
    if name in ('mathieuc', 'mathieus'):
        return mathieu(name, pr[0], pr[1], g, n)
    neg = [-t for t in g]
    if name == 'erf':
        return prim([2 / mp.sqrt(mp.pi) * t for t in jexp([-t for t in jmul(g, g)])], mp.erf(z))
    if name == 'erfc':
        return prim([-2 / mp.sqrt(mp.pi) * t for t in jexp([-t for t in jmul(g, g)])], mp.erfc(z))
    if name == 'erfi':
        return prim([2 / mp.sqrt(mp.pi) * t for t in jexp(jmul(g, g))], mp.erfi(z))
    if name == 'Ei':
        return prim(jmul(jexp(g), jinv(g)), mp.ei(z))
    if name == 'li':
        return prim(jinv(jlog(g)), mp.li(z))
    if name == 'Si':
        return prim(jmul(jsincos(g)[0], jinv(g)), mp.si(z))
    if name == 'Ci':
        return prim(jmul(jsincos(g)[1], jinv(g)), mp.ci(z))
    if name in ('Shi', 'Chi'):
        a, b = jexp(g), jexp(neg)
        s = 1 if name == 'Chi' else -1
        return prim(jmul([(u + s * v) / 2 for u, v in zip(a, b)], jinv(g)), (mp.shi if name == 'Shi' else mp.chi)(z))
    if name in ('fresnels', 'fresnelc'):
        s, c = jsincos([mp.pi / 2 * t for t in jmul(g, g)])
        return prim(s if name == 'fresnels' else c, (mp.fresnels if name == 'fresnels' else mp.fresnelc)(z))
    if name in ('uppergamma', 'lowergamma'):
        q = jmul(jpow(g, pr[0] - 1), jexp(neg))
        if name == 'uppergamma':
            return prim([-t for t in q], mp.gammainc(pr[0], z))
        return prim(q, mp.gammainc(pr[0], 0, z))
    if name == 'expint':
        return jmul(jpow(g, pr[0] - 1), prim([-t for t in jmul(jpow(g, -pr[0]), jexp(neg))], mp.gammainc(1 - pr[0], z)))
    if name == 'polylog':
        s = int(mp.re(pr[0]))
        if s == 1:
            return [-t for t in jlog([one[i] - g[i] for i in range(n)])]
        if s < 1:
            raise Bad('polylog')
        inner = _jet(SF['polylog'](sp.Integer(s - 1), args[1]), env, n, memo)
        return prim(jmul(inner, jinv(g)), mp.polylog(s, z))
    if name == 'lambertw':
        k = int(mp.re(pr[0])) if pr else 0
        w = [mp.lambertw(z, k)]
        # w' = g'/(exp(w)(1+w))
        cur = w + [mp.mpf(0)] * (n - 1)
        for i in range(1, n):
            q = jmul(dg, jinv(jmul(jexp(cur), [cur[j] + (1 if j == 0 else 0) for j in range(n)])))
            cur[i] = q[i - 1] / i
        return cur
    if name == 'airyaiprime' or name == 'airybiprime':
        fn = mp.airyai if name == 'airyaiprime' else mp.airybi
        F = ode_taylor([[0, -mp.mpf(1)], [0], [mp.mpf(1)]], z, fn(z), fn(z, derivative=1), n + 1)
        return compose([(i + 1) * F[i + 1] for i in range(n)], g)
    f0, f1 = value(name, pr, z)
    return compose(ode_taylor(eq_of(name, pr), z, f0, f1, max(n, 2))[:n], g)

RULED = ('jacobisn', 'jacobicn', 'jacobidn', 'weierstrassp', 'weierstrasspprime', 'ellippiinc', 'struveh', 'struvel', 'hankel1', 'hankel2', 'loggamma', 'digamma',
         'polygamma', 'gamma', 'ellipk', 'ellipe', 'lowergamma', 'ellipf', 'ellipeinc', 'hermite', 'laguerre', 'gegenbauer', 'jacobip', 'chebyshevt', 'chebyshevu')
_FN = {}


def by_rule(e, name, args, env, n, memo):
    """f(g(x)) from its value and the derivative rule of lang.py; the rule gives one position that may move"""
    if not _FN:
        _FN.update(table(mp.mp))
    rule = lang.RULES[name](lambda k: SF[k], args)
    J = [jet(a, env, n, memo) for a in args]
    if len(rule) != 1 or any(t != 0 for i, j in enumerate(J) if i not in rule for t in j[1:]):
        raise Bad('parameter depends on x')
    (i, d), = rule.items()
    v = mp.mpmathify(_FN[name](*[j[0] for j in J]))
    if n == 1:
        return [v]
    return jint(jmul(jet(sp.sympify(d), {k: j[:n - 1] for k, j in env.items()}, n - 1, {}), jder(J[i])[:n - 1]) + [mp.mpf(0)], v)


def holds(c, env, n, memo):
    if c in (True, S.true):
        return True
    if c in (False, S.false):
        return False
    if isinstance(c, sp.And):
        return all(holds(a, env, n, memo) for a in c.args)
    if isinstance(c, sp.Or):
        return any(holds(a, env, n, memo) for a in c.args)
    if isinstance(c, sp.Not):
        return not holds(c.args[0], env, n, memo)
    a, b = jet(c.lhs, env, n, memo)[0], jet(c.rhs, env, n, memo)[0]
    if isinstance(c, (sp.Eq, sp.Ne)):
        return (a == b) == isinstance(c, sp.Eq)
    if mp.im(a) != 0 or mp.im(b) != 0:
        raise Bad('order of complex numbers')
    return {'<': a < b, '>': a > b, '<=': a <= b, '>=': a >= b}[c.rel_op]


def jroots(e, env, n):
    """sum of g over the roots of p; the roots move when p does (Newton's method on jets)"""
    p, t, g = e.args
    cs = [jet(c, env, n, {}) for c in sp.Poly(p, t).all_coeffs()]
    out = [mp.mpf(0)] * n
    for z in roots_of([c[0] for c in cs]):
        r = const(z, n)
        if any(v != 0 for c in cs for v in c[1:]):
            k = 1
            while k < n:
                k *= 2
                a, b = [mp.mpf(0)] * n, [mp.mpf(0)] * n         # p and p' at r (Horner)
                for c in cs:
                    b = [u + v for u, v in zip(jmul(b, r), a)]
                    a = [u + v for u, v in zip(jmul(a, r), c)]
                r = [u - v for u, v in zip(r, jmul(a, jinv(b)))]
        out = [u + v for u, v in zip(out, jet(g, {**env, t: r}, n, {}))]
    eps = mp.mpf(10) ** (-mp.mp.dps * 3 // 4)
    return [mp.re(v) if abs(mp.im(v)) < eps * abs(v) else v for v in out]


def jquad(e, env, n, memo):
    """a definite integral whose upper bound moves; for tests of answers with arbitrary functions"""
    s, a, b = e.limits[0]
    A, B = jet(a, env, n, memo), jet(b, env, n, memo)
    if any(v != 0 for v in A[1:]) or any(v != 0 for k, j in env.items() if k in e.function.free_symbols and k != s for v in j[1:]):
        raise Bad('integral with a moving lower bound or integrand')
    v = mp.mpf(0) if A[0] == B[0] else mp.quad(lambda z: jet(e.function, {**env, s: const(z, 1)}, 1, {})[0], [A[0], B[0]])
    return jint(jmul(jet(e.function, {**env, s: B}, n, {}), jder(B)), v) if n > 1 else [v]


class antider(sp.Function):
    """antider(f, x): some antiderivative of f, for tests only"""
    nargs = 2


def _antider(e, env, n, memo):
    """known up to a constant, so any value will do; its derivative is the integrand"""
    import zlib
    f = e.args[0]
    return jint(jet(f, env, n, memo), mp.mpf(zlib.crc32(sp.srepr(f).encode()) % 100003 + 1000) / 90001)


# ---------------------------------------------------------------- random data
def draws(params, k, assume=None):
    r = random.Random(12345 + k)
    out = {}
    for j, p in enumerate(sorted(params, key=str)):
        v = mp.mpf(r.randint(7, 370)) / 97 + mp.sqrt(mp.mpf(r.randint(2, 50))) / 131
        if not (assume or {}).get(str(p)):
            v *= sign(k, j)
        out[p] = v
    return out


def points(k, n):
    r = random.Random(777 + k)
    out = []
    for i in range(n):
        s = [0.35, 0.8, 1.7, 4, 9][i % 5]
        v = r.uniform(-s, s)
        if abs(v) < 0.03:
            v += 0.05
        out.append(mp.mpf(v) + mp.sqrt(2) / 1000)
    return out


def rnd(rng, big=False):
    v = rng.uniform(3, 50) if big else rng.choice([rng.uniform(.1, 1), rng.uniform(.3, 2), rng.uniform(1, 5)])
    return mp.mpf(repr(round(v, 9))) * rng.choice([1, -1])

# ---------------------------------------------------------------- compiled trees
class _Doubles(MpmathPrinter):
    def _print_Rational(self, e):
        return repr(float(e))

    def _print_Integer(self, e):
        return str(e.p)

    def _print_Half(self, e):
        return '0.5'


NUM, FNUM = _module(mp.mp), _module(mp.fp)


def _sums(es):
    return [r for e in es for r in sp.sympify(e).atoms(lang.rootsum)]


def _compile(args, e, **k):
    """common subexpressions are computed once, but none that holds the bound name of a sum over roots"""
    r = _sums(e if isinstance(e, (list, tuple)) else [e])
    bound = [q.args[1] for q in r]
    return sp.lambdify(args, e, cse=(lambda es: sp.cse(es, list=False, ignore=bound)) if bound else True, **k)


def lam(args, e):
    return _compile(args, e, modules=[NUM, 'mpmath'])


def flam(args, e):
    return _compile(args, e, modules=[FNUM], printer=_Doubles({'fully_qualified_modules': False, 'inline': True, 'allow_unknown_functions': True, 'user_functions': {k: k for k in FNUM}}))


def _code(self, printer):
    p, t, g = self.args
    z = sp.Symbol('rt_%d' % (self.args[1].dummy_index if isinstance(self.args[1], sp.Dummy) else 0))
    return 'rootsum_([%s], lambda %s: %s)' % (', '.join(printer._print(c) for c in sp.Poly(p, t).all_coeffs()), z, printer._print(g.subs(t, z)))


def _code1(self, printer):
    p, t, k = self.args
    return 'rootof_([%s], %d)' % (', '.join(printer._print(c) for c in sp.Poly(p, t).all_coeffs()), int(k))


lang.rootsum._mpmathcode, lang.rootof._mpmathcode = _code, _code1
