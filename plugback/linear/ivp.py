"""Initial and boundary values for a linear equation: constants from the general solution."""
import re
import time
import sympy as sp
from .. import clock as ck
from ..check import linear_start
from ..lang import Untranslatable, parse, show, translate


impossible = []         # said by fit when the values contradict each other


def conditions(p, x):
    out = []
    y = p['function']
    for c in p['conditions']:
        l, r = c.split('=', 1)
        l = l.strip()
        m = re.match(r'^D(\d*)\(%s\)\((.*)\)$' % re.escape(y), l)
        if m:
            k, pt = int(m.group(1) or 1), m.group(2)
        else:
            m = re.match(r'^%s\((.*)\)$' % re.escape(y), l)
            if not m:
                return None
            k, pt = 0, m.group(1)
        out.append((k, parse(pt), parse(r)))
    return out


def definite(e, x, x0):
    """integrals over arbitrary functions of the problem start at the first given point (Green's function: Ince, ch. XI)"""
    s = sp.Symbol('_s')
    return e.replace(lambda u: isinstance(u, sp.Integral) and len(u.limits[0]) == 1, lambda u: sp.Integral(u.function.subs(x, s), (s, x0, x)))


def numbers(e):
    """erf(0) = 0 and the like: SymPy knows the values of its own functions"""
    def f(u):
        try:
            return translate(translate(u, 'sympy'), 'linear')
        except (Untranslatable, ValueError, TypeError):
            return u
    e = e.replace(lambda u: u.func.__name__ in ('sf_hyp0f1', 'sf_hyp1f1', 'sf_hyp2f1') and u.args[-1] == 0, lambda u: sp.S.One)
    return e.replace(lambda u: u.func.__name__.startswith('sf_') and not u.free_symbols, f)


def wronskian(d, cs, x, x0):
    """the determinant at x0 by Abel's formula, W = c exp(-int a_(n-1)/a_n), when the numbers show a simple c; else d as it is (DLMF 1.13.5)"""
    if not any(u.func.__name__.startswith('sf_') for u in d.atoms(sp.Function)):
        return d
    p = sp.cancel(sp.together(-cs[-2] / cs[-1]))
    if p.atoms(sp.Function) or not p.is_rational_function(x):
        return d
    n, q = sp.fraction(p)
    if q.has(x) and sp.degree(q, x) > 1:
        return d
    w = sp.exp(sp.integrate(p, x)).subs(x, x0)
    if w.has(sp.nan, sp.zoo, sp.oo) or w == 0:
        return d
    from ..nums import const, draws, jet, Bad
    syms, r = (d.free_symbols | w.free_symbols), None
    import mpmath as mp
    with mp.workdps(40):
        for k in range(3 if syms else 1):
            env = {s: const(v, 1) for s, v in draws(syms, k).items()}
            try:
                t = jet(d, env, 1, {})[0] / jet(w, env, 1, {})[0]
            except (Bad, ValueError, ZeroDivisionError, OverflowError):
                return d
            found = None
            for f in (sp.S.One, sp.pi, 1 / sp.pi, sp.sqrt(3), 1 / sp.sqrt(3), sp.sqrt(2), 1 / sp.sqrt(2)):
                g = t / mp.mpf(sp.N(f, 45))
                if abs(mp.im(g)) > 1e-25 * abs(g):
                    continue
                g = mp.re(g)
                for m in range(1, 25):
                    if abs(g * m - mp.nint(g * m)) < 1e-26 * (1 + abs(g)) and mp.nint(g * m) != 0:
                        found = sp.Rational(int(mp.nint(g * m)), m) * f
                        break
                if found is not None:
                    break
            if found is None or r not in (None, found):
                return d
            r = found
    return r * w


def drop_empty(e):
    return e.replace(lambda u: isinstance(u, sp.Integral) and len(u.limits[0]) == 3 and u.limits[0][1] == u.limits[0][2], lambda u: sp.S.Zero)


class Long(ck.Timeout):
    pass


def tried(f, e, sec):
    """f(e), or e when that takes too long"""
    top = ck.top()
    try:
        with ck.limit(sec, Long):
            return f(e)
    except Long:
        if top and time.time() >= top - .01:
            raise
        return e


def short(e):
    return tried(sp.simplify, e, 1.5) if sp.count_ops(e) < 40 else e


def fit(p, basis, part, x, clock, cs, rhs):
    cd = conditions(p, x)
    n = len(basis)
    if cd is None or len(cd) != n:
        return None
    from .linear import derivative
    A = sp.zeros(n, n)
    b = sp.zeros(n, 1)
    top = max(k for k, _, _ in cd)

    def ders(f):
        o = [f]
        for _ in range(top):
            o.append(derivative(o[-1], x))
        return o
    part = definite(part, x, cd[0][1])
    from .. import steady
    if n <= 4 and not any(q.has(sp.Integral) for q in [part, *basis]):
        S = [steady.attempt(lambda: steady.steady(q, x, None, p.get('assume'), more=[cd[0][1]]), 5) if q.has(sp.atan) else None for q in [part, *basis]]
        S = [q if s is None else s for s, q in zip(S, [part, *basis])]
        if S[1:] != list(basis) or S[0] != part:
            from ..check import linear
            if linear(cs, rhs, S[1:], S[0], x, npts=10, assume=p.get('assume')):
                part, basis = S[0], S[1:]
    B = [ders(f) for f in basis]
    P = ders(part)

    def at(e, v):
        r = numbers(drop_empty(e.subs(x, v)))
        if r.has(sp.nan, sp.zoo, sp.oo):
            r = sp.limit(e, x, v)
        return r
    for i, (k, pt, val) in enumerate(cd):
        for j in range(n):
            A[i, j] = short(at(B[j][k], pt))
        b[i] = short(val - at(P[k], pt))
    if A.has(sp.nan, sp.zoo, sp.oo) or b.has(sp.nan, sp.zoo, sp.oo):
        return None
    d = sp.simplify(A.det()) if not any(u.func.__name__.startswith('sf_') for u in A.atoms(sp.Function)) else A.det()
    if n == 2 and len(cs) == 3 and cd[0][1] == cd[1][1] and {k for k, _, _ in cd} == {0, 1}:
        e = tried(lambda t: wronskian(t, cs, x, cd[0][1]), d * (1 if [k for k, _, _ in cd] == [0, 1] else -1), 3)
        d = e * (1 if [k for k, _, _ in cd] == [0, 1] else -1)
    if d == 0 or d.is_number and abs(d.evalf(30)) < 1e-20:
        v = sp.symbols('v0:%d' % n)             # boundary values that leave a constant free: any value will do
        s = sp.linsolve((A.applyfunc(sp.nsimplify), b), *v)
        if not s:
            impossible.append('no solution satisfies all the given values')
            return None
        c = sp.Matrix(list(s)[0]).subs({t: 0 for t in v})
    else:
        be = sp.symbols('be_0:%d' % n)          # long numbers wait outside the elimination
        c = (A.adjugate() * sp.Matrix(be) / d).applyfunc(short).subs(dict(zip(be, b)))
    y = part
    for j in range(n):
        y += short(c[j]) * basis[j]
    best = y
    for g in () if y.has(sp.Integral) or sp.count_ops(y) > 120 else (sp.simplify,) + ((lambda t: sp.simplify(t.rewrite(sp.cos)),) if y.has(sp.I) or y.has(sp.sin, sp.tan) else ()):
        if clock():
            break
        try:
            s = tried(g, y, 4)
            if sp.count_ops(s) < sp.count_ops(best):
                best = s
        except Exception:
            pass
    for s in (best, y):
        if linear_start(s, cs, rhs, x, cd, p.get('functions') or ()):
            return {'solutions': [{'kind': 'explicit', 'y': show(s)}]}
    return None
