"""Special functions under the integral sign.
parts     f = A S^2 + B S + C with S a primitive (erf, Ei, Si, polylog, incomplete gamma and elliptic functions, li, log, ..): by parts from the top
          power down, as in the logarithmic case of Bronstein, Symbolic Integration I, 5.8, with the special function in place of the logarithm
          (Moses 1967); what is left goes back to the whole integrator
Bessel and Airy functions are left to special.py and by-parts."""
import sympy as sp
from ._order import srt
from sympy import S
from .elliptic import Fail

PRIM = ('erf', 'erfc', 'erfi', 'Ei', 'li', 'Si', 'Ci', 'Shi', 'Chi', 'fresnels', 'fresnelc', 'uppergamma', 'lowergamma', 'expint', 'polylog', 'elliptic_f', 'elliptic_e', 'elliptic_pi', 'ellipf', 'ellipeinc', 'ellippiinc', 'loggamma', 'digamma')


def name(a):
    n = a.func.__name__
    return n[3:] if n.startswith('sf_') else n


# ---------------------------------------------------------------- by parts
def primitives(f, x):
    o = []
    for a in srt(f.atoms(sp.Function)):
        n = name(a)
        if a.has(x) and n in PRIM and not any(b.has(x) for b in a.args[:-1] if n not in ('elliptic_f', 'elliptic_e', 'ellipf', 'ellipeinc', 'elliptic_pi', 'ellippiinc')):
            o.append(a)
    return o


def rank(a, others):
    """polylog(3, u) stands above polylog(2, u); a function inside another one below it"""
    r = 10 * sum(b != a and a.has(b) for b in others)
    if name(a) == 'polylog':
        r += int(a.args[0]) if a.args[0].is_Integer else 0
    return r


def parts(f, x, solve, deep=0):
    """tree or Fail. solve(g) -> tree or None integrates what is free of S"""
    ps = primitives(f, x)
    if not ps:
        raise Fail
    ps.sort(key=lambda a: (-rank(a, ps), sp.default_sort_key(a)))
    s = ps[0]
    t = sp.Dummy('t')
    g = f.xreplace({s: t})
    if g.has(s):
        raise Fail
    g = sp.expand(g) if g.is_Add or g.is_Mul or g.is_Pow else g
    try:
        P = sp.Poly(g, t)
    except sp.PolynomialError:
        raise Fail
    if P.degree() > 3 or P.degree() < 1 or any(c.has(t) for c in P.all_coeffs()):
        raise Fail
    ds = sp.diff(s, x)
    if ds.has(sp.Derivative, sp.Subs):
        raise Fail
    cs = {m[0]: c for m, c in P.terms()}
    F, n = S.Zero, P.degree()
    while n >= 0:
        c = cs.get(n, S.Zero)
        c = neat(c, x)
        if c == 0:
            n -= 1
            continue
        U = solve(c)
        if U is None:
            raise Fail
        U = sp.expand(U)
        k = S.Zero
        if U.has(s):                                                    # int c = k S + u: k S S^n S'/(n+1) part
            q = sp.expand(U.xreplace({s: t}))
            k = q.coeff(t, 1)
            U = q.coeff(t, 0)
            if k.has(x) or k.has(t) or U.has(t):
                raise Fail
            F += k * s ** (n + 1) / (n + 1)
        F += U * s ** n
        if n:
            cs[n - 1] = cs.get(n - 1, S.Zero) - n * U * ds
        cs[n] = S.Zero
        n -= 1
    return F


def neat(c, x):
    if c.count_ops() > 250:
        return c
    a = sp.expand(c)
    if a == 0:
        return a
    if a.is_rational_function(x):
        return sp.cancel(sp.together(a))
    b = sp.powsimp(a)
    return min((a, b), key=sp.count_ops)


def antiderivative(f, x, clock=None, assume=None, want=1, solve=None, deep=0):
    fs = {name(a) for a in srt(f.atoms(sp.Function)) if a.has(x)}
    if deep > 3 or f.count_ops() > 400 or solve is None:
        return
    if fs & set(PRIM):
        try:
            yield parts(f, x, solve, deep)
        except (Fail, sp.PolynomialError, NotImplementedError, TypeError, ValueError):
            pass
