"""Riccati's equation y' = f0 + f1 y + f2 y^2 through the linear equation u'' - (f1 + f2'/f2) u' + f0 f2 u = 0, y = -u'/(f2 u)
(Euler; Ince, sec. 2.15), solved by plugback/linear. The same for 1/y when that is the shorter equation."""
import time

import sympy as sp

from .. import check, lang
from .classes import solve as C
from .symmetry import core


wordless = []           # solved, but the language of the answers has no word for what stands in y: nothing better will come


def coefficients(f):
    """f0, f1, f2 of f in the names of classes/"""
    n, d = sp.fraction(sp.together(f))
    P = sp.Poly(sp.expand(n), C.Y)
    return [sp.cancel(sp.together(P.nth(k)/d)) for k in range(3)]


def ways(f0, f1, f2, x, y):
    """(a0, a1, a2, w, y of w): the same equation for w = y, 1/y or 1/(y - c), simplest a2 first. With a constant c for which f0 + f1 c + f2 c^2 loses
    a zero the linear equation loses an apparent singular point (constant Moebius maps: Reid, Riccati Differential Equations, ch. 1)"""
    W = sp.Symbol('_w')
    L = [(f0, f1, f2, y, W)]
    if f0 != 0:
        L.append((-f2, -f1, -f0, 1/y, 1/W))
    if all(q.is_rational_function(x) for q in (f0, f1, f2)):
        c = sp.Symbol('_c')
        n, d = sp.fraction(sp.cancel(sp.together(f0 + f1*c + f2*c**2)))
        N = sp.Poly(n, x)
        cs = []
        if N.degree() > 0:
            at = [N.LC()] + [N.eval(s) for s in sp.roots(sp.Poly(d, x)) if s.is_rational] if d.has(x) else [N.LC()]
            for e in at:
                e = sp.expand(e)
                if e.has(c) and e.is_polynomial(c):
                    cs += [r for r in sp.roots(e, c) if r != 0 and r not in cs]
        for r in cs[:6]:
            b = sp.cancel(sp.together((n/d).subs(c, r)))
            if b != 0:
                L.append((-f2, sp.cancel(-f1 - 2*r*f2), -b, 1/(y - r), r + 1/W))
    def zeros(a):
        n, d = sp.fraction(sp.together(a))
        return sum(sp.degree(g, x) for g, _ in sp.factor_list(n, x)[1]) if n.is_polynomial(x) else sp.count_ops(n)
    return sorted((w for w in L if w[2] != 0), key=lambda w: (zeros(w[2]), sp.count_ops(w[2])))


def integral(f0, f1, f2, x, y, end, clean=lambda e: e, problem={}, most=3):
    """((u' + a2 w u)_2/(...)_1, (u, v, a2, w, y of w)): the first integral, and what it is made of; None when no way is solved"""
    for a0, a1, a2, w, back in ways(f0, f1, f2, x, y)[:most]:
        if time.time() > end:
            return None
        r = basis(a0, a1, a2, x, problem, min(end, time.time() + 9))
        if r is None:
            continue
        u, v = r
        du, dv, g = sp.diff(u, x), sp.diff(v, x), lang.translate(a2, 'linear')
        if du.has(sp.Derivative, sp.Subs) or dv.has(sp.Derivative, sp.Subs):
            wordless.append(str(u)[:80])        # no word for the derivative (Heun, Mathieu)
            return None
        try:
            du, dv, u, v, g = [clean(e) for e in (du, dv, u, v, g)]
        except lang.Untranslatable:
            continue
        return sp.factor_terms(dv + g*w*v)/sp.factor_terms(du + g*w*u), (du, dv, u, v, g, w, back)
    return None


def through_linear(problem, f, back, log):
    x, y = C.X, C.Y
    r = integral(*coefficients(f), x, y, time.time() + core.left(), problem=problem)
    if r is None:
        return None
    I, (du, dv, u, v, g, w, of) = r
    var, c = sp.Symbol(problem['variable']), sp.Symbol('C1')
    z = of.subs(sp.Symbol('_w'), -(c*du + dv)/(g*(c*u + v)))
    s = [{'kind': 'explicit', 'y': lang.show(lang.rename(z, {**back, x: var}))}]
    t = check.judge(problem, {'solutions': s}, min(10, core.left()))
    log.append(('riccati', t))
    if t == 'right':
        return s
    # the constant alone on one side: fewer digits are lost when u and v are of very different size
    s = [{'kind': 'implicit', 'relation': lang.show(lang.rename(I, {**back, x: var, y: sp.Function(problem['function'])(var)})) + ' - C1'}]
    t = check.judge(problem, {'solutions': s}, min(10, core.left()))
    log.append(('riccati', t))
    return None if t.startswith('wrong') else s         # u and v have passed the test for linear equations


def start(problem, P, f, names, x0, y0, log):
    """y(x0) = y0: the constant from the values at x0"""
    x, y = C.X, C.Y
    r = integral(*coefficients(f), x, y, time.time() + 12, problem=problem)
    if r is None:
        return None
    _, (du, dv, u, v, g, w, of) = r
    w0 = w.subs(y, y0)
    a, b = (du + g*w0*u).subs(x, x0), (dv + g*w0*v).subs(x, x0)     # C1 a + C2 b = 0
    if a.has(sp.nan, sp.zoo, sp.oo) or b.has(sp.nan, sp.zoo, sp.oo):
        return None
    z = of.subs(sp.Symbol('_w'), -(b*du - a*dv)/(g*(b*u - a*v)))
    s = [{'kind': 'explicit', 'y': lang.show(z.xreplace({x: P.x, **{k: q for k, q in names.items() if k not in (x, y)}}))}]
    t = check.judge(problem, {'solutions': s}, min(10, core.left()))
    log.append(('riccati', t))
    return s if t == 'right' else None


def basis(f0, f1, f2, x, problem, end):
    """two independent u"""
    from ..linear.linear import solve_linear
    cs = [lang.translate(q, 'linear') for q in (sp.cancel(sp.together(f0*f2)), sp.cancel(sp.together(-f1 - sp.diff(f2, x)/f2)), sp.S.One)]
    r = solve_linear(cs, sp.S.Zero, x, problem.get('functions') or [], lambda: time.time() > end, problem.get('assume'))
    return r[0] if r else None
