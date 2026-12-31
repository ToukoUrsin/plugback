"""Start values y(x0) = y0: the first integral of the equation through the point, y isolated where that is possible, else left as I(x, y) = I(x0, y0).
The solution is followed numerically from the point to both sides, so that no answer jumps to another curve.
Sources: Ince, Ordinary Differential Equations, ch. 2; Runge-Kutta: Hairer, Norsett, Wanner, Solving Ordinary Differential Equations I, II.1."""
import re

import mpmath as mp
import sympy as sp

from .. import check, follow as walk, lang, repair, zero
from . import bridge, riccati
from .classes import solve as C
from .symmetry import darboux, explicit, implicit, ivp
from .symmetry.core import Bad, attempt, order, pw, val
from .symmetry.explicit import simp
from .symmetry.solve import nice

NUM = implicit.NUM
MAXOPS = 400


def condition(problem, P):
    """(x0, y0) or None"""
    cs = problem.get('conditions') or []
    if len(cs) != 1:
        return None
    m = re.fullmatch(r'\s*%s\((.*)\)\s*=\s*(.*)' % re.escape(P.fn), cs[0])
    if not m:
        return None
    names = {s.name: s for s in P.params}
    names.update({'pi': sp.pi, 'E': sp.E})
    return tuple(lang.parser_symmetry(names, {}).parse(m.group(i)) for i in (1, 2))


def solve(problem, P, steps, log):
    c = condition(problem, P) or slope_condition(problem, P)
    if c is None or P.F.atoms(sp.core.function.AppliedUndef):
        return None
    P.problem, P.leaves = problem, []
    fs, poly = implicit.factors_in_p(P.F, P.p)
    if poly and len(fs) > 1:                            # factors without a real slope through the point are no branches
        g = [q for q in fs if not never_real(q, P.p, {P.x: c[0], P.y: c[1]})]
        fs = g or fs
    if poly and len(fs) == 1 and sp.degree(fs[0], P.p) == 1:
        r = by_slope(problem, P, implicit.explicit_branches(fs[0], P.p, True)[0], *c, steps, log)
    else:
        r = by_general(P, *c, steps, log)
    if r or not P.leaves or P.params:
        return r
    best = None                                         # none goes all the way: the one that goes farthest, with its piece
    for s in P.leaves[:4]:
        q = steps('piece', 7, lambda: repair.piece(problem, s, 5, log))
        if q and (best is None or q[0] > best[0] + .01):
            best = q
    return [best[1]] if best else None


def never_real(q, p, at):
    """has the factor q(p) no real root at the start?"""
    try:
        r = sp.Poly(q.subs(at, simultaneous=True), p)
        return r.degree() > 1 and not r.free_symbols_in_domain and r.count_roots() == 0
    except (sp.PolynomialError, NotImplementedError, sp.CoercionFailed, ValueError, TypeError):
        return False


def turning(P, f, x0, y0):
    """y' = A + B cos(k y) + C sin(k y) (or with a x + b y inside): (cos(k y/2), sin(k y/2)) solves a linear system with constant coefficients, its angle is
    written with atan2 and a count of the turns, for every size of the parameters (Ince, ch. 2; Jeffrey, Rich 1994 for the count)"""
    x, y = P.x, P.y
    g = sp.expand(f.rewrite(sp.cos)) if f.has(sp.sec, sp.csc) else sp.expand(f)
    if any(t.is_Pow and t.base.has(sp.sin, sp.cos) for t in g.atoms(sp.Pow)):
        g = sp.expand(sp.expand(g.rewrite(sp.exp)).rewrite(sp.cos))
    T = [t for t in g.atoms(sp.sin, sp.cos) if t.has(x, y)]
    if not T or g.has(sp.tan, sp.cot, sp.exp, sp.log):
        return None
    u = T[0].args[0]
    if any(sp.expand(t.args[0] - u) != 0 for t in T):
        return None
    k, a, d = sp.diff(u, y), sp.diff(u, x), sp.Dummy('u')
    if k.has(x, y) or a.has(x, y) or k == 0:
        return None
    q = g.xreplace({t: t.func(d) for t in T})
    if q.has(x, y):
        return None
    B, C = q.coeff(sp.cos(d), 1), q.coeff(sp.sin(d), 1)
    A = sp.expand(q - B * sp.cos(d) - C * sp.sin(d))
    if any(t.has(d) for t in (A, B, C)):
        return None
    A, B, C = [sp.simplify(t) for t in (k * A + a, k * B, k * C)]       # u' = A + B cos u + C sin u
    u0, z = u.subs({x: x0, y: y0}, simultaneous=True), x - x0
    w2 = sp.simplify(A ** 2 - B ** 2 - C ** 2)
    if w2 == 0:
        return None
    w = sp.sqrt(w2)
    t = w * z / 2
    f0, g0 = sp.simplify(A + B * sp.cos(u0) + C * sp.sin(u0)), sp.simplify(B * sp.sin(u0) - C * sp.cos(u0))
    re = sp.Function('re')                              # real values, but some programs carry a zero imaginary part through sqrt(a^2 - b^2)
    U = u0 + 2 * sp.atan2(re(f0 * sp.sin(t) / w), re(sp.cos(t) + g0 * sp.sin(t) / w)) + 4 * sp.pi * sp.sign(f0) * sp.floor(z / 2 * sp.sqrt((w2 + sp.Abs(w2)) / 2) / (2 * sp.pi) + sp.S.Half)
    return y0 + (U - u0 - a * z) / k


def slope_condition(problem, P):
    """D(y)(x0) = 0 where the equation then gives y(x0) = y0 and the constant y0 is a solution"""
    m = re.fullmatch(r'\s*D\(%s\)\((.*)\)\s*=\s*0\s*' % re.escape(P.fn), (problem.get('conditions') or [''])[0])
    if not m or len(problem['conditions']) != 1:
        return None
    x0 = lang.parser_symmetry({s.name: s for s in P.params}, {}).parse(m.group(1))
    for y0 in implicit.poly_solve(P.F.subs({P.x: x0, P.p: 0}, simultaneous=True), P.y)[:4]:
        if sp.simplify(P.F.subs({P.y: y0, P.p: 0}, simultaneous=True)) == 0:
            return x0, y0
    return None


def out(P, e, relation=False):
    e = nice(e)
    ren = {P.y: '%s(%s)' % (P.fn, P.vn)}
    return [{'kind': 'implicit', 'relation': lang.show_symmetry(e, ren)}] if relation else [{'kind': 'explicit', 'y': lang.show_symmetry(e, {})}]


def by_slope(problem, P, f, x0, y0, steps, log):
    x, y, p, F = P.x, P.y, P.p, P.F
    c = f.subs(y, y0)
    if not c.has(sp.nan, sp.zoo, sp.oo) and zero.exactly(c):
        return out(P, y0)
    if f.free_symbols - {x, y} and f.has(sp.sin, sp.cos):
        e = attempt(lambda: turning(P, f, x0, y0), 5)
        if e is not None and not e.has(sp.nan, sp.zoo, sp.oo):
            s = out(P, e)
            r = walk.along(problem, s[0], 8)
            log.append(('turning', str(r)))
            if r.state == 'true':
                return s
    X, Y = explicit.QX, explicit.QY
    s1, s2 = -1 if x0.is_negative else 1, -1 if y0.is_negative else 1
    fq = f.subs({x: s1*X, y: s2*Y}, simultaneous=True)*s1*s2
    back = lambda I: None if I is None else I.subs({X: s1*x, Y: s2*y}, simultaneous=True)
    rough = f.has(sp.Abs, sp.sign)
    ways = [('coords', 10, lambda: back(explicit.solve_quadrant(fq, X, Y, log, quick=True))),
            ('darboux', 10, lambda: back(darboux.solve_darboux(fq, X, Y, log, 6)))]
    if not rough:
        ways += [('classes', 14, lambda: bridge.integral(f, x, y)), ('swapped', 12, lambda: bridge.integral(f, x, y, lambda b: b.swapped()))]
    ways += [('root', 10, lambda: back(explicit.solve_rationalized(fq, X, Y, log))), ('pairs', 14, lambda: back(explicit.solve_quadrant(fq, X, Y, log))),
             ('darboux2', 16, lambda: back(darboux.solve_darboux(fq, X, Y, log, 16)))]
    best = None
    for name, sec, fn in ways:
        I = steps(name, sec, fn)
        if I is None or I.has(sp.Integral):
            continue
        I = explicit.scaled(I, x, y)
        if not rough and any(lang.word(q)[0] in SPECIAL for q in I.atoms(sp.Function) if q.args):      # functions that may end at a regular point: Riccati first
            r = by_riccati(problem, P, f, x0, y0, steps, log)
            if r:
                return r
        r = steps('fit', 14, lambda: through(P, f, I, x0, y0, log))
        if r and r[0]['kind'] == 'explicit':
            return r
        if r:
            return r
    return (by_riccati(problem, P, f, x0, y0, steps, log) if not rough else None) or best


SPECIAL = set('besselj bessely besseli besselk hankel1 hankel2 whittakerm whittakerw hyperu hyp1f1 pcfd'.split())


def by_riccati(problem, P, f, x0, y0, steps, log):
    if 'linear2' in steps.whole:
        return None
    g, names = bridge.native(f, P.x, P.y)
    n, d = sp.fraction(sp.together(g))
    if d.has(C.Y) or not n.is_polynomial(C.Y) or sp.degree(sp.expand(n), C.Y) != 2:
        return None
    return steps('linear2', 18, lambda: riccati.start(problem, P, g, names, x0, y0, log))


def through(P, f, I, x0, y0, log):
    """the solution on I = const through the point: explicit, else a relation"""
    x, y, p, F = P.x, P.y, P.p, P.F
    for e in attempt(lambda: ivp.candidates(I, x, y, x0, y0), 8, []):
        if e.has(y, sp.Integral, sp.nan, sp.zoo, sp.oo) or sp.count_ops(e) > MAXOPS:
            continue
        r = settled(P, e, log)
        if r:
            return r
        log.append(('rejected', str(e)[:150]))
    for R in relations(I, x, y, x0, y0):
        e = attempt(lambda: explicit.isolate(R, y, sp.S.Zero), 2)
        if e is not None and not e.has(y, sp.nan, sp.zoo, sp.oo):
            r = settled(P, e, log)
            if r:
                return r
        s = out(P, R, True)
        r = walk.along(P.problem, s[0], 5)
        ok = r.state == 'true' or r.state == 'open' and attempt(lambda: follow(f, R, x, y, x0, y0), 6, False)
        log.append(('relation', str(R)[:150], str(r), ok))
        if ok:
            return s
        P.mends = getattr(P, 'mends', 0) + 1
        if r.state == 'false' and r.kind != 'start':
            P.leaves.append(s[0])
        m = attempt(lambda: repair.mend(P.problem, s[0], r, 6), 8) if r.state == 'false' and r.kind != 'start' and P.mends < 7 else None
        if m:
            return [m]
    return None


def settled(P, e, log):
    """the answer y = e when it, a shorter form or a mended one follows the solution"""
    short = attempt(lambda: simp(e), 3, e)
    first = None
    for q in dict.fromkeys((short, e)):
        s = out(P, q)
        r = walk.along(P.problem, s[0], 6)
        if r.state == 'true':
            return s
        first = first or (s, r)
        log.append(('explicit', str(r)[:120]))
    s, r = first
    if r.state == 'false' and r.kind == 'beyond':
        m = attempt(lambda: repair.stay(P.problem, s[0], r, log), 14)
        if m:
            return [m]
    if r.state == 'false' and r.kind != 'start':
        P.leaves.insert(0, s[0])
    P.mends = getattr(P, 'mends', 0) + 1
    m = attempt(lambda: repair.mend(P.problem, s[0], r, 8), 10) if r.state == 'false' and P.mends < 7 else None
    if m:
        return [m]
    if r.state == 'open' and attempt(lambda: check.start(P.F, P.x, P.y, P.p, e, *condition(P.problem, P)), 5, False):
        return out(P, e)
    return None


def relations(I, x, y, x0, y0):
    """I(x, y) - I(x0, y0), first with the logarithms joined to powers"""
    K = attempt(lambda: I.subs({x: x0, y: y0}, simultaneous=True), 2)
    try:
        J = ivp.joined(I, x, y)
        if J is not None:
            k = simp(J.subs({x: x0, y: y0}, simultaneous=True))
            if not k.has(sp.nan, sp.zoo, sp.oo):
                yield J - k
    except (TypeError, ValueError, AttributeError, sp.PolynomialError, NotImplementedError):
        pass
    if K is not None and not K.has(sp.nan, sp.zoo, sp.oo, sp.AccumBounds):
        yield I - simp(K)
    # atan(u) jumps where u has a pole, -atan(1/u) where u is 0, atan((u - t)/(1 + t u)) where u is -1/t: one of them may be steady
    # along the solution (DLMF 4.24.15)
    for a in sorted((q for q in I.atoms(sp.atan) if q.has(x, y)), key=sp.default_sort_key)[:1]:
        u = a.args[0]
        for b in [-sp.atan(sp.cancel(1/u))] + [sp.atan(sp.cancel((u - t)/(1 + t*u))) for t in map(sp.Rational, (1, -1, 2, -2, '1/2', '-1/2'))]:
            J = I.xreplace({a: b})
            k = attempt(lambda: J.subs({x: x0, y: y0}, simultaneous=True), 2)
            if k is not None and not k.has(sp.nan, sp.zoo, sp.oo, sp.AccumBounds):
                yield J - simp(k)


def real(v):
    if isinstance(v, mp.mpc):
        if abs(v.imag) > mp.mpf(10)**-15*(1 + abs(v)):
            raise Bad('not real')
        v = v.real
    return v


def follow(f, R, x, y, x0, y0):
    """R = 0 along the solution of y' = f that starts at the point, on both sides, until f stops being real or gets large"""
    import random
    Rx, Ry = R.diff(x), R.diff(y)
    if Rx.has(sp.nan) or Ry.has(sp.nan):
        return False
    syms = order((f.free_symbols | R.free_symbols | x0.free_symbols | y0.free_symbols) - {x, y})
    rnd, total = random.Random(4), 0
    with mp.workdps(30):
        for draw in range(3 if syms else 1):
            par = {s: mp.mpf(rnd.randrange(3*10**5, 2*10**6))/10**6 for s in syms}
            a, b = [mp.re(val(sp.sympify(q), par)) for q in (x0, y0)]

            def g(u, v): return real(val(f, {**par, x: u, y: v}))

            def near(u, v):
                """distance from the curve R = 0"""
                e = {**par, x: u, y: v}
                r = val(R, e)
                if abs(r) < mp.mpf(10)**-20:
                    return mp.mpf(0)
                return abs(r)/max(abs(val(Ry, e)), abs(val(Rx, e)), mp.mpf(10)**-30)
            if abs(val(R, {**par, x: a, y: b})) > mp.mpf(10)**-18:
                return False
            n = 0
            for sg in (1, -1):
                u, v = a, b
                try:
                    if abs(g(u, v)) > 10**6:
                        raise Bad('steep')
                except NUM:                     # the slope has no value at the start: begin beside it, on the curve
                    u = a + sg*mp.mpf('0.0031')*(1 + abs(a))
                    v = None
                    for q in ('0.05', '-0.05', '0.3', '-0.3', '0.9', '-0.9'):
                        try:
                            z = mp.findroot(lambda w: val(R, {**par, x: u, y: w}), b + mp.mpf(q)*(1 + abs(b)), tol=mp.mpf(10)**-40, maxsteps=40, verify=False)
                            if abs(val(R, {**par, x: u, y: z})) < mp.mpf(10)**-18 and abs(z - b) < 1.5*(1 + abs(b)):
                                v = real(z)
                                break
                        except NUM:
                            pass
                    if v is None:
                        continue
                h = sg*mp.mpf('0.017')
                try:
                    for k in range(140):
                        k1 = g(u, v)
                        if abs(k1) > 1000*(1 + abs(v)) or abs(h) < 1e-5:
                            break
                        try:
                            k2 = g(u + h/2, v + h/2*k1)
                            k3 = g(u + h/2, v + h/2*k2)
                            k4 = g(u + h, v + h*k3)
                            rough = max(abs(k2 - k1), abs(k4 - k1)) > mp.mpf('0.05')*(1 + abs(k1))
                        except NUM:
                            rough = True
                        if rough:               # too steep for this step
                            h /= 2
                            continue
                        u, v = u + h, v + h*(k1 + 2*k2 + 2*k3 + k4)/6
                        if near(u, v) > mp.mpf(10)**-3*(1 + abs(v)):         # far more than the error of the steps: a jump
                            return False
                        n += 1
                except NUM:
                    pass
            if n < 6:
                return False
            total += n
    return total > 0


def here(I, x, y, x0, y0):
    """the pieces pw(c, a, b) of I that hold at the start"""
    def pick(c, a, b):
        v = attempt(lambda: c.subs({x: x0, y: y0}, simultaneous=True), 1)
        return a if v is not None and v.is_positive else b if v is not None and v.is_negative else pw(c, a, b)
    return I.replace(pw, pick) if I.has(pw) else I


def by_general(P, x0, y0, steps, log):
    """higher degree in y': the general solution, its constant from the point"""
    x, y, p, F = P.x, P.y, P.p, P.F
    m = {s: sp.Rational(17 + 5*i, 13) for i, s in enumerate(order((F.free_symbols | x0.free_symbols | y0.free_symbols) - {x, y, p}))}
    at = lambda e: sp.N(e.subs({x: x0, y: y0}, simultaneous=True).subs(m), 20)
    many, found = slopes_at(F, p, x, y, x0, y0, m), []

    def keep(r, k):
        """another slope than the ones before?"""
        if not k.is_number or abs(sp.im(k)) > 1e-12:
            k = sp.nan
        if not any(q == k or q is not sp.nan and k is not sp.nan and abs(q - k) < 1e-9*(1 + abs(k)) for _, q in found):
            found.append((r, k))
        return len(found) >= many
    done = lambda: [s for r, _ in found for s in r]
    if sp.simplify(F.subs({y: y0, p: 0}, simultaneous=True)) == 0 and keep(out(P, y0), sp.Float(0)):
        return done()
    sols = steps('implicit', 40, lambda: implicit.solve_all(P, log))
    c = implicit.C1
    for s in sols or []:
        if implicit.has_undone(s):
            continue
        if s.kind == 'I':
            s.e = here(s.e, x, y, x0, y0)
            rel = [s.e - k for k in [attempt(lambda: simp(s.e.subs({x: x0, y: y0}, simultaneous=True)), 3)] if k is not None]
        elif s.kind == 'R':
            rel = [s.e.subs(c, k) for k in attempt(lambda: implicit.poly_solve(s.e.subs({x: x0, y: y0}, simultaneous=True), c), 4, [])]
        elif s.kind == 'E':
            rel = [y - s.e.subs(c, k) for k in attempt(lambda: implicit.poly_solve(s.e.subs(x, x0) - y0, c), 4, [])]
        else:
            rel = attempt(lambda: from_curve(s, x, y, x0, y0), 6, [])
        for R in rel:
            if R.has(sp.nan, sp.zoo, sp.oo, sp.I):
                continue
            for e in attempt(lambda: implicit.poly_solve(R, y), 4, []):
                if not e.has(y, sp.nan, sp.zoo) and attempt(lambda: check.start(F, x, y, p, e, x0, y0), 5, False):
                    if keep(out(P, attempt(lambda: simp(e), 3, e)), at(e.diff(x))):
                        return done()
            R = attempt(lambda: simp(R), 2, R)
            if attempt(lambda: follow(-R.diff(x)/R.diff(y), R, x, y, x0, y0), 6, False) and on_curve(F, R, x, y, p, x0, y0):
                if keep(out(P, R, True), at(-R.diff(x)/R.diff(y))):
                    return done()
            log.append(('general', s.kind, str(R)[:120]))
    # the slopes that are still missing, each as an equation y' = f(x, y)
    fs, poly = implicit.factors_in_p(F, p)
    for g in fs if poly else []:
        for f in attempt(lambda: implicit.explicit_branches(g, p, True), 3) or []:
            k = at(f)
            if len(found) >= many or not k.is_number or abs(sp.im(k)) > 1e-12 or any(q is not sp.nan and abs(q - k) < 1e-9*(1 + abs(k)) for _, q in found):
                continue
            r = by_slope(P.problem, P, f, x0, y0, steps, log)
            if r:
                keep(r, k)
    r = done()
    if r and len(found) < many:
        r[0] = {**r[0], 'note': 'At this start %d slopes fit the equation; %s of them %s not solved.' % (many, many - len(found), 'is' if many - len(found) == 1 else 'are')}
    return r or None


def slopes_at(F, p, x, y, x0, y0, m):
    """how many different real slopes the equation allows at the start (letters as numbers)"""
    try:
        q = sp.Poly(sp.numer(sp.together(F)).subs({x: x0, y: y0}, simultaneous=True).subs(m), p)
        r = [sp.N(t, 20) for t in sp.Poly(q, p).nroots(n=20, maxsteps=100)] if q.degree() > 0 else []
        r = [sp.re(t) for t in r if abs(sp.im(t)) < 1e-8]
        return max(1, len([t for i, t in enumerate(r) if all(abs(t - s) > 1e-6*(1 + abs(t)) for s in r[:i])]))
    except (sp.PolynomialError, ValueError, TypeError, NotImplementedError, AttributeError):
        return 1


def on_curve(F, R, x, y, p, x0, y0):
    """F(x, y, y') = 0 on R = 0 beside the start"""
    G = F.subs(p, -R.diff(x)/R.diff(y))
    syms = order((G.free_symbols | R.free_symbols | x0.free_symbols | y0.free_symbols) - {x, y})
    par = {s: mp.mpf('0.7318') + k*mp.mpf('0.2137') for k, s in enumerate(syms)}
    n = 0
    with mp.workdps(40):
        a, b = [mp.re(val(sp.sympify(q), par)) for q in (x0, y0)]
        for d in ('0.013', '-0.013', '0.047', '-0.047', '0.11', '-0.11'):
            try:
                u = a + mp.mpf(d)
                v = mp.findroot(lambda w: val(R, {**par, x: u, y: w}), (b, b + mp.mpf('0.003')), solver='secant', tol=mp.mpf(10)**-60, maxsteps=50, verify=False)
                if abs(mp.im(v)) > 1e-25 or abs(val(R, {**par, x: u, y: v})) > 1e-25 or abs(v - b) > 1 + abs(b):
                    continue
                if abs(val(G, {**par, x: u, y: mp.re(v)})) > mp.mpf(10)**-18*(1 + abs(v))**4:
                    return False
                n += 1
            except NUM:
                pass
    return n > 1


def from_curve(s, x, y, x0, y0):
    """parametric answer: constant and parameter at the point, then the parameter taken out of x(_p) if x is simple in it"""
    X, Z = s.e
    c, t = implicit.C1, implicit.T_
    res = []
    for k in implicit.poly_solve(X - x0, c)[:2]:
        for t0 in implicit.poly_solve(sp.together(Z.subs(c, k) - y0), t)[:4]:
            if t0.has(sp.nan, sp.zoo) or t0.has(t):
                continue
            k0 = simp(k.subs(t, t0))
            for T in implicit.poly_solve(sp.together(X.subs(c, k0) - x), t)[:4]:
                if not T.has(t):
                    res.append(y - Z.subs(c, k0).subs(t, T))
    return res
