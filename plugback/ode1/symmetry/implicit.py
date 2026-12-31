"""Equations F(x, y, p) = 0 that are not linear in p = y'.
Sources: Ince, Ordinary Differential Equations, ch. 3; Kamke I, part A, section 4 (Clairaut, d'Alembert, solvable for x or y,
parametric answers); a conserved quantity psi(x, y, p) on F = 0 gives the general solution by eliminating p (Lie)."""
import random, itertools, time
from fractions import Fraction
import sympy as sp
import mpmath as mp
from sympy import S, Dummy, Rational, Symbol
from .core import *
from .integ import integrate, concrete, clean_exp, rnd_real
from .explicit import solve_branch, solve_quadrant, isolate, simp, tidy, numzero, linear_integral, bound, exp_int
from sympy.core.function import AppliedUndef
from .core import _F1
from ...check import implicit as test_implicit
import flint

NUM = (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError, mp.libmp.NoConvergence)
C1 = Symbol('C1', real=True)
T_ = Symbol('_p', real=True)

def mag(e, env):
    """size of the terms that cancel in e"""
    if e.is_Add: return mp.fsum(mag(t, env) for t in e.args)
    if e.is_Mul:
        r = mp.mpf(1)
        for t in e.args: r = r*mag(t, env)
        return r
    if e.is_Pow and e.exp.is_Integer and e.exp > 0: return mag(e.base, env)**int(e.exp)
    return abs(val(e, env))

class Sol:
    """kind I: first integral e; R: relation e(x, y, C1); E: y = e(x, C1); P: (x, y)(_p, C1).
    psi(x, y, p): the constant through a datum; par(x, y, p): the parameter (kind P)"""
    guard = None              # kind I: the solution exists only where guard > 0
    def __init__(self, kind, e, psi=None, par=None, guard=None):
        self.kind, self.e, self.psi, self.par, self.guard = kind, e, psi, par, guard
    def __repr__(self): return '%s %s' % (self.kind, self.e)

# ---------------------------------------------------------------- real slopes at a datum
def real_slopes(Fc, x, y, p, env, poly):
    if poly is not None:
        cs = [val(c, env) for c in poly.all_coeffs()]
        for c in cs:
            if isinstance(c, mp.mpc) and abs(c.imag) > mp.mpf(10)**-30*(1 + abs(c)): return None
        cs = [mp.re(c) for c in cs]
        m = max(abs(c) for c in cs)
        while cs and abs(cs[0]) < m*mp.mpf(10)**(-mp.mp.dps*3//4): cs = cs[1:]
        if len(cs) < 2: return []
        r = mp.polyroots(cs, maxsteps=300, extraprec=2*mp.mp.prec)
        out = sorted(z.real for z in map(mp.mpc, r) if abs(z.imag) < mp.mpf(10)**-25*(1 + abs(z)))
        for a, b in zip(out, out[1:]):
            if abs(a - b) < mp.mpf(10)**-15*(1 + abs(a)): return None
        return out
    grid = [mp.mpf(s)*mp.mpf(10)**(mp.mpf(k)/8) for s in (-1, 1) for k in range(-20, 17)]
    grid.sort()
    def g(q):
        v = val(Fc, {**env, p: q})
        if isinstance(v, mp.mpc):
            if abs(v.imag) > mp.mpf(10)**-25*(abs(v) + mp.mpf(10)**-20): raise Bad('nonreal')
            v = v.real
        return v
    out, last = [], None
    for q in grid:
        try: v = g(q)
        except NUM: last = None; continue
        if last is not None and last[1]*v < 0:
            try:
                z = mp.findroot(g, (last[0], q), solver='anderson', tol=mp.mpf(10)**-60, verify=False, maxsteps=80)
                if abs(g(z)) < mp.mpf(10)**-25*mag(Fc, {**env, p: z}): out.append(z)
            except NUM: pass
        last = (q, v)
    return out

def verify(F, x, y, p, sols, n=28, seed=5, log=None):
    if all(s.kind == 'I' for s in sols) and any(s.e.has(sp.Integral) for s in sols):
        if verify_(F, x, y, p, sols, n, seed, log, 100, True): return True
    if verify_(F, x, y, p, sols, n, seed, log, 100): return True
    # exponentials of large arguments cancel: once more with many digits
    return F.has(sp.exp, sp.cosh, sp.sinh, sp.tanh) and verify_(F, x, y, p, sols, n, seed, log, 280)

def verify_(F, x, y, p, sols, n, seed, log, digits, free=False):
    """every returned solution holds where it is real, and together they pass through every datum with every real slope"""
    Fc, = concrete([F])
    q = sp.together(Fc)
    nq = sp.fraction(q)[0]
    poly = sp.Poly(sp.expand(nq), p) if sp.expand(nq).is_polynomial(p) else None
    cs = []
    for s in sols:
        if s.kind in 'I':
            e, gd = concrete([s.e, S.One if s.guard is None else s.guard]); cs.append((s, e.diff(x), e.diff(y), gd))
        elif s.kind == 'R':
            e, ps = concrete([s.e, s.psi]); cs.append((s, e, e.diff(x), e.diff(y), ps))
        elif s.kind == 'E':
            e, ps = concrete([s.e, s.psi]); cs.append((s, e, e.diff(x), ps))
        else:
            X, Y, ps, pr = concrete([s.e[0], s.e[1], s.psi, s.par]); cs.append((s, X, Y, X.diff(T_), Y.diff(T_), ps, pr))
    rnd = random.Random(seed)
    syms = set(Fc.free_symbols) | {x, y}
    for c in cs:
        for e in c[1:]: syms |= e.free_symbols
    syms -= {p, C1, T_}
    js = sorted(set().union(*[e.atoms(sp.Integral) for c in cs for e in c[1:3]]), key=sp.default_sort_key) if free else []
    done = slopes = 0
    with mp.workdps(digits):
        for t in range(12*n):
            if done >= n: break
            env = {s: rnd_real(rnd, s) for s in order(syms)}
            for J in js: env[J] = rnd_real(rnd)
            if t % 4 == 0: env[x] = env[x]*rnd.choice((4, 9))
            if t % 5 == 0: env[y] = env[y]*rnd.choice((4, 9))
            try: pr = real_slopes(Fc, x, y, p, env, poly)
            except NUM: continue
            if not pr: continue
            covered = [False]*len(pr)
            usable = True
            for c in cs:
                s = c[0]
                try:
                    if s.kind == 'I':
                        if s.guard is not None and mp.re(val(c[3], env)) <= 0: continue
                        a, b = val(c[1], env), val(c[2], env)
                        if b == 0: continue
                        sl = [-a/b]
                    elif s.kind == 'R':
                        sl = []
                        for q0 in pr:
                            try:
                                cc = val(c[4], {**env, p: q0})
                                e2 = {**env, C1: cc}
                                if is_zero(val(c[1], e2), mag(c[1], e2), 40): sl.append(-val(c[2], e2)/val(c[3], e2))
                            except NUM: pass
                    elif s.kind == 'E':
                        sl = []
                        for q0 in pr:
                            try:
                                cc = val(c[3], {**env, p: q0})
                                e2 = {**env, C1: cc}
                                if is_zero(val(c[1], e2) - env[y], abs(env[y]), 25): sl.append(val(c[2], e2))
                            except NUM: pass
                    else:
                        sl = []
                        for q0 in pr:
                            try:
                                e2 = {**env, p: q0}
                                e2 = {**e2, C1: val(c[5], e2), T_: val(c[6], e2)}
                                if is_zero(val(c[1], e2) - env[x], abs(env[x]), 25) and is_zero(val(c[2], e2) - env[y], abs(env[y]), 25):
                                    sl.append(val(c[4], e2)/val(c[3], e2))
                            except NUM: pass
                except NUM: 
                    continue
                for z in sl:
                    if isinstance(z, mp.mpc):
                        if abs(z.imag) > mp.mpf(10)**-25*abs(z): continue
                        z = z.real
                    hit = False
                    for i, q0 in enumerate(pr):
                        if abs(z - q0) <= mp.mpf(10)**-22*(abs(q0) + mp.mpf(10)**-10): covered[i] = hit = True
                    if not hit:
                        if log is not None: log.append(('false slope', str(s)[:80], str(mp.nstr(z, 8)), [mp.nstr(a, 8) for a in pr]))
                        return False
            if not all(covered):
                if log is not None: log.append(('uncovered', {str(k): mp.nstr(v, 6) for k, v in env.items()}, [mp.nstr(a, 8) for a in pr], covered))
                return False
            done += 1
            slopes += len(pr)
        # explicit and parametric answers at random constants
        for c in cs:
            s = c[0]
            if s.kind not in 'EP': continue
            for t in range(60):
                env = {q: rnd_real(rnd, q) for q in order(syms)}
                env[C1] = rnd_real(rnd)
                env[T_] = rnd_real(rnd)
                try:
                    if s.kind == 'E': X, Y, Q = env[x], val(c[1], env), val(c[2], env)
                    else:
                        X, Y = val(c[1], env), val(c[2], env)
                        Q = val(c[4], env)/val(c[3], env)
                    if any(isinstance(w, mp.mpc) and abs(w.imag) > mp.mpf(10)**-25*(abs(w) + 1) for w in (X, Y, Q)): continue
                    e2 = {**env, x: mp.re(X), y: mp.re(Y), p: mp.re(Q)}
                    v = val(Fc, e2)
                    sc = mag(Fc, e2)
                except NUM: continue
                if not is_zero(v, sc, 30):
                    if log is not None: log.append(('fails at random constant', str(s)[:80]))
                    return False
    if log is not None: log.append(('verified', done, slopes))
    return done >= min(n, 12)

# ---------------------------------------------------------------- structure of F
def factors_in_p(F, p):
    """irreducible factors that contain p (polynomial case) or [F]"""
    n, d = sp.fraction(sp.together(F))
    n = sp.expand(n)
    if n.is_polynomial(p):
        g = attempt(lambda: sp.factor_list(n), 6)
        if g:
            return [f for f, k in g[1] if f.has(p)], True
        return [n], True
    return [F], False

def rationalize(F, p):
    """remove one square root that contains p; false branches are dropped later by the check against F"""
    G, guard = F, None
    for it in range(3):
        r = [a for a in G.atoms(sp.Pow) if a.has(p) and a.exp.is_Rational and not a.exp.is_Integer]
        if not r: break
        bases = {a.base for a in r}
        if len(bases) != 1: 
            b = max(bases, key=sp.count_ops)
        else: b = bases.pop()
        if any(a.exp.q != 2 for a in r if a.base == b): return None
        w = Dummy('w')
        H = sp.expand(sp.fraction(sp.together(G.replace(lambda a: a.is_Pow and a.base == b and a.exp.is_Rational and a.exp.q == 2, lambda a: w**(2*a.exp))))[0])
        if not H.is_polynomial(w): return None
        P = sp.Poly(H, w)
        A = sum((c*b**(m[0]//2) for m, c in P.terms() if m[0] % 2 == 0), S.Zero)
        B = sum((c*b**((m[0] - 1)//2) for m, c in P.terms() if m[0] % 2), S.Zero)
        guard = -A/B if it == 0 else None
        G = sp.expand(A**2 - b*B**2)
    return G, guard

def explicit_branches(G, p, poly):
    """real branches p = f_i(x, y), or None"""
    if not poly:
        w = isolate(G, p, S.Zero)
        return None if w is None else [w]
    P = sp.Poly(G, p)
    d = P.degree()
    if d == 1: return [tidy(-P.nth(0)/P.nth(1))]
    if d == 2:
        a, b, c = P.nth(2), P.nth(1), P.nth(0)
        D = sp.factor(sp.expand(b*b - 4*a*c))
        s, r = S.One, S.One
        k, fl = sp.factor_list(D) if D != 0 else (S.Zero, [])
        for g, m in fl:
            s *= g**(m//2)
            r *= g**(m % 2)
        r = r*k
        q = sp.sqrt(sp.expand(r)) if not r.is_Mul or True else sp.sqrt(r)
        return [sp.together((-b + e*s*q)/(2*a)) for e in (1, -1)]
    if all(P.nth(i) == 0 for i in range(1, d)):
        h = sp.factor(-P.nth(0)/P.nth(d))
        if d % 2: return [sp.sign(h)*sp.Abs(h)**Rational(1, d)]
        return [h**Rational(1, d), -h**Rational(1, d)]
    if d % 2 == 0 and all(P.nth(i) == 0 for i in range(1, d, 2)):
        w = Dummy('w')
        in2 = explicit_branches(sum(P.nth(2*i)*w**i for i in range(d//2 + 1)), w, True)
        if in2: return [e*sp.sqrt(h) for h in in2 for e in (1, -1)]
    return None

def surface_points(F, x, y, p, n=4, seed=3):
    """real x, y > 0 and a complex root p of F, with the gradient"""
    Fc, = concrete([F])
    gr = [Fc.diff(v) for v in (x, y, p)]
    rnd = random.Random(seed)
    out = []
    syms = Fc.free_symbols | {x, y}
    with mp.workdps(70):
        for t in range(10*n):
            if len(out) >= n: break
            env = {s: rnd_real(rnd, s) for s in order(syms) if s != p}
            env[x], env[y] = abs(env[x]), abs(env[y])
            try:
                g = lambda q: val(Fc, {**env, p: q})
                z = mp.findroot(g, mp.mpc(rnd.uniform(-2, 2), rnd.uniform(-1, 1)), tol=mp.mpf(10)**-110, maxsteps=60, verify=False)
                if abs(g(z)) > mp.mpf(10)**-50: continue
                e2 = {**env, p: z}
                G = [val(a, e2) for a in gr]
                if abs(G[2]) < 1e-12 or abs(z) < 1e-12: continue
                out.append((env[x], env[y], z, G))
            except NUM: continue
            except ArithmeticError: continue
    return out

def ratio(v):
    f = Fraction(str(mp.nstr(mp.re(v), 20))).limit_denominator(60)
    return Rational(f.numerator, f.denominator) if abs(mp.mpf(f.numerator)/f.denominator - mp.re(v)) < 1e-14 else None

def clairaut_like(F, x, y, p):
    """psi = p*A(x)*B(y) constant on solutions, A in {x^k, exp(kx)}, B in {y^m, exp(my)}: Clairaut's equation in new variables.
    p'/p = -A'/A - p B'/B on F = 0 is linear in k, m."""
    pts = surface_points(F, x, y, p, 5)
    if len(pts) < 4: return None
    par = F.free_symbols - {x, y, p}
    with mp.workdps(40):
        for A in (0, 1):
            for B in (0, 1):
                rows = []
                for X, Y, q, G in pts:
                    dp = -(G[0] + q*G[1])/G[2]
                    rows.append((1/X if A == 0 else mp.mpf(1), q/Y if B == 0 else q, -dp/q))
                (a, b, e), (c, d, f) = rows[0], rows[1]
                D = a*d - b*c
                if abs(D) < 1e-15: continue
                k, m = (e*d - b*f)/D, (a*f - e*c)/D
                if any(abs(r[0]*k + r[1]*m - r[2]) > mp.mpf(10)**-22*(1 + abs(r[2])) for r in rows): continue
                if abs(mp.im(k)) > 1e-20 or abs(mp.im(m)) > 1e-20: continue
                k, m = [ratio(v) for v in (k, m)]
                if k is None or m is None: continue
                if k.q > 40 or m.q > 40: continue
                return (x**k if A == 0 else sp.exp(k*x))*(y**m if B == 0 else sp.exp(m*y))
    return None

def conserved(F, x, y, p, log=None):
    """psi(x, y, p) constant on solutions: parts of the equation itself that hold p, and the classical ones; then p is eliminated"""
    pts = surface_points(F, x, y, p, 5)
    if len(pts) < 3: return
    cand = [x + y*p, y - x*p, x + y/p, p*y + x*p**2, (y - x*p)/(x + y*p), y - x*p/2, y - 2*x*p, p, p/(x + y*p), p/(y - x*p)]
    for a in sp.preorder_traversal(F):
        if a.has(p) and a != p and a != F and not a.is_Add: cand += [q for q in a.args if q.has(p) and q != p]
        if a.is_Add and a.has(p) and a != F: cand.append(a)
    seen = []
    with mp.workdps(40):
        for c in cand[:60]:
            if c in seen or sp.count_ops(c) > 30: continue
            seen.append(c)
            cc, = concrete([c])
            g = [cc.diff(v) for v in (x, y, p)]
            ok = 0
            for X, Y, q, G in pts:
                try:
                    env = {x: X, y: Y, p: q}
                    if cc.free_symbols - set(env): 
                        ok = -9; break
                    a = [val(v, env) for v in g]
                    dp = -(G[0] + q*G[1])/G[2]
                    T = (a[0], q*a[1], a[2]*dp)
                    if abs(sum(T)) > mp.mpf(10)**-24*(sum(map(abs, T)) + mp.mpf(10)**-20): ok = -9; break
                    if sum(map(abs, T)) < 1e-20 and abs(a[2]) < 1e-15: ok = -9; break
                    ok += 1
                except NUM: pass
            if ok >= 3:
                if log is not None: log.append(('conserved', str(c)))
                for s in (attempt(lambda: poly_solve(c - C1, p), 3) or [])[:1]:
                    if s.has(p): continue
                    H = attempt(lambda: simp_rel(F.subs(p, s)) if F.is_polynomial(p) else tidy(F.subs(p, s)), 4)
                    if H is not None and H.has(C1) and H.has(y): yield [Sol('R', H, c)]

def pool_coordinates(F, x, y, p):
    base = [x, y, x**2, y**2, 1/x, 1/y, sp.log(x), sp.log(y), sp.exp(x), sp.exp(y), x + y, x - y, x*y, y/x, x/y, x**2 + y**2, x**2 - y**2, y/x**2, x/y**2,
            x**2*y, x*y**2, y**2/x, y**2/x**2, x + y**2, y + x**2, x - y**2, y - x**2, sp.atan(y/x), x**3, y**3, 1/(x*y), sp.exp(-x), sp.exp(-y), x*sp.exp(y), y*sp.exp(x), y*sp.exp(-x),
            sp.sqrt(x), sp.sqrt(y), sp.sqrt(x**2 + y**2)]
    if F.has(sp.sin, sp.cos, sp.tan): base += [sp.sin(x), sp.cos(x), sp.tan(x), sp.sin(y), sp.cos(y), sp.tan(y)]
    for a in sp.preorder_traversal(F):
        if len(base) > 60: break
        if not a.has(p) and (a.has(x) or a.has(y)) and not a.is_Symbol:
            for q in (a.args if a.is_Function or isinstance(a, sp.exp) else (a.base,) if a.is_Pow else (a,) if a.is_Add else ()):
                q = q.as_independent(x, y, as_Add=True)[1].as_independent(x, y, as_Add=False)[1]
                if q.has(x, y) and sp.count_ops(q) < 12 and q not in base and -q not in base and not q.atoms(AppliedUndef): base.append(q)
    return base

def pool_pairs(F, x, y, p, log=None):
    """pairs X, Y of simple coordinates in which F = 0 is Clairaut's equation (dY/dX constant on solutions), or in which
    dY/dX is a function of Y alone or of X alone on F = 0. All tests numeric at points of the surface."""
    from .symcurve import surface
    pts = surface(F, x, y, p, 6)
    if not pts: return
    pool = pool_coordinates(F, x, y, p)
    data = []
    with mp.workdps(40):
        for Z in pool:
            d = [Z.diff(x), Z.diff(y), Z.diff(x, 2), Z.diff(x, y), Z.diff(y, 2)]
            row = []
            try:
                for env, G in pts:
                    a, b, aa, ab, bb = [val(q, env) for q in d]
                    q, fx, fy, fp = env[p], *G
                    px, py = -fx/fp, -fy/fp
                    D = a + b*q                               # total derivative of Z
                    row.append((a, b, D, aa + ab*q + b*px, ab + bb*q + b*py, q))
            except NUM: row = None
            data.append(row)
    clair, auto = [], []
    small = mp.mpf(10)**-24
    n = len(pool)
    dps0, mp.mp.dps = mp.mp.dps, 45
    for i in range(n):
        for j in range(n):
            if i == j or data[i] is None or data[j] is None: continue
            c = u = r = True
            for A, B in zip(data[i], data[j]):
                Xx, Xy, DX, DXx, DXy, q = A
                Yx, Yy, DY, DYx, DYy, _ = B
                J = Xx*Yy - Xy*Yx
                if abs(J) < 1e-20 or abs(DX) < 1e-20: c = u = r = False; break
                # gradient of P = DY/DX on the surface, times DX^2
                Px, Py = DYx*DX - DY*DXx, DYy*DX - DY*DXy
                s = abs(DYx*DX) + abs(DY*DXx) + abs(DYy*DX) + abs(DY*DXy) + small
                if c and abs(Px + q*Py) > small*s*(1 + abs(q)): c = False
                if u and abs(Px*Yy - Py*Yx) > small*s*(abs(Yx) + abs(Yy)): u = False
                if r and abs(Px*Xy - Py*Xx) > small*s*(abs(Xx) + abs(Xy)): r = False
                if not (c or u or r): break
            if c and i < j: clair.append((pool[i], pool[j]))
            if u and not c: auto.append((sp.count_ops(pool[i]) + sp.count_ops(pool[j]), len(auto), pool[i], pool[j]))
    mp.mp.dps = dps0
    if log is not None and (clair or auto): log.append(('pool pairs', str(clair[:3]), str([a[2:] for a in sorted(auto)[:4]])))
    for X, Y in clair[:3]:
        s = (C1*X.diff(x) - Y.diff(x))/(Y.diff(y) - C1*X.diff(y))
        psi = (Y.diff(x) + Y.diff(y)*p)/(X.diff(x) + X.diff(y)*p)
        H = attempt(lambda: simp_rel(F.subs(p, s)), 5)
        if H is not None and H.has(C1): yield [Sol('R', H, psi)]
    from .symcurve import from_curve
    from .explicit import invert
    for _, _, r, u in sorted(auto)[:4]:
        R, U, P = Dummy('r', positive=True), Dummy('u', positive=True), Dummy('P', real=True)
        xd, yd = Dummy('x', positive=True), Dummy('y', positive=True)
        r0, u0 = r.subs({x: xd, y: yd}), u.subs({x: xd, y: yd})
        inv = attempt(lambda: invert(r0, u0, xd, yd, R, U), 3)
        if inv is None: continue
        rx, ry, ux, uy = r0.diff(xd), r0.diff(yd), u0.diff(xd), u0.diff(yd)
        pp = ((P*rx - ux)/(uy - P*ry)).subs({xd: inv[0], yd: inv[1]}, simultaneous=True)
        H = attempt(lambda: simp(F.subs({x: inv[0], y: inv[1], p: pp}, simultaneous=True).subs(R, 1), 3), 4)
        if H is None or H.has(sp.nan, sp.zoo): continue
        Pxy = (u.diff(x) + u.diff(y)*p)/(r.diff(x) + r.diff(y)*p)
        def back_(uu, rr):
            sg = [(a, b) for a in ((1, -1) if r.has(x) and r.subs(x, -x) == r or u.subs(x, -x) == u else (1,)) for b in ((1, -1) if r.subs(y, -y) == r and u.subs(y, -y) == u else (1,))]
            return [(a*inv[0].subs({R: rr, U: uu}, simultaneous=True), b*inv[1].subs({R: rr, U: uu}, simultaneous=True)) for a, b in sg]
        yield from from_curve(H, U, P, u, r, back_, Pxy, F, x, y, p, log)

def lagrange(G, phi, g, P):
    """u = r*phi(P) + g(P): dr/dP linear; returns r(P, C1)"""
    den = tidy(P - phi)
    if den == 0 or numzero(den): return None
    a, b = simp(phi.diff(P)/den), simp(g.diff(P)/den)
    r = Dummy('r')
    I = linear_integral(a, b, P, r)
    if I is None: return None
    # I = r*M - N
    M = I.coeff(r) if I.is_Add or I.is_Mul else S.One
    N = sp.expand(I - r*M) if not I.is_Add else I.subs(r, 0)
    M = tidy((I - I.subs(r, 0))/r)
    return M, -I.subs(r, 0)

def absval(M):
    """|M| for a product of real powers: keeps the constant of integration real"""
    out = S.One
    for t in sp.Mul.make_args(sp.powsimp(sp.factor(M)) if not M.has(sp.Integral) else M):
        b, k = t.as_base_exp()
        if isinstance(t, sp.exp) or k.is_Integer and t.is_Pow: out *= t
        elif t.is_Pow and k.is_Rational and k.q % 2 == 0 or t.is_Pow and not k.is_Integer: out *= sp.Abs(b)**k
        else: out *= t
    return out

def poly_solve(F, v):
    """solutions of F = 0 for v as expressions, [] if none"""
    n, d = sp.fraction(sp.together(F))
    n = sp.expand(n)
    if n.is_polynomial(v):
        P = sp.Poly(n, v)
        if P.degree() == 1: return [tidy(-P.nth(0)/P.nth(1))]
        if P.degree() == 2:
            r = explicit_branches(n, v, True)
            return r or []
        fl = attempt(lambda: sp.factor_list(n)[1], 3, [])
        out = []
        for f, k in fl:
            if f.has(v) and f.is_polynomial(v) and sp.degree(f, v) <= 2 and len(fl) > 1:
                out += poly_solve(f, v)
        if out: return out
        k = [m[0] for m, c in P.terms()]
        if len(k) == 2 and k[1] == 0:
            h = -P.nth(0)/P.LC()
            return [sp.sign(h)*sp.Abs(h)**Rational(1, k[0])] if k[0] % 2 else [h**Rational(1, k[0]), -h**Rational(1, k[0])]
        return []
    w = isolate(F, v, S.Zero)
    return [w] if w is not None else []

def collinear(F, x, y, p, a, b, ai, bi, seed=2):
    """at fixed P = du/dr the points of F = 0 lie on a straight line in r = a(x), u = b(y) (2-jets)"""
    from .explicit import rnd_acb
    from .core import acb, small
    Fc, = concrete([F])
    X, Y = Dummy('x', positive=True), Dummy('y', positive=True)
    r, u = Dummy('r', positive=True), Dummy('u', positive=True)
    ex, ey = ai(r)[0], bi(u)[0]
    q = a(X).diff(X).subs(X, ex)/b(Y).diff(Y).subs(Y, ey)
    rnd = random.Random(seed)
    Z = acb(0)
    good = 0
    for t in range(12):
        env = {s: Jet([rnd_acb(rnd, s), Z, Z, Z, Z, Z]) for s in order(Fc.free_symbols - {x, y, p})}
        P0 = acb(flint.arb(rnd.randrange(3, 40))/flint.arb(17), flint.arb(rnd.randrange(3, 30))/flint.arb(19))
        r0, u0 = rnd_acb(rnd, r), rnd_acb(rnd, u)
        def H(uu):
            e2 = {r: Jet([r0, acb(1), Z, Z, Z, Z]), u: Jet([uu, Z, acb(1), Z, Z, Z])}
            e3 = {**env, x: jet(ex, e2), y: jet(ey, e2)}
            e3[p] = jet(q, e2)*Jet([P0, Z, Z, Z, Z, Z])
            return jet(Fc, e3)
        try:
            for it in range(25):
                j = H(u0)
                d = j.c[0]/j.c[2]
                u0 = u0 - d
                u0 = acb(u0.real.mid(), u0.imag.mid())
                if float(abs(d).mid()) < 1e-45*(1 + float(abs(u0).mid())): break
            else: continue
            if not 1e-6 < float(abs(u0).mid()) < 1e6: continue         # a zero at infinity (or at 0) of a common factor
            j = H(u0)
        except (Bad, ZeroDivisionError, ValueError, OverflowError): continue
        c = j.c
        T1, T2, T3 = c[3]*c[2]*c[2], 2*c[4]*c[1]*c[2], c[5]*c[1]*c[1]
        s = sum(float(abs(v).mid()) for v in (T1, T2, T3))
        if not float(abs(T1 - T2 + T3).mid()) <= 1e-25*(s + 1e-30): return False
        good += 1
        if good >= 3: return True
    return good > 0

def dalembert(F, x, y, p, log):
    """y = x phi(p) + g(p), also in x -> x^2, exp(x), log(x), 1/x and the same for y"""
    r, u, P = Dummy('r', real=True), Dummy('u', real=True), T_
    maps = [(lambda z: z, lambda z: [z]), (lambda z: z**2, lambda z: [sp.sqrt(z), -sp.sqrt(z)]), (sp.exp, lambda z: [sp.log(z)]), (sp.log, lambda z: [sp.exp(z), -sp.exp(z)]), (lambda z: 1/z, lambda z: [1/z]), (lambda z: z**3, lambda z: [sp.sign(z)*sp.Abs(z)**Rational(1, 3)])]
    one = maps[0]
    def straight(m, k):
        """with 1/x or 1/y the common factors go first: Newton's steps would run to their zeros at infinity"""
        if maps[4] not in (m, k): return collinear(F, x, y, p, m[0], k[0], m[1], k[1])
        if not F.is_rational_function(x, y, p): return False
        A, B = m[1](x)[0] if m == maps[4] else x, k[1](y)[0] if k == maps[4] else y
        G = sp.fraction(sp.together(F.subs({x: A, y: B, p: p*B.diff(y)/A.diff(x)}, simultaneous=True)))[0]
        G = sp.Mul(*[g for g, _ in sp.factor_list(sp.expand(G))[1] if g.has(p)])
        m, k = [one if q == maps[4] else q for q in (m, k)]
        return G.has(y) and collinear(G, x, y, p, m[0], k[0], m[1], k[1])
    for (a, ai), (b, bi) in sorted(itertools.product(maps, maps), key=lambda t: maps.index(t[0]) + maps.index(t[1])):
        if not attempt(lambda: straight((a, ai), (b, bi)), 3, False): continue
        rp, up = Dummy('r', positive=True), Dummy('u', positive=True)
        X, Y = ai(rp)[0], bi(up)[0]
        xd, yd = Dummy('x', positive=True), Dummy('y', positive=True)
        da, db = a(xd).diff(xd).subs(xd, X), b(yd).diff(yd).subs(yd, Y)
        H = F.subs({x: X, y: Y, p: P*da/db}, simultaneous=True)
        H = attempt(lambda: sp.powsimp(sp.expand(sp.powsimp(sp.expand(H)))), 2)
        if H is None: continue
        n = sp.fraction(sp.together(H))[0]
        for g in (attempt(lambda: poly_solve(n, up), 3) or [])[:2]:
            if g.has(up): continue
            phi = attempt(lambda: simp(g.diff(rp), 1), 2)
            if phi is None: continue
            if phi.has(rp):
                if not numzero(g.diff(rp, 2)): continue
                phi = simp(phi.subs(rp, 1))
            g0 = simp(g - rp*phi)
            if g0.has(rp): g0 = simp(g0.subs(rp, 1))
            q = attempt(lambda: lagrange(g, phi, g0, P), 15)
            if log is not None: log.append(('dalembert', str(a(x)), str(b(y)), str(phi), str(g0), q is not None))
            if q is None: continue
            M, N = q
            K = absval(M)
            N1 = simp(N/M) if not N.has(sp.Integral) else N/M
            R = C1/K + N1
            U = sp.expand(R*phi) + g0 if R.has(sp.Integral) else C1*simp(phi/K) + simp(N1*phi + g0)
            ps = p*b(y).diff(y)/a(x).diff(x)
            cst = ((a(x if a is not sp.log else sp.Abs(x)) - N1)*K).subs(P, ps)
            if N1.has(sp.Integral):
                N1b = bound(N1, P); R, U = C1/K + N1b, sp.expand((C1/K + N1b)*phi) + g0
                cst = ((a(x if a is not sp.log else sp.Abs(x)) - N1b)*K).subs(P, ps)
            return [Sol('P', (Xi, Yi), cst, ps) for Xi in ai(R) for Yi in bi(U)]
    return None

def swap_solution(sols, x, y, p):
    """solutions of the equation for x(y) -> solutions for y(x)"""
    out = []
    for s in sols:
        if s.kind in 'IR': out.append(s)
        elif s.kind == 'P': out.append(Sol('P', (s.e[1], s.e[0]), s.psi, s.par))
        elif s.kind == 'E': out.append(Sol('R', x - s.e.subs(x, y), s.psi))
    return out

def reduce_order(F, x, y, p, branches, log):
    """solvable for y: y = G(x, p) -> dp/dx = (p - G_x)/G_p, a first integral J(x, p), then back to x, y"""
    both = []
    for G in (attempt(lambda: poly_solve(F, y), 4) or [])[:2]:
        if G is None or G.has(y): continue
        Gp = G.diff(p)
        if Gp == 0: continue
        f = attempt(lambda: sp.factor(sp.together((p - G.diff(x))/Gp)), 3)
        if f is None or f == 0: continue
        J = solve_branch_any(f, x, p, log)
        if log is not None: log.append(('dp/dx', str(f)[:100], str(J)[:100]))
        if J is None: continue
        if branches:
            both.append((G, J))
            if len(both) == 2:
                # which of the two roots y = A +- H holds on the branch p = b(x, y) depends on the region
                (G1, J1), (G2, J2) = both
                c = sp.together((y - (G1 + G2)/2)*(G1 - G2))
                yield [Sol('I', pw(simp(c.subs(p, b)), J1.subs(p, b), J2.subs(p, b))) for b in branches]
            sols = [Sol('I', J.subs(p, b)) for b in branches]
            yield sols
        # explicit y
        Pp = attempt(lambda: isolate(J, p, C1), 2)
        if Pp is not None and not Pp.has(p):
            yield [Sol('E', simp(G.subs(p, Pp)), J)]
        Xp = attempt(lambda: isolate(J, x, C1), 2)
        if Xp is not None and not Xp.has(x):
            Xp = Xp.subs(p, T_)
            yield [Sol('P', (Xp, simp(G.subs(p, T_).subs(x, Xp))), J, p)]

def solve_branch_any(f, x, y, log=None):
    """explicit equation: coordinates first, then Darboux"""
    from .explicit import solve_quadrant, solve_rationalized
    from .darboux import solve_darboux
    def quick(g, a, b, l): return attempt(lambda: solve_quadrant(g, a, b, l, quick=True), 13)
    def dquick(g, a, b, l): return attempt(lambda: solve_darboux(g, a, b, l, 6), 15)
    def classes(g, a, b, l):
        from ..bridge import integral
        return attempt(lambda: integral(g, a, b, sec=8), 9)
    from .affine import solve_affine
    return solve_branch(f, x, y, log, [quick, dquick, classes, solve_affine, solve_rationalized, solve_quadrant, solve_darboux])

stages = []             # what solve_factor tried: (name, seconds), for the trace

def staged(name, gen, log):
    """a generator with its time in "stages"; an error in it ends it, not the program"""
    t, n = time.time(), 0
    try:
        for s in guarded(gen, log):
            stages.append('%s %.1f*' % (name, time.time() - t)); n += 1
            yield s
            t = time.time()
    finally:
        if time.time() - t > .05: stages.append('%s %.1f' % (name, time.time() - t))

def solve_factor(G, x, y, p, poly, F, log):
    """yield sets of solutions for one irreducible factor"""
    br = attempt(lambda: explicit_branches(G, p, poly), 5)
    if log is not None: log.append(('branches', str(br)[:200]))
    if br and len(br) == 1 and poly and sp.degree(G, p) == 1:
        I = solve_branch_any(br[0], x, y, log)
        if I is not None: yield [Sol('I', I)]
        return
    Gs = sp.fraction(sp.together(G.subs({x: y, y: x}, simultaneous=True).subs(p, 1/p)))[0]
    back_ = {x: y, y: x, p: 1/p}
    def clairaut():
        psi = attempt(lambda: clairaut_like(G, x, y, p), 8)
        if psi is not None: yield [Sol('R', simp_rel(G.subs(p, C1/psi)), p*psi)]
    def lagrange_():
        fast = attempt(lambda: dalembert(G, x, y, p, log), 14)
        if fast: yield from real_logs(fast)
    def lagrange_x():
        for fast in real_logs(attempt(lambda: dalembert(Gs, x, y, p, log), 10) or []):
            yield [Sol('P', (s.e[1], s.e[0]), s.psi.subs(back_, simultaneous=True), s.par.subs(back_, simultaneous=True)) for s in fast]
    def curves():
        from .symcurve import curve_solutions
        yield from curve_solutions(G, x, y, p, log)
    def slopes():
        if not br: return
        sols = []
        for b in br:
            I = attempt(lambda: solve_branch_any(b, x, y, log), 22)
            if I is None: return
            sols.append(Sol('I', I))
        yield sols
    def by_x():
        brs = [1/b.subs({x: y, y: x}, simultaneous=True) for b in br] if br else None
        for s in reduce_order(Gs, x, y, p, brs, log):
            out = []
            for q in s:
                if q.kind == 'I': out.append(Sol('I', q.e.subs({x: y, y: x}, simultaneous=True)))
                elif q.kind == 'P': out.append(Sol('P', (q.e[1], q.e[0]), q.psi.subs(back_, simultaneous=True), 1/p if q.par == p else q.par.subs(back_, simultaneous=True)))
                else: out.append(Sol('R', x - q.e.subs(x, y), q.psi.subs(back_, simultaneous=True)))
            yield out
    def separable():
        """every slope is a product X(x) Y(y): two integrals each"""
        if not br or not all(attempt(lambda: products(b, x, y), 2, False) for b in br): return
        one = lambda g, a, c, l: attempt(lambda: solve_quadrant(g, a, c, l, quick=True), 4)
        Is = []
        for b in br:
            Is.append(attempt(lambda: solve_branch(b, x, y, log, [one]), 7))
            if Is[-1] is None: return
        yield [Sol('I', I) for I in Is]
    for name, gen in (('clairaut', clairaut), ('separable', separable), ('conserved', lambda: conserved(G, x, y, p, log)), ('lagrange', lagrange_), ('pairs', lambda: pool_pairs(G, x, y, p, log)),
                      ('lagrange-x', lagrange_x), ('curves', curves), ('slopes', slopes), ('order', lambda: reduce_order(G, x, y, p, br, log)), ('order-x', by_x),
                      ('new variables', lambda: changed(G, x, y, p, poly, F, log))):
        yield from staged(name, gen(), log)

def products(b, x, y):
    """b = X(x) Y(y), numerically"""
    b, = concrete([b.replace(sp.sign, lambda u: S.One).replace(sp.Abs, lambda u: u)])       # signs do not matter for this
    e = [b, b.diff(x), b.diff(y), b.diff(x, y)]
    rnd, n = random.Random(4), 0
    with mp.workdps(30):
        for t in range(30):
            env = {s: rnd_real(rnd, s) for s in order(b.free_symbols | {x, y})}
            try: v = [val(q, env) for q in e]
            except NUM: continue
            if abs(v[0]*v[3] - v[1]*v[2]) > mp.mpf(10)**-18*(abs(v[0]*v[3]) + abs(v[1]*v[2]) + mp.mpf(10)**-12): return False
            n += 1
            if n > 4: return True
    return False

def real_logs(sols):
    """parametric curves with log|u| for log(u), so that one real constant serves both signs of u; then as they are"""
    if not sols: return
    if len(sols) == 2 and all(s.kind == 'P' and len(s.e) == 2 for s in sols) and sols[0].e[0] == sols[1].e[0] and sols[0].e[1] == -sols[1].e[1]:
        # y = +-g(_p): a factor |u| of g says no more than u
        z = [sp.Mul(*[a.args[0] if isinstance(a, sp.Abs) else a for a in sp.Mul.make_args(s.e[1])]) for s in sols]
        if z[0] != sols[0].e[1] and z[0] == -z[1]:
            yield from real_logs([Sol('P', (s.e[0], q), s.psi, s.par) for s, q in zip(sols, z)])
    f = lambda e: e.replace(lambda a: isinstance(a, sp.log) and a.args[0].has(T_) and not a.args[0].is_positive, lambda a: sp.log(sp.Abs(a.args[0])))
    if all(s.kind == 'P' and not any(e.has(S.ImaginaryUnit) for e in s.e) for s in sols):
        new = [Sol('P', tuple(f(e) for e in s.e), s.psi, s.par) for s in sols]
        if any(a.e != b.e for a, b in zip(new, sols)):
            for a, b in zip(new, sols): a.psi = None if b.psi is None else real_part_logs(b.psi)
            yield new
    yield sols

def real_part_logs(e):
    return e.replace(lambda a: isinstance(a, sp.log) and not a.args[0].is_positive, lambda a: sp.log(sp.Abs(a.args[0])))

_depth = [0]
def changed(G, x, y, p, poly, F, log):
    """G holds log or exp of one variable alone: that function (or its inverse) becomes the new variable (Kamke I, A 4; Ince, sec. 3.6)"""
    if _depth[0]: return
    def new(v):
        """(old variable as a function of the new one, new variable as a function of the old one)"""
        if any(a.args[0] == v for a in G.atoms(sp.log)): return (lambda t: sp.exp(t)), sp.log(v)
        ks = [sp.cancel(a.args[0]/v) for a in G.atoms(sp.exp) if a.args[0].has(v)]
        if ks and all(k.is_Rational for k in ks):
            k = sp.igcd(*[abs(k.p) for k in ks])/sp.Integer(sp.ilcm(*[k.q for k in ks]))
            return (lambda t: sp.log(t)/k), sp.exp(k*v)
        return None
    a, b = new(x), new(y)
    if a is None and b is None: return
    a, b = a or ((lambda t: t), x), b or ((lambda t: t), y)
    X, Y = a[0](x), b[0](y)                     # x and y stand for the new variables from here on
    H = sp.powsimp(sp.expand(G.subs({x: X, y: Y, p: p*Y.diff(y)/X.diff(x)}, simultaneous=True)))
    H = sp.expand(sp.expand_power_exp(sp.expand_log(H, force=True)))
    w = {v: Dummy('w', positive=True) for v in (x, y)}
    H = H.replace(lambda a: isinstance(a, sp.exp) and a.args[0].as_coeff_Mul()[1] in (x, y), lambda a: w[a.args[0].as_coeff_Mul()[1]]**a.args[0].as_coeff_Mul()[0])
    H = sp.fraction(sp.together(H))[0]
    H = sp.Mul(*[g**k for g, k in sp.factor_list(sp.expand(H))[1] if g not in w.values()]) if H.is_polynomial(p, *w.values()) else H
    if H.has(sp.log, sp.exp, *w.values()): return
    fs, pol = factors_in_p(H, p)
    if log is not None: log.append(('new variables', str(a[1]), str(b[1]), str(H)[:120]))
    if len(fs) != 1: return
    m = {x: a[1], y: b[1], p: p*b[1].diff(y)/a[1].diff(x)}
    _depth[0] += 1
    try:
        for sols in solve_factor(fs[0], x, y, p, pol, fs[0], log):
            out = []
            for s in sols:
                psi = None if s.psi is None else s.psi.subs(m, simultaneous=True)
                par = None if s.par is None else s.par.subs(m, simultaneous=True)
                g = None if s.guard is None else s.guard.subs(m, simultaneous=True)
                if s.kind in 'IR': out.append(Sol(s.kind, s.e.subs(m, simultaneous=True), psi, par, g))
                elif s.kind == 'E': out.append(Sol('R', b[1] - s.e.subs(x, a[1]), psi))
                else: out.append(Sol('P', (a[0](s.e[0]), b[0](s.e[1])), psi, par))
            yield out
    finally: _depth[0] -= 1

def simp_rel(e):
    n, d = sp.fraction(sp.together(e))
    g = attempt(lambda: sp.factor_list(sp.expand(n)), 4)
    if g:
        k = [f for f, _ in g[1] if f.has(C1)]
        if len(k) >= 1: return sp.Mul(*k)
    return n

def guarded(gen, log):
    """an error in one method ends the generator, not the program"""
    try:
        yield from gen
    except (Timeout, GeneratorExit): raise
    except Exception as e:
        if log is not None: log.append(('error', repr(e)[:200]))

def solve_all(P, log=None):
    """list of Sol that together are the general solution, or None"""
    F, x, y, p = P.F, P.x, P.y, P.p
    n = sp.fraction(sp.together(F))[0]
    fs, poly = factors_in_p(F, p)
    if not poly:
        def direct():
            for s in guarded(solve_factor(F, x, y, p, False, F, log), log):
                if attempt(lambda: test_implicit(F, x, y, p, s, log=log), 15, False): return s
        t = time.time()
        r = attempt(direct, 9)
        if r: return r
        whole = time.time() - t < 8.5
        G = attempt(lambda: rationalize(F, p), 4)
        if G is not None and G[0].is_polynomial(p):
            gs, _ = factors_in_p(G[0], p)
            r = attempt(lambda: solve_nonpoly(F, gs, x, y, p, log, G[1]), 24)
        return r or (None if whole else direct())
    out = []
    for G in fs:
        got = None
        for s in guarded(solve_factor(G, x, y, p, True, F, log), log):
            if any(has_undone(q) for q in s) : continue
            if attempt(lambda: test_implicit(G, x, y, p, s, log=log), 15, False):
                got = s; break
        if got is None: return None
        out += got
    if len(fs) > 1 and not attempt(lambda: test_implicit(sp.Mul(*fs), x, y, p, out, log=log), 15, False): return None
    return out

def has_undone(s):
    es = s.e if isinstance(s.e, tuple) else (s.e,)
    for e in es:
        for I in e.atoms(sp.Integral):
            if not I.function.atoms(AppliedUndef): return True
    return False

def solve_nonpoly(F, gs, x, y, p, log, guard=None):
    """branches of the polynomial G that satisfy the original F"""
    sols = []
    for G in gs:
        br = explicit_branches(G, p, True)
        psi = attempt(lambda: clairaut_like(F, x, y, p), 6)
        if psi is not None:
            s = [Sol('R', F.subs(p, C1/psi), p*psi)]
            if attempt(lambda: test_implicit(F, x, y, p, s, log=log), 15, False): return s
        if not br: return None
        for b in br:
            t, bad = branch_holds(F, b, x, y, p)
            if t == 0: continue
            gd = None
            if bad:
                if guard is None: return None
                gd = simp(guard.subs(p, b))
            I = solve_branch_any(b, x, y, log)
            if I is None: return None
            sols.append(Sol('I', I, guard=gd))
    if sols and test_implicit(F, x, y, p, sols, log=log): return sols
    return None

def branch_holds(F, b, x, y, p):
    """does p = b(x, y) satisfy F somewhere?"""
    Fc, bc = concrete([F, b])
    rnd = random.Random(9)
    ok = bad = 0
    with mp.workdps(40):
        for t in range(100):
            env = {s: rnd_real(rnd, s) for s in order(Fc.free_symbols | bc.free_symbols | {x, y})}
            try:
                q = val(bc, env)
                if isinstance(q, mp.mpc) and abs(q.imag) > 1e-25: continue
                v = val(Fc, {**env, p: mp.re(q)})
                if is_zero(v, 1, 25): ok += 1
                else: bad += 1
            except NUM: continue
    return ok, bad
