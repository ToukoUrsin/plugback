"""Point symmetries of F(x, y, p) = 0 of any degree in p: in canonical coordinates r, u the equation is a curve H(u, P) = 0,
P = du/dr, and r = int du/P.  Sources: Lie; Cheb-Terrab, Duarte, da Mota 1996 (gr-qc/9607037); equations without x or y and
homogeneous equations of higher degree: Kamke I, A 4.; parametrising a curve of genus 0 by a pencil of lines."""
import random, itertools
import sympy as sp
import mpmath as mp
from sympy import S, Dummy, Rational
from .core import *
from .integ import integrate, concrete, rnd_real, clean_exp
from .explicit import simp, tidy, numzero, bound
from . import implicit as im
from sympy.core.function import AppliedUndef

def families(x, y):
    """(name, xi, eta, coordinates) with xi, eta linear in an unknown constant k: X = X0 + k X1"""
    out = []
    # translation in x^i, y^j: xi = x^(1-i)/i, eta = k y^(1-j)/j ; scaling: xi = x, eta = k y ; mixed
    for i, j in ((1, 1), (2, 1), (1, 2), (2, 2), (-1, 1), (1, -1)):
        out.append((('tr', i, j), x**(1 - i)/i, y**(1 - j)/j))
    out.append((('sc',), x, y))
    out.append((('ex',), S.One, y))
    out.append((('lg',), x, S.One))
    return out

def point_env(F, x, y, p, n=5):
    return im.surface_points(F, x, y, p, n)

def find_symmetries(F, x, y, p, pts=None):
    """constants k with (xi, k*eta) a symmetry of F = 0; k = oo stands for (0, eta)"""
    par = F.free_symbols - {x, y, p}
    fam = families(x, y)
    pts = pts or surface(F, x, y, p, 6)
    res = []
    if len(pts) < 4: return res
    with mp.workdps(40):
        for name, xi, eta in fam:
            x1, x2, e1, e2 = xi, xi.diff(x), eta, eta.diff(y)
            ks, bad = [], False
            for env, G in pts:
                P0 = env[p]
                a = val(xi, env)*G[0] - P0*val(x2, env)*G[2]               # xi F_x - p xi_x F_p
                b = val(eta, env)*G[1] + P0*val(e2, env)*G[2]              # eta F_y + p eta_y F_p
                ks.append((a, b))
            sa = [abs(a) for a, b in ks]; sb = [abs(b) for a, b in ks]
            sc = [abs(G[0]) + abs(G[1]) + abs(G[2]) + mp.mpf(10)**-20 for env, G in pts]
            za = all(a < s*mp.mpf(10)**-25 for a, s in zip(sa, sc))
            zb = all(b < s*mp.mpf(10)**-25 for b, s in zip(sb, sc))
            if za: res.append((name, S.Zero))
            if zb: res.append((name, None))
            if za or zb or any(b < s*mp.mpf(10)**-25 for b, s in zip(sb, sc)): continue
            k = [-a/b for a, b in ks]
            if any(abs(mp.im(q)) > 1e-18 for q in k): continue
            if any(abs(k[i] - k[i + 1]) > mp.mpf(10)**-22*(1 + abs(k[i])) for i in range(0, len(k) - 1, 2)): continue
            if all(abs(q - k[0]) < mp.mpf(10)**-20*(1 + abs(q)) for q in k):
                r = im.ratio(k[0])
                if r is not None: res.append((name, r)); continue
            if par:
                kk = symbolic_const(F, x, y, p, xi, eta)
                if kk is not None: res.append((name, kk))
    return res

def symbolic_const(F, x, y, p, xi, eta):
    """k = -(xi F_x - p xi_x F_p)/(eta F_y + p eta_y F_p) at a point (x, y, p) solved for one parameter-free unknown"""
    e = -(xi*F.diff(x) - p*xi.diff(x)*F.diff(p))/(eta*F.diff(y) + p*eta.diff(y)*F.diff(p))
    for v in (y, x):
        for s in (attempt(lambda: im.poly_solve(F, v), 3) or [])[:1]:
            k = attempt(lambda: sp.simplify(e.subs(v, s)), 4)
            if k is None: continue
            if k.has(x, y, p):
                for t in ({x: 1, y: 1, p: 1}, {x: 1, y: 1, p: 2}, {x: 2, y: 1, p: 1}):
                    q = attempt(lambda: sp.simplify(k.subs(t)), 2)
                    if q is not None and not q.has(sp.nan, sp.zoo, sp.oo): return q
            else: return k
    return None

def surface(F, x, y, p, n):
    """points on F = 0, two for each draw of the parameters: (env, gradient)"""
    Fc, = concrete([F])
    gr = [Fc.diff(v) for v in (x, y, p)]
    rnd = random.Random(3)
    out = []
    syms = Fc.free_symbols | {x, y}
    par = {}
    with mp.workdps(70):
        for t in range(14*n):
            if len(out) >= n: break
            if len(out) % 2 == 0: par = {s: rnd_real(rnd, s) for s in order(syms - {x, y, p})}
            env = dict(par)
            env[x], env[y] = abs(rnd_real(rnd)), abs(rnd_real(rnd))
            try:
                g = lambda q: val(Fc, {**env, p: q})
                z = mp.findroot(g, mp.mpc(rnd.uniform(-2, 2), rnd.uniform(-1, 1)), tol=mp.mpf(10)**-110, maxsteps=60, verify=False)
                if abs(g(z)) > mp.mpf(10)**-50: continue
                e2 = {**env, p: z}
                G = [val(a, e2) for a in gr]
                if abs(G[2]) < 1e-12 or abs(z) < 1e-12: continue
                out.append((e2, G))
            except im.NUM: continue
            except ArithmeticError: continue
    return out if len(out) >= n - 1 else []

def coordinates(name, k, x, y, R, U):
    """r(x, y), u(x, y) and x(R, U), y(R, U) for each sign choice"""
    if k is None:                                   # (0, eta): r depends on y only, u = x
        if name[0] == 'tr': 
            j = name[2]
            return y**j, x, [(U, s*R**Rational(1, j)) for s in ((1, -1) if j % 2 == 0 else (1,))]
        if name[0] in ('sc', 'ex'): return sp.log(y), x, [(U, sp.exp(R)), (U, -sp.exp(R))]
        return y, x, [(U, R)]
    if name[0] == 'tr':
        i, j = name[1:]
        return x**i, y**j - k*x**i, [(s*R**Rational(1, i), t*(U + k*R)**Rational(1, j)) for s in ((1, -1) if i % 2 == 0 else (1,)) for t in ((1, -1) if j % 2 == 0 else (1,))]
    if name[0] == 'sc':
        return sp.log(x), y*x**(-k), [(sp.exp(R), U*sp.exp(k*R))]
    if name[0] == 'ex':
        return x, y*sp.exp(-k*x), [(R, U*sp.exp(k*R))]
    if name[0] == 'lg':
        return sp.log(x), y - k*sp.log(x), [(sp.exp(R), U + k*R)]

def polar(F, x, y, p, pts):
    """rotation symmetry: xi = -y, eta = x"""
    if not pts: return False
    with mp.workdps(40):
        for env, G in pts:
            q = env[p]
            v = -env[y]*G[0] + env[x]*G[1] + (1 + q*q)*G[2]
            if abs(v) > mp.mpf(10)**-24*(abs(G[0]) + abs(G[1]) + abs(G[2]) + mp.mpf(10)**-20): return False
    return True

def curve_solutions(F, x, y, p, log=None):
    """yield lists of Sol"""
    pts = surface(F, x, y, p, 6)
    if not pts: return
    R, U, P = Dummy('r', real=True), Dummy('u', real=True), Dummy('P', real=True)
    Up, Rp = Dummy('u', positive=True), Dummy('r', positive=True)
    if polar(F, x, y, p, pts):
        # r = angle, u = radius^2; at angle 0: x = sqrt(u), y = 0, p = 2u/P
        H = F.subs({x: sp.sqrt(Up), y: 0, p: 2*Up/P}, simultaneous=True)
        if log is not None: log.append(('rotation',))
        yield from from_curve(H, Up, P, x**2 + y**2, sp.atan(y/x), lambda uu, rr: [(s*sp.sqrt(uu)*sp.cos(rr), s*sp.sqrt(uu)*sp.sin(rr)) for s in (1, -1)],
                              (2*x + 2*y*p)*(x**2 + y**2)/(x*p - y), F, x, y, p, log)
    for name, k in find_symmetries(F, x, y, p, pts):
        if name[0] == 'sc' and k is not None and not k.is_Integer:
            # y/|x|^k: the half planes x > 0 and x < 0 are different equations
            Fm = F.subs({x: -x, p: -p}, simultaneous=True)
            a = attempt(lambda: half(F, x, y, p, k, log), 12, [])
            if not real_side(Fm, x, y, p):          # no real solutions for x < 0
                yield from a[:3]
                continue
            b = attempt(lambda: half(Fm, x, y, p, k, log), 12, [])
            if not real_side(F, x, y, p):
                m = {x: -x, p: -p}
                yield from ([im.Sol('P', (-s.e[0], s.e[1]), s.psi.subs(m, simultaneous=True), s.par.subs(m, simultaneous=True)) if s.kind == 'P' else im.Sol('I', s.e.subs(x, -x), guard=-x) for s in B] for B in b[:3])
                continue
            m = {x: -x, p: -p}
            for A, B in itertools.product(a[:3], b[:3]):
                yield A + [im.Sol('P', (-s.e[0], s.e[1]), s.psi.subs(m, simultaneous=True), s.par.subs(m, simultaneous=True)) if s.kind == 'P'
                           else im.Sol('I', s.e.subs(x, -x), guard=-x) for s in B]
            continue
        r, u, inv = coordinates(name, k, x, y, R, U)
        if log is not None: log.append(('symmetry', str(name), str(k)))
        xd, yd = Dummy('x', positive=True), Dummy('y', positive=True)
        # p from P at R = r0
        r0, u0 = r.subs({x: xd, y: yd}), u.subs({x: xd, y: yd})
        rx, ry, ux, uy = r0.diff(xd), r0.diff(yd), u0.diff(xd), u0.diff(yd)
        pp = (P*rx - ux)/(uy - P*ry)
        base = S.One if name[0] in ('tr',) else S.Zero
        X, Y = coordinates(name, k, xd, yd, Rp, Up)[2][0]
        for b in ((S.One,) if name[0] == 'tr' else (S.Zero,)):
            if name[0] == 'tr' and name[1] == 1 and name[2] == 1: b = S.Zero
            if name[0] == 'tr' and k is None and name[2] == 1: b = S.Zero
            if name[0] == 'tr' and k is not None and name[1] == 1 and k == 0: b = S.Zero
            if name[0] in ('ex',) and k is not None: b = S.Zero
            if name[0] == 'lg' and k is None: b = S.Zero
            X0, Y0 = X.subs(Rp, b), Y.subs(Rp, b)
            pq = attempt(lambda: simp(limit_sub(pp, {xd: X0, yd: Y0})), 3)
            if pq is None: continue
            H = F.subs({x: X0, y: Y0, p: pq}, simultaneous=True)
            if H.has(sp.nan, sp.zoo, sp.oo): continue
            Pxy = (u.diff(x) + u.diff(y)*p)/(r.diff(x) + r.diff(y)*p)
            yield from from_curve(H, Up, P, u, r, lambda uu, rr: [(a.subs({R: rr, U: uu}, simultaneous=True), c.subs({R: rr, U: uu}, simultaneous=True)) for a, c in inv], Pxy, F, x, y, p, log)

def real_side(F, x, y, p):
    """is F real for real x > 0, y, p anywhere?"""
    Fc, = concrete([F])
    rnd = random.Random(12)
    with mp.workdps(30):
        for t in range(30):
            env = {s: rnd_real(rnd, s) for s in order(Fc.free_symbols | {x, y, p})}
            env[x] = abs(env[x])
            try: v = val(Fc, env)
            except im.NUM: continue
            if abs(mp.im(v)) < mp.mpf(10)**-20*(1 + abs(v)): return True
    return False

def half(F, x, y, p, k, log):
    """solutions with x > 0 for the scaling (x, k y)"""
    U, P = Dummy('u', positive=True), Dummy('P', real=True)
    H = F.subs({x: 1, y: U, p: P + k*U}, simultaneous=True)
    u, r = y*x**(-k), sp.log(x)
    Pxy = x*p*x**(-k) - k*u
    out = []
    for s in from_curve(H, U, P, u, r, 'half', Pxy, F, x, y, p, log):
        for q in s:
            if q.kind == 'I': q.guard = x
        out.append(s)
        if len(out) > 3: break
    fixed = []
    for s in out:
        t = []
        for q in s:
            if q.kind == 'P':
                g, J, ps = q.e
                # x = C1 E with C1 > 0; exp(C1) in its place would let a complex constant change the sign of x^k alone
                E = im.absval(clean_exp(sp.exp(J)))
                t.append(im.Sol('P', (C1_()*E, g*C1_()**k*sp.powsimp(E**k)), x/E.subs(im.T_, ps), ps))
            else: t.append(q)
        fixed.append(t)
    return fixed

def C1_(): return im.C1

def limit_sub(e, d):
    q = e.subs(d, simultaneous=True)
    if q.has(sp.nan, sp.zoo, sp.oo): q = sp.cancel(sp.together(e)).subs(d, simultaneous=True)
    return q

def numer(H):
    return sp.fraction(sp.together(sp.powsimp(sp.expand(H))))[0]

def from_curve(H, u, P, uxy, rxy, back, Pxy, F, x, y, p, log):
    T, C1 = im.T_, im.C1
    n = attempt(lambda: numer(H), 4)
    if n is None: return
    if log is not None: log.append(('curve', str(n)[:120]))
    ur = Dummy('u', real=True)
    fs = [n]
    if n.is_polynomial(P): fs = [f for f, _ in (attempt(lambda: sp.factor_list(sp.expand(n))[1], 4) or [(n, 1)]) if f.has(P)]
    # u = g(P): r = int g'(P)/P dP
    if len(fs) == 1:
        for g in (attempt(lambda: im.poly_solve(fs[0], u), 4) or []):
            if g.has(u): continue
            gT = g.subs(P, T)
            J = attempt(lambda: integrate(simp(gT.diff(T)/T), T, 8), 14)
            if J is None or J.has(sp.Integral) and not J.atoms(AppliedUndef): continue
            sols = param(gT, J, T, back, rxy, Pxy, x, y, p)
            if log is not None: log.append(('u of P', str(gT)[:60], str(J)[:60]))
            yield from im.real_logs(sols)
        g = attempt(lambda: power_curve(fs[0], u, P), 3)
        if g is not None:
            U_, P_, tt, tpar = g
            J = attempt(lambda: integrate(simp(sp.diff(U_, tt)/P_), tt, 8), 14)
            if J is not None and not J.has(sp.Integral):
                yield from im.real_logs(param(U_.subs(tt, T), J.subs(tt, T), tpar, back, rxy, Pxy, x, y, p, uxy, u, P))
        q = attempt(lambda: rational_curve(fs[0], u, P), 5)
        if q is not None:
            U_, P_, tt, tpar = q
            J = attempt(lambda: integrate(simp(sp.diff(U_, tt)/P_), tt, 8), 14)
            if J is not None and not J.has(sp.Integral):
                if log is not None: log.append(('rational curve', str(U_)[:60], str(P_)[:60]))
                yield from im.real_logs(param(U_.subs(tt, T), J.subs(tt, T), tpar, back, rxy, Pxy, x, y, p, uxy, u, P))
    # P = h_i(u), all branches
    br = []
    for f in fs:
        b = attempt(lambda: im.explicit_branches(f, P, f.is_polynomial(P)), 4)
        if not b: return
        br += b
    out = []
    for h in br:
        if h == 0: return
        hr = h.subs(u, ur)
        J = attempt(lambda: integrate(simp(1/hr), ur, 8), 16)
        if J is None or J.has(sp.Integral) and not J.atoms(AppliedUndef): return
        if J.has(sp.Integral): J = bound(J, ur)
        out.append(im.Sol('I', J.subs(ur, uxy) - rxy))
    yield out

def param(g, J, tpar, back, rxy, Pxy, x, y, p, uxy=None, u=None, P=None):
    """x, y as functions of the parameter; r = J + C1"""
    T, C1 = im.T_, im.C1
    if J.has(sp.Integral): J = bound(J, T)
    ps = Pxy if uxy is None else tpar.subs({u: uxy, P: Pxy}, simultaneous=True)
    if back == 'half': return [im.Sol('P', (g, J, ps))]
    logs = rxy.has(sp.log)
    out = []
    for X, Y in back(g, J + C1 if not logs else Dummy('zz')):
        pass
    if logs:
        # exp(J + C) = C * exp(J), kept real
        E = im.absval(clean_exp(sp.exp(J)))
        z = Dummy('z', positive=True)
        for X, Y in back(g, sp.log(z)):
            X, Y = sp.powsimp(sp.expand_log(X)), sp.powsimp(sp.expand_log(Y))
            for sg in (1, -1):
                pass
            X1, Y1 = X.subs(z, C1*E), Y.subs(z, C1*E)
            w = x if rxy.has(x) else y
            cst = w/E.subs(T, ps)
            if Y.has(z) and X.has(z):
                # y = u*x^k: for x < 0 and fractional k the formula with |x| keeps y real
                pass
            out.append(im.Sol('P', (X1, Y1), cst, ps))
        return out[:1] if rxy.has(x) or True else out
    cst = rxy - J.subs(T, ps)
    for X, Y in back(g, J + C1): out.append(im.Sol('P', (X, Y), cst, ps))
    return out

def power_curve(H, u, P):
    """(a P + b u)^n + terms linear in u, P: v = a P + b u parametrises"""
    n = sp.Poly(sp.expand(H), u, P)
    d = n.total_degree()
    top = sum(c*u**m[0]*P**m[1] for m, c in n.terms() if sum(m) == d)
    fl = sp.factor_list(top)[1]
    if len(fl) != 1 or not fl[0][0].has(u) or not fl[0][0].has(P): return None
    L = sp.Poly(fl[0][0], u, P)
    if L.total_degree() != 1: return None
    v = Dummy('v', real=True)
    a, b = L.coeff_monomial(P), L.coeff_monomial(u)
    G = sp.expand(H.subs(P, (v - b*u)/a))
    if sp.degree(G, u) != 1: return None
    G = sp.Poly(G, u)
    Uv = sp.factor(-G.nth(0)/G.nth(1))
    return Uv, sp.factor((v - b*Uv)/a), v, a*P + b*u

def rational_curve(H, u, P):
    """H(u, P) = 0 with only two different degrees for some weights: u^a = t P^b"""
    n = sp.Poly(sp.expand(H), u, P)
    ms = [(m, c) for m, c in n.terms()]
    t = Dummy('t', real=True)
    for a, b in ((1, 1), (2, 1), (1, 2), (1, -1), (3, 1), (1, 3), (3, 2), (2, 3), (2, -1), (1, -2)):
        # weights: u = s^a.., use u = t^? : put u = t*P^(b/a) only with a = 1, or P = t*u^(a/b) with b = 1
        if a == 1:
            deg = sorted({m[0]*b + m[1] for m, c in ms})
            if len(deg) != 2: continue
            # P^(d2-d1) = -A(t)/B(t)
            A = sum(c*t**m[0] for m, c in ms if m[0]*b + m[1] == deg[0])
            B = sum(c*t**m[0] for m, c in ms if m[0]*b + m[1] == deg[1])
            if deg[1] - deg[0] != 1: continue
            Pv = sp.factor(-A/B)
            return sp.factor(t*Pv**b), Pv, t, u/P**b
        if b == 1:
            deg = sorted({m[1]*a + m[0] for m, c in ms})
            if len(deg) != 2 or deg[1] - deg[0] != 1: continue
            A = sum(c*t**m[1] for m, c in ms if m[1]*a + m[0] == deg[0])
            B = sum(c*t**m[1] for m, c in ms if m[1]*a + m[0] == deg[1])
            Uv = sp.factor(-A/B)
            return Uv, sp.factor(t*Uv**a), t, P/u**a
    return None
