"""First integrals Phi with D Phi = 0, D = d/dt + sum f_i d/dX_i, in a finite space of products of kernels and logarithms of factors.
Linear algebra modulo a prime; idea: undetermined coefficients for integrating factors (Cheb-Terrab, Roche physics/9711027) and
Darboux/Prelle-Singer sums c_i log P_i (Prelle-Singer 1983; Avellar et al. math-ph/0508001), own implementation."""
import itertools, random, time
import sympy as sp
from ..linalg import leftmost, rank, rational
from ..zero import NoVal, P, Point, root_orders
from .tools import *
from .sym import base, kernels

def factors(es, X):
    o = set()
    for e in es:
        for part in sp.fraction(sp.together(e)):
            try:
                for g, _ in sp.factor_list(part)[1]:
                    if g.free_symbols & set(X) and size(g) < 25: o.add(g)
            except (sp.PolynomialError, NotImplementedError): pass
    return o

def search(f, X, t, B, params=(), seed=11):
    """integrals in the span of B; coefficients may be polynomials of degree one in the parameters"""
    rng = random.Random(seed); ro = root_orders(*[sp.sympify(e) for e in f], *B)
    D = [[sp.diff(b, t)]+[sp.diff(b, v) for v in X] for b in B]; pm = [sp.S.One]+list(params) if params else [sp.S.One]
    if len(params) > 1 and len(B)*(1+len(params)+len(params)*(len(params)+1)//2) < 260: pm += [a*b for a, b in itertools.combinations_with_replacement(params, 2)]
    n = len(B)*len(pm); rows = []; tries = 0
    while len(rows) < n+12 and tries < 4*n+80:
        tries += 1
        try:
            pt = Point(rng, ro); fv = [pt(e) for e in f]; pv = [pt(m) for m in pm]; row = []
            for d in D:
                s = pt(d[0])+sum(a*pt(b) for a, b in zip(fv, d[1:]) if b != 0); row += [s*c % P for c in pv]
            rows.append(row)
        except NoVal: continue
    if len(rows) < n+3: return []
    out = []
    for v in leftmost(rows, n):
        c = [rational(a) for a in v]
        if any(a is None for a in c): continue
        e = sum(c[i*len(pm)+j]*pm[j]*B[i] for i in range(len(B)) for j in range(len(pm)) if c[i*len(pm)+j] != 0)
        if e.free_symbols & set(X): out.append(tidy(e))
    return out
def tidy(e):
    """pure sums of logarithms (and terms in t): exponentiate"""
    ts = sp.Add.make_args(sp.expand(e)); lg = [s for s in ts if s.has(sp.log)]
    if lg and all(isinstance(s.as_coeff_Mul()[1], sp.log) for s in lg):
        rest = [s for s in ts if not s.has(sp.log)]; cs = [s.as_coeff_Mul()[0] for s in lg]; k = sp.ilcm(*[c.q for c in cs])/sp.igcd(*[c.p for c in cs]) if len(cs) else 1
        k = sp.Rational(k); m = sp.Mul(*[s.as_coeff_Mul()[1].args[0]**(c*k) for s, c in zip(lg, cs)])
        return m*sp.exp(k*sum(rest)) if len(rest) < 2 else e
    return sp.factor(e) if len(ts) < 6 else e
def independent(L, X, need, seed=3):
    """greedy choice of integrals whose gradients in X are independent"""
    rng = random.Random(seed); got = []
    for e in L:
        c = got+[e]
        for _ in range(10):
            try:
                pt = Point(rng, root_orders(*c)); r = rank([[pt(sp.diff(g, v)) for v in X] for g in c], len(X)); break
            except NoVal: r = 0
        if r == len(c): got = c
        if len(got) == need: break
    return got

def monos(V, deg, neg=()):
    o = []
    for e in itertools.product(range(deg+1), repeat=len(V)):
        if 0 < sum(e) <= deg: o.append(sp.Mul(*[v**k for v, k in zip(V, e)]))
    return sorted(o, key=lambda b: (sp.Poly(b, *V).total_degree(), str(b)))

def system_integrals(f, X, t, params=(), cap=150):
    fs = sorted(factors(f, X) | set(X) | {a-b for a, b in itertools.combinations(X, 2)} | {a+b for a, b in itertools.combinations(X, 2)}, key=lambda g: (size(g), str(g)))[:10]
    V = [t]+list(X); ker = set()
    for e in f:
        for a in sp.sympify(e).atoms(sp.exp, sp.sin, sp.cos, sp.log):
            if a.free_symbols == {t}: ker.add(a)
    got = []
    for deg in (2, 3):
        B = monos(V, deg)
        for k in sorted(ker, key=str)[:3]: B += [k]+[k*v for v in X]+([1/k*v for v in X] if isinstance(k, sp.exp) else [])
        B += [sp.log(g) for g in fs]+([sp.log(t)] if any(sp.sympify(e).has(t) for e in f) else [])+[v/w for v in V for w in V if v != w]+[1/v for v in V]
        if len(B)*(1+len(params)) > cap*2: break
        got = independent(search(f, X, t, B, params), X, len(X))
        if len(got) == len(X): break
    return got

def scalar_integrals(w, params=(), cap=110):
    """Phi(x,y,p) for y''=w"""
    kx, ky = kernels(w); bx, by = base(x, kx), base(y, ky)
    B = sorted({sp.powsimp(a*b*p**k) for a in bx for b in by for k in (0, 1, 2)}-{sp.S.One}, key=lambda b: (size(b), str(b)))[:cap]
    fs = sorted(factors([w], [x, y, p]) | {p, y, x*p-y, x, x*p+y}, key=lambda g: (size(g), str(g)))[:9]
    # exp(k x): k = rational multiple of the damping or of the square root of the linear coefficient (autonomous equations)
    E = []
    if free(w, x):
        c = set()
        try:
            a = sp.diff(w, p).subs({y: 0, p: 0}); b = sp.diff(w, y).subs({y: 0, p: 0})
            c = {nf(e, 1) for e in (a, sp.sqrt(sp.factor(b)), sp.sqrt(sp.factor(a*a+4*b))) if e != 0 and not e.has(sp.nan, sp.zoo, sp.oo)}
        except Exception: pass
        c = {sp.powdenest(e, force=True) for e in c}
        E = [[sp.exp(r*e*x)*m for m in (p, p**2, p*y, p*y**2, y, y**2, y**3, y**4, 1)] for e in c for r in (1, -1, 2, -2, sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(2, 3), -sp.Rational(2, 3), 3, -3, sp.Rational(4, 3), sp.Rational(-4, 3), 4, -4, 6, -6)]
    L = search([p, w], [y, p], x, B+[sp.log(g) for g in fs], params)
    for e in E:
        if len(L) >= 2: break
        L += search([p, w], [y, p], x, e, params)
    return independent(L, [y, p], 2)

def exact(w, n, sec=6):
    """first integrals I of y^(n) = w with mu (y^(n)-w) = dI/dx for simple mu, by integrating the highest derivative away again and again
    (exact equations: Ince, Ordinary Differential Equations, 5.2; Kamke 1944, A 23)"""
    end, o = time.time()+sec, []; y0, y1 = Y[0], Y[1]
    D = lambda e: sp.diff(e, x)+sum(sp.diff(e, Y[j])*Y[j+1] for j in range(n))
    for mu in (sp.S.One, y1, x, y0, 1/y0, 1/y1, 1/x, x**2, x*y1, x*y0, 1/y0**2, 1/y1**2, y0*y1):
        E, I = sp.expand(mu*(Y[n]-w)), sp.S.Zero
        for k in range(n-1, -1, -1):
            if time.time() > end: return o
            a = nf(sp.diff(E, Y[k+1]), 1)
            if not free(a, Y[k+1]): break
            if a == 0: continue
            a = a.subs(Y[k+1], 1) if a.has(Y[k+1]) else a; J = tryit(2, INT, a, Y[k], 2, False)
            if J is None: break
            I += J; E = nf(sp.expand(E-D(J)), 1)
            if E.has(Y[k+1]) and not free(E, Y[k+1]): break
        else:
            if all(free(E, v) for v in Y[:n+1]):
                F = tryit(2, INT, E.subs({v: 1 for v in Y[:n+1]}), x, 2, False) if E != 0 else sp.S.Zero
                if F is not None: o.append(nf(I+F, 1))
        if len(o) == n: break
    return o
