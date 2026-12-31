"""Point symmetries of y''=w(x,y,p) with xi, eta in a finite space of products of kernels.
Determining equation: Lie 1891, Olver ch. 2; solved as a linear system modulo a prime (own implementation), after Cheb-Terrab, Duarte, da Mota gr-qc/9703082."""
import random
import sympy as sp
from ..linalg import modular, rational
from ..zero import NoVal, P, Point, root_orders
from .tools import *

def kernels(w):
    """functions of x alone and of y alone that occur"""
    kx, ky = set(), set()
    for e in sp.preorder_traversal(w):
        if isinstance(e, (sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh, sp.tanh, sp.cot)) or (e.is_Pow and not e.exp.is_Integer):
            es = [e] if not isinstance(e, sp.exp) else [sp.exp(t) for t in sp.Add.make_args(sp.expand(e.args[0]))]
            for t in es:
                f = t.free_symbols & {x, y, p}
                if f == {x}: kx.add(t)
                elif f == {y}: ky.add(t)
    return kx, ky
def base(v, ks):
    m = [v**0, v, v**2, 1/v, v**3, 1/v**2]; o = list(m)
    for k in sorted(ks, key=str)[:4]:
        if isinstance(k, (sp.sin, sp.cos, sp.tan, sp.cot)): pass
        else: o += ([sp.exp(k.args[0]/2), sp.exp(-k.args[0]/2)] if isinstance(k, sp.exp) else [])+[k, 1/k, v*k, k/v] if not isinstance(k, sp.log) else [k, v*k, k/v, 1/k, 1/(v*k)]
        if isinstance(k, (sp.sin, sp.cos, sp.tan, sp.cot)): a = k.args[0]; o += [sp.sin(a), sp.cos(a), sp.tan(a), 1/sp.cos(a), 1/sp.sin(a), 1/sp.tan(a), sp.sin(a)**2, v*sp.sin(a), v*sp.cos(a), v*sp.tan(a)]
        if k.is_Pow: o += [k**2, 1/k**2]
    out = []
    for t in o:
        if t not in out: out.append(t)
    return out

def symmetries(w, params=(), cap=84, seed=5, extra=()):
    kx, ky = kernels(w); bx, by = base(x, kx), base(y, ky); rng = random.Random(seed)
    B = sorted({sp.powsimp(a*b) for a in bx for b in by}, key=lambda t: (size(t), str(t)))[:cap]
    B += [t for t in extra if t not in B]
    r = _solve_ansatz(w, B, params, rng)
    if len(r) < 2:                                        # rational coefficients: denominators from the equation
        from .fint import factors
        den = [g for g in factors([1/sp.denom(sp.together(w))], [x, y]) if not g.is_Symbol and not g.has(p) and size(g) < 15][:3]
        nu = sorted({sp.powsimp(a*b*x**i*y**j) for a in [1]+[k for k in list(kx)[:2]] for b in [1]+[k for k in list(ky)[:2]]+[1/k for k in list(ky)[:2] if isinstance(k, sp.exp)] for i in range(4) for j in range(4) if i+j < 5}, key=lambda t: (size(t), str(t)))[:70]
        for g in den:
            r += [X for X in _solve_ansatz(w, [m/g for m in nu], params, rng) if X not in r]
            if len(r) > 1: break
    a = sp.diff(w, p)
    if len(r) < 2 and a != 0 and free(a, x) and free(a, y) and free(a, p):      # damping a: exp(k a x) with rational k
        a = nf(a, 1); r += [X for X in _solve_ansatz(w, [sp.exp(sp.Rational(n, d)*a*x)*b for n, d in ((-1, 3), (-1, 5), (-1, 2), (-1, 1), (-2, 1), (-2, 3), (-3, 5), (-1, 4), (-2, 5)) for b in (1, y)], params, rng) if X not in r]
    return r

def _solve_ansatz(w, B, params, rng):
    W = [w]+[sp.diff(w, v) for v in (x, y, p)]
    D = [[b, sp.diff(b, x), sp.diff(b, y), sp.diff(b, x, 2), sp.diff(b, x, y), sp.diff(b, y, 2)] for b in B]
    n = len(B); rows = []; tries = 0; pv = {c: sp.Integer(rng.randrange(10**15, 10**17)) for c in params}; ro = root_orders(w, *B)
    pvi = {c: int(v) % P for c, v in pv.items()}
    kx = {}
    while len(rows) < 2*n+12 and tries < 8*n+100:
        tries += 1
        try:
            pt = Point(rng, ro, pvi); q0 = pt(p); w0, wx, wy, wp = [pt(e) for e in W]
            xi, eta = [], []
            for d in D:
                b, bx, by, bxx, bxy, byy = [pt(e) for e in d]
                xi.append((-bxx*q0-2*bxy*q0**2-byy*q0**3-(2*bx+3*by*q0)*w0-b*wx+(bx*q0+by*q0**2)*wp) % P)
                eta.append((bxx+2*bxy*q0+byy*q0**2+by*w0-b*wy-(bx+by*q0)*wp) % P)
            rows.append(xi+eta)
        except NoVal: continue
    if len(rows) < 2*n+4: return []
    res = []
    for v in modular(rows, 2*n):
        c = [rational(a) for a in v]
        if any(t is None for t in c) or max((abs(t.p)+t.q for t in c)) > 10**6:
            if params:
                S = [i for i, a in enumerate(v) if a]; s = _support(w, B, S, W, D, params)
                res += s
            continue
        res.append((sum(c[i]*B[i] for i in range(n)), sum(c[n+i]*B[i] for i in range(n))))
    return res
def _support(w, B, S, W, D, params):
    """coefficients that depend on parameters: solve symbolically on the few functions that occur"""
    if len(S) > 7: return []
    n = len(B); u = sp.symbols('u0:%d' % len(S)); e = 0
    for c, i in zip(u, S):
        b, bx, by, bxx, bxy, byy = D[i % n]
        e += c*((-bxx*p-2*bxy*p**2-byy*p**3-(2*bx+3*by*p)*W[0]-b*W[1]+(bx*p+by*p**2)*W[3]) if i < n else (bxx+2*bxy*p+byy*p**2+by*W[0]-b*W[2]-(bx+by*p)*W[3]))
    eqs = []; rng = random.Random(1)
    e = sp.powsimp(sp.expand(sp.numer(sp.together(e))))
    try:
        gens = sorted({t for t in sp.preorder_traversal(e) if (t.free_symbols & {x, y, p}) and not t.is_Add and not t.is_Mul and not (t.is_Pow and t.exp.is_Integer)}, key=str)
        eqs = sp.Poly(e, *gens).coeffs()
    except sp.PolynomialError: return []
    s = tryit(4, sp.solve, eqs, u, dict=True)
    if not s: return []
    s = s[0]; fr = [c for c in u if c not in s]; res = []
    for f in fr:
        val = {c: s.get(c, c).subs({g: 1 if g == f else 0 for g in fr}) if c in s else (1 if c == f else 0) for c in u}
        res.append((sp.factor(sum(val[c]*B[i] for c, i in zip(u, S) if i < n)), sp.factor(sum(val[c]*B[i-n] for c, i in zip(u, S) if i >= n))))
    return res
def bracket(X, Z):
    f = lambda A, h: A[0]*sp.diff(h, x)+A[1]*sp.diff(h, y)
    return (sp.factor(f(X, Z[0])-f(Z, X[0])), sp.factor(f(X, Z[1])-f(Z, X[1])))
