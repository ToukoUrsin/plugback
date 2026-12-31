"""y'' = A0+A1 y'+A2 y'^2+A3 y'^3 that a point transformation turns into u''=0 (Lie's linearisation test, Lie 1883, Tresse 1896).
Then every solution is C1 f1+C2 f2+f3 = 0 where f_i(x,y) span the solutions of the rank-3 linear system of the flat projective connection
(Liouville 1889; Cartan 1924; Bryant-Dunajski-Eastwood 2009). The system is solved along x on a line y=y0, then along y."""
import sympy as sp
from .tools import *

def system(w):
    n = sp.expand(sp.together(w)) if not w.has(sp.exp) else sp.expand(w)
    if zero(sp.diff(w, p, 4)) is not True: return None
    d = [w]+[sp.diff(w, p, k) for k in (1, 2, 3)]
    A = [nf(e.subs(p, 0)/sp.factorial(k), 2) for k, e in enumerate(d)]
    if any(a.has(sp.nan, sp.zoo) for a in A): return None
    A0, A1, A2, A3 = A
    # f_xx = a f_x + b f_y + g1 f ...   rows: coefficients of (f, f_x, f_y)
    g = sp.symbols('g1 g2 g3'); XX, XY, YY = [g[0], A1/3, -A0], [g[1], A2/3, -A1/3], [g[2], A3, -A2/3]
    def dif(c, var):                                         # derivative of c.(f,fx,fy)
        o = [sp.diff(c[0], var), sp.diff(c[1], var), sp.diff(c[2], var)]; o[1 if var == x else 2] += c[0]
        for k, S in ((1, XX if var == x else XY), (2, XY if var == x else YY)):
            for j in range(3): o[j] += c[k]*S[j]
        return o
    E = [a-b for a, b in zip(dif(XX, y), dif(XY, x))]+[a-b for a, b in zip(dif(XY, y), dif(YY, x))]
    s = tryit(4, sp.solve, [E[1], E[2], E[4], E[5]], g, dict=True)
    if not s or len(s[0]) < 3: return None
    s = {k: nf(v, 1) for k, v in s[0].items()}
    # Liouville's invariants
    XX, XY, YY = [[e.subs(s) for e in r] for r in (XX, XY, YY)]
    E = [a-b for a, b in zip(dif(XX, y), dif(XY, x))]+[a-b for a, b in zip(dif(XY, y), dif(YY, x))]
    if any(zero(e) is not True for e in E): return None
    return XX, XY, YY

def gauge(c, v, h):
    """equation for g, f = h g with h'/h rational: coefficients"""
    n = len(c)-1; L = [sp.S.One]; r = sp.diff(h, v)/h
    for k in range(n): L.append(sp.diff(L[-1], v)+L[-1]*r)       # h^(k)/h
    o = [sum(c[k]*sp.binomial(k, j)*L[k-j] for k in range(j, n+1)) for j in range(n+1)]
    return [nf(e, 1) for e in o]
def lode(c, v, sec=8):
    """basis of sum c[k] f^(k)=0; gauges exp(quadratic) are tried, missing solutions come from reduction of order (d'Alembert)"""
    n = len(c)-1; c = [nf(e/c[-1], 1) for e in c]
    r = lode0(c, v, sec)
    if r is not None and len(r) == n: return r
    a = nf(c[-2], 1); best = r or []
    if a != 0 and a.is_polynomial(v) and sp.degree(a, v) == 1:
        for k in (sp.Rational(-1, n), -1, sp.Rational(1, n), sp.Rational(-1, 2), 1, sp.Rational(-2, 3)):
            h = sp.exp(k*sp.integrate(a, v)); g = lode0(gauge(c, v, h), v, sec/2)
            if g and len(g) > len(best): best = [h*e for e in g]
            if len(best) == n: return best
    a0 = sum(1 for e in c if e != 0)
    if not best or n < 2: return None
    u = nf(sp.powsimp(best[0]), 1); d = gauge(c, v, u)                       # f = u g, g'=z of order n-1
    if n == 2: z = [sp.exp(-INT(d[1]/d[2], v))]
    else: z = lode(d[1:], v, sec)
    if not z: return None
    return [u]+[u*INT(nf(e, 1), v) for e in z]
def lode0(c, v, sec=8):
    """plugback/linear; with FriCAS also a part of the solutions"""
    from .transform import linear_n
    n = len(c)-1
    if v == x or not any(e.has(x) for e in c):
        r = linear_n([sp.sympify(e).subs(v, x) for e in c], sp.S.Zero, sec)
        if r and all(e != 0 for e in r[:n]) and not any(e.has(sp.Integral) for e in r[:n]): return [e.subs(x, v) for e in r[:n]]
    F = fri()
    if F.p:
        F.raw("YY := operator('YY)", 3)
        E = '+'.join('(%s)*%s' % (out(e.subs(v, x)), 'YY(x)' if k == 0 else 'D(YY(x),x,%d)' % k) for k, e in enumerate(c) if e != 0)
        t = F.ask('(ss := solve(%s=0,YY,x); if ss case "failed" then [0::Expression Integer] else ss.basis)' % E, sec)
        r = back(t, set().union(*[sp.sympify(e).subs(v, x).free_symbols for e in c]) | {x})
        if isinstance(r, list) and 0 < len(r) <= n and all(e != 0 for e in r) and all(isinstance(e, (sp.Expr, int)) for e in r): return [sp.sympify(e).subs(x, v) for e in r]
    return None

def along(S, T, v, k0):
    """linear equation in v for f; S = f_vv, T = f_vw as rows on (f, f_v, f_w); k0 index of f_v"""
    other = 3-k0; a = S[other]
    if zero(a) is True: return [-S[0], -S[k0], sp.S.One], None
    # f_w = (f_vv - S0 f - Sk f_v)/a ; differentiate: f_vvv
    d = [sp.diff(e, v) for e in S]
    # f_vvv = d.(f,fv,fw) + S0 f_v + Sk f_vv + a (T0 f+Tk f_v+To f_w)
    cw = d[other]+a*T[other]; c = [-(d[0]+a*T[0]-cw*S[0]/a), -(d[k0]+S[0]+a*T[k0]-cw*S[k0]/a), -(S[k0]+cw/a), sp.S.One]
    return [nf(e, 1) for e in c], a

def flat(w):
    S = system(w)
    if not S: return []
    XX, XY, YY = S; res = []
    for (V, W, VV, VW, WW, kv) in ((x, y, XX, XY, YY, 1), (y, x, YY, XY, XX, 2)):
        kw = 3-kv
        for w0 in (0, 1, -1):
            try: r0 = [[sp.sympify(e).subs(W, w0) for e in r] for r in (VV, VW, WW)]
            except Exception: continue
            if any(e.has(sp.nan, sp.zoo, sp.oo) for r in r0 for e in r): continue
            c, a = along(r0[0], r0[1], V, kv)
            if a is None: continue_ = True
            else: continue_ = False
            g = tryit(8, lode, c, V)
            if not g: continue
            if continue_:                                   # f_vv closes: f_w(v,w0)=h solves h_v = T0 f+Tk f_v+To h
                E = tryit(4, lambda: expo_(INT(r0[1][kw], V, 5, False), V)) if r0[1][kw] != 0 else sp.S.One
                if E is None: continue
                try: inits = [(sp.S.Zero, E)]+[(f, E*INT(nf((r0[1][0]*f+r0[1][kv]*sp.diff(f, V))/E, 1), V, 5, False)) for f in g]
                except NoInt: continue
            else: inits = [(f, (sp.diff(f, V, 2)-r0[0][0]*f-r0[0][kv]*sp.diff(f, V))/a) for f in g]
            c2, a2 = along([WW[0], WW[1], WW[2]], [VW[0], VW[1], VW[2]], W, kw)
            h = tryit(8, lode, c2, W)
            if not h: continue
            n = len(h); fs = []
            for f, fw in inits:
                rows = [f, fw]+([sum(r0[2][j]*e for j, e in ((0, f), (kv, sp.diff(f, V)), (kw, fw)))] if n == 3 else [])
                M = sp.Matrix(n, n, lambda i, j: sp.diff(h[j], W, i).subs(W, w0)); 
                if M.has(sp.nan, sp.zoo): fs = None; break
                k = tryit(3, M.LUsolve, sp.Matrix(rows))
                if k is None: fs = None; break
                fs.append(nf(sum(k[i]*h[i] for i in range(n)), 2))
            if not fs or any(f == 0 for f in fs): continue
            den = [f for f in fs]; pick = min(range(3), key=lambda i: size(fs[i])); o = [f for i, f in enumerate(fs) if i != pick]
            res.append([{'kind': 'implicit', 'relation': C1*nf(sp.powsimp(sp.expand(o[0]/fs[pick])), 1)+C2*nf(sp.powsimp(sp.expand(o[1]/fs[pick])), 1)+1}]); break
        if res: break
    return res
def expo_(A, v):
    from .first import expo
    return expo(A, v)
