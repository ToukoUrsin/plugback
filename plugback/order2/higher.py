"""Equations whose derivative splits off a linear equation (generalised Clairaut equations), and equations of order three and more."""
import time
import sympy as sp
from .tools import *
from ..check import Tester, total
from ..check import order_n as judge
from .main import say

def poly_sol(n):
    c = [sp.Symbol('c%d_' % i) for i in range(n)]
    return c, sum(c[i]*x**i for i in range(n))

def Dx(e, n): return sp.diff(e, x)+sum(sp.diff(e, Y[j])*Y[j+1] for j in range(n+1))

def weight(r): return size(sum(r))+50*any(t.has(sp.sqrt(sp.Symbol('u')).func) and any(not s.exp.is_integer for s in t.atoms(sp.Pow)) for t in r)

def clairaut(A):
    """D_x E has the factor y^(n+1): every solution polynomial of degree n whose constants satisfy one relation.
    Classical (Clairaut 1734; Kamke 1944, C 4.11, for higher order: Ince 2.42)."""
    n = A.n; N = sp.numer(sp.together(A.e)); D = Dx(N, n)
    if zero(D.subs(Y[n+1], 0)) is not True and nf(sp.expand(D.subs(Y[n+1], 0).doit()), 3) != 0: return None
    c, S = poly_sol(n+1); K = N
    for k in range(n, -1, -1): K = K.subs(Y[k], sp.diff(S, x, k))
    K = tryit(5, sp.simplify, K.doit()); say('clairaut', K)
    if K is None: return None
    if K.has(x): K = sp.simplify(sp.expand(K))
    if K.has(x) and free(K, x): K = K.subs(x, 1)
    if K.has(x) or K == 0: return None
    best = None
    for i in range(n+1):
        r = tryit(4, solve_for, K, c[i])
        if r and (best is None or weight(r) < weight(best[1])) and not any(t.has(sp.Dummy) for t in r): best = (i, r)
    if not best: return None
    i, rs = best; oth = [a for a in c if a is not c[i]]
    sols = [{'kind': 'explicit', 'y': S.subs(c[i], r).subs(dict(zip(oth, CC)))} for r in rs]
    if A.arb: return sols                                 # arbitrary functions: the relation is an identity
    t = Tester(A.e, n, A.params, A.assume); j = judge(t, sols, min(A.end, time.time()+10)); say('clairaut', sols, j)
    return sols if j == 'correct' else None

def linear_branches(A):
    """a product of linear equations"""
    from .order2 import branches_of
    from .transform import linear_n
    n = A.n; ws = branches_of(A.e, Y[n]); sols = []
    for w in ws or ():
        if any(zero(sp.diff(w, a, b)) is not True for a in Y[:n] for b in Y[:n]): return None
        r = linear_n([-nf(sp.diff(w, k), 1) for k in Y[:n]]+[sp.S.One], sp.expand(w).subs({k: 0 for k in Y[:n]}), 15)
        if not r: return None
        sols.append({'kind': 'explicit', 'y': r[n]+sum(c*b for c, b in zip(CC, r))})
    return sols if sols and tested(A, sols, 'linear') else None
def attack(A):
    r = tryit(20, linear_branches, A) or tryit(12, clairaut, A)
    if r: return r
    r = tryit(max(5, (A.end-time.time())*.7), attack1, A)
    return r or (autonomous(A) if any(not A.e.has(Y[0]) for _ in [0]) else None)
def attack1(A):
    from .order2 import branches_of
    n = A.n; low = min(k for k in range(n+1) if A.e.has(Y[k]))
    if low == 0: return autonomous(A)
    # y, .., y^(low-1) missing: z = y^(low) (Kamke 1944, A 16)
    E = A.e.subs({Y[k]: Y[k-low] for k in range(low, n+1)}, simultaneous=True); m = n-low
    ws = branches_of(E, Y[m]); say('order lowered', low, ws)
    if not ws: return None
    T = Tester(A.e, n, A.params, A.assume); T.make_data(); parts = []
    for w in ws:
        got = None
        for zs in lower(w, m, A):                          # list of explicit z(x; C1..Cm) or parametric pairs
            out = []
            for z in zs:
                try:
                    if isinstance(z, tuple):
                        X_, Z = z
                        for k in range(low): Z = INT(nf(Z*sp.diff(X_, P_), 1), P_)+CC[m+k]
                        out.append({'kind': 'parametric', 'x': X_, 'y': Z, 'hint': up(getattr(zs, 'hint', []), low)})
                    else:
                        for k in range(low): z = INT(nf(z, 1), x)+CC[m+k]
                        out.append({'kind': 'explicit', 'y': z, 'hint': up(getattr(zs, 'hint', []), low)})
                except NoInt: out = None; break
            if not out: continue
            if len(ws) == 1:
                j = judge(T, out, min(A.end, time.time()+20)); say('lowered', out, j)
                if j != 'correct': continue
            got = out; break
        if not got: return None
        parts += got
    if len(ws) > 1:
        j = judge(T, parts, min(A.end, time.time()+20)); say('lowered', parts, j)
        if j != 'correct': return None
    return parts

class H(list):
    def __init__(s, l, hint): super().__init__(l); s.hint = hint
def up(h, low): return [e.subs({Y[k]: Y[k+low] for k in range(5)}, simultaneous=True) for e in h]
def lower(w, m, A):
    """explicit or parametric general solutions of z^(m) = w(x,z,..), m = 1 or 2"""
    if m == 0: yield [w]; return
    if m == 1:
        from .first import solve1
        for d in solve1(w, x, y):
            if d.get('ps'): yield H(d['ps'], [C1-d['phi']] if d.get('phi') is not None else [])
            if d.get('ts'): yield [(t.subs(y, P_), P_) for t in d['ts']]
            if d.get('par'): yield [(a.subs(sp.Symbol('v_'), P_), b.subs(sp.Symbol('v_'), P_)) for a, b, _ in d['par']]
        return
    if m == 2:
        from .order2 import candidates
        for nm, sols in candidates(w, A, min(A.end-5, time.time()+25)):
            o = []
            for s in sols:
                if s['kind'] == 'parametric': o.append((s['x'], s['y']))
                elif s['kind'] == 'explicit': o.append(s['y'])
                else:
                    r = tryit(4, solve_for, s['relation'], y)
                    if not r:                                # x as a function of z: a parametric curve
                        r = tryit(3, solve_for, s['relation'], x)
                        if not r: o = None; break
                        o += [(e.subs(y, P_), P_) for e in r]; continue
                    o += r
            if o: yield H(dict.fromkeys(o), sols[0].get('hint', []))

def tested(A, sols, name, sec=20):
    T = Tester(A.e, A.n, A.params, A.assume); T.make_data()
    try:
        j = judge(T, sols, min(A.end, time.time()+sec))
    except Exception as ex: j = 'crash %r' % ex
    say(name, sols, j); return j == 'correct' or j.startswith('partial:')      # false slopes for complex constants only

def autonomous(A):
    from .order2 import branches_of
    n = A.n; ws = branches_of(A.e, Y[n])
    if not ws or len(ws) != 1: return None
    w = ws[0]
    for f in (power_of_linear, swapped3, schwarz, integrals3, by_p):
        r = tryit(min(25, A.end-time.time()-1), f, A, w)
        if r: return r
    return None

def power_of_linear(A, w):
    """u=g(x,y) makes the equation linear: g_yy/g_y is read off the coefficient of y' y^(n-1) (Kamke 1944, C 7; Ibragimov-Meleshko 2005 for order three)"""
    n = A.n; a = -nf(sp.diff(w, Y[1], Y[n-1])/n, 1)
    if n == 3: a = nf(sp.diff(-w, Y[1], Y[2])/3, 1)
    if a == 0 or any(zero(sp.diff(a, Y[k])) is not True for k in range(1, n)): return None
    from .order2 import pick2
    a = pick2(a, Y[1:n]); g = nf(INT(nf(sp.powsimp(sp.exp(INT(a, y, 5, False))), 1), y, 5, False), 1)
    from .first import expo
    g = nf(INT(nf(expo(INT(a, y, 5, False), y), 1), y, 5, False), 1)
    U = total(g, n); z = sp.symbols('z0:%d' % (n+1)); s = {}; e = U[n].subs(Y[n], w)
    for k in range(n):                                    # y^(k) in terms of u^(k)
        r = solve_for(U[k].subs(s, simultaneous=True)-z[k], Y[k], 3)
        if not r: return None
        s[Y[k]] = r[0]
    R = nf(sp.powsimp(sp.expand(sp.expand_log(e.subs(s, simultaneous=True), force=True))), 3)
    if any(zero(sp.diff(R, a_, b_)) is not True for a_ in z[:n] for b_ in z[:n]): return None
    from .transform import linear_n
    r = linear_n([-nf(sp.diff(R, z[k]), 1) for k in range(n)]+[sp.S.One], R.subs({z[k]: 0 for k in range(n)}), 15)
    if not r: return None
    sols = [{'kind': 'implicit', 'relation': g-r[n]-sum(c*b for c, b in zip(CC, r))}]
    return sols if tested(A, sols, 'u=%s' % g) else None

def schwarz(A, w):
    """{y,x} + F(y) y'^2 = G(x): quotients of solutions of v''+F/2 v=0 and u''+G/2 u=0 are Moebius-related (Schwarz; Hille, ODE in the complex domain, ch. 10)"""
    if A.n != 3: return None
    from .transform import linear2
    R = nf(sp.expand(w/Y[1]-sp.Rational(3, 2)*Y[2]**2/Y[1]**2), 2)      # = G - F y'^2
    if R.has(Y[2]): return None
    F = nf(-sp.diff(R, Y[1], 2)/2, 1); G = nf(sp.expand(R+F*Y[1]**2), 1)
    if F.has(x) or F.has(Y[1]) or G.has(y) or G.has(Y[1]): return None
    def quot(H, v):
        r = linear2(sp.S.Zero, -(H/2).subs(v, x), sp.S.Zero)
        return None if not r else nf(sp.powsimp(r[0]/r[1]), 1).subs(x, v)
    a, b = (quot(F, y) if F != 0 else y), (quot(G, x) if G != 0 else x)
    if a is None or b is None: return None
    C = CC; sols = [{'kind': 'implicit', 'relation': a*(C[2]*b+1)-C[0]*b-C[1]}]
    return sols if tested(A, sols, 'schwarz') else None

def integrals3(A, w):
    """first integrals of the equation of order three by linear algebra; three eliminate y', y''; one lowers the order"""
    if A.n != 3: return None
    import itertools
    from .fint import exact, factors, independent, search
    from .order2 import candidates
    X = [Y[0], Y[1], Y[2]]; B = []
    for e in itertools.product((-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2), (-1, 0, 1), (0, 1, 2)):
        if 0 < abs(e[0])+abs(e[1])+abs(e[2])+e[3] <= 4: B.append(X[0]**e[0]*X[1]**e[1]*X[2]**e[2]*x**e[3])
    B.sort(key=lambda b: (size(b), str(b))); B = B[:150]+[X[0]**3, X[1]**3]
    fs = sorted(factors([w], X) | set(X) | {1+Y[1]**2}, key=lambda g: (size(g), str(g)))[:8]
    ps = [c for c in A.params if w.has(c)]
    L = independent(search([X[1], X[2], w], X, x, B+[sp.log(g) for g in fs], ps[:1]), X, 3)
    if len(L) < 3: L = tryit(4, independent, L+(tryit(6, exact, w, 3) or []), X, 3) or L
    say('integrals3', L)
    if len(L) == 3:
        for perm in itertools.permutations(range(3)):
            a, b, c = [L[i] for i in perm]; K = [CC[i] for i in perm]
            if not a.has(Y[2]): continue
            r2 = tryit(3, solve_for, a-K[0], Y[2]); 
            if not r2 or len(r2) > 2: continue
            sols = []
            for s2 in r2:
                e = nf((b-K[1]).subs(Y[2], s2), 1); r1 = tryit(3, solve_for, e, Y[1]) if e.has(Y[1]) else None
                if not r1: sols = None; break
                sols += [{'kind': 'implicit', 'relation': nf((c-K[2]).subs(Y[2], s2).subs(Y[1], s1), 1), 'hint': [CC[i]-L[i] for i in range(3)]} for s1 in r1]
            if sols and tested(A, sols, 'three integrals'): return sols
    for a in L:
        if not a.has(Y[2]): continue
        r2 = tryit(3, solve_for, a-sp.Symbol('K3_'), Y[2]); parts = []
        for s2 in r2 or []:
            A.params.append(sp.Symbol('K3_')); A.nofint = False
            try: g = next((s for _, s in candidates(nf(s2, 1), A, min(A.end-6, time.time()+14)) if s), None)
            finally: A.params.pop()
            if not g: parts = None; break
            m = {CC[1]: CC[2], CC[0]: CC[1], sp.Symbol('K3_'): CC[0]}
            parts += [{k: (v.subs(m, simultaneous=True) if k in ('x', 'y', 'relation') else [CC[0]-a]+[h.subs(m, simultaneous=True) for h in v] if k == 'hint' else v) for k, v in s.items()} for s in g]
        if parts and tested(A, parts, 'one integral of order two'): return parts
    return None

def swapped3(A, w):
    """x as function of y satisfies a linear equation"""
    if A.n != 3: return None
    a = sp.symbols('a1 a2 a3'); s = {Y[1]: 1/a[0], Y[2]: -a[1]/a[0]**3}                    # x'=1/y', x''=-y''/y'^3, x'''=(3y''^2-y'y''')/y'^5
    R = nf(((3*Y[2]**2-Y[1]*w)/Y[1]**5).subs(s, simultaneous=True), 2); v = [x, a[0], a[1]]
    if any(zero(sp.diff(R, i, j)) is not True for i in v for j in v): return None
    from .transform import linear_n
    c = [nf(sp.diff(R, k), 1) for k in v]; h = sp.expand(R).subs({k: 0 for k in v})
    r = linear_n([-e.subs(y, x) for e in c]+[sp.S.One], sp.sympify(h).subs(y, x), 15)
    if not r: return None
    S = [{'kind': 'implicit', 'relation': x-(r[3]+sum(k*b for k, b in zip(CC, r))).subs(x, y)}]
    return S if tested(A, S, 'x(y) linear') else None

def by_p(A, w):
    """x missing, order three: p(y)=y' satisfies an equation of order two (Kamke 1944, A 16)"""
    if A.n != 3 or not free(w, x): return None
    from .order2 import candidates
    P1 = Y[1]                             # new unknown p(y): names y->x, p->y
    w1 = w.subs({Y[2]: sp.Symbol('a1')*Y[1]}, simultaneous=True).subs({y: x, Y[1]: y}, simultaneous=True).subs(sp.Symbol('a1'), P1)
    w2 = nf((w1/y-P1**2)/y, 2); T = Tester(Y[2]-w2, 2, [c for c in A.params if w2.has(c)], A.assume); T.make_data()
    for nm, sols in candidates(w2, A, min(A.end-8, time.time()+18)):
        o = []
        for s in sols:
            if s['kind'] == 'parametric': o = None; break
            r = [s['y']] if s['kind'] == 'explicit' else tryit(4, solve_for, s['relation'], y)
            if not r: o = None; break
            o += r
        if not o: continue
        try: sols = [{'kind': 'implicit', 'relation': x-CC[2]-INT(nf(1/r, 1), x).subs(x, y)} for r in o]
        except NoInt: continue
        if tested(A, sols, 'p(y) '+nm): return sols
    return None
