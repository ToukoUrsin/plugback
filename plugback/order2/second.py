"""Second-order equations y''=w(x,y,y'): reduction and second integration in closed form."""
import sympy as sp
from .tools import *
from .first import solve1, v_
r_, s_, q_ = sp.symbols('r_ s_ q_')

def I(rel, **k): return dict({'kind': 'implicit', 'relation': rel}, **k)

def elliptic(G, r, depth=0):
    """r'^2 = G(r,C1): find z=g(r) with z'^2 a polynomial of degree 3 or 4 in z.
    Even: z = A sn(B s+C2, m) (DLMF 22.13.1). General: Biermann-Weierstrass formula (Whittaker-Watson 20.6), with a root as the free constant.
    Returns [(g(r), Z(s), C1 old in terms of C1 new)]"""
    z, A = sp.Dummy('z'), C1; c = []
    ag = {e.args[0].as_independent(r, as_Add=False)[1] for e in G.atoms(sp.exp, sp.sin, sp.cos, sp.tan, sp.log) if e.has(r)}
    if len(ag) == 1 and depth == 0:
        g_ = ag.pop()
        if g_ != r and not isinstance(g_, sp.Add):                      # kernels of g(r): g is the unknown
            rs = solve_for(g_-z, r, 2)
            if rs:
                zp = sp.Dummy('zp', positive=True); H = nf(sp.powdenest((G*sp.diff(g_, r)**2).subs(r, rs[0].subs(z, zp)), force=True), 1).subs(zp, r)
                return [(a_.subs(r, g_), b_, c_) for a_, b_, c_ in elliptic(H, r, 1)]
    ks = {abs(sp.diff(e.args[0], r)) for e in G.atoms(sp.exp) if e.has(r)}
    ts = {abs(sp.diff(e.args[0], r)) for e in G.atoms(sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot) if e.has(r)}
    hs = {abs(sp.diff(e.args[0], r)) for e in G.atoms(sp.sinh, sp.cosh, sp.tanh) if e.has(r)}
    for k in ts:
        if k.has(r): continue
        H = sp.expand(sp.expand_trig(G.subs({sp.cos(k*r): 1-2*z**2}))); 
        if not H.has(r): c.append((sp.sin(k*r/2), H*(1-z**2)*k**2/4))
        c.append((sp.exp(sp.I*k*r), (G.rewrite(sp.exp).subs(r, sp.log(z)/(sp.I*k)))*(-k**2*z**2)))
    for k in ks | hs:
        if k.has(r): continue
        for m in (1, sp.Rational(1, 2), -1, -sp.Rational(1, 2)):
            c.append((sp.exp(m*k*r), G.rewrite(sp.exp).subs(r, sp.log(z)/(m*k))*(m*k*z)**2))
    if not c:
        es = {e.exp for e in G.atoms(sp.Pow) if e.base == r}
        for m in [1, 2, -1, -2, sp.Rational(1, 2), -sp.Rational(1, 2)]+[sp.Rational(1, e.q) for e in es if e.is_Rational and e.q > 1]+[e for e in es if e.free_symbols]:
            c.append((r**m, (G*(m*r**(m-1))**2).subs(r, z**(1/sp.sympify(m)))))
    o = []; 
    for g, H in c:
        H = sp.expand(sp.powdenest(sp.powsimp(sp.expand(H)), force=True)); H = nf(H, 1)
        try: po = sp.Poly(sp.expand(H), z)
        except sp.PolynomialError: continue
        if po.degree() <= 2 and not any(t.has(z) or t.has(r) for t in po.all_coeffs()): return []       # elementary
        if po.degree() > 4 or any(t.has(z) or t.has(r) for t in po.all_coeffs()): continue
        a4, a3, a2, a1, a0 = [po.coeff_monomial(z**k) for k in (4, 3, 2, 1, 0)]
        if a3 == 0 and a1 == 0 and a0 != 0:
            h = sp.Dummy('h'); new = solve_for(sp.expand(H.subs(C1, h).subs(z, A)), h)
            if not new: continue
            n = new[0]; w2 = nf(a0.subs(C1, n)/A**2, 1); m = nf(a4.subs(C1, n)*A**4/a0.subs(C1, n), 1)
            o.append((g, A*jacobisn(sp.sqrt(w2)*s_+C2, m), n, 0))
        elif a4 == 0:
            g2 = nf(-a3*a1/4+a2**2/12, 1); g3 = nf(sp.Matrix([[a4, a3/4, a2/6], [a3/4, a2/6, a1/4], [a2/6, a1/4, a0]]).det(), 1)
            o.append((g, (4*weierstrassp(s_+C2, g2, g3)-a2/3)/a3, C1, 1))
        else:
            h = sp.Dummy('h'); new = solve_for(sp.expand(H.subs(C1, h).subs(z, A)), h)
            if not new: continue
            n = new[0]; K = sp.expand(H.subs(C1, n)); a4, a3, a2, a1, a0 = [nf(K.coeff(z, k), 1) for k in (4, 3, 2, 1, 0)]
            g2 = nf(a4*a0-a3*a1/4+a2**2/12, 1); g3 = nf(sp.Matrix([[a4, a3/4, a2/6], [a3/4, a2/6, a1/4], [a2/6, a1/4, a0]]).det(), 1)
            d1, d2 = nf(sp.diff(K, z).subs(z, A), 1), nf(sp.diff(K, z, 2).subs(z, A), 1)
            o.append((g, A+d1/(4*weierstrassp(s_+C2, g2, g3)-d2/6), n, 2))
    o.sort(key=lambda t: t[3])
    return [t[:3] for t in o]

def reduced(F, r, qv, S, Rr, D, hintv):
    """s''=F(r,s') : s, r are functions Rr=(r(x,y), s(x,y)); D = s' as function of (x,y,p). Yields lists of solutions, safest first."""
    alt = []
    for d in solve1(F, r, qv):
        phi = d.get('phi'); h = []; Ps = [P for P in d.get('ps', []) if not P.has(sp.zoo, sp.nan)]
        if phi is not None: h = [C1-phi.subs({r: Rr[0], qv: D}, simultaneous=True)]
        G2 = {nf(sp.expand(1/P**2), 1) for P in Ps}; found = False
        if len(G2) == 1 and len(Ps) > 1 and any(zero(Ps[0]+P) is True for P in Ps[1:]):      # dr/ds = 1/P with both signs, else squaring adds false solutions
            for g, Z, old in tryit(8, elliptic, list(G2)[0], r, default=[]) or []:
                hh = [old-phi.subs({r: Rr[0], qv: D}, simultaneous=True)] if phi is not None else []
                found = True; yield [I(g.subs(r, Rr[0])-Z.subs(s_, Rr[1]), hint=hh)]
        if found: continue
        got = []
        for P in Ps:
            J = tryit(6, INT, P, r)
            if J is None and len(Ps) > 1:                  # right up to a constant sign: +P and -P together still give all solutions
                c_, g_ = sp.sympify(P).as_independent(r, as_Add=False); k_ = [F_ for (f_, w_), l_ in SIGNED.items() if w_ == r and f_ in (P, g_) for F_ in l_]
                if k_: J = k_[0]*(1 if zero(sp.diff(k_[0], r)**2-P**2) is True else c_)
            if J is None: got = None; break
            got.append(I(Rr[1]-J.subs(r, Rr[0])-C2, hint=h))
        if got:
            yield got; continue
        got = []
        for Tt in d.get('ts', []):                     # r = T(q,C1): s = int q T'(q) dq
            J = tryit(6, INT, nf(qv*sp.diff(Tt, qv), 1), qv)
            if J is None: got = None; break
            got.append(('par', Tt.subs(qv, P_), J.subs(qv, P_)+C2, [P_-D]+h))
        if got: yield got; continue
        got = []
        for Tt, Pp, iv in d.get('par', []):
            J = tryit(6, INT, nf(Pp*sp.diff(Tt, v_), 1), v_)
            if J is None: got = None; break
            got.append(('par', Tt.subs(v_, P_), J.subs(v_, P_)+C2, [P_-iv.subs({r: Rr[0], qv: D}, simultaneous=True)]+h))
        if got: yield got

def canonical(X):
    """r, s with X r=0, X s=1"""
    xi, eta = X; o = []
    if xi == 0:
        S = INT(1/eta, y, 5, False); return x, S
    if eta == 0:
        S = INT(1/xi, x, 5, False); return y, S
    g = nf(eta/xi, 1); phi = None
    # monomials: a x d/dx + b y d/dy
    a, b = nf(xi/x, 1), nf(eta/y, 1)
    if zero(b*sp.diff(a, x)-a*sp.diff(b, x)) is True and zero(b*sp.diff(a, y)-a*sp.diff(b, y)) is True and (b/a).is_Rational if not nf(b/a, 1).free_symbols else False:
        k = nf(b/a, 1); phi = y**k.q/x**k.p
        if k.p == k.q == -1 or (k.p == -1 and k.q == 1): phi = x*y
        ys = r_**sp.Rational(1, k.q)*x**k
    else:
        ds = solve1(g, x, y, 5)
        for d in ds:
            if d.get('phi') is not None and d.get('ps'): phi = d['phi']; ys = d['ps'][0].subs(C1, r_); break
        else: return None
    f = nf(1/xi.subs(y, ys), 1); S = None
    try: S = INT(f, x, 5, False).subs(r_, phi)
    except NoInt: pass
    if S is None: return None
    # r_ as function: undo r_^(1/q) of phi
    S = nf(sp.powdenest(S, force=True), 1)
    if zero(xi*sp.diff(S, x)+eta*sp.diff(S, y)-1) is not True: return None
    if zero(xi*sp.diff(phi, x)+eta*sp.diff(phi, y)) is not True: return None
    return phi, S

def through(w, R, S):
    """equation in canonical coordinates: s''=F(r,q). X r=0, so F is read off on a section x=const or y=const"""
    rx, ry, sx, sy = sp.diff(R, x), sp.diff(R, y), sp.diff(S, x), sp.diff(S, y)
    Q = (sx+sy*p)/(rx+ry*p)
    DQ = (sp.diff(Q, x)+p*sp.diff(Q, y)+w*sp.diff(Q, p))/(rx+ry*p)
    best = None
    for var, oth in ((y, x), (x, y)):
        for v0 in (0, 1, 2, -1):
            try: R1 = sp.simplify(R.subs(var, v0)) if size(R) < 40 else R.subs(var, v0)
            except Exception: continue
            if not R1.has(oth) or R1.has(sp.zoo, sp.nan, sp.oo): continue
            rs = [r_] if R1 == oth else tryit(3, solve_for, R1-r_, oth)
            if not rs: continue
            rho = rs[0]
            Q1 = Q.subs(var, v0).subs(oth, rho); D1 = DQ.subs(var, v0).subs(oth, rho)
            if Q1.has(sp.zoo, sp.nan, sp.oo) or D1.has(sp.zoo, sp.nan): continue
            ps = tryit(3, solve_for, Q1-q_, p)
            if not ps: continue
            F = nf(D1.subs(p, ps[0]), 2)
            if F.has(sp.zoo, sp.nan): continue
            if best is None or size(F) < size(best): best = F
            if size(F) < 9: return F, Q
    return (best, Q) if best is not None else None

def inverse_xy(R, S):
    """x, y as functions of r_, s_"""
    try: z = sp.solve([R-r_, S-s_], [x, y], dict=True)
    except Exception: return None
    return [(d[x], d[y]) for d in z if x in d and y in d]

def lie_route(w, X):
    c = tryit(8, canonical, X)
    if not c: return
    R, S = c; t = tryit(10, through, w, R, S)
    if not t: return
    F, Q = t
    for sset in reduced(F, r_, q_, S, (R, S), Q, None):
        if isinstance(sset[0], tuple):
            inv_ = tryit(4, inverse_xy, R, S)
            if not inv_: continue
            res = []
            for _, a, b, hh in sset:
                for X_, Y_ in inv_: res.append({'kind': 'parametric', 'x': X_.subs({r_: a, s_: b}, simultaneous=True), 'y': Y_.subs({r_: a, s_: b}, simultaneous=True), 'hint': hh})
            yield res
        else: yield sset

def removal(w):
    """y''= -A(x,y) y'^2 + ...: u=int exp(int A dy) dy leaves no y'^2 (Painleve-Gambier normal form, Ince ch. XIV)"""
    p2 = nf(sp.diff(w, p, 2)/2, 1)
    if p2 == 0 or zero(sp.diff(p2, p)) is not True: return None
    p2 = p2 if not p2.has(p) else p2.subs(p, 0)
    try: M = expo2(-INT(p2, y, 5, False)); U = INT(nf(M, 1), y, 5, False)
    except NoInt: return None
    return nf(U, 1)
def expo2(A):
    from .first import expo
    return expo(A, y)
