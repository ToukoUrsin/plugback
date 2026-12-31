"""First-order equations dp/dt=g(t,p) that arise by reduction. Result: list of dicts
{'phi': first integral or None, 'ps': [p=P(t,C1)], 'ts': [t=T(p,C1)], 'par': [(t(v),p(v))]}
Sources: Kamke 1944 part A (separable, linear, Bernoulli, homogeneous, integrating factors mu(t), mu(p)); Olver ch. 2 for the symmetry step."""
import importlib, time
import sympy as sp
import mpmath as mp
from .. import clock
from ..lang import rootof, rootsum
from .tools import *
v_ = sp.Symbol('v_')

def linear_in(g, t, z):
    """g = a(t) z + b(t)?"""
    a = sp.diff(g, z)
    if zero(sp.diff(a, z)) is not True: return None
    b = nf(sp.expand(g-a*z), 1); a = nf(a, 1)
    for s in (0, 1, 2, 3):
        if a.has(z): 
            try: a2 = a.subs(z, s)
            except Exception: continue
            if not a2.has(sp.zoo, sp.nan): a = a2
        if b.has(z): 
            b2 = b.subs(z, s)
            if not b2.has(sp.zoo, sp.nan): b = b2
    return a, b
def expint(a, t):
    """exp(int a dt) with logarithms cancelled"""
    A = INT(a, t); A = sp.expand(sp.expand_log(A, force=True)) if A.has(sp.log) else A
    pw, rest = 1, 0
    for s in sp.Add.make_args(sp.expand(A)):
        c, m = s.as_coeff_Mul()
        l = [f for f in sp.Mul.make_args(s) if isinstance(f, sp.log)]
        if len(l) == 1 and not (s/l[0]).has(t): pw = pw*l[0].args[0]**(s/l[0])
        else: rest += s
    return nf(pw, 1)*sp.exp(rest)

def solve1(g, t, z, sec=12, depth=0):
    res = _solve1(g, t, z, sec, depth)
    for d in res:                                      # both real branches of the Lambert function
        d['ps'] = [b for a in d.get('ps', []) for b in lamb(a)]; d['ts'] = [b for a in d.get('ts', []) for b in lamb(a)]
    return res
def lamb(e):
    e = delog(e)
    W = e.atoms(sp.LambertW)
    if len(W) != 1: return [e]
    w = list(W)[0]; return [e, e.subs(w, sp.LambertW(w.args[0], -1))]
def _solve1(g, t, z, sec=12, depth=0):
    res = []
    for f in (separable, bernoulli, swapped, scaling, factor_mu, riccati):
        r = tryit(sec, f, g, t, z, depth)
        if r: res += r if isinstance(r, list) else [r]
        if res and any(d.get('ps') for d in res): break
    return res or tryit(sec, asked, g, t, z, depth) or []

class AskOver(clock.Stop): pass
spent = [0.0]                                              # seconds that ode1/ got in this problem
def asked(g, t, z, depth):
    """nothing found here: the methods of plugback/ode1, as text"""
    if depth or has_arb(g) or spent[0] > 14 or not g.has(z) or size(g) > 120: return None
    S = importlib.import_module('plugback.solve'); t0 = time.time()
    nm = {s: sp.Symbol('q%d' % i) for i, s in enumerate(sorted(g.free_symbols-{t, z}, key=str))}; back = {v: k for k, v in nm.items()}
    try: q_ = {'type': 'ode', 'function': 'y', 'variable': 'x', 'order': 1, 'equation': 'diff(y(x),x) = '+show(g.subs({**nm, t: x, z: sp.Function('y')(x)}, simultaneous=True))}
    except ValueError: return None
    try:
        for part in ('symmetry', 'classes'):
            m = S.part(part); m.reset(); r = None; lim = min(5, (clock.top() or time.time()+5)-time.time()-.2)
            if lim < 1: return None
            try:
                with clock.limit(lim, AskOver, shield=True), clock.depth(1000), mp.workdps(15): r = m.run(q_, lim, [])
            except (AskOver, clock.Timeout): pass
            except Exception: pass
            if r and r.get('solutions'): return [d for d in (taken(s, t, z, back) for s in r['solutions']) if d]
    finally: spent[0] += time.time()-t0
def taken(s, t, z, back):
    """an answer of ode1/ in the form of solve1"""
    if s['kind'] not in ('explicit', 'implicit'): return None
    e = parse(s['y'] if s['kind'] == 'explicit' else s['relation'], ('y',)); u = sp.Function('y')(x)
    if e.has(sp.Integral, sp.Piecewise, rootsum, rootof, sp.elliptic_f, sp.elliptic_e, sp.elliptic_pi) or not e.has(C1): return None
    e = e.subs({u: z, x: t}, simultaneous=True).subs(back); R = z-e if s['kind'] == 'explicit' else e; a = sp.diff(R, C1)
    if not a.has(C1): phi = -R.subs(C1, 0)/a
    else: phi = (tryit(2, solve_for, R, C1) or [None])[0]
    ps = [e] if s['kind'] == 'explicit' else tryit(3, solve_for, R, z) or []
    return {'phi': phi, 'ps': ps, 'ts': []} if phi is not None or ps else None

def split_var(g, t, z):
    """g = a(t) b(z)?"""
    if zero(g*sp.diff(g, t, z)-sp.diff(g, t)*sp.diff(g, z)) is not True: return None
    if has_arb(g):
        a, b = sp.factor(g).as_independent(z, as_Add=False)
        if not b.has(t): return a, b
    best = None
    for t0 in (0, 1, 2, sp.Rational(1, 2), -1, 3):
        if best and size(best[0])+size(best[1]) < 12: break
        for z0 in (0, 1, 2, sp.Rational(1, 2), -1, 3):
            try: k = g.subs({t: t0, z: z0}); a, b = g.subs(z, z0), g.subs(t, t0)
            except Exception: continue
            if k == 0 or zero(k) is not False or any(e.has(sp.nan, sp.zoo, sp.oo) for e in (k, a, b)): continue
            r = nf(a/k, 1), nf(b, 1)
            if best is None or size(r[0])+size(r[1]) < size(best[0])+size(best[1]): best = r
            break
    return best
def separable(g, t, z, depth):
    s = split_var(g, t, z)
    if not s: return None
    a, b = s; A, B = INT(a, t), INT(1/b, z)
    return finish_sep(A, B, t, z)
def finish_sep(A, B, t, z):
    """B(z) = A(t) + C"""
    d = {'phi': B-A, 'ps': [], 'ts': []}
    B2 = sp.expand(sp.expand_log(B, force=True))
    ls = [s for s in sp.Add.make_args(B2) if s.has(sp.log)]
    # only logarithms with commensurable constant coefficients: exponentiate
    cs = [s.as_independent(z) for s in sp.Add.make_args(B2) if s.has(z)]
    if cs and all(isinstance(w, sp.log) for _, w in cs):
        k = cs[0][0]; ra = [sp.nsimplify(sp.simplify(c/k)) for c, _ in cs]
        if all(r.is_Rational for r in ra):
            m = sp.ilcm(*[r.q for r in ra]); k = k/m; prod = sp.Mul(*[w.args[0]**(r*m) for r, (_, w) in zip(ra, cs)])
            EA = expo(A/k, t); ex = prod/EA
            d['phi'] = ex; ps = solve_for(sp.numer(sp.together(prod))-C1*EA*sp.denom(sp.together(prod)), z)
            d['ps'] = ps or []; ts = None if d['ps'] and size(prod) < 5 else tryit(3, solve_for, prod-C1*EA, t)
            d['ts'] = ts or []
            if d['ps'] or d['ts']: return d
    d['ps'] = tryit(4, invert, B, z, A+C1) or []
    d['ts'] = tryit(4, invert, A, t, B-C1) or []
    return d
def expo(A, t):
    A = sp.expand(sp.expand_log(A, force=True)); pw, rest = 1, 0
    for s in sp.Add.make_args(A):
        l = [f for f in sp.Mul.make_args(s) if isinstance(f, sp.log)]
        if len(l) == 1 and not (s/l[0]).has(t) and (s/l[0]).is_number: pw = pw*l[0].args[0]**(s/l[0])
        else: rest += s
    return pw*sp.exp(rest)
def invert(B, z, rhs):
    """B(z) = rhs"""
    if not B.has(z): return []
    W = sp.Dummy('W'); r = solve_for(B-W, z, 3)
    return [s.subs(W, rhs) for s in r] if r else []

def bernoulli(g, t, z, depth, hs=None):
    """linear in h(z), h = z^m, exp(k z), log z, or a kernel of g"""
    hs = [z]+[z**k for k in (2, -1, -2, 3, -3, 4, sp.Rational(1, 2), -sp.Rational(1, 2), -4)]
    ks = set()
    for e in g.atoms(sp.exp):
        k = sp.diff(e.args[0], z)
        if k != 0 and not k.has(z) and not k.has(t): ks |= {k, -k}
    hs += [sp.exp(k*z) for k in ks]+[sp.log(z)]+[f for f in g.atoms(sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh) if f.free_symbols & {z} and not f.has(t)]
    m = z*sp.diff(g, z)
    # z^m with symbolic or rational m: g = a z + b z^(1-m)
    s2 = sp.diff(g, z, 2)
    if s2 != 0:
        k = nf(z*sp.diff(s2, z)/s2, 1)                          # = -1-m if only one nonlinear power
        if k.free_symbols.isdisjoint({z, t}) and k != -1: hs.insert(1, z**(-1-k))
    for h in hs:
        G = sp.powsimp(sp.expand(g*sp.diff(h, z))); H = sp.Dummy('H')
        # G must be a(t) h + b(t):  d/dz (G_z/h_z) = 0
        hz = sp.diff(h, z); a = sp.diff(G, z)/hz
        if zero(sp.diff(a, z)) is not True: continue
        a = pick(a, z); b = pick(G-a*h, z)
        if a is None or b is None: continue
        E = expint(-a, t); I = INT(nf(b*E, 1), t)
        d = {'phi': h*E-I, 'ps': [], 'ts': []}
        rhs = (I+C1)/E
        rhs = nf(rhs, 1)
        if h == z: d['ps'] = [rhs]
        elif h.is_Pow and h.base == z:
            m = h.exp
            d['ps'] = powers(rhs, m) if m.is_Integer and m > 0 else powers(1/rhs, -m) if m.is_Integer else [rhs**(1/m)]
        else: d['ps'] = tryit(3, solve_for, h-rhs, z) or []
        d['ts'] = tryit(2, solve_for, h*E-I-C1, t) or [] if not b.has(t) and not a.has(t) else []
        return d
def pick(a, z):
    """a does not depend on z: choose a value of z that makes it short"""
    a = nf(a, 1)
    if not a.has(z): return a
    for s in (1, 2, sp.Rational(1, 2), 3, 0, sp.E):
        try: r = a.subs(z, s)
        except Exception: continue
        if not r.has(sp.zoo, sp.nan, sp.oo) and zero(r-a) is True: return nf(r, 1)
    return None
def swapped(g, t, z, depth):
    """linear or Bernoulli for t(z)"""
    if depth: return None
    r = bernoulli(1/g, z, t, 1)
    if not r: return None
    return {'phi': r['phi'], 'ts': r['ps'], 'ps': [] if not r['phi'] else tryit(4, solve_for, r['phi']-C1, z) or []}
def scaling(g, t, z, depth):
    """p = t^k v or p = e^(k t) v or p=v+k t ...: symmetries a d/dt + (b p + c) d/dp with constants, t d/dt + b p d/dp + c d/dp"""
    gt, gz = sp.diff(g, t), sp.diff(g, z); out = []
    a, b, c, e = sp.symbols('a b c e')
    # xi = a t + b, eta = c p + e:  eta_t + (eta_z-xi_t) g - xi g_t - eta g_z = 0
    from ..linalg import modular, rational
    from ..zero import NoVal, P, Point
    import random
    rng = random.Random(3); rows = []
    ro = {}
    for s in sp.preorder_traversal(g):
        if s.is_Pow and s.base.is_Symbol and s.exp.is_Rational: ro[s.base] = sp.ilcm(ro.get(s.base, 1), s.exp.q)
    pv = {s: rng.randrange(10**15, 10**17) for s in g.free_symbols-{t, z}}
    for _ in range(40):
        try:
            pt = Point(rng, ro, pv); G, Gt, Gz, T, Z = pt(g), pt(gt), pt(gz), pt(t), pt(z)
            rows.append([(-G-T*Gt) % P, -Gt % P, (G-Z*Gz) % P, -Gz % P])
        except NoVal: continue
        if len(rows) == 9: break
    if len(rows) < 6: return None
    for n in modular(rows, 4):
        n = [rational(u) for u in n]
        if None in n: continue
        a, b, c, e = n; r = one_sym(g, t, z, a*t+b, c*z+e)
        if r: out.append(r)
    return out
def one_sym(g, t, z, xi, eta):
    """canonical coordinates for a(t) d/dt + (c z+e) d/dz; then a quadrature"""
    if xi == 0: return None
    a, b = sp.diff(xi, t), sp.diff(xi, z); a, b = sp.diff(xi, t), xi.subs(t, 0); c, e = sp.diff(eta, z), eta.subs(z, 0)
    if a != 0:                                       # shift t, z to the fixed point
        t1 = t+b/a; s = sp.log(t1)/a
        z1 = z+e/c if c != 0 else z-e*s
        k = c/a
        if c != 0:
            zv = v_*t1**k-e/c; tau = 1-b/a           # section t1=1
        else: zv = v_+e*s; tau = 1-b/a
        g0 = g.subs({z: zv}).subs(t, tau) if c == 0 else g.subs(z, v_-e/c).subs(t, tau)
        rhs = nf(g0-k*v_ if c != 0 else g0-e/a, 1)   # dv/dlog t1
        H = INT(1/rhs, v_)
        inv_v = z1/t1**k if c != 0 else z-e/a*sp.log(t1)
        ET = expo(H, v_)                              # t1 = C ET(v)
        d = {'phi': t1/ET.subs(v_, inv_v), 'ps': [], 'ts': []}
        vs = tryit(4, solve_for, sp.numer(sp.together(ET*C1-t1)), v_) if size(ET) < 60 else None
        if vs and c != 0: d['ps'] = [w*t1**k-e/c for w in vs]
        T = C1*ET-b/a; d['par'] = [(T, v_*(C1*ET)**k-e/c if c != 0 else v_+e/a*sp.log(C1*ET), inv_v)]
        return d
    if c != 0:                                        # e^(ct/b) scaling
        k = c/b; rhs = nf(g.subs(z, v_-e/c).subs(t, 0)-k*v_, 1); H = INT(1/rhs, v_); inv_v = (z+e/c)*sp.exp(-k*t)
        d = {'phi': t-H.subs(v_, inv_v), 'ps': [], 'ts': []}
        ET = expo(k*H, v_); vs = tryit(4, solve_for, sp.numer(sp.together(C1*ET-sp.exp(k*t))), v_)
        if vs: d['ps'] = [w*sp.exp(k*t)-e/c for w in vs]
        d['par'] = [(H+C1, v_*sp.exp(k*(H+C1))-e/c, (z+e/c)*sp.exp(-k*t))]
        return d
    k = e/b; rhs = nf(g.subs(z, v_).subs(t, 0)-k, 1); H = INT(1/rhs, v_)
    d = {'phi': t-H.subs(v_, z-k*t), 'ps': [], 'ts': []}
    vs = tryit(4, invert, H, v_, t-C1)
    if vs: d['ps'] = [w+k*t for w in vs]
    d['par'] = [(H+C1, v_+k*(H+C1), z-k*t)]
    return d
def riccati(g, t, z, depth):
    """z'=A z^2+B z+C: z=-u'/(A u), u linear of order two (Riccati 1724; Kamke 1944, A 4.9)"""
    if depth or sp.diff(g, z, 2) == 0 or zero(sp.diff(g, z, 3)) is not True: return None
    from .transform import linear2
    A = pick(sp.diff(g, z, 2)/2, z); B = pick(sp.expand(sp.diff(g, z)-2*A*z), z); C = pick(sp.expand(g-A*z**2-B*z), z)
    if A is None or B is None or C is None: return None
    m = {t: x} if t != x else {}; b_ = nf((sp.diff(A, t)/A+B).subs(m), 1); c_ = nf((-A*C).subs(m), 1)
    r = tryit(9, linear2, b_, c_, sp.S.Zero, 6)
    if not r: return None
    u1, u2 = [e.subs(x, t) for e in r[:2]]; f = lambda u: A*z*u+sp.diff(u, t)
    return {'phi': f(u1)/f(u2), 'frac': (f(u1), f(u2)), 'ps': [nf(-(sp.diff(u1, t)-C1*sp.diff(u2, t))/(A*(u1-C1*u2)), 1)], 'ts': []}
def factor_mu(g, t, z, depth):
    """M dt + N dz = 0 with integrating factor mu(t), mu(z) or mu(t z), rational case"""
    n, de = sp.fraction(sp.together(g)); M, N = -n, de
    E = sp.diff(M, z)-sp.diff(N, t); mus = []
    r = nf(E/N, 1); s = nf(-E/M, 1); u = E/(t*M-z*N) if zero(t*M-z*N) is False else None
    if zero(E) is True: mus.append(1)
    elif free(r, z): mus.append(expint(pick(r, z), t))
    elif free(s, t): mus.append(expint(pick(s, t), z))
    for mu in mus:
        F = INT(nf(mu*M, 1), t); h = nf(mu*N-sp.diff(F, z), 1); h = pick(h, t) if h != 0 else h
        if h is None: continue
        F = F+INT(h, z)
        return {'phi': F, 'ps': tryit(4, solve_for, F-C1, z) or [], 'ts': tryit(4, solve_for, F-C1, t) or []}
