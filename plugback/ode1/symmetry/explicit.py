"""First integrals I(x, y) of y' = f(x, y).

Idea of the whole file: find coordinates (r, u) in which the equation is separable, linear or Bernoulli.
Tests are numeric (2-jets at random points, 60 digits), the construction afterwards is exact.
Sources: canonical coordinates of a point symmetry (Cheb-Terrab, Duarte, da Mota 1996, gr-qc/9607037);
symmetries xi=F(x), eta=P(x)y+Q(x) from a linear system (Cheb-Terrab, Kolokolnikov 2000, math-ph/0007023);
separable, linear, Bernoulli, homogeneous types: Ince, Ordinary Differential Equations, ch. 2."""
import random, itertools, time
import sympy as sp
import mpmath as mp
from sympy import S, Dummy, Rational
from .core import *
from .core import acb, _F1, applied, _xi
from .integ import integrate, concrete, clean_exp, rnd_real, good_antiderivative
from ...check import quadrant
from ... import linalg
import flint
from sympy.core.function import AppliedUndef

HALF = S.Half

def rnd_acb(rnd, s):
    v = rnd.randrange(10**11, 25*10**11)
    a = flint.arb(flint.fmpq(v*10**15 + rnd.randrange(10**15), 10**27))
    if not (s.is_positive or rnd.random() < .5): a = -a
    return acb(a)

ONE, ZERO = acb(1), acb(0)

class Points:
    """2-jets at random real points of the quadrant, two points for each draw of the parameters"""
    def __init__(self, f, x, y, n=4, seed=1):
        self.x, self.y = x, y
        self.pts = []
        rnd = random.Random(seed)
        fc, = concrete([f])
        tries = 0
        par = {}
        while len(self.pts) < n and tries < 20*n:
            tries += 1
            if len(self.pts) % 2 == 0: par = {s: Jet([rnd_acb(rnd, s), ZERO, ZERO, ZERO, ZERO, ZERO]) for s in order(fc.free_symbols - {x, y})}
            env = {**par, **{s: Jet([rnd_acb(rnd, s), ZERO, ZERO, ZERO, ZERO, ZERO]) for s in order((x, y))}}
            env[x].c[1] = ONE
            env[y].c[2] = ONE
            try:
                j = jet(fc, env)
            except (Bad, ZeroDivisionError, ValueError, OverflowError):
                continue
            self.pts.append((env, j, {}))
    def get(self, i, e):
        env, _, memo = self.pts[i]
        r = memo.get(e)
        if r is None:
            ec, = concrete([e])
            for s in ec.free_symbols:
                if s not in env: env[s] = Jet([rnd_acb(random.Random(str(s) + str(i//2)), s), ZERO, ZERO, ZERO, ZERO, ZERO])
            r = memo[e] = jet(ec, env)
        return r

def inv(j):
    z = j.c[0]
    return j.fun(1/z, -1/(z*z), 2/(z*z*z))

def neg(j): return Jet([-a for a in j.c])

def apply(a, b, G):
    """a*G_x + b*G_y, one order lower"""
    gx = Jet([G.c[1], G.c[3], G.c[4], ZERO, ZERO, ZERO])
    gy = Jet([G.c[2], G.c[4], G.c[5], ZERO, ZERO, ZERO])
    return a*gx + b*gy

def close(a, b, s=None):
    s = abs(fl(a)) + abs(fl(b)) if s is None else s
    return float(abs(a - b).mid()) <= 1e-22*(s + 1e-12)

def classify(P, r, u):
    """which of sep / lin / bern (with exponent) holds for du/dr = g(r, u)"""
    x, y = P.x, P.y
    rx, ry, ux, uy = r.diff(x), r.diff(y), u.diff(x), u.diff(y)
    sep = lin = True
    ns = []
    if len(P.pts) < 2: return None
    for i in range(len(P.pts)):
        try:
            f = P.pts[i][1]
            Rx, Ry, Ux, Uy, U = [P.get(i, e) for e in (rx, ry, ux, uy, u)]
            J = Rx*Uy + neg(Ry*Ux)
            if small(J.c[0]): return None
            Ji = inv(J)
            den = Rx + Ry*f
            if small(den.c[0]): return None
            g = (Ux + Uy*f)*inv(den)
            va, vb = neg(Ry)*Ji, Rx*Ji
            wa, wb = Uy*Ji, neg(Ux)*Ji
            if small(g.c[0]):
                return ('const', None)
            gu = apply(va, vb, g)
            guu = apply(va, vb, gu)
            sc = sum(abs(fl(c)) for c in g.c)
            if not float(abs(guu.c[0]).mid()) <= 1e-22*(sc + abs(fl(gu.c[0]))): lin = False
            q = gu*inv(g)
            t = apply(wa, wb, q).c[0]
            sq = sum(abs(fl(c)) for c in q.c[:3])
            if not float(abs(t).mid()) <= 1e-22*(sq + 1e-6): sep = False
            if True:
                h = g*inv(U)
                hu = apply(va, vb, h)
                huu = apply(va, vb, hu)
                ns.append(None if small(hu.c[0], abs(fl(h.c[0]))) else U.c[0]*huu.c[0]/hu.c[0] + 2)
                if not lin and not sep:
                    if ns[-1] is None or i % 2 and (ns[-2] is None or not close(ns[-2], ns[-1])): return None
        except (Bad, ZeroDivisionError, ValueError, OverflowError):
            return None
    if sep: return ('sep', None)
    if lin: return ('lin', None)
    if None in ns: return None
    n = [fl(a) for a in ns]
    if any(abs(a.imag) > 1e-15 for a in n): return None
    if params_free(P) or max(abs(a - n[0]) for a in n) < 1e-14:
        return ('bern', n)
    return None

def oriented(P, u):
    """u or -u, whichever is positive where the equation is real: the new variables count as positive in what follows"""
    if u in (P.x, P.y): return u
    for i, (_, f, _) in enumerate(P.pts):
        if not small(f.c[0].imag, abs(fl(f.c[0]))): continue
        try: v = fl(P.get(i, u).c[0])
        except (Bad, ZeroDivisionError, ValueError, OverflowError): continue
        if abs(v.imag) < 1e-12*abs(v): return -u if v.real < 0 else u
    return u

def params_free(P):
    return bool(set(P.pts[0][0]) - {P.x, P.y})

# ---------------------------------------------------------------- inversion of coordinates
def isolate(e, v, t):
    """solve e(v) = t for v > 0"""
    for _ in range(40):
        if e == v: return t
        if not e.has(v): return None
        if e.is_Add or e.is_Mul:
            a, b = e.as_independent(v, as_Add=e.is_Add)
            if e.is_Add:
                if a != 0:
                    t, e = t - a, b
                    continue
            elif a != 1:
                t, e = t/a, b
                continue
            if sum(1 for q in e.args if q.has(v)) == 1: return None
            # several occurrences
            ee = sp.together(e)
            n, d = sp.fraction(ee)
            if n.is_polynomial(v) and d.is_polynomial(v):
                p = sp.Poly(sp.expand(n - t*d), v)
                if p.degree() == 1: return sp.cancel(-p.nth(0)/p.nth(1))
                if p.degree() == 2 and p.nth(1) == 0: return sp.sqrt(sp.cancel(-p.nth(0)/p.nth(2)))
            return None
        if e.is_Pow and not isinstance(e, sp.exp):
            b, k = e.base, e.exp
            if not k.has(v): t, e = t**(1/k), b
            elif not b.has(v): t, e = sp.log(t)/sp.log(b), k
            else: return None
            continue
        if isinstance(e, sp.exp): t, e = sp.log(t), e.args[0]; continue
        if isinstance(e, sp.log): t, e = sp.exp(t), e.args[0]; continue
        iv = {sp.sin: sp.asin, sp.cos: sp.acos, sp.tan: sp.atan, sp.asin: sp.sin, sp.acos: sp.cos, sp.atan: sp.tan, sp.sinh: sp.asinh, sp.cosh: sp.acosh, sp.tanh: sp.atanh,
              sp.cot: lambda z: sp.atan(1/z), sp.sec: lambda z: sp.acos(1/z), sp.csc: lambda z: sp.asin(1/z)}.get(e.func)
        if iv is None: return None
        t, e = iv(t), e.args[0]
    return None

def invert(r, u, x, y, R, U):
    """x, y as expressions in R = r(x, y), U = u(x, y)"""
    if r == x:
        Y = isolate(u.subs(x, R), y, U)
        return None if Y is None else (R, Y)
    if r == y:
        X = isolate(u.subs(y, R), x, U)
        return None if X is None else (X, R)
    for a, A, b, B in ((r, R, u, U), (u, U, r, R)):
        for v, w in ((y, x), (x, y)):
            Y = isolate(a, v, A) if a.has(v) else None
            if Y is None or Y.has(v): continue
            Q = sp.powsimp(sp.simplify(b.subs(v, Y)))
            X = isolate(Q, w, B)
            if X is not None and not X.has(w):
                Yv = Y.subs(w, X)
                return (X, Yv) if w == x else (Yv, X)
    return None

# ---------------------------------------------------------------- building the integral
def tidy(e):
    e = sp.powsimp(sp.powdenest(e), combine='exp')
    c = attempt(lambda: sp.cancel(sp.together(e)), 2)
    return c if c is not None and sp.count_ops(c) <= sp.count_ops(e) else e

def clean_args(e):
    """arguments of arbitrary functions in expanded form"""
    if not e.atoms(AppliedUndef): return e
    return e.replace(lambda a: isinstance(a, AppliedUndef), lambda a: a.func(*[sp.cancel(sp.expand(q)) if q.is_rational_function() else sp.expand(sp.powsimp(sp.expand(q))) for q in a.args]))

def denest(G):
    """(w^p)^q -> w^(p q) for symbolic exponents; valid where w > 0"""
    f = lambda a: a.base.base**sp.cancel(a.base.exp*a.exp)
    for _ in range(3):
        H = G.replace(lambda a: a.is_Pow and not isinstance(a, sp.exp) and a.base.is_Pow and not isinstance(a.base, sp.exp) and not (a.exp.is_Rational and a.base.exp.is_Rational), f)
        if H == G: break
        G = H
    return G

def simp(e, sec=2):
    e = canon(clean_args(e))
    bk = {}
    if e.has(sp.Integral):
        # whole integrals first, or f(x) inside would become a constant
        def top(a):
            if isinstance(a, sp.Integral):
                bk.setdefault(a, Dummy('J%d' % len(bk), real=True)); return
            for q in a.args: top(q)
        top(e)
        e = e.xreplace(bk)
    if e.atoms(AppliedUndef):
        # arbitrary functions are independent symbols for the simplifier
        e = e.xreplace({a: bk.setdefault(a, Dummy('F%d' % len(bk), real=True)) for a in sorted(e.atoms(sp.Derivative, sp.Subs, AppliedUndef), key=sp.default_sort_key) if applied(a)})
    inverse = sorted(e.atoms(sp.atan, sp.asin, sp.acos, sp.atanh, sp.asinh, sp.acosh), key=sp.default_sort_key)
    if inverse and not any(a.has(b) for a in inverse for b in inverse if a != b): e = e.xreplace({a: bk.setdefault(a, Dummy('T%d' % len(bk), real=True)) for a in inverse})
    if e.has(sp.sign): e = e.xreplace({a: bk.setdefault(a, Dummy('S%d' % len(bk), real=True)) for a in sorted(e.atoms(sp.sign), key=sp.default_sort_key)})
    if bk:
        bk = {s: a for a, s in bk.items()}
    a = tidy(e)
    if sp.count_ops(a) >= 12:
        b = attempt(lambda: sp.simplify(a), sec)
        if b is not None and sp.count_ops(b) < sp.count_ops(a): a = b
    return a.xreplace(bk).xreplace(bk) if bk else a

def split_product(G, r, u):
    """G = A(r)*B(u) -> (A, B)"""
    best = None
    vals = [S.One, S(2), HALF, S(3), S(5), Rational(1, 3), Rational(3, 2)]
    # first try: divide by the value at u0 and see r cancel
    for u0 in vals[:3]:
        q = attempt(lambda: simp(G.subs(u, u0), 1), 2)
        if q is None or q == 0 or q.has(sp.nan, sp.zoo, sp.oo) or numzero(q): continue
        B = attempt(lambda: simp(G/q, 1), 2)
        if B is not None and not B.has(r): return q, B
    fg = []
    for r0 in vals:
        q = attempt(lambda: G.subs(r, r0), 2)
        if q is None or q.has(sp.nan, sp.zoo, sp.oo) or q == 0: continue
        fg.append((sp.count_ops(q), len(fg), q, r0))
        if len(fg) >= 3: break
    if not fg: return None
    _, _, Bu, r0 = min(fg)
    Bu = simp(Bu)
    fg = []
    for u0 in vals:
        c = Bu.subs(u, u0)
        if c.has(sp.nan, sp.zoo, sp.oo) or c == 0 or numzero(c): continue
        q = attempt(lambda: G.subs(u, u0)/c, 2)
        if q is None or q.has(sp.nan, sp.zoo, sp.oo): continue
        fg.append((sp.count_ops(q), len(fg), q))
        if len(fg) >= 3: break
    if not fg: return None
    return simp(min(fg)[2]), Bu

def numzero(e):
    rnd = random.Random(3)
    e, = concrete([e])
    try:
        with mp.workdps(30):
            return abs(val(e, {s: rnd_real(rnd, s) for s in order(e.free_symbols)})) < 1e-20
    except Exception:
        return False

def bound(e, w):
    """Integral(h, w) -> Integral(h(t), (t, 1, w)), so that w may be replaced"""
    def f(I):
        if len(I.limits[0]) == 1:
            t = I.limits[0][0]
            s = Dummy('_s')
            lo = S.One
            q = I.function.subs(t, 0)
            if q.has(sp.zoo, sp.nan, sp.oo): lo = sp.sign(t)              # do not integrate across the pole at 0
            return sp.Integral(I.function.subs(t, s), (s, lo, t))
        return I
    return e.replace(lambda a: isinstance(a, sp.Integral), f)

def back(I, R, U, r, u, x, y):
    if I.has(sp.Integral) and not (r == x): I = bound(I, R)
    elif I.has(sp.Integral):
        I = I.replace(lambda a: isinstance(a, sp.Integral) and len(a.limits[0]) == 1 and a.limits[0][0] == U, lambda a: bound(a, U))
    return I.subs({R: r, U: u}, simultaneous=True)

def exp_int(A):
    return clean_exp(sp.exp(sp.expand(A)))

def linear_integral(a, b, r, u):
    """u' = a(r) u + b(r): u*M - int(b*M), M = exp(-int a)"""
    A = integrate(a, r)
    if A is None: return None
    M = exp_int(-A)
    M = attempt(lambda: sp.powsimp(M), 1, M)
    if b == 0: return u*M
    q = simp(b*M)
    B = integrate(q, r)
    if B is None: return None
    return u*M - B

def fit_product(g, x, y, r, u, R, U):
    """g = c r^i u^j h with h one of 1, F, 1/F for an arbitrary function F of r or u: used when x, y cannot be isolated"""
    hs = [(S.One, S.One, S.One)]
    for a in g.atoms(AppliedUndef):
        if len(a.args) != 1: continue
        for w, W in ((r, R), (u, U)):
            c = sp.simplify(a.args[0]/w)
            if not c.has(x, y):
                t = a.func(c*W)
                hs += [(a, t, S.One) if w == r else (a, S.One, t), (1/a, 1/t, S.One) if w == r else (1/a, S.One, 1/t)]
    rnd = random.Random(12)
    for h, hr, hu in hs:
        q, rc, uc = concrete([g/h, r, u])
        env = {s: rnd_real(rnd, s) for s in order(q.free_symbols | rc.free_symbols | uc.free_symbols)}
        rows = []
        with mp.workdps(40):
            for t in range(30):
                env[x], env[y] = abs(rnd_real(rnd)), abs(rnd_real(rnd))
                try: a, b, c = val(q, env), val(rc, env), val(uc, env)
                except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError): continue
                if any(isinstance(z, mp.mpc) for z in (a, b, c)) or b <= 0 or c <= 0 or a == 0: continue
                rows.append((mp.log(abs(a)), mp.log(b), mp.log(c)))
                if len(rows) >= 6: break
            if len(rows) < 6: continue
            M = mp.matrix([[1, z[1], z[2]] for z in rows[:3]])
            try: s = mp.lu_solve(M, mp.matrix([z[0] for z in rows[:3]]))
            except ZeroDivisionError: continue
            if any(abs(s[0] + s[1]*z[1] + s[2]*z[2] - z[0]) > 1e-20 for z in rows): continue
            i, j = [sp.nsimplify(sp.Float(str(mp.nstr(z, 20)), 20), rational=True, tolerance=1e-15) for z in (s[1], s[2])]
        for at in ((1, 1), (1, 4), (1, 9), (4, 1)):
            c = sp.simplify((g/(h*r**i*u**j)).subs({x: at[0], y: at[1]}))
            if not c.has(sp.nan, sp.zoo, sp.oo): break
        else: continue
        return R**i*hr, c*U**j*hu
    return None

def pm_one(q):
    """is q = +-1 at real points where it is real, for all parameters?"""
    q, = concrete([q])
    rnd = random.Random(8)
    n = 0
    with mp.workdps(30):
        for t in range(40):
            try: v = val(q, {s: rnd_real(rnd, s) for s in order(q.free_symbols)})
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError): continue
            if abs(v - 1) > 1e-20 and abs(v + 1) > 1e-20: return False
            n += 1
    return n > 5

def always_one(q):
    rnd = random.Random(18)
    n = 0
    with mp.workdps(30):
        for t in range(150):
            env = {s: rnd_real(rnd, s)*rnd.choice((1, 1, 5)) for s in order(q.free_symbols)}
            try: v = val(q, env)
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError): continue
            if abs(v - 1) > 1e-18: return False
            n += 1
    return n > 10

def locally_constant(q, x, y):
    q, = concrete([q])
    d = [q.diff(x), q.diff(y)]
    rnd = random.Random(9)
    n = 0
    with mp.workdps(40):
        for t in range(25):
            env = {s: rnd_real(rnd, s) for s in order(q.free_symbols | {x, y})}
            try: a = [abs(val(z, env)) for z in d]; b = abs(val(q, env))
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError): continue
            if max(a) > 1e-22*(1 + b): return False
            n += 1
    return n > 3

def solve_pair(f, x, y, r, u, cls):
    R, U = Dummy('r', positive=True), Dummy('u', positive=True)
    if r == x: R = x
    if u == y: U = y
    if r == y: R = y
    if u == x: U = x
    xy = attempt(lambda: invert(r, u, x, y, R, U), 4)
    g = (u.diff(x) + u.diff(y)*f)/(r.diff(x) + r.diff(y)*f)
    if g.has(sp.DiracDelta): g = g.replace(sp.DiracDelta, lambda *a: S.Zero)            # sign(..) is constant on every interval
    if xy is None:
        if cls[0] != 'sep': return None
        ab = attempt(lambda: fit_product(g, x, y, r, u, R, U), 5)
        if ab is None: return None
        A, B = ab
        i1, i2 = integrate(1/B, U), integrate(A, R)
        return None if i1 is None or i2 is None else back(i1 - i2, R, U, r, u, x, y)
    G = g.subs({x: xy[0], y: xy[1]}, simultaneous=True)
    if G.atoms(sp.Derivative, sp.Subs): G = G.doit()
    if sp.count_ops(G) > 1500: return None
    # y > 0 on this quadrant: (w^(1/n))^n = w
    if any(not a.exp.is_Rational for a in G.atoms(sp.Pow) if not isinstance(a, sp.exp)): G = denest(G)
    if xy[1] != y: G = G.replace(lambda a: a.is_Pow and not a.exp.is_Integer and not isinstance(a, sp.exp) and a.base.is_Add | a.base.is_Mul, lambda a: sp.cancel(sp.together(a.base))**a.exp)
    G = simp(G, 3)
    k, n = cls
    if k == 'const':
        return u
    if k == 'sep':
        ab = split_product(G, R, U)
        if ab is None: return None
        A, B = ab
        i2 = integrate(A, R)
        if i2 is None: return None
        i1 = integrate(simp(1/B), U)
        if i1 is None: return None
        I = back(i1 - i2, R, U, r, u, x, y)
        rad = any(not a.exp.is_Integer and not isinstance(a, sp.exp) for a in G.atoms(sp.Pow))
        if rad and (not always_one(g/(A*B).subs({R: r, U: u}, simultaneous=True)) or attempt(lambda: quadrant(I, f, x, y, 40), 5, (0, 1))[1]):
            # sqrt(a*b) and sqrt(a)*sqrt(b) differ by a locally constant sign
            q = g/(A*B).subs({R: r, U: u}, simultaneous=True)
            J = back(i1, R, U, r, u, x, y) - (Sgn if pm_one(q) else LC)(q)*back(i2, R, U, r, u, x, y)
            if locally_constant(q, x, y) and attempt(lambda: quadrant(J, f, x, y), 5, (0, 1))[1] == 0: return J
        return I
    if k == 'lin':
        a = simp(sp.diff(G, U))
        if a.has(U): a = simp(a.subs(U, 1))
        b = attempt(lambda: G.subs(U, 0), 1)
        if b is None or b.has(sp.nan, sp.zoo, sp.oo): b = G.subs(U, 1) - a
        b = simp(b)
        I = linear_integral(a, b, R, U)
        if I is None: return None
        return back(I, R, U, r, u, x, y)
    if k == 'bern':
        h = G/U
        m = 2 + U*sp.diff(h, U, 2)/sp.diff(h, U)
        num = sp.nsimplify(round(n[0].real, 12), rational=True) if max(abs(a - n[0]) for a in n) < 1e-14 else None
        if num is not None and num.q <= 12: N = num
        else:
            N = attempt(lambda: sp.simplify(m), 4)
            if N is None or N.has(R, U): N = attempt(lambda: sp.simplify(m.subs({R: 1, U: 1})), 3)
            if N is None or N.has(R, U, sp.nan, sp.zoo): return None
        b = simp(sp.diff(h, U).subs(U, 1)/(N - 1))
        a = simp(h.subs(U, 1) - b)
        w = Dummy('w', positive=True)
        I = linear_integral((1 - N)*a, (1 - N)*b, R, w)
        if I is None: return None
        return back(I.subs(w, U**(1 - N)), R, U, r, u, x, y)

# ---------------------------------------------------------------- candidates
def candidate_coordinates(f, x, y):
    """arguments and factors that occur in the equation itself, then the standard invariants"""
    out = []
    def add(u):
        u = sp.sympify(u)
        c, u = u.as_independent(x, y, as_Add=False)
        c, u = u.as_independent(x, y, as_Add=True)
        c, u = u.as_independent(x, y, as_Add=False)
        if u.is_Pow and u.exp.is_Rational:                          # a coordinate is as good as its powers
            c, u = u.base.as_independent(x, y, as_Add=True)
            c, u = u.as_independent(x, y, as_Add=False)
        if not (u.has(x) and u.has(y)): return
        if u.could_extract_minus_sign(): u = -u
        if u not in out and 1/u not in out and sp.count_ops(u) < 25: out.append(u)
    seen = set()
    for a in sp.preorder_traversal(f):
        if a in seen: continue
        seen.add(a)
        if a.is_Function or isinstance(a, sp.exp):
            for q in a.args: add(q)
            if isinstance(a, sp.log): add(sp.expand_log(a, force=True))
            if isinstance(a, sp.exp): add(a)
        elif a.is_Pow and not a.exp.is_Integer:
            add(a.base)
            if a.exp.has(x) or a.exp.has(y): add(a.exp)
        elif a.is_Pow or a.is_Add:
            add(a.base if a.is_Pow else a)
    n, d = sp.fraction(attempt(lambda: sp.factor(f), 3, f))
    for e in (n, d):
        for t in sp.Mul.make_args(e): add(t.as_base_exp()[0])
    out.sort(key=sp.count_ops)              # y/x before cos(y/x)
    single = []
    for a in f.atoms(sp.Function, sp.exp):
        for v in (x, y):
            if a.free_symbols & {x, y} == {v} and not isinstance(a, AppliedUndef):
                single.append((v, a))
    # companions: tan(y) when only sin(y), cos(y) occur
    for v, a in list(single):
        fam_ = (sp.tan, sp.sin, sp.cos) if a.func in (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc) else (sp.tanh, sp.sinh, sp.cosh) if a.func in (sp.sinh, sp.cosh, sp.tanh) else ()
        for h in fam_:
            if (v, h(a.args[0])) not in single: single.append((v, h(a.args[0])))
    single.sort(key=lambda t: (t[0].name, sp.default_sort_key(t[1])))
    std = [y/x, x*y, y/x**2, y**2/x, x**2*y, x*y**2, y + x, y - x, x**2 + y**2, x**2 - y**2, y + x**2, y - x**2, y**2 + x, y**2 - x, y/x**3, x**3*y]
    for v, a in single:
        w = y if v == x else x
        if isinstance(a, (sp.exp, sp.log)):
            for u in (w*a, w/a, w + a, w - a): 
                std.append(u)
    for u in std:
        if all(u != q for q in out): out.append(u)
    return out, single

def scaling_candidates(P):
    """one-parameter families: y/x^k, y*exp(-k x), y - k log x, y - k x, exp(y)..; k read off from the 1-jet"""
    x, y = P.x, P.y
    res = []
    ks = {k: [] for k in ('gh', 'ex', 'lg', 'tr', 'ey')}
    for env, j, _ in P.pts:
        f, fx, fy = j.c[0], j.c[1], j.c[2]
        X, Y = env[x].c[0], env[y].c[0]
        def q(name, a, b):
            try:
                r = a/b
                ks[name].append(fl(r) if r.is_finite() else None)
            except ZeroDivisionError: ks[name].append(None)
        q('gh', f + X*fx, f - Y*fy)
        q('ex', fx, f - Y*fy)
        q('lg', -(f + X*fx), fy)
        q('tr', -fx, fy)
        q('ey', f - Y*fy, fx)
    return ks

def symbolic_k(name, f, x, y):
    fx, fy = f.diff(x), f.diff(y)
    e = {'gh': (f + x*fx)/(f - y*fy), 'ex': fx/(f - y*fy), 'lg': -(f + x*fx)/fy, 'tr': -fx/fy}[name]
    for p in ((1, 1), (2, 1), (1, 2), (3, 2)):
        k = attempt(lambda: sp.simplify(e.subs({x: p[0], y: p[1]})), 3)
        if k is not None and not k.has(sp.nan, sp.zoo, sp.oo): return k

def half_angle(e):
    """sin, cos, tan of integer multiples of one angle as rational functions of tan(angle/2)"""
    ar = {a.args[0] for a in e.atoms(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)}
    if not ar: return e
    out = {}
    base = min(ar, key=sp.count_ops)
    m = {}
    for u in ar:
        k = sp.cancel(u/base)
        w, k = (base/2, 2*k) if k.is_Integer else (u/2, S(2))
        t = sp.tan(w)
        z = [S.One, S.Zero]
        for _ in range(abs(int(k))): z = [sp.expand(z[0] - t*z[1]), sp.expand(z[1] + t*z[0])]
        c, s = z[0], z[1]*(1 if k > 0 else -1)
        d = (1 + t**2)**(abs(int(k))//2)
        m.update({sp.sin(u): s/d, sp.cos(u): c/d, sp.tan(u): s/c, sp.cot(u): c/s, sp.sec(u): d/c, sp.csc(u): d/s})
    return e.xreplace(m)

def to_rational(es):
    """replace roots, symbolic powers and functions by symbols: (rational expressions, substitution back)"""
    def primes(a):
        out = S.One
        for p, k in sp.factorrat(a.base).items(): out *= sp.Integer(p)**sp.expand(k*a.exp)
        return out
    es = [sp.expand_power_base(e).replace(lambda a: a.is_Pow and a.base.is_Rational and a.base > 0 and a.exp.free_symbols, primes) for e in es]
    es = [half_angle(e.rewrite([sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch], sp.exp) if e.has(sp.sinh, sp.cosh, sp.tanh) else e) for e in es]
    es = [sp.expand_power_base(sp.expand_power_exp(e)) for e in es]
    q = {}
    for e in es:
        for a in e.atoms(sp.Pow):
            if not isinstance(a, sp.exp) and a.exp.is_Rational and not a.exp.is_Integer: q[a.base] = sp.ilcm(q.get(a.base, 1), a.exp.q)
    fw, bk = {}, {}
    def sym(a):
        if a not in fw:
            fw[a] = Dummy('g%d' % len(fw)); bk[fw[a]] = a
        return fw[a]
    memo = {}
    def go(a):
        if a in memo: return memo[a]
        if a.is_Rational or a.is_Symbol: r = a
        elif a.is_Add or a.is_Mul: r = a.func(*[go(t) for t in a.args])
        elif isinstance(a, sp.exp):
            c, m = a.args[0].as_coeff_Mul()
            if m.could_extract_minus_sign(): c, m = -c, -m
            r = sym(sp.exp(m/c.q))**c.p
        elif a.is_Pow:
            if a.exp.is_Integer: r = go(a.base)**a.exp
            elif a.exp.is_Rational: r = sym(a.base**Rational(1, q.get(a.base, a.exp.q)))**(a.exp*q.get(a.base, a.exp.q))
            else:
                c, m = a.exp.as_coeff_Mul()
                if m.could_extract_minus_sign(): c, m = -c, -m
                r = sym(a.base**(m/c.q))**c.p
        else: r = sym(a)
        memo[a] = r
        return r
    return [go(e) for e in es], bk

def fraction_of(v):
    """a number as a fraction with small denominator, or None"""
    if abs(mp.im(v)) > mp.mpf(10)**-18: return None
    q = sp.nsimplify(sp.Float(str(mp.nstr(mp.re(v), 25)), 25), rational=True, tolerance=1e-16) if abs(v) > mp.mpf(10)**-18 else S.Zero
    return q if q.q < 5000 and abs(mp.mpf(q.p)/q.q - mp.re(v)) < mp.mpf(10)**-16*(1 + abs(v)) else None

def rref_rational(rows):
    m = len(rows[0])
    es, bk = to_rational([c for r in rows for c in r])
    R, piv = linalg.rref([es[i:i + m] for i in range(0, len(es), m)])
    return sp.Matrix(len(R), m, [c for r in R for c in r]).subs(bk)

def linear_symmetry(f, x, y):
    """[F(x), P(x) y + Q(x)]: the determining equation is linear in (P', Q', F', F, P, Q) for every y
    (Cheb-Terrab, Kolokolnikov 2000). Rows for several y, reduction, then differential consistency of the
    algebraic relations left between F, P, Q. Returns the invariant u = y*m(x) - q(x)."""
    fx, fy = f.diff(x), f.diff(y)
    row = [canon(c) for c in (y, S.One, -f, -fx, f - y*fy, -fy)]
    rnd = random.Random(7)
    crow = concrete(row)
    env = {s: rnd_real(rnd, s) for s in order(set().union(*[c.free_symbols for c in crow]))}
    NUM = (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError)
    def num(rw):
        return [val(c, env) for c in concrete(rw)]
    with mp.workdps(50):
        M = []
        for k in range(8):
            env[y] = mp.mpf(k + 1)/3 + mp.mpf(rnd.randrange(10**9))/10**10
            try: M.append([val(c, env) for c in crow])
            except NUM: pass
        if len(M) < 7: return None
        rk, piv = rank(M, 1e-30)
        if rk == 6 or piv[:3] != [0, 1, 2]: return None
    R = None
    for ys in ([1, 4, 9, 16, Rational(1, 4), 25, Rational(1, 9)], [1, 2, 3, 4, 5, 6, HALF]):
        sel, cur = [], []
        with mp.workdps(50):
            for a in ys:
                rw = [c.subs(y, a) for c in row]
                if any(c.has(sp.nan, sp.zoo, sp.oo) for c in rw): continue
                rw = [tidy(c) for c in rw]
                try: nv = num(rw)
                except NUM: continue
                if rank(cur + [nv], 1e-30)[0] > len(cur): cur.append(nv); sel.append(rw)
                if len(sel) == rk: break
        if len(sel) < rk: continue
        R = attempt(lambda: rref_rational(sel), 6)
        if R is not None: break
    if R is None: return None
    B = sp.Matrix(3, 3, lambda i, j: -R[(2, 0, 1)[i], 3 + j])        # rows F', P', Q'; columns F, P, Q
    rel = [list(R.row(i))[3:] for i in range(3, rk)]
    if not rel: rel = [[S.Zero, S.Zero, S.One]]          # Riccati: every equation has three; try those with Q = 0
    def reduce(rows):
        """independent rows, numerically decided"""
        out, cur = [], []
        with mp.workdps(50):
            for rw in rows:
                rw = [simp(c, 1) for c in rw]
                try: nv = num(rw)
                except NUM: return None
                if max(abs(c) for c in nv) < 1e-25: continue
                if rank(cur + [nv], 1e-28)[0] > len(cur): cur.append(nv); out.append(rw)
        return out
    rel = reduce(rel)
    for _ in range(3):
        if rel is None or len(rel) != 1: break
        A = sp.Matrix([rel[0]])
        rel = reduce(rel + [list(A.diff(x) + A*B)])
        if rel is not None and len(rel) == 1:
            # two symmetries (Bernoulli's equation for y + q): the relation at F = 0 gives q
            a, b, c = rel[0]
            if c == 0 or numzero(c): return None
            u = y + simp(-b/c)
            return u if u != y else None
    if rel is None or len(rel) != 2: return None
    a, b = [sp.Matrix(1, 3, q) for q in rel]
    w = [sp.cancel(sp.together(c)) for c in a.cross(b)]
    if numzero(w[0]): return None
    al, be = simp(w[1]/w[0], 1), simp(w[2]/w[0], 1)
    A = integrate(al, x)
    if A is None: return None
    m = exp_int(-A)
    if be == 0 or numzero(be): return y*m
    q = integrate(simp(m*be), x)
    if q is None: return None
    return y*m - q

def grouped(f, x, y):
    """grouping: D dy - N dx is split by the powers of an arbitrary function; the invariants of the parts are the new coordinates
    (integrating factors by inspection, Ince, sec. 2.21)"""
    out = []
    n, d = sp.fraction(sp.together(f))
    n, d = sp.expand(n), sp.expand(d)
    for a in sorted({q for q in f.atoms(AppliedUndef) if q.has(x) and q.has(y)}, key=str)[:2]:
        w = Dummy('w')
        n1, d1 = n.subs(a, w), d.subs(a, w)
        if not (n1.is_polynomial(w) and d1.is_polynomial(w)): continue
        out.append(a.args[0])
        N, D = sp.Poly(n1, w), sp.Poly(d1, w)
        for k in range(max(N.degree(), D.degree()) + 1):
            nk, dk = N.nth(k), D.nth(k)
            if nk == 0 and dk == 0: continue
            if nk == 0: out.append(y); continue
            if dk == 0: out.append(x); continue
            h = sp.cancel(nk/dk)
            I = attempt(lambda: solve_quadrant(h, x, y, None, quick=True), 4)
            if I is None: continue
            if I.has(sp.log):
                E = clean_exp(sp.exp(sp.expand_log(sp.expand(I), force=True)))
                if not E.has(sp.exp): I = E
            out.append(I)
    r = []
    for q in out:
        if q not in r: r.append(q)
    return r

def rank(M, tol):
    M = [list(r) for r in M]
    n = len(M[0]); rk = 0; piv = []
    for c in range(n):
        b, i = max(((abs(M[i][c]), i) for i in range(rk, len(M))), default=(0, 0))
        sc = max([abs(z) for r in M for z in r] or [1])
        if b <= tol*sc: continue
        M[rk], M[i] = M[i], M[rk]
        p = M[rk][c]
        M[rk] = [z/p for z in M[rk]]
        for i in range(rk + 1, len(M)):
            q = M[i][c]
            if q != 0: M[i] = [a - q*b for a, b in zip(M[i], M[rk])]
        piv.append(c); rk += 1
        if rk == len(M): break
    return rk, piv

def check_quadrant(I, f, x, y, n=8, seed=11, signs=(1, 1)):
    if I.has(sp.Integral):
        # the values of the integrals do not matter when only their derivatives are used: try random values first
        r = check_quadrant_(I, f, x, y, n, seed, signs, True)
        if r[0] and not r[1]: return r
    return check_quadrant_(I, f, x, y, n, seed, signs, False)

def check_quadrant_(I, f, x, y, n, seed, signs, free):
    """(points where I_x + f I_y = 0, points where not) among real points where f is real"""
    Ic, fc = concrete([I, f])
    a, b = Ic.diff(x), Ic.diff(y)
    if a.has(sp.nan) or b.has(sp.nan): return 0, 99
    rnd = random.Random(seed)
    ok = bad = undef = 0
    syms = fc.free_symbols | Ic.free_symbols | {x, y}
    js = sorted(a.atoms(sp.Integral) | b.atoms(sp.Integral), key=sp.default_sort_key) if free else []
    with mp.workdps(120 if fc.has(sp.exp, sp.sinh, sp.cosh, sp.tanh) else 50):
        for t in range(6*n):
            env = {s: rnd_real(rnd, s) for s in order(syms)}
            env[x], env[y] = signs[0]*abs(env[x]), signs[1]*abs(env[y])
            for J in js: env[J] = rnd_real(rnd)
            try:
                F = val(fc, env)
                if isinstance(F, mp.mpc):
                    if abs(F.imag) > mp.mpf(10)**-35*abs(F): continue
                    F = F.real
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError, mp.libmp.NoConvergence):
                continue
            try:
                A, B = val(a, env), val(b, env)
                if is_zero(B, abs(A) + mp.mpf(10)**-30, 30): undef += 1; continue
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError, mp.libmp.NoConvergence):
                undef += 1
                continue
            if is_zero(A + F*B, abs(A) + abs(F*B), 28): ok += 1
            else: bad += 1
            if ok + bad >= n: break
    if ok + bad == 0 and undef: return 0, undef
    return ok, bad

# ---------------------------------------------------------------- driver for one quadrant
def solve_quadrant(f, x, y, log=None, extra=(), quick=False):
    f = canon(f)
    return solve_quadrant_(f, x, y, log, extra, quick)

def solve_quadrant_(f, x, y, log, extra, quick):
    """I(x, y) for x > 0, y > 0 (x, y positive symbols)"""
    P = Points(f, x, y, 4)
    if len(P.pts) < 2: return None
    Pi = None
    done = set()
    fails = []
    later = []
    def pair(r, u, c=None):
        if c is None:
            if (r, u) in done: return None
            done.add((r, u))
            c = classify(P, r, u)
            if c is None: return None
            r, u = oriented(P, r), oriented(P, u)
            t = time.time()
            I = attempt(lambda: solve_pair(f, x, y, r, u, c), 1.5)
            if I is None and time.time() - t > 1.4: later.append((r, u, c))
        else: I = attempt(lambda: solve_pair(f, x, y, r, u, c), 20)
        if I is None or I.has(sp.nan, sp.zoo):
            fails.append((r, u, c)); return None
        ok, bad = attempt(lambda: quadrant(I, f, x, y), 6, (0, 1))
        if log is not None: log.append((str(r), str(u), c[0], ok, bad))
        if ok > 0 and bad == 0: return I
        fails.append((r, u, c))
        if ok > 0: partial.append((ok/(ok + bad), I))
        return None
    partial = []
    def gen():
        yield x, y
        yield y, x
        cands, single = candidate_coordinates(f, x, y)
        for v, a in single:
            w = y if v == x else x
            yield w, a
            yield a, w
        ks = scaling_candidates(P)
        for name, l in ks.items():
            if name == 'ey' or len(l) < 2 or None in l: continue
            if any(abs(k.imag) > 1e-12 for k in l): continue
            if any(abs(l[i] - l[i+1]) > 1e-11*(1 + abs(l[i])) for i in range(0, len(l) - 1, 2)): continue
            pf = params_free(P)
            const = max(abs(k - l[0]) for k in l) < 1e-11*(1 + abs(l[0]))
            if const:
                k = sp.nsimplify(round(l[0].real, 11), rational=True)
                if k.q > 60: k = symbolic_k(name, f, x, y)
            elif pf: k = symbolic_k(name, f, x, y)
            else: continue
            if k is None or k == 0 and name in ('ex', 'tr'): continue
            u = {'gh': y*x**(-k), 'ex': y*sp.exp(-k*x), 'lg': y - k*sp.log(x), 'tr': y - k*x}[name]
            yield x, u
            if name == 'gh' and k != 0: yield y, x*y**(-1/k)
        for u in cands:
            for r in (x, y): 
                yield r, u
                yield u, r
        if f.atoms(AppliedUndef) and not quick:
            vs = attempt(lambda: grouped(f, x, y), 12, [])
            for a, b in itertools.permutations(vs, 2): yield a, b
        yield x**2 + y**2, y/x
        yield y/x, x**2 + y**2
        yield x*y, y/x
        yield y/x, x*y
        yield x**2 + y**2, x*y
        if quick: return
        for g, a, b in ((f, x, y), (1/f, y, x)):
            u = attempt(lambda: linear_symmetry(g, a, b), 7)
            if log is not None: log.append(('linsym', str(u)))
            if u is not None: yield a, u
        fs = cands[:8]
        for a in fs:
            for b in fs:
                if a != b: yield a, b
        for u in extra:
            for r in (x, y): yield r, u
    for r, u in gen():
        if left() < 1: break
        I = pair(r, u)
        if I is not None: return I
    for r, u, c in sorted(later, key=lambda t: sp.count_ops(t[0]) + sp.count_ops(t[1])):       # those that needed more time
        if left() < 1: break
        I = pair(r, u, c)
        if I is not None: return I
    if partial: return max(partial, key=lambda t: t[0])[1]
    return None

def solve_rationalized(f, x, y, log=None):
    """one square root sqrt(Q), Q of degree <= 2 in y (or x): Euler's substitution makes the equation rational"""
    rs = {a.base for a in f.atoms(sp.Pow) if a.exp.is_Rational and a.exp.q == 2}
    if any(a.exp.is_Rational and a.exp.q > 2 for a in f.atoms(sp.Pow)) or f.atoms(AppliedUndef): return None
    qs = []
    for q in rs:
        q = sp.expand(q)
        if not q.is_polynomial(x, y): return None
        k, fl = sp.factor_list(q)
        core = sp.expand(sp.Mul(*[g for g, m in fl if m % 2]))
        if core.has(x, y) and core not in qs: qs.append(core*(1 if not fl else 1))
    if len(qs) != 1: return None
    base = [b for b in rs][0]
    w = QW
    k, fl = sp.factor_list(sp.expand(base))
    Q = sp.expand(k*sp.Mul(*[g for g, m in fl if m % 2])); sq = sp.Mul(*[g**(m//2) for g, m in fl])
    fr = f.replace(lambda a: a.is_Pow and a.exp.is_Rational and a.exp.q == 2, lambda a: (w*sq)**(2*a.exp))
    fr = sp.factor(sp.together(fr))
    # the other sign of the root has been solved already
    for Q0, f0, I0 in _rat:
        if sp.expand(Q0 - Q) == 0:
            for sg in (1, -1):
                if sp.cancel(sp.together(f0.subs(w, sg*w) - fr)) == 0: return I0.subs(w, sg*sp.sqrt(Q))
    for v, o in ((y, x), (x, y)):
        P = sp.Poly(Q, v)
        if P.degree() > 2: continue
        t = Dummy('t', real=True)
        a, b, c = P.nth(2), P.nth(1), P.nth(0)
        def root(e):
            if e == 0: return None
            k, fl = sp.factor_list(e)
            if any(m % 2 for g, m in fl): return None
            s = sp.sqrt(k)
            return s*sp.Mul(*[g**(m//2) for g, m in fl]) if s.is_Rational else None
        sa, sc = root(a), root(c)
        if a == 0: V, W, back_ = (t**2 - c)/b, t, sp.sqrt(Q)
        elif sa is not None: V = (t**2 - c)/(b + 2*sa*t); W = t - sa*V; back_ = sp.sqrt(Q) + sa*v
        elif sc is not None: V = (b - 2*sc*t)/(t**2 - a); W = t*V + sc; back_ = (sp.sqrt(Q) - sc)/v
        else:
            lin = [g for g, m in sp.factor_list(Q)[1] if sp.degree(g, v) == 1]
            if len(lin) != 2: continue
            g1, g2 = lin[0], sp.cancel(Q/lin[0])
            a1, b1, a2, b2 = g1.coeff(v), g1.subs(v, 0), sp.expand(g2).coeff(v), sp.expand(g2).subs(v, 0)
            V = (b2 - t**2*b1)/(t**2*a1 - a2); W = t*(a1*V + b1); back_ = sp.sqrt(Q)/g1
        if v == y: h = (fr.subs({w: W}).subs(y, V) - sp.diff(V, x))/sp.diff(V, t)
        else: h = (1/fr.subs({w: W}).subs(x, V) - sp.diff(V, y))/sp.diff(V, t)
        h = attempt(lambda: sp.factor(sp.together(h)), 5)
        if h is None or not h.is_rational_function(o, t): continue
        if log is not None: log.append(('rationalized', str(h)[:150]))
        T, O = QT, QO
        from .darboux import solve_darboux
        I = None
        def quick(g, a, b, l): return solve_quadrant(g, a, b, l, quick=True)
        I = attempt(lambda: solve_branch(h.subs({t: T, o: O}), O, T, log, [quick, solve_darboux]), 20)
        if I is None: continue
        I = I.subs({T: back_.subs(sp.sqrt(Q), w), O: o}, simultaneous=True)
        _rat.append((Q, fr, I))
        del _rat[:-8]
        return I.subs(w, sp.sqrt(Q))
    return None

QX, QY = Dummy('x', positive=True), Dummy('y', positive=True)
QW, QT, QO = Dummy('w', real=True), Dummy('t', real=True), Dummy('o', real=True)
_rat = []

def fun_at(name, n, u):
    f = sp.Function(name, real=True)
    return canon(f(u) if n == 0 else sp.Subs(sp.Derivative(f(_xi), (_xi, n)), _xi, u))

def mirrored(f, x, y):
    """f(-x) -> a new arbitrary function of x"""
    names, m = set(), {}
    for a in f.atoms(AppliedUndef, sp.Subs, sp.Derivative):
        w = applied(a)
        if w and w[2] in (-x, -y):
            names.add(w[0] + 'mm')
            m[a] = (-1)**w[1]*fun_at(w[0] + 'mm', w[1], -w[2])
    return (f.xreplace(m), names) if m else (f, names)

def unmirrored(I, names):
    if not names: return I
    def rep(a):
        w = applied(a)
        return (-1)**w[1]*fun_at(w[0][:-2], w[1], -w[2])
    for _ in range(3):
        m = {a: rep(a) for a in I.atoms(AppliedUndef, sp.Subs, sp.Derivative) if applied(a) and applied(a)[0] in names}
        if not m: break
        I = I.xreplace(m)
    return I

def scaled(I, x, y):
    """a first integral without the constant factor that all its terms share, and without constant terms"""
    if I.has(sp.Integral, sp.hyper) or not I.is_Add: return I
    t = [q.as_independent(x, y, as_Add=False) for q in I.args if q.has(x, y)]
    c0 = min((c for c, _ in t), key=lambda c: (sp.count_ops(c), sp.default_sort_key(c)))
    if c0.is_Rational and all(c.is_Rational for c, _ in t):
        g = sp.Rational(sp.igcd(*[c.p for c, _ in t]), sp.ilcm(*[c.q for c, _ in t]))
        return sp.Add(*[c/g*q for c, q in t])
    r = attempt(lambda: [simp(c/c0, 1) for c, _ in t], 1)
    if r is None or sum(map(sp.count_ops, r)) > sum(sp.count_ops(c) for c, _ in t): return I
    return sp.Add(*[c*q for c, (_, q) in zip(r, t)])

def solve_branch(f, x, y, log=None, methods=None):
    """I(x, y) that holds on all real regions; pieces by quadrant when needed"""
    X, Y = QX, QY
    pieces = {}
    todo = []
    for s in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        todo.append(s)
    sols = []
    meth = methods or [solve_quadrant]
    failed = 0
    for s in todo:
        hit = None
        real = has_real(f, x, y, s)
        if not real:
            pieces[s] = None
            continue
        for I in sols:
            ok, bad = attempt(lambda: quadrant(I, f, x, y, signs=s), 6, (0, 1))
            if ok and not bad: hit = I; break
        if hit is None:
            fq = f.subs({x: s[0]*X, y: s[1]*Y}, simultaneous=True)*s[0]*s[1]
            fq, mirror = mirrored(fq, X, Y)
            for m in meth:
                J = attempt(lambda: m(fq, X, Y, log), 60)
                if J is None: continue
                J = scaled(unmirrored(J, mirror), X, Y)
                J = J.xreplace({X: x, Y: y}) if s == (1, 1) else bound(J, X).subs({X: s[0]*x, Y: s[1]*y}, simultaneous=True)
                ok, bad = quadrant(J, f, x, y, signs=s)
                if ok and not bad:
                    hit = J
                    sols.append(J)
                    break
            if hit is None: return None
        pieces[s] = hit
    hits = [h for h in pieces.values() if h is not None]
    if not hits: return None
    if all(h == hits[0] for h in hits): return hits[0]
    g = lambda a, b: a if b is None or a == b else b if a is None else None
    def comb(v, a, b):
        if a is None: return b
        if b is None or a == b: return a
        return pw(v, a, b)
    p = pieces
    l = lambda s, t: comb(y, p[(s, 1)], p[(s, -1)])
    if g(p[(1, 1)], p[(1, -1)]) is None or g(p[(-1, 1)], p[(-1, -1)]) is None:
        a = comb(x, p[(1, 1)], p[(-1, 1)]); b = comb(x, p[(1, -1)], p[(-1, -1)])
        c1 = comb(y, a, b)
        c2 = comb(x, l(1, 0), l(-1, 0))
        return min(c1, c2, key=sp.count_ops)
    return comb(x, l(1, 0), l(-1, 0))

def has_real(f, x, y, s):
    fc, = concrete([f])
    rnd = random.Random(21)
    syms = fc.free_symbols | {x, y}
    with mp.workdps(70):
        for t in range(120):
            env = {q: rnd_real(rnd, q) for q in order(syms)}
            env[x], env[y] = s[0]*abs(env[x]), s[1]*abs(env[y])
            try:
                v = val(fc, env)
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError, mp.libmp.NoConvergence): continue
            if not isinstance(v, mp.mpc) or abs(v.imag) < mp.mpf(10)**-55*abs(v): return True
    return False
