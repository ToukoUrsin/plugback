"""First-order methods on y' = f(x, y) in a differential field; every solver returns Phi(x, y) with Phi = const.
"""
import sympy as sp
from sympy import S, Symbol, Rational
from .tower import Tower, Frac, TowerError
from . import integ
from .integ import integrate, quiet, Timeout

# ------------------------------------------------------------ constants field linear algebra
def const_gens(K):
    out = []
    for i in range(K.nv):
        if K.D[0][i] is not None and K.D[1][i] is not None and K.D[0][i].is_zero() and K.D[1][i].is_zero(): out.append(i)
    return set(out)

def vectorise(K, els):
    """elements -> coefficient vectors over the constants (common denominator)"""
    cg = const_gens(K)
    D = K.one_p
    for e in els:
        g = D.gcd(e.d); D = D * (e.d // g)
    vecs = []; mons = {}
    for e in els:
        p = e.n * (D // e.d); v = {}
        if K.algs:
            q = p
            for i, qq, B in K.algs:
                if q.degrees()[i] >= qq:
                    fr = K._redp(q, i, qq, B); q = fr.n   # denominators are common factors only if B is polynomial
                    if not fr.d.is_constant(): raise TowerError('alg base')
        else: q = p
        for ex, c in q.to_dict().items():
            m = tuple(0 if i in cg else k for i, k in enumerate(ex))
            r = tuple(k if i in cg else 0 for i, k in enumerate(ex))
            v.setdefault(m, {})
            v[m][r] = v[m].get(r, 0) + c
        vecs.append({m: K.mk(K.ctx.from_dict(d), K.one_p) for m, d in v.items()})
    return vecs

def nullspace(K, rows):
    """rows: list of dict; returns basis of linear relations sum c_i rows_i = 0 (c in the constants)"""
    n = len(rows)
    work = [(dict(r), [K.one if i == j else K.zero for j in range(n)]) for i, r in enumerate(rows)]
    piv = []; rel = []
    for r, c in work:
        for (pm, pr, pc) in piv:
            if pm in r and not r[pm].is_zero():
                f = r[pm] / pr[pm]
                for m, v in pr.items():
                    nv = r.get(m, K.zero) - f * v
                    if nv.is_zero(): r.pop(m, None)
                    else: r[m] = nv
                c = [a - f * b for a, b in zip(c, pc)]
        r = {m: v for m, v in r.items() if not v.is_zero()}
        if r:
            m = min(r, key=lambda m: (sum(m), m)); piv.append((m, r, c))
        else: rel.append(c)
    return rel

def express(K, target, els):
    """coefficients of target in span of els over the constants, or None"""
    v = vectorise(K, list(els) + [target])
    for r in nullspace(K, v):
        if not r[-1].is_zero():
            return [-(a / r[-1]) for a in r[:-1]]
    return None

def is_const(F): return F.dx().is_zero() and F.dy().is_zero()

def xonly(K, F, var=0):
    """sympy form of an element whose derivative by the other variable vanishes"""
    e = K.to_sympy(F)
    o = K.y if var == 0 else K.x
    if o is not None and e.has(o):
        e = sp.simplify(sp.powsimp(sp.expand_log(e, force=True)))
        if e.has(o):
            for c in (1, 2, Rational(3, 2)):
                g = e.subs(o, c)
                if not g.has(sp.zoo, sp.nan, sp.oo) and g != 0: return g
            raise TowerError('dependence')
    return e

# ------------------------------------------------------------ separation of the right side
def split_vars(K, F):
    """F = sum a_i(x) b_i(y) with independent a_i and b_i, or None (needs a tower with split generators)"""
    xg = set(K.xgens); yg = set(K.ygens)
    if xg & yg: return None
    if any(set([i]) & xg and False for i, q, B in K.algs): return None
    def side(p):
        dg = p.degrees()
        hx = any(dg[i] > 0 for i in xg); hy = any(dg[i] > 0 for i in yg)
        return hx, hy
    c, fs = F.d.factor()
    dx = K.one_p * int(c); dy = K.one_p
    for p, k in fs:
        hx, hy = side(p)
        if hx and hy: return None
        if hy: dy = dy * p ** int(k)
        else: dx = dx * p ** int(k)
    groups = {}
    for ex, co in F.n.to_dict().items():
        my = tuple(k if i in yg else 0 for i, k in enumerate(ex))
        mx = tuple(0 if i in yg else k for i, k in enumerate(ex))
        groups.setdefault(my, {})[mx] = co
    ys = [K.mk(K.ctx.from_dict({m: 1}), dy) for m in groups]
    xs = [K.mk(K.ctx.from_dict(d), dx) for d in groups.values()]
    # reduce to independent xs
    while True:
        rel = nullspace(K, vectorise(K, xs))
        if not rel: break
        r = rel[0]
        j = max(i for i in range(len(r)) if not r[i].is_zero())
        # x_j = -sum r_i/r_j x_i
        for i in range(len(r)):
            if i != j and not r[i].is_zero(): ys[i] = ys[i] - ys[j] * r[i] / r[j]
        del xs[j]; del ys[j]
    return xs, ys

# ------------------------------------------------------------ separable, Lie-Scheffers classes
def separable(K, a, b, v=None):
    X = xonly(K, a, 0); Y = xonly(K, 1 / b, 1)
    I2 = integrate(Y, K.y)
    if I2 is None: return None
    I1 = integrate(X, K.x)
    if I1 is None: return None
    return I2 - I1

def linear(a, b, x, u):
    """u' = a + b u; variation of the constant"""
    if a == 0:
        B = integrate(b, x)
        return None if B is None else (sp.log(u) - B)
    def direct():
        K = Tower([b], x, None); return dlog_solve(K, -K.el[0])
    E2 = quiet(direct, 3) if b != 0 else S.One
    if E2 is None:
        B = integrate(b, x)
        if B is None: return None
        E2 = tidy_exp(-B)
    J = integrate(sp.powsimp(a * E2, combine='exp') if a * E2 != 0 else S.Zero, x)
    if J is None: return None
    return u * E2 - J

def tidy_exp(B):
    """exp(B) with logarithms with rational factor turned into powers"""
    B = sp.expand(B); r = S.One; rest = S.Zero
    for t in sp.Add.make_args(B):
        c, l = t.as_independent(sp.log)
        if isinstance(l, sp.log) and not c.has(sp.log): r *= l.args[0] ** sp.cancel(c)
        else: rest += t
    return r * sp.exp(rest)

def lie_scheffers(K, F, depth=0):
    """y' = sum a_i(x) b_i(y): the fields b_i d/dy generate an algebra of dimension 1, 2 or 3 exactly when a function u(y)
    turns the equation into a separable, linear or Riccati one. Source: Lie, Vorlesungen ueber continuierliche Gruppen (1893);
    Carinena, Grabowski, Marmo, Lie-Scheffers Systems (2000)."""
    sv = split_vars(K, F)
    if sv is None: return None
    xs, ys = sv
    if len(xs) > 3: return None
    if len(xs) == 1: return ('separable', xs[0], ys[0])
    alg = list(ys)
    def br(a, b): return a * b.dy() - b * a.dy()
    i = 0
    changed = True
    while changed:
        changed = False
        for i in range(len(alg)):
            for j in range(i):
                c = br(alg[i], alg[j])
                if c.is_zero(): continue
                if express(K, c, alg) is None:
                    alg.append(c); changed = True
                    if len(alg) > 3: return None
    if len(alg) == 2:
        n = br(alg[0], alg[1])
        if n.is_zero(): return None
        nc = express(K, n, alg)
        o = alg[0] if not nc[1].is_zero() else alg[1]
        X = o / n
        dX = X.dy()
        A = K.zero; B = K.zero
        for a, b in zip(xs, ys):
            r = express(K, b * dX, [K.one, X])
            if r is None: return None
            A = A + a * r[0]; B = B + a * r[1]
        return ('linear', X, A, B)
    if len(alg) == 3:
        n = nilpotent(K, alg, br)
        if n is None: return None
        # element h with [h, n] ~ n: linear conditions
        rows = [br(e, n) for e in alg]
        rel = nullspace(K, vectorise(K, rows + [n]))
        h = None
        for r in rel:
            if r[-1].is_zero(): continue
            h = sum((c * e for c, e in zip(r[:-1], alg)), K.zero)
        if h is None: return None
        X = h / n; dX = X.dy()
        co = [K.zero] * 3
        for a, b in zip(xs, ys):
            r = express(K, b * dX, [K.one, X, X * X])
            if r is None: return None
            co = [c + a * q for c, q in zip(co, r)]
        return ('riccati', X, co)
    return None

def nilpotent(K, alg, br):
    def ad(e):
        M = []
        for b in alg:
            c = br(e, b)
            M.append(express(K, c, alg) if not c.is_zero() else [K.zero] * 3)
        return M
    ads = [ad(e) for e in alg]
    def tr(A, B):
        s = K.zero
        for i in range(3):
            for j in range(3): s = s + A[i][j] * B[j][i]
        return s
    G = [[tr(ads[i], ads[j]) for j in range(3)] for i in range(3)]
    for i in range(3):
        if G[i][i].is_zero(): return alg[i]
    for i in range(3):
        for j in range(i):
            # G_ii + 2 t G_ij + t^2 G_jj = 0
            r = sqrt_const(K, G[i][j] * G[i][j] - G[i][i] * G[j][j])
            if r is not None:
                t = (r - G[i][j]) / G[j][j]
                return alg[i] + alg[j] * t
    # try a third direction with small integers
    for (p, q) in ((1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):
        for k in range(3):
            i, j = [z for z in range(3) if z != k]
            e = alg[i] * p + alg[j] * q
            Aii = G[i][i] * p * p + G[i][j] * 2 * p * q + G[j][j] * q * q
            Aik = G[i][k] * p + G[j][k] * q
            r = sqrt_const(K, Aik * Aik - Aii * G[k][k])
            if r is not None: return e + alg[k] * ((r - Aik) / G[k][k])
    return None

def is_square(p):
    c, fs = p.factor()
    if any(int(k) % 2 for _, k in fs): return None
    c = int(c)
    if c < 0: return None
    r = sp.integer_nthroot(c, 2)
    if not r[1]: return None
    out = None
    for q, k in fs: out = q ** (int(k) // 2) if out is None else out * q ** (int(k) // 2)
    return r[0], out

def sqrt_const(K, F):
    if F.is_zero(): return F
    m = F.n * F.d
    s = is_square(m)
    if s is None: return None
    r = K.one_p * int(s[0])
    if s[1] is not None: r = r * s[1]
    return K.mk(r, F.d)

# ------------------------------------------------------------ polynomial coefficients in y
def ycoeffs(K, F):
    """F as polynomial in y with coefficients free of y: list or None"""
    if K.y not in K.idx or len(K.ygens) != 1: return None
    i = K.idx[K.y]
    if F.d.degrees()[i] > 0: return None
    c = K.coeffs_p(F.n, i)
    return [K.mk(c.get(k, K.zero_p), F.d) for k in range(max(c) + 1 if c else 1)]

# ------------------------------------------------------------ linear symmetry class
def dlog_solve(K, a, extra=()):
    """a = sum k_i p_i'/p_i with constants k_i: then exp(int a dx) = prod p_i^k_i needs no integration. The p_i are the
    factors of the denominator of a (Bronstein 2005, ch. 5, logarithmic derivatives) and the exponential generators"""
    ps = []
    def add(p):
        if p.is_constant() or any(p == q for q in ps) or any(p.degrees()[i] > 0 and K.D[0][i] is None for i in range(K.nv)): return
        if not Frac(K, p).dx().is_zero(): ps.append(p)
    for e in (a,) + tuple(extra):
        for p, k in e.d.factor()[1]: add(p)
        if e is not a:
            for p, k in e.n.factor()[1]: add(p)
    for i in K.xgens:
        if K.D[0][i] is None: continue
        g = K.gen(i); d = g.dx() / g
        if d.n.degrees()[i] <= 0 and d.d.degrees()[i] <= 0 and (a.has(i) or not d.has(i)) and K.vals.get(K.syms[i]) is not None:
            add(K.gp[i])
            for p, k in d.d.factor()[1]: add(p)
    ps = [p for p in ps if all(p.degrees()[i] <= 0 for i in K.ygens)]
    if not ps or len(ps) > 14: return None
    r = express(K, a, [Frac(K, p).dx() / Frac(K, p) for p in ps])
    if r is None: return None
    out = S.One
    for p, k in zip(ps, r):
        if not k.is_zero(): out *= K.to_sympy(Frac(K, p)) ** K.to_sympy(k)
    return sp.powsimp(out)

def expint_x(K, a, extra=()):
    """exp(int a dx) as sympy, a free of y"""
    if a.is_zero(): return S.One
    r = quiet(lambda: dlog_solve(K, a, extra), 3)
    if r is not None: return r
    e = integrate(xonly(K, a), K.x)
    if e is None: return None
    return tidy_exp(e)

def linear_symmetry(K, F):
    """w = alpha(x) y + beta(x) makes the equation separable. Source: Cheb-Terrab and Kolokolnikov, First order ODEs,
    symmetries and linear transformations (2000), math-ph/0007023; Chini, Sull'integrazione di alcune equazioni (1924)."""
    x, y = K.x, K.y
    f1 = F.dy(); f2 = f1.dy()
    if f2.is_zero(): return None
    f3 = f2.dy()
    if f3.is_zero(): return None
    A = f2 / f3
    Ay = A.dy(); Ayy = Ay.dy()
    w = Symbol('_w')
    if not Ayy.is_zero():
        I = Ay.dx() / Ayy
        if not I.dy().dy().is_zero(): return None
        g = F + I
        if g.is_zero(): return None
        Iy = I.dy()
        if not Iy.dy().is_zero(): return None
        c = (g.dx() - I * g.dy()) / g
        if not c.dy().is_zero(): return None
        al = expint_x(K, Iy)
        if al is None: return None
        i0 = I - Iy * K.conv(y)
        be = integrate(sp.powsimp(al * xonly(K, i0)), x) if not i0.is_zero() else S.Zero
        if be is None: return None
        # f + I = X(x) G(w)/alpha: take G from a fixed x
        X = expint_x(K, c + Iy)   # X with G normalised
        if X is None: return None
        gs = K.to_sympy(g)
        G = None
        for x0 in (S.One, Rational(1, 2), S(2), Rational(1, 3), S(3)):
            try:
                a0 = al.subs(x, x0); b0 = be.subs(x, x0); X0 = X.subs(x, x0)
                h = (gs * al / X).subs(x, x0).subs(y, (w - b0) / a0)
                if h.has(sp.nan, sp.zoo, sp.oo) or h == 0: continue
                G = h; break
            except Exception: continue
        if G is None: return None
        I1 = integrate(sp.powsimp(X), x)
        if I1 is None: return None
        G1 = quiet(lambda: sp.simplify(1 / G), 3, 1 / G)
        I2 = integrate(G1, w)
        if I2 is None: return None
        return I2.subs(w, al * y + be) - I1
    return None

def chini(K, F):
    """y' = A (y+s)^m + B (y+s) + C with symbolic or rational m, and y' = A exp(k y) + B y + C.
    Source: Chini 1924, Kamke A.55; constant invariant Abel equations m = 3, Liouville 1903."""
    x, y = K.x, K.y
    f1 = F.dy(); f2 = f1.dy()
    if f2.is_zero(): return None
    f3 = f2.dy(); w = Symbol('_w')
    if f3.is_zero(): return None
    A = f2 / f3; a = A.dy()
    if not a.dy().is_zero() or not a.dx().is_zero(): return None
    if a.is_zero():
        k = 1 / A
        if not k.dy().is_zero(): return None
        f_e = f2 / (k * k)                      # A exp(k y)
        r = F - f_e
        B = r.dy()
        if not B.dy().is_zero(): return None
        C = r - B * K.conv(y)
        c1 = B + k.dx() / k
        if c1.is_zero(): return None            # linear in exp: Lie-Scheffers
        # w = k y + beta; w' = X (e^w + w + d), X = c1, e^beta = k*coef/X
        fe = K.to_sympy(f_e); ks = xonly(K, k)
        coef = sp.simplify(fe * sp.exp(-ks * y))
        if coef.has(y): return None
        X = xonly(K, c1)
        be = sp.log(sp.simplify(ks * coef / X))
        d = sp.simplify((ks * xonly(K, C) + sp.diff(be, x)) / X - be)
        if d.has(x): return None
        I2 = integrate(1 / (sp.exp(w) + w + d), w)
        if I2 is None: return None
        return None
    s = A / a - K.conv(y)
    if not s.dy().is_zero(): return None
    mexp = 1 / a + 2
    ms = sp.cancel(K.to_sympy(mexp))
    z = K.conv(y) + s
    Azm = f2 * z * z / (mexp * (mexp - 1)) if not (mexp.is_zero() or (mexp - 1).is_zero()) else None
    if Azm is None: return None                 # logarithmic cases are left out
    r = F + s.dx() - Azm
    B = r.dy()
    if not B.dy().is_zero(): return None
    C = r - B * z
    if C.is_zero(): return ('bernoulli', z, Azm / z, B, ms)
    # logarithmic derivative of A(x) = Azm/z^m : d/dx log at fixed z
    lA = Azm.dx() / Azm - mexp * s.dx() / z
    if not lA.dy().is_zero(): return None
    # alpha^m = A/C (up to a constant), X = alpha C d, conditions
    lal = (lA - C.dx() / C) / mexp
    cond = (B + lal)
    X_l = lal + C.dx() / C                      # X'/X, X = alpha*C
    if not cond.is_zero():
        t = cond.dx() / cond - X_l
        if not t.is_zero(): return None
    # numbers: w = al*z, w' = X (c_m w^m + c1 w + 1)
    Cs = xonly(K, C); zs = K.to_sympy(z)
    def in_field():
        al = expint_x(K, lal)
        if al is None: return None
        aK = K.conv(al)
        cm = Azm / C * K.conv(sp.expand_power_base(sp.powdenest(zs ** (-ms), force=True), force=True)) * K.conv(sp.expand_power_base(sp.powdenest(al ** (-ms), force=True), force=True))
        c1 = cond / (aK * C)
        if not (is_const(cm) and is_const(c1)): return None
        return al, K.to_sympy(cm), K.to_sympy(c1)
    q = quiet(in_field, 4)
    if q is not None:
        al, cm, c1 = q
        I1 = integrate(sp.powsimp(al * Cs), x)
        if I1 is None: return None
        I2 = integrate(1 / (cm * w ** ms + c1 * w + 1), w)
        if I2 is None: return None
        return I2.subs(w, al * zs) - I1
    As = quiet(lambda: sp.powsimp(sp.simplify(K.to_sympy(Azm) / zs ** ms)), 3)
    if As is None: return None
    if As.has(y):
        As = K.to_sympy(Azm).subs(y, 1 - (zs - y)) if ms.is_number else None
        if As is None: return None
        As = sp.simplify(As)
    if ms.is_Integer and ms % 2 == 0 or not ms.is_Integer:
        al = sp.powsimp(sp.powdenest(sp.simplify(As / Cs) ** (1 / ms), force=False))
    else: al = sp.simplify(As / Cs) ** (1 / ms)
    # a smooth alpha without the root is better: alpha = exp(int lal)
    al2 = expint_x(K, lal)
    if al2 is not None: al = al2
    pts = [S.One, Rational(1, 2), S(2), Rational(1, 3), Rational(3, 2)]
    def konst(e):
        for p in pts:
            v = sp.simplify(e.subs(x, p))
            if not v.has(sp.nan, sp.zoo, sp.oo): return v
        return None
    cm = konst(As * al ** (-ms) / Cs)
    c1 = konst(xonly(K, cond) / (al * Cs)) if not cond.is_zero() else S.Zero
    if cm is None or c1 is None: return None
    G = cm * w ** ms + c1 * w + 1
    I1 = integrate(sp.powsimp(al * Cs), x)
    if I1 is None: return None
    I2 = integrate(1 / G, w)
    if I2 is None: return None
    return I2.subs(w, al * zs) - I1
