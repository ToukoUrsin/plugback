"""Integrals with roots: rationalising substitutions where the curve has genus 0, and elliptic integrals in Legendre form.
antiderivative(f, x, clock, assume, want) -> [Anti(expr, by, where)]
Sources, one line each:
- rational stand-in: Hermite reduction and partial fractions, Bronstein, Symbolic Integration I (2005), ch. 2; quadratic factors by Gradshteyn-Ryzhik 2.17
- one linear-fractional radicand: t = ((a x+b)/(c x+d))^(1/n), Euler's classical substitution (Fichtenholz, vol. 2, sec. 278)
- square root of a quadratic: Euler's three substitutions (Fichtenholz, vol. 2, sec. 280)
- binomial differentials x^m (a+b x^n)^p: Chebyshev's theorem and substitutions (Chebyshev 1853; Fichtenholz, vol. 2, sec. 279)
- elliptic: reduction to Legendre's F, E, Pi by x = e3 + (e1-e3) s^2 and a Moebius move for quartics, DLMF 19.2, 19.7, 19.29"""
import itertools
import sympy as sp
try:
    from ._order import srt
except ImportError:                             # asked alone, outside the package
    from _order import srt
from sympy import S, I
try:                                   # as plugback.integ.algebraic, or alone beside special.py
    from . import special
except ImportError:
    import special
Anti, Watch, Late, test, EVERY, LOCAL, UNTESTED, nz, tidy, same_sign = (special.Anti, special.Watch, special.Late, special.test, special.EVERY,
                                                                      special.LOCAL, special.UNTESTED, special.nz, special.tidy, special.same_sign)

ERRS = (sp.PolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError, AttributeError, KeyError, RecursionError, sp.GeneratorsNeeded, sp.CoercionFailed)


# ---------------------------------------------------------------- rational stand-in
def rational(R, x, w=None):
    """antiderivative of a rational function, or None. Roots of constants are taken as new letters during the work (the result stays an
    identity; SymPy's algebra over towers of square roots of letters can take minutes)"""
    R = sp.sympify(R)
    cr = [p for p in srt(R.atoms(sp.Pow)) if not p.has(x) and not p.exp.is_Integer and p.free_symbols]
    if cr:
        back = {}
        for p in cr:
            back[sp.Dummy('k')] = p
        R2 = R.xreplace({v: k for k, v in back.items()})
        F = _rational(R2, x, w)
        return None if F is None else F.xreplace(back)
    return _rational(R, x, w)


def _rational(R, x, w=None):
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    try:
        N, D = sp.Poly(n, x), sp.Poly(d, x)
    except ERRS:
        return None
    q, r = sp.div(N, D)
    F = q.integrate().as_expr()
    if r.is_zero:
        return F
    lc = D.LC()
    D, r = D.monic(), r * (1 / lc) if False else sp.Poly(r.as_expr() / lc, x)
    # Hermite: D = prod V_k^k
    G = S.Zero
    sq = sp.sqf_list(D)[1]
    A = r
    for V, k in sq:
        if k < 2:
            continue
        U = sp.Poly(sp.cancel(D.as_expr() / V.as_expr() ** k), x)
        for j in range(k - 1, 0, -1):
            if w:
                w.check()
            dV = V.diff(x)
            # A/(U V^(j+1)) : solve B (U V') + C V = A / (-j) for B with  A = ...
            s, t, g = sp.gcdex(U * dV, V)
            if g.degree() > 0:
                return None
            B = (s * A * sp.Poly(-sp.Rational(1, j) if j else 1, x)).rem(V)
            Cc = sp.Poly(sp.cancel(((A + sp.Poly(j, x) * U * dV * B).as_expr()) / V.as_expr()), x) if sp.cancel(((A + sp.Poly(j, x) * U * dV * B).as_expr()) / V.as_expr()).is_polynomial(x) else None
            if Cc is None:
                return None
            G += B.as_expr() / V.as_expr() ** j
            A = Cc - U * B.diff(x)
        D = sp.Poly(sp.cancel(D.as_expr() / V.as_expr() ** (k - 1)), x)
        sq = sq
    # A/D with D squarefree (after the loop, D holds the remaining squarefree part times U)
    Dsq = sp.Poly(sp.Mul(*[V.as_expr() for V, k in sp.sqf_list(D)[1]]), x)
    rest = sp.cancel(r.as_expr() / (lc and 1) / D.as_expr() * 0 + A.as_expr() / Dsq.as_expr()) if False else sp.cancel(A.as_expr() / Dsq.as_expr())
    L = logpart(rest, x)
    if L is None:
        return None
    return F + G + L


def logpart(R, x):
    """integral of A/D, D squarefree: factors of degree 1 and 2 explicitly, others as a sum over roots"""
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    N, D = sp.Poly(n, x), sp.Poly(d, x)
    q, r = sp.div(N, D)
    F = q.integrate().as_expr()
    if r.is_zero:
        return F
    lc, fs = sp.factor_list(D)
    if any(k > 1 for g, k in fs):
        return None
    t = sp.Dummy('t')
    for g, k in fs:
        H = sp.Poly(sp.cancel(D.as_expr() / g.as_expr()), x)
        s, _, one = sp.gcdex(H, g)
        if one.degree() > 0:
            return None
        A = (s * r).rem(g)                 # r/D = A/g + ...
        if g.degree() == 1:
            F += sp.cancel(A.as_expr() / g.LC()) * sp.log(g.as_expr())
        elif g.degree() == 2:
            a, b, c = g.all_coeffs()
            B, C = (A.all_coeffs() + [0, 0])[:2] if A.degree() == 1 else (S.Zero, A.as_expr())
            if A.degree() == 1:
                B, C = A.all_coeffs()
            F += B / (2 * a) * sp.log(g.as_expr())
            K = nz(C - B * b / (2 * a))
            if K != 0:
                de = nz(4 * a * c - b * b)
                sq = sp.sqrt(de)
                F += 2 * K / sq * sp.atan((2 * a * x + b) / sq)
        else:
            dg = g.diff(x)
            F += sp.RootSum(sp.Poly(g.as_expr().subs(x, t), t), sp.Lambda(t, sp.cancel(A.as_expr().subs(x, t) / dg.as_expr().subs(x, t)) * sp.log(x - t)), auto=False)
    return F


# ---------------------------------------------------------------- tools
def radicals(f, x):
    """[(base, exponent)] of every non-integer rational power whose base holds x"""
    return [(p.base, p.exp) for p in srt(f.atoms(sp.Pow)) if p.exp.is_Rational and not p.exp.is_Integer and p.base.has(x)]


def ratfunc(e, x):
    try:
        return e.is_rational_function(x)
    except ERRS:
        return False


def integrate_in(g, t, w):
    """integral of g(t): rational stand-in first, then the special-function table"""
    g = sp.cancel(sp.together(sp.powsimp(sp.powdenest(g, force=True), force=True)))
    if ratfunc(g, t):
        return rational(g, t, w)
    try:
        r = special.by_terms(g, t, w)
    except ERRS:
        r = None
    return r[0] if r else None


def mobius_root(b, x):
    """b = (a x + c)/(d x + e) up to a constant: (a, c, d, e) or None"""
    n, d = sp.fraction(sp.cancel(sp.together(b)))
    try:
        if sp.degree(n, x) <= 1 and sp.degree(d, x) <= 1 and (sp.degree(n, x) == 1 or sp.degree(d, x) == 1):
            pn, pd = sp.Poly(n, x), sp.Poly(d, x)
            return [pn.nth(1), pn.nth(0), pd.nth(1), pd.nth(0)]
    except ERRS:
        pass
    return None


# ---------------------------------------------------------------- substitutions: (name, g(t) dt, t, t(x))
def subs_linear(f, x, w):
    """all radicands the same linear-fractional (or x itself): t^n = radicand"""
    rs = radicals(f, x)
    if not rs:
        return
    bases = {}
    for b, e in rs:
        bases.setdefault(b, []).append(e)
    # radicands that are constant multiples of each other count as one (the factor is locally constant)
    for b0 in list(bases):
        m = mobius_root(b0, x)
        if m is None:
            continue
        yield from _sub_one(f, x, b0, m, {b: es for b, es in bases.items() if not nz(b / b0).has(x)})


def _sub_one(f, x, b0, m, bases):
    n = sp.ilcm(1, *[e.q for es in bases.values() for e in es])
    t = sp.Dummy('t', positive=True)
    a, c, d, e = m
    X = sp.cancel((c - e * t ** n) / (d * t ** n - a))   # (a X + c)/(d X + e) = t^n
    rep = {}
    for b in bases:
        k = nz(b / b0)
        for ee in bases[b]:
            rep[b ** ee] = (k ** ee) * t ** (ee * n)
    g = f.xreplace(rep)
    g = sp.powdenest(g.subs(x, X), force=True) * sp.diff(X, t)
    g = g.replace(lambda p: p.is_Pow and p.exp.is_Rational and not p.exp.is_Integer and p.base.has(t), lambda p: sp.factor(p.base) ** p.exp)
    if g.has(x):
        return
    yield 'root', g, t, b0 ** sp.Rational(1, n)


def subs_innermost(f, x, w):
    """x = t^n removes every root of x itself (also inside other roots)"""
    es = [p.exp for p in srt(f.atoms(sp.Pow)) if p.base == x and p.exp.is_Rational and not p.exp.is_Integer]
    if not es:
        return
    n = sp.ilcm(1, *[e.q for e in es])
    t = sp.Dummy('t', positive=True)
    g = sp.powdenest(f.subs(x, t ** n), force=True) * n * t ** (n - 1)
    yield 'x=t^%d' % n, g, t, x ** sp.Rational(1, n)


def subs_euler(f, x, w):
    """one square root of a quadratic: Euler's substitutions"""
    rs = radicals(f, x)
    bs = list(dict.fromkeys(b for b, e in rs))
    if len(bs) != 1:
        # nested roots: an innermost square root of a quadratic goes first, the outer roots become roots in t
        inner = [b for b, e in rs if e.q == 2 and not radicals(b, x) and b.is_polynomial(x) and sp.degree(b, x) == 2]
        outer = [b for b in bs if radicals(b, x)]
        if not inner or not outer or len(set(inner)) != 1:
            return
        bs = [inner[0]]
        rs = [(b, e) for b, e in rs if b == inner[0]]
    Q = bs.pop()
    if any(e.q != 2 for b, e in rs):
        return
    try:
        P = sp.Poly(sp.expand(Q), x)
    except ERRS:
        return
    if P.degree() != 2:
        return
    c, b, a = [sp.factor(P.nth(k)) for k in range(3)]
    t = sp.Dummy('t')
    W = sp.sqrt(Q)
    cands = []
    # 1st: sqrt(Q) = t - sqrt(a) x
    sa = sp.sqrt(a)
    X = (t ** 2 - c) / (b + 2 * sa * t)
    cands.append(('euler1', X, t - sa * X, W + sa * x))
    sa2 = -sa
    X2 = (t ** 2 - c) / (b + 2 * sa2 * t)
    cands.append(('euler1-', X2, t - sa2 * X2, W + sa2 * x))
    # 2nd: sqrt(Q) = x t + sqrt(c)
    if c != 0:
        sc = sp.sqrt(c)
        X = (2 * sc * t - b) / (a - t ** 2)
        cands.append(('euler2', X, X * t + sc, (W - sc) / x))
    # 3rd: real roots r1: sqrt(Q) = t (x - r1)
    rts = sp.roots(P, x)
    if rts and sum(rts.values()) == 2 and len(rts) == 2 and all(sp.im(r) == 0 for r in rts if r.is_number):
        r1, r2 = list(rts)
        X = (a * r2 - r1 * t ** 2) / (a - t ** 2)
        cands.append(('euler3', X, t * (X - r1), W / (x - r1)))
    def cost(cand):
        X = cand[1]
        rad = [p for p in srt(X.atoms(sp.Pow)) if p.exp.is_Rational and not p.exp.is_Integer]
        return (len(rad) + X.has(I), sp.count_ops(X))
    cands.sort(key=cost)
    for name, X, Wt, back in cands:
        w.check()
        g = f.xreplace({p: Wt ** (p.exp * 2) for p in srt(f.atoms(sp.Pow)) if p.base == Q and p.exp.is_Rational and p.exp.q == 2})
        g = g.subs(x, X) * sp.diff(X, t)
        g = g.replace(lambda p: p.is_Pow and p.exp.is_Rational and not p.exp.is_Integer and p.base.has(t), lambda p: sp.factor(p.base) ** p.exp)
        if g.has(x):
            continue
        yield name, g, t, back


def subs_binomial(f, x, w):
    """x^m (a + b x^n)^p, m, n, p rational: Chebyshev's three cases"""
    q = special.bases(f, x)
    if q is None:
        return
    c, o = q
    big = [(b, k) for b, k in o.items() if b.is_Add]
    if len(big) != 1 or not big[0][1].is_Rational or big[0][1].is_Integer:
        return
    rest = c * sp.Mul(*[b ** k for b, k in o.items() if not b.is_Add])
    r = special.power_part(rest, x)
    if r is None or not r[1].is_Rational:
        return
    B, p = big[0]
    ts = [special.power_part(s, x) for s in sp.Add.make_args(sp.expand(B))]
    if None in ts or len(ts) != 2:
        return
    (A, e1), (Bc, e2) = sorted(ts, key=lambda s: (s[1] != 0, s[1]))
    if e1 != 0 or not e2.is_Rational:
        return
    m, n = r[1], e2
    k = r[0]
    t = sp.Dummy('t', positive=True)
    s = (m + 1) / n
    pre = f / (k * x ** m * B ** p)         # locally constant
    if s.is_Integer:
        # t^q = a + b x^n
        qd = p.q
        X = ((t ** qd - A) / Bc) ** (1 / n)
        g = k * X ** m * t ** (p.p) * sp.diff(X, t)
        yield 'chebyshev2', pre * sp.powdenest(sp.powsimp(g, force=True), force=True), t, B ** sp.Rational(1, qd)
    elif (s + p).is_Integer:
        qd = p.q
        X = (A / (t ** qd - Bc)) ** (1 / n)   # t^q = (a + b x^n)/x^n
        g = k * X ** m * (t ** qd * X ** n) ** p * sp.diff(X, t)
        yield 'chebyshev3', pre * sp.powdenest(sp.powsimp(g, force=True), force=True), t, (B / x ** n) ** sp.Rational(1, qd)


def squares_out(f, x):
    """radicands that are perfect squares (or powers): (f without them, the locally constant factor), or None"""
    rep = {}
    for p in srt(f.atoms(sp.Pow)):
        if not (p.exp.is_Rational and not p.exp.is_Integer and p.base.has(x)):
            continue
        q = p.exp.q
        if not ratfunc(p.base, x):
            # exponentials and powers inside: factor with them as generators; exp(a)^(1/q) = exp(a/q) for real a
            fb = sp.factor(p.base)
            r, ok = S.One, True
            for tt in sp.Mul.make_args(fb):
                b_, m_ = tt.as_base_exp()
                if not tt.has(x):
                    r *= sp.Pow(tt, sp.Rational(1, q))
                elif isinstance(tt, sp.exp):
                    r *= sp.exp(tt.args[0] / q)
                elif m_.is_Integer and m_ % q == 0:
                    r *= b_ ** (m_ // q)
                else:
                    ok = False
                    break
            if ok:
                rep[p] = r ** p.exp.p
            continue
        n, d = sp.fraction(sp.cancel(sp.together(p.base)))
        try:
            c, fs = sp.factor_list(sp.expand(n * d ** (q - 1)), x)
        except ERRS:
            continue
        if any(m % q for g, m in fs):
            continue
        r = sp.Mul(*[g ** (m // q) for g, m in fs]) / d
        rep[p] = (r ** p.exp.p) * sp.Pow(c, p.exp)
    if not rep:
        return None
    fr = f.xreplace(rep)
    sgn = sp.powsimp(sp.cancel(sp.together(f / fr)))
    return fr, sgn


def subs_mobius(f, x, w):
    """one radical base R^(1/n) with R = c L^n M^r, M = (a x + b)/(e x + g) or linear: the curve s^n = M^r has genus 0;
    t = s^al M^be (al r + be n = 1) gives s = t^r, M = t^n, everything rational in t, and t(x) is an expression on the integrand's own branch.
    (Classical: Chebyshev/Euler substitutions for one linear-fractional radicand; Fichtenholz vol. 2, sec. 278)"""
    rs = radicals(f, x)
    bases = {b for b, e in rs}
    if len(bases) != 1:
        return
    R = bases.pop()
    n = sp.ilcm(1, *[e.q for b, e in rs])
    N, D = sp.fraction(sp.cancel(sp.together(R)))
    try:
        cn, fn_ = sp.factor_list(N, x)
        cd, fd = sp.factor_list(D, x)
    except ERRS:
        return
    fs = [(g, m) for g, m in fn_] + [(g, -m) for g, m in fd]
    c = cn / cd
    L = S.One
    odd = []
    for g, m in fs:
        q, r = divmod(m, n)
        L *= g ** q
        if r:
            odd.append((g, r))
    if not odd or len(odd) > 2 or any(sp.degree(g, x) != 1 for g, r in odd):
        return
    if len(odd) == 2:
        (g1, r1), (g2, r2) = odd
        if (r1 + r2) % n:
            return
        L *= g2 ** ((r1 + r2) // n)
        M, r = g1 / g2, r1
    else:
        (g1, r1), = odd
        M, r = g1, r1
    if sp.gcd(r, n) != 1:
        return
    al = sp.mod_inverse(r, n)
    be = (1 - al * r) // n
    cr = c ** sp.Rational(1, n)
    s_expr = R ** sp.Rational(1, n) / (cr * L)
    t = sp.Dummy('t')
    # x from M = t^n
    mn, md = sp.fraction(sp.cancel(M))
    a1, b1 = sp.Poly(mn, x).nth(1), sp.Poly(mn, x).nth(0)
    e1, g1_ = (sp.Poly(md, x).nth(1), sp.Poly(md, x).nth(0)) if sp.degree(md, x) >= 1 else (S.Zero, md)
    X = sp.cancel((g1_ * t ** n - b1) / (a1 - e1 * t ** n))
    rep = {}
    for p in srt(f.atoms(sp.Pow)):
        if p.base == R and p.exp.is_Rational and not p.exp.is_Integer:
            k = p.exp * n
            rep[p] = (t ** r * cr * L) ** k
    g = f.xreplace(rep)
    g = g.subs(x, X) * sp.diff(X, t)
    if g.has(x):
        return
    back = s_expr ** al * M ** be
    yield 'mobius', sp.cancel(sp.together(g)), t, back


def subs_xpow(f, x, w):
    """radicand with a factor x^m, m not a multiple of the root's index n: x = t^(n/gcd(m, n)) (t > 0) clears it"""
    for b, e in radicals(f, x):
        N, D = sp.fraction(sp.cancel(sp.together(b)))
        m = 0
        for q, sg in ((N, 1), (D, -1)):
            p = sp.Poly(q, x)
            k = min(mon[0] for mon in p.monoms())
            m += sg * k
        n = e.q
        if m % n:
            k = n // sp.gcd(m, n)
            t = sp.Dummy('t', positive=True)
            g = sp.powdenest(f.subs(x, t ** k) * k * t ** (k - 1), force=True)
            yield 'x=t^%d' % k, g, t, x ** sp.Rational(1, k)
            return


def subs_power(f, x, w):
    """f(x) dx = h(x^k) d(x^k) for k = 2, 3, 4, 6"""
    u = sp.Dummy('u', positive=True)
    for k in (2, 3, 4, 5, 6, 7, 8):
        w.check()
        g = sp.powdenest(sp.powsimp(f / x ** (k - 1)), force=True)
        h = g.subs(x, u ** sp.Rational(1, k))
        h = sp.powdenest(h, force=True)
        if not h.has(x) and not any(p.base == u or (p.base.is_Pow and p.base.base == u) for p in h.atoms(sp.Pow) if not p.exp.is_Integer):
            back = sp.powdenest(h.subs(u, x ** k), force=True)
            if nz(sp.together(back - g)) == 0 or sp.simplify(back - g) == 0:
                yield 'u=x^%d' % k, h / k, u, x ** k
                return


def subs_kernel(f, x, w):
    """x only inside one transcendental kernel: u = exp(a x), x = exp(u) (logarithms of x), u = tan(x), u = tan(x/2)"""
    u = sp.Dummy('u', positive=True)
    ex = [t for t in srt(f.atoms(sp.exp)) if t.has(x)]
    lg = [t for t in srt(f.atoms(sp.log)) if t.has(x)]
    tr = [t for t in srt(f.atoms(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)) if t.has(x)]
    hy = [t for t in srt(f.atoms(sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)) if t.has(x)]
    if hy and not tr:
        f = f.rewrite(sp.exp)
        ex = [t for t in srt(f.atoms(sp.exp)) if t.has(x)]
        hy = []
    if ex and not lg and not tr:
        ls = [special.lin(t.args[0], x) for t in ex]
        if None in ls:
            return
        a0 = ls[0][0]
        rs = [nz(l[0] / a0) for l in ls]
        if not all(r.is_Rational for r in rs):
            return
        q = sp.ilcm(1, *[r.q for r in rs])
        a = a0 / q
        g = f.xreplace({t: u ** int(r * q) * sp.exp(l[1]) for t, l, r in zip(ex, ls, rs)})
        if g.has(x):
            g = g.subs(x, sp.log(u) / a)
        g = g / (a * u)
        if not g.has(x):
            yield 'u=exp', g, u, sp.exp(a * x)
    if lg and not ex and not tr:
        if all(t.args[0] == x for t in lg):
            g = sp.powdenest(f.xreplace({t: u for t in lg}).subs(x, sp.exp(u)) * sp.exp(u), force=True)
            v = sp.Dummy('v')
            g = g.xreplace({u: v})
            if not g.has(x):
                yield 'x=exp', g, v, sp.log(x)
    if tr and not ex and not lg:
        args = {t.args[0] for t in tr}
        if len(args) != 1:
            return
        A = args.pop()
        l = special.lin(A, x)
        if l is None:
            return
        a = l[0]
        v = sp.Dummy('v')
        # u = tan(A): sin^2, cos^2 and tan rational in u
        g = f.rewrite(sp.tan).xreplace({sp.tan(A / 2): v}) if False else None
        h = f.rewrite(sp.sin).rewrite(sp.cos) if False else f
        sub = {sp.tan(A): v, sp.cot(A): 1 / v, sp.sin(A) ** 2: v ** 2 / (1 + v ** 2), sp.cos(A) ** 2: 1 / (1 + v ** 2),
               sp.sec(A) ** 2: 1 + v ** 2, sp.csc(A) ** 2: (1 + v ** 2) / v ** 2}
        g = f.subs(sub)
        if not g.has(x):
            yield 'u=tan', g / (a * (1 + v ** 2)), v, sp.tan(A)
        t2 = sp.Dummy('t')
        sub2 = {sp.sin(A): 2 * t2 / (1 + t2 ** 2), sp.cos(A): (1 - t2 ** 2) / (1 + t2 ** 2), sp.tan(A): 2 * t2 / (1 - t2 ** 2),
                sp.cot(A): (1 - t2 ** 2) / (2 * t2), sp.sec(A): (1 + t2 ** 2) / (1 - t2 ** 2), sp.csc(A): (1 + t2 ** 2) / (2 * t2)}
        g = f.xreplace(sub2)
        if not g.has(x):
            yield 'u=tan(x/2)', g * 2 / (a * (1 + t2 ** 2)), t2, sp.tan(A / 2)


# ---------------------------------------------------------------- elliptic
def ell_roots(P, x):
    """roots of a cubic or quartic as closed forms, only when every factor has degree at most 2"""
    lc, fs = sp.factor_list(P)
    out = []
    for g, k in fs:
        if g.degree() > 2:
            return None
        out += [rr for rr, mm in sp.roots(g).items() for _ in range(mm * k)]
    return lc, out


def legendre_s(j, s, m):
    """integral of s^(2j) / sqrt((1-s^2)(1-m s^2)) ds from 0, DLMF 19.2.4, 19.2.5 and the recurrence from d/ds (s^(2j-3) W)"""
    W = sp.sqrt((1 - s ** 2) * (1 - m * s ** 2))
    phi = sp.asin(s)
    K = [sp.elliptic_f(phi, m), (sp.elliptic_f(phi, m) - sp.elliptic_e(phi, m)) / m]
    for k in range(2, j + 1):
        # d/ds(s^(2k-3) W) = ((2k-3) s^(2k-4) - (2k-2)(1+m) s^(2k-2) + (2k-1) m s^(2k)) / W
        K.append((s ** (2 * k - 3) * W - (2 * k - 3) * K[k - 2] + (2 * k - 2) * (1 + m) * K[k - 1]) / ((2 * k - 1) * m))
    return K[j]


def elliptic(f, x, w):
    """R(x)/sqrt(P), P of degree 3 or 4 with known roots, R a polynomial: Legendre forms. Yields candidates"""
    rs = radicals(f, x)
    bs = {b for b, e in rs}
    if len(bs) != 1 or any(e.q != 2 for b, e in rs):
        return
    P0 = bs.pop()
    try:
        P = sp.Poly(sp.expand(P0), x)
    except ERRS:
        return
    if P.degree() not in (3, 4):
        return
    z = sp.Dummy('z')
    g = sp.cancel(sp.together(f.xreplace({p: z ** (int(p.exp * 2) % 2) * P0 ** ((int(p.exp * 2) - int(p.exp * 2) % 2) // 2) for p in srt(f.atoms(sp.Pow)) if p.base == P0})))
    n, d = sp.fraction(g)
    try:
        nz_, dz = sp.Poly(n, z), sp.Poly(d, z)
    except ERRS:
        return
    if dz.degree() > 0 or nz_.degree() > 1 and False:
        return
    # f = (A(x) + B(x) z) / D(x): rational part A/D and B/D * sqrt(P) = B P/(D sqrt P)
    A = sp.cancel(nz_.nth(0) / d) if nz_.degree() >= 0 else S.Zero
    odd = sum(nz_.nth(k) * P0 ** ((k - 1) // 2) for k in range(1, nz_.degree() + 1, 2))
    even = sum(nz_.nth(k) * P0 ** (k // 2) for k in range(0, nz_.degree() + 1, 2))
    R = sp.cancel(odd * P0 / d)              # f = even/d + R / sqrt(P)
    Fr = rational(sp.cancel(even / d), x, w) if even != 0 else S.Zero
    if Fr is None or not ratfunc(R, x) or not sp.cancel(R).is_polynomial(x):
        return
    er = ell_roots(P, x)
    if er is None:
        return
    lc, rts = er
    if len(rts) == 3 and sum(1 for r in rts if r.is_real is False or sp.im(r) != 0) == 2 and not Fr and nz(R).is_number is not False and not R.has(x):
        # one real root e and a complex pair b +- i a: Byrd-Friedman 239.00, DLMF 19.7 with cos(phi) = (A - (x-e))/(A + (x-e))
        e = [r for r in rts if sp.im(r) == 0][0]
        b = sp.re([r for r in rts if sp.im(r) != 0][0])
        A2 = sp.Mul(*[(e - r) for r in rts if sp.im(r) != 0])
        A = sp.sqrt(sp.expand(A2))
        m = sp.radsimp((A + b - e) / (2 * A))
        phi = sp.acos((A - (x - e)) / (A + (x - e)))
        G = R * sp.elliptic_f(phi, m) / sp.sqrt(lc * A)
        for sg in (1, -1, I, -I):
            yield 'legendre-pair', sg * G
    if P.degree() == 4 and all(P.nth(k) == 0 for k in (1, 3)) and sp.Poly(R, x).as_expr().is_polynomial(x) and all(k % 2 == 0 for (k,) in sp.Poly(R, x).monoms()):
        # biquadratic: P = c (1 - al x^2)(1 - be x^2); s = sqrt(al) x, DLMF 19.2.4-5
        a4, a2, a0 = P.nth(4), P.nth(2), P.nth(0)
        s = sp.Dummy('s')
        if a0 != 0:
            u2 = sp.Dummy('u2')
            rr = sp.roots(sp.Poly(a0 * u2 ** 2 + a2 * u2 + a4, u2))   # al, be: roots of a0 t^2 + a2 t + a4 = 0  (1 - al x^2)(1 - be x^2)
            if sum(rr.values()) == 2:
                al_be = [k for k, v in rr.items() for _ in range(v)]
                for al, be in (al_be, al_be[::-1]):
                    if al == 0:
                        continue
                    m = nz(be / al)
                    sa = sp.sqrt(al)
                    Rs = sp.expand(R.subs(x, s / sa))
                    G = S.Zero
                    for (j,), c in sp.Poly(Rs, s).terms():
                        G += c * legendre_s(j // 2, s, m)
                    G = (G / (sa * sp.sqrt(a0))).subs(s, sa * x)
                    for sg in (1, -1, I, -I):
                        yield 'legendre-even', Fr + sg * G
    if len(rts) == 4:
        moves = [(e4, [r for r in rts if r is not e4]) for e4 in rts[:4]]
    else:
        moves = [(None, rts)]
    s = sp.Dummy('s')
    for e4, r3 in moves:
        w.check()
        if e4 is not None:
            # x = e4 + 1/y: P(x) = lc prod(x - ei) = lc y^-4 (1 - (e1-e4) y)...: cubic in y
            y = sp.Dummy('y')
            Ry = sp.cancel(R.subs(x, e4 + 1 / y))
            cub = [1 / (ei - e4) for ei in r3]
            c3 = lc * sp.Mul(*[(e4 - ei) for ei in r3])   # P = c3 * prod(y - 1/(ei-e4)) / y^4 ... sign checked numerically
            # dx/sqrt(P) = -dy / y^2 / sqrt(P) = -dy/sqrt(c3 prod(y - ci)) (for y>0)
            G = sp.cancel(-Ry)
            for perm in itertools.permutations(cub):
                yield from legendre_cubic(G, y, c3, perm, s, w, Fr, e4 + 1 / y, 1 / (x - e4), x)
        else:
            for perm in itertools.permutations(r3):
                yield from legendre_cubic(R, x, lc, perm, s, w, Fr, None, None, x)


def legendre_cubic(R, y, lc, perm, s, w, Fr, Xy, ybk, x):
    """integral of R(y)/sqrt(lc (y-e1)(y-e2)(y-e3)), R polynomial in y (or Laurent), y = e3 + (e1-e3) s^2"""
    e1, e2, e3 = perm
    d13 = e1 - e3
    if nz(d13) == 0:
        return
    m = nz((e2 - e3) / d13)
    if m == 0 or nz(m - 1) == 0:
        return
    Ys = e3 + d13 * s ** 2
    Rs = sp.expand(sp.cancel(R.subs(y, Ys)))
    if not Rs.is_polynomial(s):
        return
    # dy / sqrt(lc (y-e1)(y-e2)(y-e3)) = 2 d13 s ds / sqrt(lc d13^3 s^2 (s^2-1)(s^2 - m))  = 2/sqrt(-lc d13) ds/W up to sign
    k = 2 / sp.sqrt(lc * d13)
    F = S.Zero
    for (j,), c in sp.Poly(Rs, s).terms():
        if j % 2:
            return
        F += c * legendre_s(j // 2, s, m)
    sback = sp.sqrt((y - e3) / d13)
    G = (k * F).subs(s, sback)
    if Xy is not None:
        G = G.subs(y, ybk)
    for sg in (1, -1, I, -I):
        yield 'legendre', Fr + sg * G


# ---------------------------------------------------------------- one square root of a polynomial: Hermite reduction and the logarithmic part
# Sources: Trager, Integration of Algebraic Functions (thesis, MIT 1984), ch. 4-5 (Hermite reduction on the curve, residues and torsion
# divisors); Kauers 2008 (log part found by looking for principal divisors place by place); Bronstein, Symbolic Integration Tutorial (1998), sec. 3.
def poly(e, x):
    return sp.Poly(e, x)


def norm_root(f, x):
    """all square roots in f written as (locally constant) * r(x) * sqrt(P), one squarefree polynomial P: (g(x, y), P) with y^2 = P, or None"""
    roots = [p for p in srt(f.atoms(sp.Pow)) if p.exp.is_Rational and not p.exp.is_Integer and p.base.has(x)]
    if not roots or any(p.exp.q != 2 for p in roots):
        return None
    y = sp.Dummy('y')
    P = None
    rep = {}
    yb = None
    for p in roots:
        n, d = sp.fraction(sp.cancel(sp.together(p.base)))
        try:
            c, fs = sp.factor_list(sp.expand(n * d), x)
        except ERRS:
            return None
        odd = sp.Mul(*[g ** (m % 2) for g, m in fs])
        sq = sp.Mul(*[g ** (m // 2) for g, m in fs])
        if not odd.has(x):
            return None
        Q = sp.expand(c * odd)
        if P is None:
            P = Q
        else:
            r = sp.cancel(Q / P)
            if r.has(x):
                return None
            # sqrt(Q) = sqrt(r) sqrt(P): r is a constant
            sq = sq * sp.sqrt(r)
        k = int(p.exp * 2)
        rep[p] = (sq * y / d) ** k
        if yb is None:
            yb = sp.sqrt(p.base) * d / sq          # y itself, on the branch of the integrand
    norm_root.back = yb
    g = f.xreplace(rep)
    if g.has(*roots) or any(a.has(x) for a in g.atoms(sp.Pow) if a.exp.is_Rational and not a.exp.is_Integer and a.base.has(x)):
        return None
    return g, P, y


def split_y(g, x, y, P):
    """g in K(x, y), y^2 = P -> (A, B) with g = A + B y"""
    n, d = sp.fraction(sp.cancel(sp.together(g)))
    def red(e):
        e = sp.Poly(sp.expand(e), y)
        a = b = S.Zero
        for (k,), c in e.terms():
            if k % 2:
                b += c * P ** (k // 2)
            else:
                a += c * P ** (k // 2)
        return sp.expand(a), sp.expand(b)
    n0, n1 = red(n)
    d0, d1 = red(d)
    den = sp.expand(d0 * d0 - d1 * d1 * P)
    if den == 0:
        return None
    A = sp.cancel((n0 * d0 - n1 * d1 * P) / den)
    B = sp.cancel((n1 * d0 - n0 * d1) / den)
    return A, B


def solve_lin(eqs, unk):
    if not unk:
        return {}
    sol = sp.linsolve(eqs, unk)
    if not sol:
        return None
    s = list(sol)[0]
    free = set().union(*[e.free_symbols for e in s]) & set(unk)
    return {u: sp.cancel(v.subs({z: 0 for z in free})) for u, v in zip(unk, s)}


def hermite_sqrt(G, x, P, w):
    """G/y with y^2 = P: (H, E, M, S, Q) with G/y = (H y/E)' + M/(S y) + Q/y, S squarefree prime to P, deg Q <= deg P - 2"""
    Gn, Gd = sp.fraction(sp.cancel(sp.together(G)))
    Gn, Gd = poly(Gn, x), poly(Gd, x)
    Pp = poly(P, x)
    E = poly(1, x)
    S = poly(1, x)
    for g, m in sp.factor_list(Gd)[1]:
        if g.degree() == 0:
            continue
        if sp.rem(Pp, g).is_zero:
            E = E * g ** m
        else:
            E = E * g ** (m - 1)
            S = S * g
    dP = Pp.degree()
    h = max(0, Gn.degree() - Gd.degree() - dP + 1) + E.degree() + 1
    hs = sp.symbols('h0:%d' % (h + 1))
    ms = sp.symbols('m0:%d' % max(S.degree(), 1)) if S.degree() > 0 else ()
    qs = sp.symbols('q0:%d' % max(dP - 1, 0)) if dP >= 2 else ()
    H = sp.Add(*[c * x ** i for i, c in enumerate(hs)])
    M = sp.Add(*[c * x ** i for i, c in enumerate(ms)])
    Q = sp.Add(*[c * x ** i for i, c in enumerate(qs)])
    Ee, Se = E.as_expr(), S.as_expr()
    rhs = (2 * P * (sp.diff(H, x) * Ee - H * sp.diff(Ee, x)) + H * Ee * sp.diff(P, x)) / (2 * Ee ** 2) + M / Se + Q
    L = sp.lcm(sp.lcm(Gd.as_expr(), 2 * Ee ** 2), Se)
    eq = sp.expand(sp.cancel(G * L) - sp.cancel(rhs * L))
    w.check()
    eqs = sp.Poly(eq, x).coeffs()
    sol = solve_lin(eqs, list(hs) + list(ms) + list(qs))
    if sol is None:
        return None
    return sp.expand(H.subs(sol)), Ee, sp.expand(M.subs(sol)), Se, sp.expand(Q.subs(sol))


def sqrt_mod(P, D, k, Y0, x):
    """Y with Y^2 = P mod D^k, Y = Y0 mod D (Newton)"""
    Dk = poly(D, x) ** k
    Y = poly(Y0, x)
    Pp = poly(P, x)
    for _ in range(max(1, int(k).bit_length() + 1)):
        s, t, g = sp.gcdex(2 * Y, Dk)
        if g.degree() > 0:
            return None
        Y = (Y - (Y * Y - Pp) * s * (1 / g.LC())).rem(Dk)
    return Y


def principal(P, D, Y0, x, w, kmax=10):
    """p + q y (y^2 = P) with zeros of order k at the places (a, Y0(a)), D(a) = 0, and no other finite zeros: (p, q, k) or None"""
    dP = sp.degree(P, x)
    d = sp.degree(D, x)
    for k in range(1, kmax + 1):
        w.check()
        dq = (k * d - dP) // 2
        dp = (k * d) // 2
        if dq < 0:
            continue
        Yk = sqrt_mod(P, D, k, Y0, x)
        if Yk is None:
            return None
        Dk = poly(D, x) ** k
        cs = sp.symbols('c0:%d' % (dq + 1))
        q = sum(c * x ** i for i, c in enumerate(cs))
        pr = (poly(-q, x) * Yk).rem(Dk) if False else sp.rem(sp.expand(-q * Yk.as_expr()), Dk.as_expr(), x)
        pp = sp.Poly(pr, x)
        eqs = [pp.coeff_monomial(x ** j) for j in range(dp + 1, k * d)]
        if eqs and all(e == 0 for e in eqs):
            eqs = []
        A = sp.Matrix([[sp.diff(e, c) for c in cs] for e in eqs]) if eqs else sp.zeros(0, len(cs))
        ns = A.nullspace() if eqs else [sp.Matrix([1] + [0] * dq)]
        for v in ns:
            sub = {c: vi for c, vi in zip(cs, v)}
            qq = sp.expand(q.subs(sub))
            if qq == 0:
                continue
            p = sp.expand(pr.subs(sub))
            nrm = sp.expand(p * p - qq * qq * P)
            if nrm != 0 and sp.cancel(nrm / sp.expand(D ** k)).is_polynomial(x) and not sp.cancel(nrm / sp.expand(D ** k)).has(x):
                return p, qq, k
    return None


def unit_at_infinity(P, x, w, dqmax=10):
    """p + q y with p^2 - q^2 P a nonzero constant (deg P even), smallest degree: (p, q) or None.
    Zero at one place at infinity of the highest order the degrees allow (Abel 1826; Trager 1984, sec. 5.3 torsion test at infinity)"""
    dP = sp.degree(P, x)
    if dP % 2:
        return None
    n = dP // 2
    z = sp.Dummy('z')
    Pt = sp.expand(z ** dP * P.subs(x, 1 / z))
    N = 2 * dqmax + n + 2
    ser = sp.series(sp.sqrt(Pt), z, 0, N).removeO()
    s = [ser.coeff(z, j) for j in range(N)]
    for dq in range(0, dqmax + 1):
        w.check()
        cs = sp.symbols('c0:%d' % (dq + 1))
        def coef(m):                        # coefficient of x^m in q Y, m = i + n - j
            return sp.expand(sum(cs[i] * s[i + n - m] for i in range(dq + 1) if 0 <= i + n - m < N))
        eqs = [coef(-m) for m in range(1, dq + n)]
        A = sp.Matrix([[sp.diff(e, c) for c in cs] for e in eqs]) if eqs else None
        ns = A.nullspace() if A is not None else [sp.Matrix([1] + [0] * dq)]
        for v in ns:
            sub = dict(zip(cs, v))
            q = sp.expand(sum(c * x ** i for i, c in enumerate(cs)).subs(sub))
            if q == 0:
                continue
            p = -sp.expand(sum(coef(m).subs(sub) * x ** m for m in range(0, dq + n + 1)))
            nrm = sp.expand(p * p - q * q * P)
            if nrm != 0 and not nrm.has(x):
                return p, q
    return None


def log_part_sqrt(M, S, P, x, y, w):
    """integral of M/(S y): sum of c/k log((p + q y)/(p - q y)) over the residues c, or None"""
    if M == 0:
        return S.Zero if False else sp.Integer(0)
    Z = sp.Dummy('Z')
    Sp = poly(S, x)
    dS = Sp.diff(x).as_expr()
    R = sp.resultant(sp.expand(S), sp.expand(M * M - Z * Z * dS * dS * P), x)
    R = sp.Poly(R, Z)
    if R.is_zero:
        return None
    out = sp.Integer(0)
    used = []
    lc, fs = sp.factor_list(R.as_expr(), Z)
    for g, m in fs:
        w.check()
        gp = sp.Poly(g, Z)
        if gp.degree() == 1:
            c = sp.cancel(-gp.nth(0) / gp.nth(1))
            c2 = c * c
        elif gp.degree() == 2 and gp.nth(1) == 0:
            c2 = sp.cancel(-gp.nth(0) / gp.nth(2))     # residues +-c, c^2 in K: work on the curve (c y)^2 = c^2 P
            c = sp.sqrt(c2)
        else:
            return None
        if c == 0 or any(nz(c + u) == 0 or nz(c - u) == 0 for u in used):
            continue
        used.append(c)
        D = sp.gcd(sp.expand(S), sp.expand(M * M - c2 * dS * dS * P))
        if sp.degree(D, x) < 1:
            return None
        s_, t_, g_ = sp.gcdex(poly(dS, x), poly(D, x))
        if g_.degree() > 0:
            return None
        Y0 = (poly(M, x) * s_ * (1 / g_.LC())).rem(poly(D, x)).as_expr()   # = c y at the places with residue c
        r = principal(sp.expand(c2 * P), sp.expand(D / sp.Poly(D, x).LC()), Y0, x, w)
        if r is None:
            return None
        p, q, k = r
        out += c / k * sp.log((p + q * c * y) / (p - q * c * y))
    return out


def sqrt_curve(f, x, w):
    """candidates for the integral of f in K(x, sqrt(P))"""
    r = norm_root(f, x)
    if r is None:
        return
    g, P, y = r
    ybk = norm_root.back
    sp_ = split_y(g, x, y, P)
    if sp_ is None:
        return
    A, B = sp_
    FA = rational(A, x, w) if A != 0 else sp.Integer(0)
    if FA is None:
        return
    G = sp.cancel(B * P)
    he = hermite_sqrt(G, x, P, w)
    if he is None:
        return
    H, E, M, Sd, Q = he
    F = FA + H * y / E
    L = log_part_sqrt(M, Sd, P, x, y, w) if M != 0 else sp.Integer(0)
    if L is None:
        return
    F = F + L
    Yb = sp.sqrt(P)
    if Q != 0 and L != 0 and sp.degree(P, x) % 2 == 0:
        # the logarithms may carry residues at the two places at infinity: what is left over
        dL = sp.diff(L, x).subs(sp.Derivative(y, x), 0)
        dL = sp.diff(L.subs(y, Yb), x)
        r2 = split_y(sp.cancel(sp.together(dL.subs(Yb, y))), x, y, P) if True else None
        if r2 is not None and nz(r2[0]) == 0:
            Q2 = sp.cancel(Q - (r2[1] * P - M / Sd))
            if not Q2.has(x) or Q2.is_polynomial(x):
                Q = sp.expand(Q2)
    if Q != 0 and sp.degree(P, x) % 2 == 0 and sp.degree(P, x) >= 4:
        u = unit_at_infinity(P, x, w)
        if u is not None:
            p, q = u
            Nu = sp.cancel((2 * (p * sp.diff(q, x) - sp.diff(p, x) * q) * P + p * q * sp.diff(P, x)) / sp.expand(p * p - q * q * P))
            n = sp.degree(P, x) // 2
            a, b = sp.Poly(Q, x).coeff_monomial(x ** (n - 1)), sp.Poly(Nu, x).coeff_monomial(x ** (n - 1))
            if b != 0 and a != 0:
                lam = sp.cancel(a / b)
                F = F + lam * sp.log((p + q * y) / (p - q * y))
                Q = sp.expand(Q - lam * Nu)
    if Q == 0:
        yield 'trager', F.subs(y, ybk)
        return
    if sp.degree(P, x) <= 2:
        r = antiderivative(Q / Yb, x, w, {}, 1)
        if r:
            yield 'trager+' + r[0].by, F.subs(y, ybk) + r[0].expr.replace(lambda p: p.is_Pow and p.base == P and p.exp.is_Rational and p.exp.q == 2, lambda p: ybk ** int(2 * p.exp))
        return
    if sp.degree(P, x) in (3, 4):
        w2 = Watch(w, 8)
        for name, G2 in elliptic(Q / Yb, x, w2):
            yield 'trager+' + name, F.subs(y, ybk) + G2.replace(lambda p: p.is_Pow and p.base == P and p.exp.is_Rational and p.exp.q == 2, lambda p: ybk ** int(2 * p.exp))
            if w2.left() < 0:
                break


def piecewise_join(f, x, cands, w):
    """each real interval between the real branch points gets the first candidate that holds there (SPEC section 4: an antiderivative may jump)"""
    import mpmath as mp
    if f.free_symbols - {x}:
        return None
    rs = [b for b, e in radicals(f, x)]
    pts = set()
    for b in rs:
        n, d = sp.fraction(sp.cancel(sp.together(b)))
        for q in (n, d):
            try:
                pts |= {r for r in sp.Poly(q, x).real_roots()}
            except ERRS:
                return None
    pts = sorted(pts, key=lambda r: float(r))
    edges = [None] + pts + [None]
    pieces = []
    old = mp.mp.dps
    mp.mp.dps = 30
    try:
        for a, b in zip(edges, edges[1:]):
            w.check()
            lo = float(a) if a is not None else (float(b) - 6 if b is not None else -6)
            hi = float(b) if b is not None else lo + 12
            xs = [lo + (hi - lo) * t for t in (0.21, 0.5, 0.77)]
            real = []
            for z in xs:
                try:
                    u = special.value(f, {x: mp.mpf(z)})
                    real.append(abs(mp.im(u)) < 1e-20 * (abs(u) + 1))
                except Exception:
                    real.append(False)
            if not all(real):
                continue
            pick = None
            for G in cands:
                dG = sp.diff(G, x)
                try:
                    if all(abs(special.value(dG, {x: mp.mpf(z)}) - special.value(f, {x: mp.mpf(z)})) < 1e-20 for z in xs):
                        pick = G
                        break
                except Exception:
                    continue
            if pick is None:
                return None
            pieces.append((pick, b))
    finally:
        mp.mp.dps = old
    if not pieces:
        return None
    if len(pieces) == 1:
        return pieces[0][0]
    args = [(G, x < b) for G, b in pieces[:-1]] + [(pieces[-1][0], True)]
    return sp.Piecewise(*args)


# ---------------------------------------------------------------- one n-th root y^n = P, P squarefree: Hermite per component, residues, torsion
# Sources: Trager 1984 (simple radical extensions, ch. 4-5); Bronstein, Symbolic Integration Tutorial (1998) sec. 3; Kauers 2008 (log part
# by looking for principal divisors at the places of each residue).
def nth_root_form(f, x):
    """(g(x, y), P, y, n, y_back): all radicals of f share one base R = c L^n P with P squarefree; y_back = R^(1/n)/L on the integrand's branch"""
    rs = radicals(f, x)
    bases = {b for b, e in rs}
    if len(bases) != 1:
        return None
    R = bases.pop()
    n = sp.ilcm(1, *[e.q for b, e in rs])
    if n < 3:
        return None
    N, D = sp.fraction(sp.cancel(sp.together(R)))
    try:
        cn, fn_ = sp.factor_list(N, x)
        cd, fd = sp.factor_list(D, x)
    except ERRS:
        return None
    L = S.One
    P = cn / cd
    for g, m in [(g, m) for g, m in fn_] + [(g, -m) for g, m in fd]:
        q, r = divmod(m, n)
        L *= g ** q
        if r > 1:
            return None
        if r == 1:
            P *= g
    P = sp.expand(P)
    if not P.has(x):
        return None
    y = sp.Dummy('y')
    rep = {p: (y * L) ** int(p.exp * n) for p in srt(f.atoms(sp.Pow)) if p.base == R and p.exp.is_Rational and not p.exp.is_Integer}
    g = f.xreplace(rep)
    if any(a.has(x) for a in g.atoms(sp.Pow) if a.exp.is_Rational and not a.exp.is_Integer):
        return None
    return g, P, y, n, R ** sp.Rational(1, n) / L


def components(g, x, y, n, P):
    """g = sum a_i(x) y^i, i < n"""
    num, den = sp.fraction(sp.cancel(sp.together(g)))
    md = sp.Poly(y ** n - P, y)
    def red(e):
        p = sp.Poly(sp.expand(e), y)
        return p.rem(md) if p.degree() >= n else p
    nu, de = red(num), red(den)
    if de.degree() > 0:
        try:
            inv = sp.invert(de.as_expr(), md.as_expr(), y)
        except (sp.NotInvertible, sp.PolynomialError, sp.ComputationFailed):
            return None
        nu = red(sp.expand(nu.as_expr() * inv))
        dc = S.One
    else:
        dc = de.as_expr()
    out = [S.Zero] * n
    for (i,), c in nu.terms():
        out[i] += sp.cancel(c / dc)
    return out


def hermite_root(G, x, P, e, w):
    """integral of G P^e, -1 < e < 0: (H, E, M, S, Q) with G P^e = (H P^(e+1)/E)' + (M/S + Q) P^e, S squarefree prime to P, deg Q <= deg P - 2"""
    Gn, Gd = sp.fraction(sp.cancel(sp.together(G)))
    Gn, Gd = poly(Gn, x), poly(Gd, x)
    Pp = poly(P, x)
    E, Sx = poly(1, x), poly(1, x)
    for g, m in sp.factor_list(Gd)[1]:
        if g.degree() == 0:
            continue
        if sp.rem(Pp, g).is_zero:
            E = E * g ** m
        else:
            E = E * g ** (m - 1)
            Sx = Sx * g
    dP = Pp.degree()
    h = max(0, Gn.degree() - Gd.degree() - dP + 1) + E.degree() + 1
    hs = sp.symbols('h0:%d' % (h + 1))
    ms = sp.symbols('m0:%d' % Sx.degree()) if Sx.degree() > 0 else ()
    qs = sp.symbols('q0:%d' % (dP - 1)) if dP >= 2 else ()
    H = sp.Add(*[c * x ** i for i, c in enumerate(hs)])
    M = sp.Add(*[c * x ** i for i, c in enumerate(ms)])
    Q = sp.Add(*[c * x ** i for i, c in enumerate(qs)])
    Ee, Se = E.as_expr(), Sx.as_expr()
    rhs = ((sp.diff(H, x) * Ee - H * sp.diff(Ee, x)) * P + (e + 1) * H * Ee * sp.diff(P, x)) / Ee ** 2 + M / Se + Q
    Lc = sp.lcm(sp.lcm(Gd.as_expr(), Ee ** 2), Se)
    eq = sp.expand(sp.cancel(G * Lc) - sp.cancel(rhs * Lc))
    w.check()
    sol = solve_lin(sp.Poly(eq, x).coeffs(), list(hs) + list(ms) + list(qs))
    if sol is None:
        return None
    return sp.expand(H.subs(sol)), Ee, sp.expand(M.subs(sol)), Se, sp.expand(Q.subs(sol))


def nth_mod(P, D, k, Y0, n, x):
    """Y with Y^n = P mod D^k, Y = Y0 mod D (Newton)"""
    Dk = poly(D, x) ** k
    Y, Pp = poly(Y0, x), poly(P, x)
    for _ in range(max(1, int(k).bit_length() + 1)):
        s, t, g = sp.gcdex((n * Y ** (n - 1)).rem(Dk), Dk)
        if g.degree() > 0:
            return None
        Y = (Y - (Y ** n - Pp).rem(Dk) * s * (1 / g.LC())).rem(Dk)
    return Y


def principal_n(P, D, Y0, n, x, w, kmax=8):
    """u = sum p_m y^m (y^n = P) vanishing to order k at the places (a, Y0(a)), D(a) = 0, norm = lam D^k: (list p, k) or None"""
    dP = sp.degree(P, x)
    d = sp.degree(D, x)
    for k in range(1, kmax + 1):
        w.check()
        Yk = nth_mod(P, D, k, Y0, n, x)
        if Yk is None:
            return None
        Dk = sp.expand(D ** k)
        degs = [(k * d - m * dP) // n for m in range(n)]
        if all(dm < 0 for dm in degs[1:]):
            continue
        cs, ps = [], [None]
        for m in range(1, n):
            cm = sp.symbols('c%d_0:%d' % (m, max(degs[m] + 1, 0))) if degs[m] >= 0 else ()
            cs += list(cm)
            ps.append(sp.Add(*[c * x ** i for i, c in enumerate(cm)]))
        if not cs:
            continue
        Ypow = [S.One] + [sp.rem(sp.expand(Yk.as_expr() ** m), Dk, x) for m in range(1, n)]
        p0 = sp.rem(sp.expand(-sum(ps[m] * Ypow[m] for m in range(1, n))), Dk, x)
        pp = sp.Poly(p0, x)
        eqs = [pp.coeff_monomial(x ** j) for j in range(max(degs[0], -1) + 1, k * d)]
        eqs = [e for e in eqs if e != 0]
        A = sp.Matrix([[sp.diff(e, c) for c in cs] for e in eqs]) if eqs else None
        ns = A.nullspace() if A is not None else [sp.Matrix([1] + [0] * (len(cs) - 1))]
        z = sp.Dummy('z')
        for v in ns[:3]:
            sub = dict(zip(cs, v))
            u = [sp.expand(p0.subs(sub))] + [sp.expand(ps[m].subs(sub)) for m in range(1, n)]
            if all(c == 0 for c in u[1:]):
                continue
            nrm = sp.resultant(sp.Add(*[u[m] * z ** m for m in range(n)]), z ** n - P, z)
            q = sp.cancel(nrm / Dk)
            if nrm != 0 and not q.has(x):
                return u, k
    return None


def log_part_nth(M, S_, P, n, j, x, y, w):
    """integral of M/(S y^j), y^n = P, gcd(j, n) = 1: sum over residues c in K of sum_s c zeta^(-s j)/k log(u(zeta^(-s) y)), or None"""
    if sp.gcd(j, n) != 1:
        return None
    Z = sp.Dummy('Z')
    dS = sp.diff(S_, x)
    R = sp.resultant(sp.expand(S_), sp.expand(M ** n - Z ** n * dS ** n * P ** j), x)
    R = sp.Poly(R, Z)
    if R.is_zero:
        return None
    jinv = sp.mod_inverse(j, n)
    tt = (1 - j * jinv) // n                 # j jinv + n tt = 1
    zeta = sp.exp(2 * sp.pi * I / n)
    out = S.Zero
    covered = S.One
    for g, mult in sp.factor_list(R.as_expr(), Z)[1]:
        w.check()
        gp = sp.Poly(g, Z)
        m_ = gp.degree()
        if m_ == 1:
            c = sp.cancel(-gp.nth(0) / gp.nth(1))
            cn = c ** n
        elif n % m_ == 0 and all(gp.nth(i) == 0 for i in range(1, m_)):
            rho = sp.cancel(-gp.nth(0) / gp.nth(m_))      # residues rho^(1/m) times roots of unity
            c = sp.root(rho, m_)
            cn = rho ** (n // m_)
        else:
            continue
        if c == 0:
            continue
        D = sp.gcd(sp.expand(S_), sp.expand(M ** n - cn * dS ** n * P ** j))
        if sp.degree(D, x) < 1 or sp.degree(sp.gcd(covered, D), x) > 0:
            continue
        covered = sp.expand(covered * D)
        Dp = poly(D, x)
        s1, _, g1 = sp.gcdex(poly(dS, x), Dp)
        if g1.degree() > 0:
            return None
        yj = (poly(M, x) * s1 * (1 / g1.LC())).rem(Dp)            # c y^j at the places with residue c
        # y' = lam y with lam = c^jinv: y'^n = cn^jinv P and y' = (c y^j)^jinv P^tt there, both free of c
        Ph = sp.expand(cn ** jinv * P)
        if tt >= 0:
            Y0 = (yj ** jinv * poly(Ph, x) ** tt).rem(Dp)
        else:
            sp_, _, gp_ = sp.gcdex(poly(Ph, x), Dp)
            Y0 = (yj ** jinv * (sp_ * (1 / gp_.LC())) ** (-tt)).rem(Dp)
        if not ((Y0 ** n - poly(Ph, x)).rem(Dp)).is_zero:
            return None
        r = principal_n(Ph, sp.expand(D / Dp.LC()), Y0.as_expr(), n, x, w)
        if r is None:
            return None
        u, k = r
        lam = c ** jinv
        for s in range(n):
            us = sp.Add(*[u[m] * (lam * zeta ** (-s) * y) ** m for m in range(n)])
            out += c * zeta ** (-s * j) / k * sp.log(us)
    if sp.degree(covered, x) != sp.degree(S_, x):
        return None
    return out


def nth_curve(f, x, w):
    r = nth_root_form(f, x)
    if r is None:
        return
    g, P, y, n, yb = r
    comps = components(g, x, y, n, P)
    if comps is None:
        return
    F = rational(comps[0], x, w) if comps[0] != 0 else S.Zero
    if F is None:
        return
    for i in range(1, n):
        a = comps[i]
        if a == 0:
            continue
        w.check()
        e = sp.Rational(i, n) - 1
        he = hermite_root(sp.cancel(a * P), x, P, e, w)
        if he is None:
            return
        H, E, M, S_, Q = he
        F += H * y ** i / E
        if M != 0:
            L = log_part_nth(M, S_, P, n, n - i, x, y, w)
            if L is None:
                return
            F += L
    yield 'trager-n', F.subs(y, yb)


# ---------------------------------------------------------------- driver
def tidy_back(e):
    return e


_depth = [0]


def antiderivative(f, x, clock=None, assume=None, want=1):
    if _depth[0] == 0:
        try:
            return _antiderivative_guarded(f, x, clock, assume, want)
        except Exception:                  # the caller's clock may raise its own exception
            return []
    return _antiderivative_guarded(f, x, clock, assume, want)


def _antiderivative_guarded(f, x, clock=None, assume=None, want=1):
    if _depth[0] >= 3:
        return []
    f = sp.sympify(f)
    if special.huge(f):
        return []
    pars = sorted(f.free_symbols - {x}, key=str)
    if _depth[0] == 0 and pars and radicals(f, x) and sp.count_ops(f) > 25:
        # with letters SymPy's algebra can run far past any clock: first the same integral at generic numbers, with a short clock;
        # no answer there means none is tried with letters
        vals = [sp.Rational(p, q) for p, q in ((17, 7), (23, 11), (31, 13), (41, 17), (47, 19), (53, 23), (59, 29), (67, 31))]
        g = f.xreplace({p: vals[i % len(vals)] * (1 if i % 2 == 0 else -1) for i, p in enumerate(pars)})
        _depth[0] += 1
        try:
            probe = _antiderivative(g, x, Watch(clock, max(2, 0.3 * (clock.left() if clock is not None else 20))), {}, 1)
        except Late:
            probe = []
        finally:
            _depth[0] -= 1
        if not probe:
            return []
    _depth[0] += 1
    try:
        return _antiderivative(f, x, clock, assume, want)
    finally:
        _depth[0] -= 1


def _antiderivative(f, x, clock=None, assume=None, want=1):
    f = sp.sympify(f)
    assume = assume or {}
    w = Watch(clock)
    out, seen = [], set()
    f0 = f
    f, back = special.constants(f, x)

    def add(F, by):
        F = sp.sympify(F)
        if F in seen or F.has(sp.nan, sp.zoo):
            return False
        seen.add(F)
        j = special.judge(F, f, x, assume, w)
        if DEBUG:
            print('cand', by, sp.count_ops(F), None if j is None else j[1], str(F)[:200], flush=True)
            DEBUG_C.append((by, F))
        if j is not None:
            a = Anti(j[0].xreplace(back), 'algebraic.' + by, j[1])
            out.append(a)
            if special.judge.cplx:
                cok.add(id(a))
            return j[1] == EVERY
        return False

    cok = set()

    def done():
        # stop early only with an elementary form that is right at complex points too; otherwise keep looking while there is time
        return sum(a.where == EVERY and elementary(a.expr) and id(a) in cok for a in out) >= want or (out and w.left() < 0.3 * total)
    total = max(w.left(), 1)
    try:
        if ratfunc(f, x):
            r = rational(f, x, w)
            if r is not None:
                add(r, 'rational')
            return out
        if not radicals(f, x):
            return out
        ps = squares_out(f, x)
        if ps is not None:
            fr, sgn = ps
            G = rational(fr, x, w) if ratfunc(fr, x) else None
            if G is None:
                r = antiderivative(fr, x, w, assume, 1)
                G = r[0].expr if r else None
            if G is None and not radicals(fr, x):
                r = special.antiderivative(fr, x, w, assume, 1)
                G = r[0].expr if r else None
            if G is not None and add(G * sgn, 'square root of a square') and done():
                return order(out, want, cok)
        if any(a.has(x) for a in f.atoms(sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh, sp.coth)):
            for name, g, t, bk in subs_kernel(f, x, w):
                w.check()
                try:
                    r = antiderivative(g, t, w, {}, 1)
                except Late:
                    raise
                except ERRS:
                    r = []
                if r and add(r[0].expr.subs(t, bk), name + ':' + r[0].by) and done():
                    return order(out, want, cok)
            return order(out, want, cok)
        nr = norm_root(f, x)
        fn = nr[0].subs(nr[2], sp.sqrt(nr[1])) if nr else None
        ybk = norm_root.back if nr else None
        if nr and nr[1].free_symbols - {x}:
            # parameters in the radicand: residues first, the substitutions make large rational functions in several letters
            try:
                for name, G in sqrt_curve(f, x, w):
                    if add(G, name) and done():
                        return order(out, want, cok)
            except ERRS:
                pass

        def to_branch(G, h):
            """forms found for the normalised integrand: sqrt(P) back to the integrand's own branch"""
            if h is f or fn is None:
                return G
            return G.replace(lambda p: p.is_Pow and p.base == nr[1] and p.exp.is_Rational and p.exp.q == 2, lambda p: ybk ** int(2 * p.exp))
        for gen, h in [(gen, h) for h in ([f] if fn is None or fn == f else [fn, f]) for gen in (subs_linear, subs_mobius, subs_innermost, subs_euler, subs_binomial, subs_power, subs_xpow)]:
            for name, g, t, bk in gen(h, x, w):
                w.check()
                G = None
                try:
                    G = integrate_in(g, t, w)
                    if G is None and radicals(g, t):
                        r = antiderivative(g, t, w, assume, 1)
                        G = r[0].expr if r else None
                except Late:
                    raise
                except ERRS:
                    G = None
                if G is not None:
                    add(to_branch(G.subs(t, bk), h), name)
                    if done():
                        return order(out, want, cok)
        try:
            for name, G in nth_curve(f, x, w):
                if add(G, name) and done():
                    return order(out, want, cok)
        except ERRS:
            if DEBUG:
                import traceback
                traceback.print_exc()
        try:
            for name, G in sqrt_curve(f, x, w):
                if add(G, name) and done():
                    return order(out, want, cok)
        except ERRS:
            if DEBUG:
                import traceback
                traceback.print_exc()
        if not done():
            ts = sp.Add.make_args(sp.expand(f, mul=True, multinomial=False, power_exp=False, power_base=False, log=False))
            if 1 < len(ts) <= 6:
                Fs = []
                for tm in ts:
                    r = antiderivative(tm, x, Watch(w, max(1, w.left() / len(ts))), assume, 1)
                    if not r:
                        break
                    Fs.append(r[0].expr)
                else:
                    if add(sp.Add(*Fs), 'terms') and done():
                        return order(out, want, cok)
        cands = []
        for name, G in elliptic(f, x, w):
            cands.append(G)
            if add(G, name) and done():
                break
        else:
            if cands and not done():
                G = piecewise_join(f, x, cands, w)
                if G is not None:
                    add(G, 'legendre-pieces')
    except Late:
        pass
    except ERRS as e:
        if DEBUG:
            import traceback
            traceback.print_exc()
    return order(out, want, cok)


DEBUG = False
DEBUG_C = []


def elementary(e):
    return not e.has(sp.hyper, sp.elliptic_f, sp.elliptic_e, sp.elliptic_pi, sp.uppergamma, sp.polylog, sp.Ei, sp.erf, sp.erfi)


def order(out, want, cok=()):
    k = {EVERY: 0, LOCAL: 1, UNTESTED: 2}
    return sorted(out, key=lambda a: (k[a.where], id(a) not in cok, not elementary(a.expr), sp.count_ops(a.expr)))[:max(want, 1)]
