"""Products of powers of a few functions, exponents may be letters: f(x) dx = W(t) Q(t) dt, W a product of powers of linear functions of
t = x^n, sin, cos, tan, sin^2, sinh, cosh, tanh, sinh^2, exp; Q rational. Then
    two bases    2F1    int v^a (1 - z)^b dv, Euler's integral (DLMF 15.6.1; 8.17.7)
    three bases  Appell's F1    int v^a (1 - z1)^b (1 - z2)^c dv (DLMF 16.15.1)
    all exponents halves of whole numbers, three or four bases    elliptic.py
Families and the device of locally constant factors (a root of a product against the product of the roots) as in Rubi's rules 1.1.1, 1.1.3, 4.1 to 4.7,
6.1 to 6.6 (A. D. Rich et al., MIT licence, see the file NOTICE); the substitutions are Bioche's (Goursat, Cours d'analyse I, 107)."""
import sympy as sp
from ._order import srt
from sympy import S, oo, I
from . import _num as N, elliptic
from .elliptic import T, Fail, zero

Q_ = sp.Rational
TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
HYP = (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)
appellf1 = None                                                         # set below from the common language


def _appell():
    global appellf1
    if appellf1 is None:
        from .. import lang
        appellf1 = lang.NATIVE['appellf1']
    return appellf1


class Part:
    """f = W R(t) dt/dx: ks = [(linear a t + b, exponent)], R rational in T, W the tree of the powers in x"""

    def __init__(self, ks, R, W, tx, phi=None):
        self.ks, self.R, self.W, self.tx, self.phi = ks, R, W, tx, phi


# ---------------------------------------------------------------- f as a product
def factors(f):
    """[(base, exponent)] of a product"""
    o = []
    for a in sp.Mul.make_args(f):
        b, e = (a, S.One) if isinstance(a, sp.exp) else a.as_base_exp()
        o.append((b, e))
    return o


def linear_arg(fs, x):
    """the one argument w (linear in x) of all functions, or None; multiples 2w are written out by the caller"""
    ws = {a.args[0] for a in fs}
    if not ws:
        return None
    w = min(srt(ws), key=sp.count_ops)
    if sp.diff(w, x, 2) != 0 or sp.expand(sp.diff(w, x)).has(x):
        return None
    return w if ws == {w} else None


def spread(f, x):
    """products written term by term when only polynomials in front differ: f = sum (rational) * (same powers)"""
    pw, rat = [], S.One
    for b, e in factors(f):
        if b.has(x) and not e.is_Integer:
            pw.append((b, e))
        else:
            rat *= b ** e
    return pw, rat


def cases(f, x):
    """Parts of the product f for every variable t that fits"""
    if f.is_Add:
        g = sp.factor_terms(f)
        if g.is_Add:
            g = sp.together(f)
            if g.is_Add:
                raise Fail
        f = g
    pw, rat = spread(f, x)
    if not pw:
        raise Fail
    fs = {a for a in srt(f.atoms(*TRIG, *HYP)) if a.has(x)}
    ex = {a for a in srt(f.atoms(sp.exp, sp.Pow)) if a.has(x) and a.exp.has(x)}
    if fs:
        if ex or any(x in sp.sympify(b).free_symbols for b in [f.xreplace({a: sp.Dummy() for a in fs})]):
            raise Fail
        w = linear_arg(fs, x)
        if w is None:
            raise Fail
        yield from trig(pw, rat, w, x, any(isinstance(a, HYP) for a in fs))
        return
    if ex:
        raise Fail
    yield from plain(pw, rat, x)


def plain(pw, rat, x):
    """t = x or x^n"""
    ns = set()
    for b, e in pw + [(rat, S.One)]:
        for a in srt(b.atoms(sp.Pow)):
            if a.base == x and not (a.exp.is_Integer and a.exp > 0) and not a.exp.has(x):
                ns.add(a.exp)
        if b == x and not e.has(x):
            pass
    W = sp.Mul(*[b ** e for b, e in pw])
    ns = [n for n in ns if not n.is_Integer]
    ints = [int(a.exp) for b, _ in pw for a in srt(b.atoms(sp.Pow)) if a.base == x and a.exp.is_Integer]
    cand = [S.One]
    if ns:
        n0 = min(srt(ns), key=sp.count_ops)
        if all(sp.cancel(n / n0).is_Integer for n in ns):
            cand = [n0]
        else:
            return
    else:
        import math
        g = 0
        for b, _ in pw:
            if b != x:
                if not (b.is_polynomial(x) or b.is_rational_function(x)):
                    return
                for q in sp.fraction(sp.together(b)):
                    for (k,) in sp.Poly(q, x).monoms():
                        g = math.gcd(g, k)
        if g > 1:
            cand = [sp.Integer(g), S.One] if g != 2 else [S.One, sp.Integer(2)]
        for b, _ in pw:                                                 # x in denominators: 1/x is no new variable, only bases change
            pass
    for n in cand:
        ks, R, ok = [], rat, True
        extra = S.Zero                                                  # power of x left over
        sub = (lambda e: e) if n == 1 else (lambda e: e)
        t = T
        for b, e in pw:
            if b == x:
                extra += e
                continue
            c = b if n == 1 else inpower(b, x, n)
            if c is None:
                ok = False
                break
            c = c.xreplace({x: t}) if n == 1 else c
            num, den = sp.fraction(sp.together(c))
            try:
                for q, s in ((num, 1), (den, -1)):
                    for r, k in (elliptic.linear_factors(q, t, 4) if q.has(t) else []):
                        ks.append((t - r, s * k * e))
            except (Fail, sp.PolynomialError):
                ok = False
                break
        if not ok:
            continue
        if n == 1:
            R = rat.xreplace({x: t})
            if not R.is_rational_function(t):
                continue
            if extra != 0:
                ks.append((t, extra))
            yield Part(merge(ks), sp.cancel(R), W, x)
            continue
        # rat = x^k r(x^n), dx = t^(1/n - 1)/n dt
        rr = split_power(rat, x, n)
        if rr is None:
            continue
        k, r = rr
        a = extra + k
        if a != 0:
            ks.append((t, (a + 1) / n - 1))
        else:
            ks.append((t, 1 / n - 1))
        yield Part(merge(ks), sp.cancel(r / n), W * x ** (k + 1 - n), x ** n)


def inpower(b, x, n):
    """b as a function of T = x^n, or None"""
    o = S.Zero
    for q in sp.Add.make_args(sp.expand(b)):
        c, r = q.as_independent(x, as_Add=False)
        bb, e = r.as_base_exp()
        if r == 1:
            o += c
        elif bb == x and sp.cancel(e / n).is_Integer:
            o += c * T ** sp.cancel(e / n)
        else:
            return None
    return o


def split_power(rat, x, n):
    """rat = x^k r(x^n): (k, r(T)); sums need one k for all terms"""
    num, den = sp.fraction(sp.together(rat))
    o = []
    for q in (num, den):
        k0, r = None, S.Zero
        for t in sp.Add.make_args(sp.expand(q)):
            c, m = t.as_independent(x, as_Add=False)
            e = S.Zero
            for u in sp.Mul.make_args(m):
                b, k = u.as_base_exp()
                if b == x and not k.has(x):
                    e += k
                elif u != 1:
                    return None
            if k0 is None:
                k0 = e
            j = sp.cancel(sp.expand((e - k0) / n))
            if not j.is_Integer:
                return None
            r += c * T ** j
        o.append((k0, r))
    return sp.expand(o[0][0] - o[1][0]), sp.cancel(o[0][1] / o[1][1])


def merge(ks):
    """equal bases together; whole exponents stay for the caller"""
    o = []
    for l, e in ks:
        for i, (m, k) in enumerate(o):
            if sp.cancel(l - m) == 0:
                o[i] = (m, sp.expand(k + e))
                break
        else:
            o.append((l, sp.expand(e)))
    return [(l, e) for l, e in o if e != 0]


def trig(pw, rat, w, x, hyp):
    s, c = sp.Symbol('s_'), sp.Symbol('c_')
    sn, cn = (sp.sinh(w), sp.cosh(w)) if hyp else (sp.sin(w), sp.cos(w))
    g = sp.diff(w, x)
    q = -1 if hyp else 1                                                # c^2 = 1 - q s^2 ... sin: c^2 = 1 - s^2; sinh: c^2 = 1 + s^2
    sub = ({sn: s, cn: c, sp.tanh(w): s / c, sp.coth(w): c / s, sp.sech(w): 1 / c, sp.csch(w): 1 / s} if hyp else
           {sn: s, cn: c, sp.tan(w): s / c, sp.cot(w): c / s, sp.sec(w): 1 / c, sp.csc(w): 1 / s})
    W = sp.Mul(*[b ** e for b, e in pw])
    lst = []
    for b, e in pw:
        n, d = sp.fraction(sp.together(b.xreplace(sub)))
        for p, k in ((n, 1), (d, -1)):
            for f, m in sp.factor_list(sp.expand(p), s, c)[1]:
                lst.append((f, k * m * e))
    r = sp.together(rat.xreplace(sub))
    if r.has(x) or not r.is_rational_function(s, c):
        raise Fail
    one = lambda e, a, z: sp.expand(sp.expand(e).replace(lambda t: t.is_Pow and t.base == a and t.exp.is_Integer and t.exp > 1, lambda t: z ** (t.exp // 2) * a ** (t.exp % 2)))

    def reduce(e, a, z):
        """e as p + q a with a^2 = z"""
        n, d = sp.fraction(sp.together(e))
        n, d = one(n, a, z), one(d, a, z)
        if d.has(a):
            d0, d1 = d.coeff(a, 0), d.coeff(a, 1)
            n, d = one(sp.expand(n * (d0 - d1 * a)), a, z), sp.expand(d0 ** 2 - d1 ** 2 * z)
        return sp.cancel(n.coeff(a, 0) / d), sp.cancel(n.coeff(a, 1) / d)
    # t = sin (sinh) or cos (cosh): the other one is a root of a polynomial in t
    zs, zc = 1 - q * s ** 2, (1 - c ** 2) * q
    for a, b, z, tx, dt in ((c, s, zs, sn, S.One), (s, c, zc, cn, -S(q))):          # a is the root, b the variable; dt = dt_ a dw
        ks, ok = [], True
        rp = S.Zero                                                     # power of a
        for f, e in lst:
            if f == a:
                rp += e
                continue
            f = one(f, a, z)
            if f.has(a):
                ok = False
                break
            try:
                ks += [(T - r_, k * e) for r_, k in elliptic.linear_factors(f.xreplace({b: T}), T, 4)] if f.has(b) else []
            except (Fail, sp.PolynomialError):
                ok = False
                break
        if not ok:
            continue
        ends = [r_ for r_, _ in elliptic.linear_factors(z.xreplace({b: T}), T)]
        for p, j in zip(reduce(r, a, z), (0, 1)):
            if p == 0:
                continue
            kk = merge(ks + [(T - r_, (rp + j - 1) / 2) for r_ in ends])
            phi = None
            if not hyp:
                h = sp.expand(w / 2 - sp.pi / 4) if b == s else w / 2        # {u: (angle, sin(angle) cos(angle), cos(angle))} with u = sin(angle)^2
                k = (cn if b == s else sn) / 2
                phi = {(1 - T) / 2: (-h if b == s else h, k, None), (1 + T) / 2: (sp.expand(w / 2 + sp.pi / 4), k, None) if b == s else (sp.pi / 2 - w / 2, k, None),
                       T ** 2: (w, None, cn) if b == s else (sp.pi / 2 - w, None, sn)}
            yield Part(kk, sp.cancel(p.xreplace({b: T}) / (g * dt)), W * {c: cn, s: sn}[a] ** (j - 1), tx, phi)
    # t = tan (tanh)
    ks, ok, rp = [], True, S.Zero
    t2 = 1 + q * T ** 2                                                 # 1/c^2
    hom = 0
    for f, e in lst:
        P = sp.Poly(f, s, c)
        d = P.total_degree()
        if any((d - sum(m)) % 2 for m in P.monoms()):
            ok = False
            break
        h = sum(k * T ** m[0] * t2 ** ((d - sum(m)) // 2) for m, k in P.terms())
        rp -= d * e                                                     # f = c^d h(T)
        try:
            ks += [(T - r_, k * e) for r_, k in elliptic.linear_factors(sp.expand(h), T, 4)] if h.has(T) else []
        except (Fail, sp.PolynomialError):
            ok = False
            break
    if ok:
        n, d = (sp.Poly(p, s, c) for p in sp.fraction(r))
        o = []
        for P in (n, d):
            for par in (0, 1):
                pass
        dn = {sum(m) % 2 for m in n.monoms()}
        dd = {sum(m) % 2 for m in d.monoms()}
        if len(dd) == 1:
            D = sum(k * T ** m[0] * t2 ** ((d.total_degree() - sum(m)) // 2) for m, k in d.terms())     # d = c^deg D
            for par in dn:
                ts = [(m, k) for m, k in n.terms() if sum(m) % 2 == par]
                top = max(sum(m) for m, _ in ts)
                Nn = sum(k * T ** m[0] * t2 ** ((top - sum(m)) // 2) for m, k in ts)
                j = top - d.total_degree()                              # c^j Nn/D, dw = dT/t2
                e = (rp - j) / 2 - 1
                try:
                    ends = [r_ for r_, _ in elliptic.linear_factors(t2, T)]
                except Fail:
                    ends = []
                W2 = W * cn ** (j + 2)
                yield Part(merge(ks + [(T - r_, e) for r_ in ends]), sp.cancel(Nn / D / g), W2, sn / cn)
    # t = sin^2: everything even in s and c apart from powers of s and c themselves
    ks, ok, ps, pc = [], True, S.Zero, S.Zero
    for f, e in lst:
        if f == s:
            ps += e
        elif f == c:
            pc += e
        else:
            h = one(sp.expand(f), c, zs)
            if h.has(c) or any(m[0] % 2 for m in sp.Poly(h, s).monoms()):
                ok = False
                break
            h = sum(k * T ** (m[0] // 2) for m, k in sp.Poly(h, s).terms())
            try:
                ks += [(T - r_, k * e) for r_, k in elliptic.linear_factors(h, T)] if h.has(T) else []
            except (Fail, sp.PolynomialError):
                ok = False
                break
    if ok:
        A, B = reduce(r, c, zs)
        for p, j in ((A, 0), (B, 1)):
            if p == 0:
                continue
            n, d = (sp.Poly(u, s) for u in sp.fraction(p))
            dd = {m[0] % 2 for m in d.monoms()}
            if len(dd) > 1:
                continue
            for par in {m[0] % 2 for m in n.monoms()}:
                i = par - (1 if 1 in dd else 0)                         # s^i times an even function
                Nn = sum(k * T ** ((m[0] - par) // 2) for m, k in n.terms() if m[0] % 2 == par)
                D = sum(k * T ** ((m[0] - (1 if 1 in dd else 0)) // 2) for m, k in d.terms())
                kk = merge(ks + [(T, (ps + i - 1) / 2), (T - q, (pc + j - 1) / 2)])
                yield Part(kk, sp.cancel(Nn / D / (2 * g)), W * sn ** (i - 1) * cn ** (j - 1), sn ** 2)


def sgn(l, P, score):
    """1 or -1: the sign that makes l positive where the integrand is real"""
    p = m = 0
    for i in score.R.points()[:5]:
        try:
            v = N.Ev(score.R.pts.env(i), score.x).val(l.subs(T, P.tx))
            if v.imag.contains(0):
                p, m = p + (v.real > 0), m + (v.real < 0)
        except (N.NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
            pass
    return -1 if m > p else 1


# ---------------------------------------------------------------- integration of a Part
def halves(e):
    return e.is_Rational and e.q == 2


def pieces(P, score):
    """trees in x, candidates"""
    ks = [(l, e) for l, e in P.ks if not e.is_Integer]
    R = P.R * sp.Mul(*[l ** e for l, e in P.ks if e.is_Integer])
    if not ks:
        raise Fail
    W = P.W / sp.Mul(*[l.subs(T, P.tx) ** e for l, e in P.ks if e.is_Integer])
    if len(ks) == 1 and ks[0][1].is_Rational or len(ks) == 2 and all(e.is_Rational for _, e in ks) and (sum(e for _, e in ks)).is_Integer:
        t = sp.Dummy('t')                                               # genus 0: an integral with roots of linear functions (Chebyshev)
        z = [sgn(l, P, score) * l for l, _ in ks]
        g = R.subs(T, t) * sp.Mul(*[l.subs(T, t) ** e for l, (_, e) in zip(z, ks)])
        G = score.solve(g, t)
        if G is not None:
            yield sp.powsimp(W / sp.Mul(*[l.subs(T, P.tx) ** e for l, (_, e) in zip(z, ks)])) * G.subs(t, P.tx)
            return
    if all(halves(e) for _, e in ks):
        if len(ks) in (3, 4):
            B = R * sp.Mul(*[l ** (e + S.Half) for l, e in ks])
            Pq = sp.expand(sp.Mul(*[l for l, _ in ks]))
            y = sp.Mul(*[l.subs(T, P.tx) ** (e + S.Half) for l, e in ks]) / W
            yield from elliptic.integrate(sp.cancel(B), Pq, y, P.tx, score, P.phi)
        return
    if len(ks) > 3:
        raise Fail
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    ds = elliptic.linear_factors(d, T) if d.has(T) else []
    for i, (l, e) in enumerate(ks):                                     # a pole at a zero of a base belongs to the base
        for p, k in list(ds):
            if zero(l.subs(T, p)):
                ds.remove((p, k))
                d = sp.cancel(d / (T - p) ** k)
                ks[i] = (l, sp.expand(e - k))
                W = W * l.subs(T, P.tx) ** (-k)
    ks = [(sp.Poly(l, T).monic().as_expr(), e) for l, e in ks]
    if not d.has(T) or len(ks) + len(ds) <= 4:                          # by parts first: Q modulo derivatives of W * polynomial
        B = ks + [(T - p, sp.Integer(-k)) for p, k in ds]
        num, V = lower(sp.cancel(n / (sp.Poly(d, T).LC() if d.has(T) else d)), B)
        if V != 0:
            pre = sp.Mul(*[l ** k for l, k in B if k.is_Integer]) * sp.Mul(*[l for l, _ in B]) * V
            pre = sp.factor(pre)
            if num == 0:
                yield (W * pre).subs(T, P.tx)
                return
            n, d = num, (sp.Mul(*[(T - p) ** k for p, k in ds]) if ds else S.One)
        else:
            pre = S.Zero
    else:
        pre = S.Zero
    if len(ks) + len(ds) > 3:                                           # partial fractions: one pole at a time
        parts = split(n, d, ds)
    else:
        parts = [(n / (sp.Poly(d, T).LC() if d.has(T) else d), ds)]
    # one centre for all parts: a zero of a base
    for i in range(len(ks)):
        e0, a = -ks[i][0].subs(T, 0), ks[i][1]
        if sp.simplify(e0 - 0).has(oo):
            continue
        tot, ok = S.Zero, True
        for num, poles in parts:
            r = euler(num, [(l, e) for j, (l, e) in enumerate(ks) if j != i] + [(T - p, -k) for p, k in poles], e0, a)
            if r is None:
                ok = False
                break
            tot += r
        if ok:
            yield (W * (tot + pre)).subs(T, P.tx)


def lower(Q, bases):
    """(Q', V): W Q = W Q' + d/dT (W D V), W = prod l^a, D = prod l; deg Q' < number of bases - 1 when nothing stops it
    (reduction of hyperexponential functions: Bostan, Chen, Chyzak, Li, Xin, ISSAC 2013, in the case of simple poles)"""
    n = len(bases)
    D = sp.Poly(sp.expand(sp.Mul(*[l for l, _ in bases])), T)
    E = sum((sp.Poly(sp.expand((a + 1) * sp.cancel(D.as_expr() / l)), T) for l, a in bases), sp.Poly(0, T))
    q, V = sp.Poly(sp.expand(Q), T), S.Zero
    if q.degree() > 40:
        return Q, V
    while not q.is_zero and q.degree() >= n - 1:
        k = q.degree() - n + 1
        m = sp.Poly(T ** k, T)
        im = D * m.diff(T) + E * m
        if im.degree() < q.degree() or zero(im.LC()):
            break
        c = sp.cancel(q.LC() / im.LC())
        q = sp.Poly(sp.expand(0), T) + sum((sp.Poly(sp.cancel(u) * T ** e, T) for (e,), u in (q - im * c).terms() if e < q.degree()), sp.Poly(0, T))
        V += c * T ** k
    return q.as_expr(), V


def split(n, d, ds):
    """R as polynomial and principal parts: [(numerator constant or polynomial, [(pole, order)])]"""
    q, r = sp.div(sp.Poly(n, T), sp.Poly(d, T))
    o = [(q.as_expr(), [])] if q != 0 else []
    lc = sp.Poly(d, T).LC()
    for p, k in ds:
        h = r.as_expr() / lc / sp.Mul(*[(T - u) ** j for u, j in ds if u != p])
        for i in range(k):
            c = sp.cancel(sp.together(h.subs(T, p))) / sp.factorial(i)
            if c != 0:
                o.append((c, [(p, k - i)]))
            if i < k - 1:
                h = sp.diff(h, T)
    return o


def euler(num, bases, e0, a):
    """V with d/dT [W V] = W num prod(poles): W = (T-e0)^a prod l^b locally up to a constant; at most two other bases"""
    bases = [(l, sp.sympify(b)) for l, b in bases if b != 0]
    if len(bases) > 2:
        return None
    v = T - e0
    try:
        q = sp.Poly(sp.expand(num.subs(T, T + e0)), T)
    except sp.PolynomialError:
        return None
    if q.degree() > 24:
        return None
    zs, pre = [], S.One
    for l, b in bases:
        D = sp.cancel(l.subs(T, e0))
        if D == 0:
            return None
        z = sp.cancel(-v / D)                                           # l = D (1 - z)
        zs.append((z, b))
        if b.is_Integer:
            pre *= D ** b                                               # a pole: not part of W
    tot = S.Zero
    for (j,), c in q.terms():
        k = a + j + 1
        if k == 0 or k.is_Integer and k < 0:
            return None
        if len(zs) == 0:
            g = S.One
        elif len(zs) == 1:
            g = sp.hyper([-zs[0][1], k], [k + 1], zs[0][0])
        else:
            g = _appell()(k, -zs[0][1], -zs[1][1], k + 1, zs[0][0], zs[1][0])
        tot += c * v ** (j + 1) / k * g
    fac = sp.Mul(*[(1 - z) ** (-b) for z, b in zs if not b.is_Integer])
    return pre * fac * tot


# ---------------------------------------------------------------- the door
def antiderivative(f, x, clock=None, assume=None, want=1):
    """candidates (trees); the caller tests them"""
    if not any(p.base.has(x) and not p.exp.is_Integer for p in f.atoms(sp.Pow) if not isinstance(p, sp.exp)):
        return
    if f.count_ops() > 300 or f.has(sp.log, sp.atan, sp.asin, sp.Abs, sp.sign):
        return
    R = N.Real(f, x, assume, want=4)
    seen = set()

    def solve(g, t):
        from .front import _all, Till
        r = _all(sp.powsimp(g), t, Till(clock, 2), None, 1, 1, True)
        return r[0].expr if r else None

    def score(P):
        def fn(u, m):
            """0 is best: u in (0, 1) and 0 < m < 1 where the integrand is real"""
            t = 0
            for i in R.points()[:3]:
                env = R.pts.env(i)
                try:
                    ev = N.Ev(env, x)
                    a, b = ev.val(u.subs(T, P.tx)), ev.val(m)
                    for v in (a, b):
                        t += 0 if v.imag.contains(0) and v.real > 0 and v.real < 1 else 1 if v.imag.contains(0) and v.real < 0 else 2 if v.imag.contains(0) else 3
                except (N.NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
                    t += 4
            return t
        fn.R, fn.x, fn.solve = R, x, solve
        return fn
    for g in dict.fromkeys((f, sp.expand_power_base(sp.powdenest(f)))):
        try:
            for P in sorted(cases(g, x), key=lambda P: sum(not e.is_Integer for _, e in P.ks)):
                if clock is not None:
                    clock.check()
                try:
                    for F in pieces(P, score(P)):
                        if F in seen or F.has(S.NaN, S.ComplexInfinity):
                            continue
                        seen.add(F)
                        yield F
                except (Fail, sp.PolynomialError, ZeroDivisionError, NotImplementedError):
                    continue
        except (Fail, sp.PolynomialError):
            continue
