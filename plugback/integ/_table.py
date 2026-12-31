"""Integrals with fixed bounds that need no antiderivative.
Mellin transforms on (0, oo): int x^(s-1) K(x) dx (Erdelyi et al., Tables of Integral Transforms I, 1954, ch. 6; Oberhettinger, Tables of
Mellin Transforms, 1974; DLMF 5.9, 5.13, 8.19, 10.22, 25.5, 25.11); powers of log x by d/ds; terms that diverge alone by the value of the
analytic continuation at s (Titchmarsh, Fourier Integrals, 1.5). Beta integrals (DLMF 5.12). Moments of exp(quadratic) (DLMF 7.7).
Rational times exp(i a x) on the real line by residues, the path just below the axis (Ahlfors, Complex Analysis, 4.5.3).
Everything here is only a proposal: definite.py keeps what an independent numerical integration confirms."""
import sympy as sp
from ._order import srt
from sympy import S, I, pi, oo, gamma, zeta, log, exp, sin, cos, sqrt
from .. import clock as ck

s = sp.Symbol('s_')


class dbeta(sp.Function):
    """Dirichlet's beta function: Euler numbers at odd places (DLMF 24.8, 25.11), Catalan's constant at 2, else Hurwitz zeta functions"""
    @classmethod
    def eval(cls, z):
        if z.is_Integer and z > 0 and z % 2:
            k = int(z) // 2
            return abs(sp.euler(2 * k)) * pi ** (2 * k + 1) / (4 ** (k + 1) * sp.factorial(2 * k))
        if z == 2:
            return S.Catalan
        if z == 1:
            return pi / 4
        if z.is_number:
            return 4 ** (-z) * (zeta(z, sp.Rational(1, 4)) - zeta(z, sp.Rational(3, 4)))


def eta(z):
    return (1 - 2 ** (1 - z)) * zeta(z)


def kernels(k, x):
    """(M(s), c, p) with k = K(c x^p) and int_0^oo x^(s-1) K(x) dx = M(s); None"""
    def mono(u):
        c, r = u.as_independent(x, as_Add=False)
        b, e = r.as_base_exp()
        return (c, e) if b == x and not e.has(x) else None
    n = k.func.__name__
    if isinstance(k, exp):
        e = sp.expand(k.exp)
        m = mono(e)
        if m:
            return gamma(s), -m[0], m[1]
        return None
    if k.is_Pow and not k.exp.has(x):
        b, q = k.base, k.exp
        if b.is_Add:
            c0, r = b.as_independent(x, as_Add=True)
            m = mono(r)
            if m and c0 != 0:                                        # (c0 + c x^p)^q
                return c0 ** q * gamma(s) * gamma(-q - s) / gamma(-q), m[0] / c0, m[1]
            if q == -1 and c0 != 0 and r.is_Add and len(r.args) == 2:
                m = [mono(a) for a in r.args]
                if all(m):
                    m.sort(key=lambda t: sp.default_sort_key(t[1]))
                    if sp.simplify(m[1][1] - 2 * m[0][1]) == 0 or sp.simplify(m[0][1] - 2 * m[1][1]) == 0:
                        (c1, p), (c2, _) = m if sp.simplify(m[1][1] - 2 * m[0][1]) == 0 else m[::-1]
                        l = sqrt(c2 / c0)                               # c0 (1 + 2 cos(th) z + z^2), z = l x^p
                        th = sp.acos(sp.simplify(c1 / (2 * sqrt(c0 * c2))))
                        return pi * sin(th * (1 - s)) / (sin(th) * sin(pi * s)) / c0, l, p
            es = [a for a in srt(b.atoms(exp)) if a.has(x)]                  # 1/(c1 exp(u) + c0)
            if q == -1 and len(es) == 1:
                t = sp.Dummy('t')
                P = b.xreplace({es[0]: t})
                m = mono(sp.expand(es[0].exp))
                if m and P.is_polynomial(t) and sp.degree(P, t) == 1 and not P.has(x):
                    a1, a0 = sp.Poly(P, t).all_coeffs()
                    z = -a0 / a1
                    if z == 1:
                        return gamma(s) * zeta(s) / a1, m[0], m[1]
                    if z == -1:
                        return gamma(s) * eta(s) / a1, m[0], m[1]
                    return gamma(s) * sp.polylog(s, z) / z / a1, m[0], m[1]
        q = -q
        if q.is_Integer and q in (1, 2) and k.base.func in (sp.sinh, sp.cosh):
            m = mono(k.base.args[0])
            if m:
                sh = k.base.func == sp.sinh
                if q == 1:
                    return (2 * (1 - 2 ** (-s)) * gamma(s) * zeta(s) if sh else 2 * gamma(s) * dbeta(s)), m[0], m[1]
                return 4 * 2 ** (-s) * gamma(s) * (zeta(s - 1) if sh else eta(s - 1)), m[0], m[1]
        return None
    a = k.args[-1] if k.args else None
    m = mono(a) if a is not None else None
    if n in ('sech', 'csch') and m:
        return kernels(1 / (sp.cosh if n == 'sech' else sp.sinh)(a), x)
    if n == 'sin' and m:
        return gamma(s) * sin(pi * s / 2), m[0], m[1]
    if n == 'cos' and m:
        return gamma(s) * cos(pi * s / 2), m[0], m[1]
    if n == 'atan' and m:
        return -pi / (2 * s * cos(pi * s / 2)), m[0], m[1]
    if n == 'erfc' and m:
        return gamma((s + 1) / 2) / (sqrt(pi) * s), m[0], m[1]
    if n == 'Ei' and m:
        return -gamma(s) / s, -m[0], m[1]
    if n == 'besselj' and m and not k.args[0].has(x):
        v = k.args[0]
        return 2 ** (s - 1) * gamma((v + s) / 2) / gamma(1 + (v - s) / 2), m[0], m[1]
    if n == 'besselk' and m and not k.args[0].has(x):
        v = k.args[0]
        return 2 ** (s - 2) * gamma((s - v) / 2) * gamma((s + v) / 2), m[0], m[1]
    if n == 'log' and a.is_Add:
        c0, r = a.as_independent(x, as_Add=True)
        m = mono(r)
        if m and c0 == 1:
            return pi / (s * sin(pi * s)), m[0], m[1]
        es = [b for b in srt(a.atoms(exp)) if b.has(x)]
        if len(es) == 1 and c0 == 1:
            c, e = r.as_independent(x, as_Add=False)
            m = mono(sp.expand(es[0].exp))
            if e == es[0] and m and c in (1, -1):
                return (gamma(s) * eta(s + 1) if c == 1 else -gamma(s) * zeta(s + 1)), -m[0], m[1]
    return None


def split(t, x):
    """t = c x^a log(x)^n K: (c, a, n, K factors)"""
    c, r = t.as_independent(x, as_Add=False)
    a, n, ks = S.Zero, 0, []
    for f in sp.Mul.make_args(r):
        b, e = f.as_base_exp() if not isinstance(f, exp) else (f, S.One)
        if b == x and not e.has(x):
            a += e
        elif b == log(x) and e.is_Integer and e > 0:
            n += int(e)
        else:
            ks.append(f)
    return c, a, n, ks


def damped(ks, x):
    """exp(-a x) sin(b x) or cos: (M, 1, 1)"""
    if len(ks) != 2:
        return None
    e = [k for k in ks if isinstance(k, exp)]
    t = [k for k in ks if isinstance(k, (sp.sin, sp.cos))]
    if len(e) != 1 or len(t) != 1:
        return None
    u, v = sp.expand(e[0].exp), sp.expand(t[0].args[0])
    a, b = -u / x, v / x
    a, b = sp.expand(a), sp.expand(b)
    if a.has(x) or b.has(x):
        return None
    f = sin if isinstance(t[0], sp.sin) else cos
    return gamma(s) * (a ** 2 + b ** 2) ** (-s / 2) * f(s * sp.atan(b / a)), S.One, S.One


def mellin(f, x, terms):
    """value of int_0^oo f dx or None. terms: f written as a sum"""
    parts = []
    for t in terms:
        c, a, n, ks = split(t, x)
        if not ks:
            continue                                                    # a pure power: 0 in the continuation
        k = kernels(ks[0], x) if len(ks) == 1 else damped(ks, x)
        if k is None:
            return None
        M, l, p = k
        g = l ** (-s / p) * M.subs(s, s / p) / sp.Abs(p) if not p.is_positive else l ** (-s / p) * M.subs(s, s / p) / p
        if not p.is_number:
            g = l ** (-s / p) * M.subs(s, s / p) / p
        for _ in range(n):
            g = sp.diff(g, s)
        parts.append((c, a + 1, g))
    if not parts:
        return None
    if len(parts) == 1:
        c, a, g = parts[0]
        try:
            v = g.subs(s, a)
            if not v.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
                return c * v
        except (ValueError, ZeroDivisionError):
            pass
    e = sp.Dummy('e', positive=True)
    tot = sp.Add(*[c * g.subs(s, a + e) for c, a, g in parts])
    try:
        v = tot.subs(e, 0)
        if not v.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
            return v
    except (ValueError, ZeroDivisionError):
        pass
    return constant_term(parts, e)


def constant_term(parts, e):
    """value at e = 0 of a sum whose poles cancel: Laurent series of every term"""
    tot = S.Zero
    for c, a, g in parts:
        h = series(g.subs(s, a + e), e)
        if h is None:
            return None
        tot += c * h
    tot = sp.expand(tot)
    return None if tot.has(S.NaN, S.ComplexInfinity) else tot


def series(h, e, depth=4):
    """coefficient of e^0 of h: product of factors, each expanded by itself"""
    fs = sp.Mul.make_args(h) if h.is_Mul else (h,)
    if h.is_Add:
        r = [series(t, e, depth) for t in h.args]
        return None if None in r else sp.Add(*r)
    low, L = 0, []
    for f in fs:
        q = laurent(f, e, depth)
        if q is None:
            return None
        L.append(q)
    out = {0: S.One}
    for q in L:
        new = {}
        for i, u in out.items():
            for j, v in q.items():
                new[i + j] = new.get(i + j, 0) + u * v
        out = {k: v for k, v in new.items() if k <= depth}
    return out.get(0, S.Zero)


def laurent(f, e, n):
    """{power: coefficient} up to e^n, poles included"""
    if not f.has(e):
        return {0: f}
    if f.func == gamma or f.is_Pow and f.base.func == gamma and f.exp.is_Integer:
        k = 1 if f.func == gamma else int(f.exp)
        u = f.args[0] if f.func == gamma else f.base.args[0]
        a = u.subs(e, 0)
        d = sp.expand(u - a).coeff(e, 1)
        if sp.expand(u - a - d * e) != 0:
            return None
        if a.is_Integer and a <= 0:                                      # reflection to 1: gamma(a + z) = gamma(1 + z)/(z (z-1) ... )
            m = -int(a)
            base = {i: v for i, v in enumerate(taylor(sp.gamma(1 + d * e) / sp.Mul(*[d * e - j for j in range(1, m + 1)]), e, n + 1))}
            q = {i - 1: v / d for i, v in base.items()}
        else:
            q = dict(enumerate(taylor(sp.gamma(a + d * e), e, n)))
        if k < 0:
            q = inverse(q, n + 1)
            if q is None:
                return None
        o = {0: S.One}
        for _ in range(abs(k)):
            o = times(o, q, n)
        return o
    try:
        with ck.limit(2.0, ck.Timeout):
            v = f.subs(e, 0)
            if v not in (S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity) and not v.has(S.NaN, S.ComplexInfinity):
                return dict(enumerate(taylor(f, e, n)))
            g = sp.series(f, e, 0, n + 1).removeO()
            o = {}
            for t in sp.Add.make_args(sp.expand(g)):
                c, r = t.as_independent(e, as_Add=False)
                p = r.as_base_exp()[1] if r != 1 else S.Zero
                if not p.is_Integer:
                    return None
                o[int(p)] = o.get(int(p), 0) + c
            return o
    except (ck.Timeout, ValueError, TypeError, NotImplementedError, AttributeError):
        return None


def taylor(f, e, n):
    o, k = [], S.One
    for i in range(n + 1):
        o.append(f.subs(e, 0) / k)
        k *= i + 1
        if i < n:
            f = sp.diff(f, e)
    return o


def times(a, b, n):
    o = {}
    for i, u in a.items():
        for j, v in b.items():
            if i + j <= n:
                o[i + j] = o.get(i + j, 0) + u * v
    return o


def inverse(q, n):
    ks = sorted(k for k, v in q.items() if sp.simplify(v) != 0)
    if not ks:
        return None
    m, a0 = ks[0], q[ks[0]]
    r = {0: 1 / a0}
    for i in range(1, n + 1):
        r[i] = -sum(q.get(m + j, 0) * r[i - j] for j in range(1, i + 1)) / a0
    return {i - m: v for i, v in r.items()}


# ---------------------------------------------------------------- beta
def beta(f, x, a, b):
    """int_a^b (x-a)^(p-1) (b-x)^(q-1) log^m(x-a) log^n(b-x) dx, sums of such terms; x^c in place of x on (0, b)"""
    L = b - a
    t = sp.Dummy('t', positive=True)
    p, q = sp.symbols('p_ q_', positive=True)
    tot = []
    for h in sp.Add.make_args(f):
        c, r = h.as_independent(x, as_Add=False)
        P, Q_, m, n, w = S.One, S.One, 0, 0, None
        k = S.One
        for g in sp.Mul.make_args(r):
            u, e = (g, S.One) if isinstance(g, sp.log) else g.as_base_exp()
            if isinstance(u, sp.log) and e.is_Integer and e > 0:
                v = sp.factor(u.args[0])
                if sp.expand(v - x) == 0 and a == 0:
                    m += int(e)
                    continue
                if sp.expand(v - (b - x)) == 0 and (b == 1):
                    n += int(e)
                    continue
                if a == 0 and b == 1 and v.is_Add:
                    c0, z = v.as_independent(x, as_Add=True)
                    if c0 == 1 and sp.expand(z + x ** z.as_base_exp()[1]) == 0:
                        pass
                return None
            if e.has(x):
                return None
            if a == 0 and u == x:
                P += e
                continue
            c0, z = sp.expand(u).as_independent(x, as_Add=True)
            c1, z = z.as_independent(x, as_Add=False)
            bb, d = z.as_base_exp()
            if bb != x:
                return None
            if d == 1 and sp.simplify(c0 + c1 * a) == 0:
                P, k = P + e, k * c1 ** e
            elif d == 1 and sp.simplify(c0 + c1 * b) == 0 and w in (None, S.One):
                Q_, k, w = Q_ + e, k * (-c1) ** e, S.One
            elif a == 0 and sp.simplify(c0 + c1 * b ** d) == 0 and w in (None, d):
                Q_, k, w = Q_ + e, k * c0 ** e, d
            else:
                return None
        w = w or S.One
        if w == 1:
            B = gamma(p) * gamma(q) / gamma(p + q) * L ** (p + q - 1)
            at = {p: P, q: Q_}
        else:                                                           # x = b u^(1/w); here k holds (c0)^e
            B = gamma(p / w) * gamma(q) / gamma(p / w + q) * b ** p / w
            at = {p: P, q: Q_}
        if (m or n) and (L != 1 and w == 1 and a != 0):
            return None
        for _ in range(m):
            B = sp.diff(B, p)
        for _ in range(n):
            B = sp.diff(B, q)
        tot.append(c * k * B.subs(at))
    return sp.Add(*tot)


def wallis(f, x):
    """int_0^(pi/2) sin(x)^m cos(x)^n log(sin x)^j log(cos x)^k dx, sums of such terms (Wallis; DLMF 5.12.2)"""
    p, q = sp.symbols('p_ q_', positive=True)
    f = f.replace(sp.tan, lambda u: sin(u) / cos(u)).replace(sp.cot, lambda u: cos(u) / sin(u)).replace(sp.sec, lambda u: 1 / cos(u)).replace(sp.csc, lambda u: 1 / sin(u))
    if f.count_ops() < 60:
        f = sp.expand_log(sp.powdenest(sp.powsimp(f), force=True), force=True)
        f = sp.expand(f) if f.has(log) else f
    tot = []
    for h in sp.Add.make_args(f):
        c, r = h.as_independent(x, as_Add=False)
        e = {sin(x): S.Zero, cos(x): S.Zero, log(sin(x)): 0, log(cos(x)): 0}
        for g in sp.Mul.make_args(r):
            b, k = (g, S.One) if isinstance(g, log) else g.as_base_exp()
            if b not in e or k.has(x) or isinstance(b, log) and not (k.is_Integer and k > 0):
                return None
            e[b] += k
        B = gamma(p) * gamma(q) / gamma(p + q) / 2
        for _ in range(int(e[log(sin(x))])):
            B = sp.diff(B, p) / 2
        for _ in range(int(e[log(cos(x))])):
            B = sp.diff(B, q) / 2
        m, n = (e[sin(x)] + 1) / 2, (e[cos(x)] + 1) / 2
        if m.is_Rational and n.is_Rational and (m > 300 or n > 300):
            B = B.subs({p: sp.UnevaluatedExpr(m), q: sp.UnevaluatedExpr(n)}) if False else gamma(m, evaluate=False) * gamma(n, evaluate=False) / gamma(m + n, evaluate=False) / 2
        else:
            B = B.subs({p: m, q: n})
        tot.append(c * B)
    return sp.Add(*tot)


# ---------------------------------------------------------------- the whole line
def gauss(f, x, half=False):
    """int over R of sum P(x) exp(-A x^2 + B x + C), sines and cosines written as exponentials"""
    g = sp.expand(f.rewrite(sp.exp) if f.has(sin, cos, sp.sinh, sp.cosh) else f)
    g = sp.expand(sp.powsimp(g, combine='exp'))
    o = []
    for t in sp.Add.make_args(g):
        c, r = t.as_independent(x, as_Add=False)
        P, e = S.One, S.Zero
        for u in sp.Mul.make_args(r):
            if isinstance(u, exp):
                e += u.exp
            elif u.is_Pow and not u.base.has(x):
                e += u.exp * log(u.base)
            else:
                P *= u
        e = sp.expand(e)
        if not P.is_polynomial(x) or not e.is_polynomial(x) or sp.degree(e, x) != 2:
            return None
        A, B, C = -e.coeff(x, 2), e.coeff(x, 1), e.coeff(x, 0)
        y = sp.Dummy('y')
        m = S.Zero
        for (k,), w in sp.Poly(sp.expand(P.subs(x, y + B / (2 * A))), y).terms():
            if k % 2 == 0:
                m += w * gamma(sp.Rational(k + 1, 2)) / A ** sp.Rational(k + 1, 2)
        o.append(c * m * exp(sp.expand(C + B ** 2 / (4 * A))))
    return sp.Add(*o)


def waves(f, x):
    """[(R, w)] with f = sum R exp(i w x), R rational, or None"""
    g = f.rewrite(sp.exp) if f.has(sin, cos) else f
    n, d = sp.fraction(sp.together(g))
    if not d.is_polynomial(x):
        c, r = sp.factor_terms(d).as_independent(x, as_Add=False)
        g = sp.expand(sp.expand(n) / d) if False else g
    o = {}
    for t in sp.Add.make_args(sp.expand(n)):
        c, r = t.as_independent(x, as_Add=False)
        e, P = S.Zero, S.One
        for u in sp.Mul.make_args(r):
            if isinstance(u, exp):
                e += u.exp
            else:
                P *= u
        ed = S.Zero
        e = sp.expand(e)
        k = e.coeff(x, 1)
        if k.has(x) or sp.expand(e - k * x).has(x) or not P.is_rational_function(x):
            return None
        w = sp.expand(k / I)
        o[w] = o.get(w, 0) + c * P * exp(sp.expand(e - k * x))
    # the denominator may hold exponentials that are constant multiples of one: only a pure polynomial is taken
    dd = S.One
    shift = S.Zero
    for u in sp.Mul.make_args(sp.factor_terms(d)):
        if isinstance(u, exp):
            shift += u.exp
        else:
            dd *= u
    shift = sp.expand(shift)
    k = shift.coeff(x, 1)
    if not dd.is_polynomial(x) or sp.expand(shift - k * x).has(x):
        return None
    return [(R / dd * exp(-sp.expand(shift - k * x)), sp.expand(w - k / I)) for w, R in o.items()]


def line(f, x, names):
    """int over R of a sum of rational * exp(i w x) without real poles: residues; the path runs just below the axis"""
    ws = waves(f, x)
    if ws is None or not ws:
        return None
    tot = S.Zero
    zero = sp.Add(*[R for R, w in ws if w == 0])
    if zero != 0:
        n, d = sp.fraction(sp.cancel(sp.together(zero)))
        if sp.degree(n, x) > sp.degree(d, x) - 1:
            return None
    big = S.Zero
    for R, w in ws:
        v = [names.real(w, e) for e in names.pos]
        if None in v or len({u > 0 for u in v}) > 1:
            return None
        up = v[0] >= 0
        d = sp.fraction(sp.together(R))[1]
        ps = poles(d, x)
        if ps is None:
            return None
        if w == 0:
            n0, d0 = sp.fraction(sp.cancel(sp.together(R)))
            if n0 == 0:
                continue
            if sp.degree(n0, x) == sp.degree(d0, x) - 1:                 # half circle of a term c/x
                big += I * pi * sp.LC(sp.Poly(n0, x)) / sp.LC(sp.Poly(d0, x))
        for p, m in ps:
            im = [names.num(p, e) for e in names.pos]
            if None in im:
                return None
            im = [z.imag if abs(z.imag) > 1e-20 else 0 for z in im]
            side = {1 if t >= 0 else -1 for t in im}
            if len(side) > 1:
                return None
            if (side.pop() > 0) != up:
                continue
            g = sp.cancel(sp.together(R * (x - p) ** m)) if d.is_polynomial(x) else R * (x - p) ** m
            h = sp.diff(g * exp(I * w * x), x, m - 1) if m > 1 else g * exp(I * w * x)
            tot += (1 if up else -1) * 2 * pi * I * h.subs(x, p) / sp.factorial(m - 1)
    return tot - big


def poles(d, x):
    """[(root, multiplicity)] of a polynomial, all of them, or None"""
    if not d.has(x):
        return []
    try:
        P = sp.Poly(d, x)
        o = []
        for f, m in sp.factor_list(d, x)[1]:
            q = sp.Poly(f, x)
            r = sp.roots(q)
            if sum(r.values()) != q.degree():
                return None
            o += [(z, m * k) for z, k in r.items()]
        return o if sum(m for _, m in o) == P.degree() else None
    except (sp.PolynomialError, NotImplementedError):
        return None


def rational_power(f, x, names):
    """int_0^oo x^(a-1) R(x) log(x)^n dx = pi/sin(pi a) times the sum of the residues of (-z)^(a-1) R(z) (Titchmarsh, Theory of Functions, 3.123)"""
    c, a, n, ks = split(f, x)
    R = sp.Mul(*ks)
    if not ks or not R.is_rational_function(x):
        return None
    P, d = sp.fraction(sp.together(R))
    ps = poles(d, x)
    if ps is None:
        return None
    g = S.Zero
    for p, m in ps:
        if p == 0:
            return None
        h = sp.cancel(R * (x - p) ** m) * (-x) ** (s - 1)
        h = sp.diff(h, x, m - 1) if m > 1 else h
        g += h.subs(x, p) / sp.factorial(m - 1)
    M = pi / sin(pi * s) * g
    for _ in range(n):
        M = sp.diff(M, s)
    v = M.subs(s, a + 1)
    if v.has(S.NaN, S.ComplexInfinity):
        e = sp.Dummy('e')
        k = pi / sin(pi * s) * g
        try:
            with ck.limit(3.0, ck.Timeout):
                v = sp.series(k.subs(s, a + 1 + e), e, 0, n + 1).removeO()
                v = sp.expand(v).coeff(e, n) * sp.factorial(n)
        except (ck.Timeout, ValueError, TypeError, NotImplementedError, AttributeError):
            return None
    return c * v
