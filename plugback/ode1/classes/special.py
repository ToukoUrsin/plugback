"""Integrals outside the elementary range that turn up in separable and linear equations."""
import sympy as sp
from sympy import S, Rational, Wild
from .evalnum import hyp1f1, hyp2f1, ellipf

def power_exp_int(f, v):
    """x^a exp(c x^b): incomplete gamma function, DLMF 8.2 and 13.6.5, written with 1F1 so that it holds for either sign.
    x^a (1 + c x^b)^p: 2F1, DLMF 15.6"""
    f = sp.powsimp(sp.expand_power_base(f), combine='exp')
    a = S.Zero; ex = None; c0 = S.One; bin_ = None
    # proportional bases are one base
    bs = {}; rest = S.One
    for t in sp.Mul.make_args(f):
        b, k = t.as_base_exp()
        if t.has(v) and not isinstance(t, sp.exp) and b != v and b.is_Add and not k.has(v):
            u, P = sp.Poly(b, v).primitive() if b.is_polynomial(v) and not (b.free_symbols - {v}) else (S.One, b)
            u = sp.sympify(u); P = P.as_expr() if isinstance(P, sp.Poly) else P
            if P.could_extract_minus_sign() and k.is_Integer: P = sp.expand(-P); u = -u
            if True: pass
            bs[P] = bs.get(P, 0) + k; rest *= u ** k
        else: rest *= t
    f = rest
    for b, k in bs.items(): f *= b ** k
    for t in sp.Mul.make_args(f):
        if not t.has(v): c0 *= t; continue
        if isinstance(t, sp.exp):
            if ex is not None: return None
            ex = t.exp; continue
        b, k = t.as_base_exp()
        if b == v and not k.has(v): a += k; continue
        if bin_ is None and not k.has(v): bin_ = (b, k); continue
        return None
    def mono(u):
        c, m = u.as_independent(v, as_Add=False)
        b, k = m.as_base_exp()
        return (c, k) if b == v and not k.has(v) else None
    if ex is not None and bin_ is None:
        c1, e1 = sp.expand(ex).as_independent(v, as_Add=True)
        m = mono(e1)
        if not m: return None
        c, b = m
        s = sp.cancel((a + 1) / b)
        if s.is_Integer and s <= 0:
            z = c * v ** b
            n = int(1 - s)   # int x^a e^z = x^(a+1)/b * E_n(-z)*(-1)
            return -c0 * sp.exp(c1) * v ** (a + 1) / b * sp.expint(n, -z)
        return c0 * sp.exp(c1) * v ** (a + 1) / (a + 1) * hyp1f1(s, s + 1, c * v ** b)
    if bin_ is not None and ex is None:
        B, p = bin_
        c1, e1 = sp.expand(B).as_independent(v, as_Add=True)
        m = mono(e1)
        if not m or c1 == 0: return None
        c, b = m
        s = sp.cancel((a + 1) / b)
        if s.is_Integer and s <= 0: return None
        return c0 * v ** (a + 1) / (a + 1) * hyp2f1(-p, s, s + 1, -c * v ** b / c1) * c1 ** p if (c1.is_positive or p.is_Integer) else c0 * v ** (a + 1) / (a + 1) * hyp2f1(-p, s, s + 1, -c * v ** b / c1) * B ** p * (B / c1) ** (-p)
    return None

def two_point_int(f, v):
    """R^k with R = c (v-a)^m (v-b)^n: incomplete beta function as 2F1 (DLMF 8.17.7); the quotient of the two sides is locally constant"""
    c0 = S.One; ex = {}
    for t in sp.Mul.make_args(f):
        if not t.has(v): c0 *= t; continue
        b, k = t.as_base_exp()
        if k.has(v): return None
        for g in sp.Mul.make_args(sp.factor(sp.together(b))):
            if not g.has(v): continue
            bb, kk = g.as_base_exp()
            if not bb.is_polynomial(v): return None
            P = sp.Poly(bb, v)
            if P.degree() == 1: rs = {-P.all_coeffs()[1] / P.all_coeffs()[0]: 1}
            elif P.degree() == 2: rs = sp.roots(P)
            else: return None
            for r, m in rs.items(): ex[r] = ex.get(r, 0) + k * kk * m
    ex = {r: e for r, e in ex.items() if e != 0}
    extra = [r for r, e in ex.items() if e.is_Integer and e > 0]
    if len(ex) > 2 and len(ex) - len(extra) == 2:
        # polynomial numerator: expand it in powers of (v - a)
        (a, p), (b, q) = [t for t in sorted(ex.items(), key=lambda t: str(t[0])) if t[0] not in extra]
        N = S.One
        for r in extra: N *= (v - r) ** ex[r]
        base = f / N; tot = S.Zero; z = (v - a) / (b - a)
        co = sp.Poly(sp.expand(N.subs(v, v + a)), v).all_coeffs()[::-1]
        for j, c in enumerate(co):
            if c == 0: continue
            pj = p + j
            if pj == -1 or (pj.is_Integer and pj < 0): return None
            tot += c * base * (v - a) ** (j + 1) / (pj + 1) * (1 - z) ** (-q) * hyp2f1(-q, pj + 1, pj + 2, z)
        return tot
    if len(ex) != 2: return None
    (a, p), (b, q) = sorted(ex.items(), key=lambda t: str(t[0]))
    if p.is_Integer and p < 0: (a, p), (b, q) = (b, q), (a, p)
    if p.is_Integer and p < 0: return None
    z = (v - a) / (b - a)
    return f * (v - a) / (p + 1) * (1 - z) ** (-q) * hyp2f1(-q, p + 1, p + 2, z)

def elliptic_int(f, v):
    """const/sqrt(quartic or cubic with known roots): Legendre's first integral, DLMF 19.29 / Byrd-Friedman, through the
    Moebius map that sends three roots to 0, 1, oo; the factor sqrt(..)*sqrt(..) keeps the derivative right on every interval"""
    if f.is_rational_function(v): return None
    b = sp.factor(sp.together(sp.expand(sp.powdenest(1 / f ** 2)))); nu, de = sp.fraction(b)
    if de.has(v) or not nu.is_polynomial(v): return None
    P = sp.Poly(nu / de, v); d = P.degree(); c = 1
    if d not in (3, 4): return None
    rts = []
    for r, m in sp.roots(P).items(): rts += [r] * m
    if len(rts) != d or len(set(rts)) != d: return None
    if all(r.is_real for r in rts): rts.sort()
    # x -> s = (x-r1)(r2-r3)/((x-r3)(r2-r1)) sends r1,r2,r3 to 0,1,oo
    out = None
    r1, r2, r3 = rts[0], rts[1], rts[2]
    s = (v - r1) * (r2 - r3) / ((v - r3) * (r2 - r1))
    m = (r3 - (rts[3] if d == 4 else 0)) if False else None
    if d == 4:
        r4 = rts[3]; s4 = (r4 - r1) * (r2 - r3) / ((r4 - r3) * (r2 - r1))
    else:
        s4 = (r2 - r3) / (r2 - r1)
    k2 = 1 / s4
    F = 2 * ellipf(sp.asin(sp.sqrt(s)), k2)
    # dF = ds/ sqrt(s(1-s)(1-k2 s)); correct the constant (and the branch) by the quotient, which is locally constant
    ds = sp.diff(s, v)
    quot = sp.sqrt(s) * sp.sqrt(1 - s) * sp.sqrt(1 - k2 * s) / ds * f
    return c * F * quot
