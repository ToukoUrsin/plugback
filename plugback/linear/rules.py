"""Integrals that FriCAS leaves open but that have a short closed form in the SPEC functions."""
import sympy as sp
from sympy import S
from ..lang import SF


def gamma_rule(f, x):
    """int c x^a exp(b x^n): incomplete gamma function, DLMF 8.2"""
    c, r = sp.powsimp(sp.expand_power_base(f, force=True), force=True).as_independent(x, as_Add=False)
    a, b, n = S.Zero, None, None
    for t in sp.Mul.make_args(r):
        if isinstance(t, sp.exp) or (t.is_Pow and t.base is S.Exp1):
            g = sp.expand(t.args[0] if isinstance(t, sp.exp) else t.exp)
            k, m = g.as_independent(x, as_Add=False)
            bb, nn = m.as_base_exp()
            if bb != x or nn.has(x) or b is not None:
                return None
            b, n = k, nn
        else:
            bb, e = t.as_base_exp()
            if bb != x or e.has(x):
                return None
            a += e
    if b is None:
        return None
    s = sp.simplify((a + 1) / n)
    if s.is_integer and s > 0:
        return None                 # elementary
    z = -b * x ** n
    # x^(a+1) (z)^(-s): constant factor kept by hand so that it is right for x > 0 and by symmetry elsewhere
    return -c * x ** (a + 1) / n * z ** (-s) * SF['uppergamma'](s, z)


def exp_rational(f, x):
    """int exp(c x) R(exp(m x)): partial fractions in t = exp(m x) and 2F1(1, s; 1+s; t/p), DLMF 15.6"""
    I = S.ImaginaryUnit
    g = f.rewrite(sp.exp)
    g = sp.powsimp(sp.expand(g))
    # collect the exponents
    es = set()
    for t in g.atoms(sp.exp) | {p for p in g.atoms(sp.Pow) if p.base is S.Exp1}:
        u = sp.expand(t.args[0] if isinstance(t, sp.exp) else t.exp)
        k = u.coeff(x, 1)
        if sp.expand(u - k * x) != 0 and u.has(x) and sp.expand(u - k * x).has(x):
            return None
        es.add(k)
    if (g.has(x) and not es) or not es:
        return None
    # t = exp(m x): m from the denominators
    n, d = sp.fraction(sp.together(g))
    d = sp.powsimp(sp.expand(d))
    ks = [sum((sp.expand(u.args[0]).coeff(x, 1) for u in sp.Mul.make_args(t) if isinstance(u, sp.exp)), S.Zero) for t in sp.Add.make_args(d)]
    k0 = ks[0]
    d = sp.powsimp(sp.expand(d * sp.exp(-k0 * x)))
    n = sp.powsimp(sp.expand(n * sp.exp(-k0 * x)))
    de = set()
    for t in d.atoms(sp.exp):
        de.add(sp.expand(t.args[0]).coeff(x, 1))
    de.discard(S.Zero)
    if not de:
        return None
    m0 = next(iter(de))
    q = [sp.nsimplify(sp.simplify(k / m0)) for k in de]
    if not all(k.is_Rational for k in q):
        return None
    den = sp.ilcm(*[k.q for k in q]) if len(q) > 1 else q[0].q
    num = sp.igcd(*[int(k * den) for k in q]) if len(q) > 1 else abs(int(q[0] * den))
    m = m0 * sp.Rational(num, den)
    T = sp.Symbol('T_')
    d2 = sp.expand(d).replace(lambda u: isinstance(u, sp.exp), lambda u: T ** sp.simplify(sp.expand(u.args[0]).coeff(x, 1) / m) * sp.exp(sp.expand(u.args[0]).subs(x, 0)))
    if d2.has(x):
        return None
    tot = S.Zero
    for t in sp.Add.make_args(sp.expand(n)):
        c0, r = t.as_independent(x, as_Add=False)
        k = S.Zero
        for u in sp.Mul.make_args(r):
            if isinstance(u, sp.exp):
                w = sp.expand(u.args[0])
                k += w.coeff(x, 1)
                c0 *= sp.exp(w.subs(x, 0))
            elif u != 1:
                return None
        # int exp(k x)/d2(T)
        pf = sp.apart(1 / sp.factor(d2, extension=[I]) if True else 1 / d2, T)
        for h in sp.Add.make_args(pf):
            hn, hd = sp.fraction(sp.together(h))
            hp = sp.Poly(hd, T)
            hc = sp.Poly(hn, T)
            if hp.degree() == 0 or hc.degree() > 0:
                if hd.has(T) or not True:
                    return None
            if hp.degree() == 1:
                p = -hp.nth(0) / hp.nth(1)
                a = hn / hp.nth(1)
                if p == 0:
                    kk = k - m
                    tot += c0 * a * (x if sp.simplify(kk) == 0 else sp.exp(kk * x) / kk)
                    continue
                # a/(T-p) = -(a/p) sum (T/p)^j
                s = sp.simplify(k / m)
                if s.is_integer and s <= 0:
                    return None
                tot += -c0 * a / p * sp.exp(k * x) / k * SF['hyp2f1'](S.One, s, s + 1, sp.simplify(1 / p) * sp.exp(m * x))
            elif hp.degree() == 0:
                tot += c0 * h * (x if k == 0 else sp.exp(k * x) / k)
            else:
                b, e = hd.as_independent(T, as_Add=False)[1].as_base_exp()
                if b == T and e.is_Integer:
                    kk = k - e * m
                    tot += c0 * h * T ** e * (x if sp.simplify(kk) == 0 else sp.exp(kk * x) / kk)
                else:
                    return None
    return None if tot.has(T) else tot


def extra(f, x):
    for r in (gamma_rule, exp_rational):
        try:
            g = r(f, x)
        except Exception:
            g = None
        if g is not None:
            yield g
