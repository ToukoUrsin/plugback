"""The same solution space in functions that go through the point where the argument of a Bessel, Whittaker or Kummer function is zero.

sqrt(x) J_(1/4)(x^2/2) solves y'' + x^2 y = 0 only for x > 0; x 0F1(;5/4; -x^4/16) is the same function there and solves it everywhere.
DLMF 10.2.2, 10.25.2 (Bessel functions by 0F1), 13.14.2 (Whittaker by 1F1), 13.2.4 (the second solution of Kummer's equation), 12.7.12-14 (parabolic cylinder)."""
import sympy as sp

from ..lang import SF, word

BESSEL = {'besselj': -1, 'bessely': -1, 'hankel1': -1, 'hankel2': -1, 'besseli': 1, 'besselk': 1}
WHITTAKER = ('whittakerm', 'whittakerw')
KUMMER = ('hyp1f1', 'hyperu')
ALL = tuple(BESSEL) + WHITTAKER + KUMMER


def power(z, x):
    """(c, a, q) with z = c (x - a)^q, or None"""
    z = sp.expand(z)
    if not z.is_polynomial(x):
        c, r = z.as_independent(x, as_Add=False)
        b, q = r.as_base_exp()
        return (c, sp.S.Zero, q) if b == x and q.is_Rational and q > 0 else None
    p = sp.Poly(z, x)
    q = p.degree()
    if q < 1:
        return None
    c = p.LC()
    a = sp.cancel(-p.coeff_monomial(x ** (q - 1)) / (q * c))
    return (c, a, sp.Integer(q)) if sp.expand(c * (x - a) ** q - z) == 0 else None


def split(b, x):
    """(prefactor, name, parameters, argument) of a product with one special function"""
    f = [t for t in sp.Mul.make_args(b) if t.has(x) and t.args and word(t)[0] in ALL and t.is_Function]
    rest = sp.Mul(*[t for t in sp.Mul.make_args(b) if t not in f])
    if len(f) != 1 or any(g.has(x) and word(g)[0] in SF for g in rest.atoms(sp.Function) if g.args):
        return None
    n, a = word(f[0])
    return rest, n, a[:-1], a[-1]


def spread(e, x, a):
    """(r, rest) with e = (x - a)^r rest up to a constant, rest without a power of x - a"""
    r, o, L = sp.S.Zero, [], sp.expand(x - a)
    for t in sp.Mul.make_args(sp.powsimp(sp.powdenest(e, force=True), force=True)):
        b, k = t.as_base_exp()
        if isinstance(t, sp.exp) or not t.has(x):
            o.append(t)
            continue
        z = power(b, x) if b.is_polynomial(x) else None
        if z and sp.expand(z[1] - a) == 0 and not k.has(x):
            r += z[2] * k
        else:
            o.append(t)
    return r, sp.Mul(*o)


def gammas(e, x):
    """incomplete gamma functions of c x^q by Kummer's function, which is regular at 0: Gamma(a, z) = Gamma(a) - z^a/a 1F1(a; a + 1; -z) (DLMF 8.5.1);
    the constant is left out, so the caller must test the result"""
    out = sp.S.Zero
    for t in sp.Add.make_args(sp.expand_mul(e)):
        f = [u for u in sp.Mul.make_args(t) if u.args and u.has(x) and u.is_Function and word(u)[0] in ('uppergamma', 'lowergamma')]
        if len(f) != 1:
            if any(g.args and word(g)[0] in ('uppergamma', 'lowergamma') and g.has(x) for g in t.atoms(sp.Function)):
                return None
            out += t
            continue
        n, (a, z) = word(f[0])
        w = power(z, x)
        if w is None or a.has(x) or a.is_integer and a <= 0:
            return None
        c, s, q = w
        r, rest = spread(t / f[0], x, s)
        k = sp.nsimplify(sp.expand(r + q * a))
        if not k.is_Integer or k < 0:
            return None
        # the constant factor from the numbers: rest * z^a without its power of x - s, on the side x > s
        v = sp.simplify(sp.powdenest((t / f[0] * z ** a / (x - s) ** k).subs(x, s + sp.Dummy('d', positive=True)), force=False))
        g = [d for d in v.free_symbols if isinstance(d, sp.Dummy)]
        if any(v.has(d) for d in g):
            v = v.subs({d: x - s for d in g})
        out += (-1 if n == 'uppergamma' else 1) * v * (x - s) ** k / a * SF['hyp1f1'](a, a + 1, -z)
    return out


def regular(basis, cs, x):
    """another basis, or None when this is no case for it"""
    if len(basis) != 2 or len(cs) != 3:
        return None
    s = [split(b, x) for b in basis]
    if any(t is None for t in s):
        return None
    P, n, par, z = s[0]
    w = power(z, x)
    if w is None:
        return None
    c, a, q = w
    for k in (0, 1):                                    # an ordinary point?
        v = sp.limit(sp.cancel(sp.together(cs[k] / cs[2])), x, a) if not cs[2].subs(x, a).is_nonzero else (cs[k] / cs[2]).subs(x, a)
        if v.has(sp.oo, sp.zoo, sp.nan):
            return None
    r, P0 = spread(P, x, a)
    L, one = x - a, sp.S.One
    if n in BESSEL:
        nu = par[0]
        Z = BESSEL[n] * sp.expand(z ** 2) / 4
        two = [(nu, SF['hyp0f1'](1 + nu, Z), one), (-nu, SF['hyp0f1'](1 - nu, Z), one)]
    elif n in WHITTAKER:
        k, m = par
        two = [(sp.S.Half + s * m, SF['hyp1f1'](sp.S.Half + s * m - k, 1 + 2 * s * m, z), sp.exp(-z / 2)) for s in (1, -1)]
    else:
        A, B = par
        two = [(sp.S.Zero, SF['hyp1f1'](A, B, z), one), (1 - B, SF['hyp1f1'](A - B + 1, 2 - B, z), one)]
    out = []
    for e, f, g in two:
        t = sp.nsimplify(sp.expand(r + q * e))
        if not t.is_Integer or t < 0 or any(p.is_Integer and p <= 0 for p in f.args[:-1][-1:]):
            return None
        out.append(L ** t * sp.powsimp(P0 * g) * f)
    return sorted(out, key=lambda b: b.has(L) and sp.count_ops(b))
