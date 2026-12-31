"""y'' = g(y) with y(x0) = y0, y'(x0) = v0: the solution written down from the start values, for every x where it exists.

y'^2 = f(y) = v0^2 + 2 int_(y0)^y g.
    f of degree 3 or 4      Weierstrass' formula through the point (Whittaker, Watson, A Course of Modern Analysis, 20.6); when the discriminant is
                            zero the P-function is elementary (DLMF 23.10, limits of 23.6.5)
    g = A sin(k y + d)      the pendulum: u/2 = asin(k sn) below the top, the amplitude am above it (DLMF 22.16(i), 22.19(i)); am without jumps from
                            am(w) = t + atan((sn cos t - cn sin t)/(cn cos t + sn sin t)), t = pi w/(2 K)
    g = A exp(k y)          exp(-k y/2) solves a linear equation (Liouville 1853)
    g = c/y^3               y^2 is a polynomial of degree 2 (Ermakov 1880)
All of it is tested along the solution afterwards (follow.py)."""
import mpmath as mp
import sympy as sp

from ..lang import NATIVE
from ..nums import ERR

H = sp.S.Half


def number(e):
    v = sp.N(e, 40)
    return v if v.is_real else None


def solve(g, y, x, x0, y0, v0):
    """list of candidates y(x)"""
    z = x - x0
    if sp.simplify(g.subs(y, y0)) == 0 and v0 == 0:
        return [y0]
    out = []
    for way in (polynomial, circular, exponential, cube, inverse_square):
        r = way(g, y, z, sp.sympify(y0), sp.sympify(v0))
        if r is not None:
            out += r if isinstance(r, list) else [r]
    return out


def energy(g, y, y0, v0):
    G = sp.integrate(sp.expand(2 * g), y)
    return sp.expand(G - G.subs(y, y0) + v0 ** 2)


def polynomial(g, y, z, y0, v0):
    if not g.is_polynomial(y) or not 2 <= sp.degree(sp.expand(g), y) <= 3:
        return None
    f = energy(g, y, y0, v0)
    q = sp.Poly(f, y)
    c = [q.coeff_monomial(y ** i) for i in range(5)]
    a0, a1, a2, a3, a4 = c[4], c[3] / 4, c[2] / 6, c[1] / 4, c[0]
    g2 = sp.simplify(a0 * a4 - 4 * a1 * a3 + 3 * a2 ** 2)
    g3 = sp.simplify(a0 * a2 * a4 + 2 * a1 * a2 * a3 - a2 ** 3 - a0 * a3 ** 2 - a1 ** 2 * a4)
    D = [sp.simplify(sp.diff(f, y, k).subs(y, y0)) for k in range(5)]
    if sp.simplify(g2 ** 3 - 27 * g3 ** 2) == 0:
        w = sp.Symbol('_w')
        if g2 == 0:
            P = 1 / w ** 2
        else:
            A = sp.cbrt(sp.Abs(g3)) / 2 if number(g3) is None else sp.nsimplify(sp.root(sp.Abs(g3) / 8, 3))
            s = number(g3)
            if s is None:
                return None
            P = A + 3 * A / sp.sinh(sp.sqrt(3 * A) * w) ** 2 if s < 0 else -A + 3 * A / sp.sin(sp.sqrt(3 * A) * w) ** 2
        e = form(P, sp.diff(P, w), D, y0, v0).subs(w, z)
        o = []
        for t in (sp.simplify, sp.factor):
            try:
                o.append(t(sp.simplify(e.rewrite(sp.exp)) if e.has(sp.sinh) else e))
            except (ValueError, TypeError, NotImplementedError, sp.PolynomialError):
                pass
        return o + [e]
    P, Q = NATIVE['weierstrassp'](z, g2, g3), NATIVE['weierstrasspprime'](z, g2, g3)
    return [form(P, Q, D, y0, v0)]


def form(P, Q, D, y0, v0):
    f0, f1, f2, f3, f4 = D
    R = P - f2 / 24
    if f0 == 0:
        return y0 + f1 / 4 / R
    return y0 + (-v0 * Q + f1 / 2 * R + f0 * f3 / 24) / (2 * R ** 2 - f0 * f4 / 48)


def am(w, m):
    """the amplitude for 0 < m < 1, or m < 0, without jumps"""
    t = sp.pi * w / (2 * sp.elliptic_k(m))
    s, c = NATIVE['jacobisn'](w, m), NATIVE['jacobicn'](w, m)
    return t + sp.atan((s * sp.cos(t) - c * sp.sin(t)) / (c * sp.cos(t) + s * sp.sin(t)))


def circular(g, y, z, y0, v0):
    c, r = sp.expand_mul(g).as_independent(y, as_Add=False)
    if not isinstance(r, (sp.sin, sp.cos)):
        return None
    k = sp.diff(r.args[0], y)
    if k.has(y) or k == 0:
        return None
    u = r.args[0] + (sp.pi / 2 if isinstance(r, sp.cos) else 0)     # g = c sin(u)
    B = sp.simplify(c * k)                                      # u'' = B sin u
    s = number(B)
    if s is None:
        return any_size(B, u, k, y, z, y0, v0)
    d = sp.simplify(u - k * y)
    if s > 0:
        d = d - sp.pi                                           # from the lowest point: u'' = -|B| sin u
        B = -B
    B = -B
    p0, w0 = sp.simplify((k * y0 + d) / 2), k * v0 / 2          # p = u/2
    v = number(p0)
    if v is None or number(w0) is None:
        return None
    n = int(mp.nint(mp.mpf(str(v)) / mp.pi))
    q0 = p0 - n * sp.pi
    E = sp.simplify(w0 ** 2 + B * sp.sin(q0) ** 2)
    sg = 1 if number(w0) >= 0 else -1
    t = sg * z
    e = number(E - B)
    if abs(e) < 1e-30:
        p = 2 * sp.atan(sp.exp(sp.sqrt(B) * t) * sp.tan(q0 / 2 + sp.pi / 4)) - sp.pi / 2 if sg > 0 else -2 * sp.atan(sp.exp(-sp.sqrt(B) * t * -1) * sp.tan(-q0 / 2 + sp.pi / 4)) + sp.pi / 2
    elif e < 0:
        h = sp.sqrt(sp.simplify(E / B))
        a = sp.simplify(sp.sin(q0) / h)
        F = sp.S.Zero if a == 0 else sp.elliptic_k(h ** 2) * a if a in (1, -1) else sp.elliptic_f(sp.asin(a), h ** 2)
        p = sp.asin(h * NATIVE['jacobisn'](sp.sqrt(B) * z * sg + F, h ** 2)) if a not in (1, -1) else sp.asin(h * NATIVE['jacobisn'](sp.sqrt(B) * z + F, h ** 2))
    else:
        if s > 0:                                               # over the top: count from the angle of the equation itself
            d, n = d + sp.pi, 0
            q0 = sp.simplify((k * y0 + d) / 2)
            n = int(mp.nint(mp.mpf(str(number(q0))) / mp.pi))
            q0, B = q0 - n * sp.pi, -B
            E = sp.simplify(w0 ** 2 + B * sp.sin(q0) ** 2)
        m = sp.simplify(B / E)
        F = sp.S.Zero if q0 == 0 else sp.elliptic_f(q0, m)
        p = am(sp.sqrt(E) * z * sg + F, m)
    return sp.expand_mul((2 * (p + n * sp.pi) - d) / k)


def any_size(B, u, k, y, z, y0, v0):
    """u'' = B sin u with letters in it: p = u/2 turns over the top for m < 1 and swings back for m > 1 (cn(w, m) = dn(sqrt(m) w, 1/m) > 0); one text for both"""
    p0, w0 = sp.simplify(u.subs(y, y0) / 2), sp.simplify(k * v0 / 2)
    v = number(p0)
    if v is None or w0 == 0:
        return None
    n = int(mp.nint(mp.mpf(str(v)) / mp.pi))
    q0 = p0 - n * sp.pi
    E = sp.simplify(w0 ** 2 - B * sp.sin(q0) ** 2)
    m = sp.simplify(-B / E)
    w = sp.sqrt(E) * z * sp.sign(w0) + (sp.S.Zero if q0 == 0 else sp.elliptic_f(q0, m))
    re = sp.Function('re')                              # real values, but some programs carry a zero imaginary part
    p = sp.atan2(re(NATIVE['jacobisn'](w, m)), re(NATIVE['jacobicn'](w, m))) + 2 * sp.pi * sp.Piecewise((sp.floor(re(w / (4 * sp.elliptic_k(m))) + H), m < 1), (0, True))
    d = sp.simplify(u - k * y)
    return (2 * (p + n * sp.pi) - d) / k


def exponential(g, y, z, y0, v0):
    c, r = sp.powsimp(sp.expand_mul(g)).as_independent(y, as_Add=False)
    if not isinstance(r, sp.exp):
        return None
    k = sp.diff(r.args[0], y)
    if k.has(y) or k == 0:
        return None
    A = c * sp.exp(r.args[0] - k * y)
    C = sp.simplify(v0 ** 2 - 2 * A / k * sp.exp(k * y0))
    q = sp.simplify(k ** 2 * C / 4)
    s = number(q)
    b = k * v0 / 2
    if q == 0:
        w = 1 - b * z
    elif s is not None and s < 0:
        l = sp.sqrt(-q)
        w = sp.cos(l * z) - b * sp.sin(l * z) / l
    else:
        l = sp.sqrt(q)
        w = sp.cosh(l * z) - b * sp.sinh(l * z) / l
    return y0 - 2 / k * sp.log(w)


P_ = sp.Symbol('_p')


def inverse_square(g, y, z, y0, v0):
    """y'' = k/y^2, the radial Kepler problem: y and x by one parameter that runs through the turning point (Landau, Lifshitz, Mechanics, 15): with
    h = y'^2 + 2 k/y: y = (k/h)(1 + s cosh p), x = x0 + ((k/h)(p + s sinh p) - ..)/sqrt(h) for h > 0; cos and sin for h < 0"""
    k = sp.simplify(g * y ** 2)
    if k.has(y) or number(k) is None or number(y0) is None or number(v0) is None or number(y0) == 0:
        return None
    x0 = -z.subs([(s, 0) for s in z.free_symbols])
    h = sp.simplify(v0 ** 2 + 2 * k / y0)
    a = number(h)
    if abs(a) < 1e-30:                                      # y^(3/2) is linear in x
        s, r = 1 if number(y0) > 0 else -1, 1 if number(v0) > 0 else -1
        w = sp.Abs(y0) ** sp.Rational(3, 2) + s * r * sp.Rational(3, 2) * sp.sqrt(2 * sp.Abs(k)) * z
        return [s * w ** sp.Rational(2, 3)] if v0 != 0 else None
    A = k / h
    c = sp.simplify(y0 / A - 1)                              # s cosh p0 or cos p0
    n = number(c)
    if a > 0:
        s = 1 if n > 0 else -1
        X = lambda p: (A * p + s * A * sp.sinh(p)) / sp.sqrt(h)
        Y = A * (1 + s * sp.cosh(P_))
        p0 = sp.acosh(s * c)
    else:
        X = lambda p: (A * (p + sp.sin(p))) / sp.sqrt(-h)
        Y = A * (1 + sp.cos(P_))
        p0 = sp.acos(c)
    # y dp/dx = +-sqrt(|h|) with the sign that X has: v0 decides the side of p0
    d = sp.diff(Y, P_) / sp.diff(X(P_), P_)
    if v0 != 0 and p0 != 0 and sp.sign(number(d.subs(P_, p0))) != sp.sign(number(v0)):
        p0 = -p0
    return [('curve', sp.simplify(x0 - X(p0)) + X(P_), Y)]


def cube(g, y, z, y0, v0):
    c = sp.simplify(g * y ** 3)
    if c.has(y) or y0 == 0:
        return None
    s = number(y0)
    if s is None:
        return None
    return (1 if s > 0 else -1) * sp.sqrt(sp.expand(y0 ** 2 + 2 * y0 * v0 * z + sp.simplify(v0 ** 2 + c / y0 ** 2) * z ** 2))
