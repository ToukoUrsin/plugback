"""Elliptic integrals: int B(t)/y dt with y^2 = kappa P(t), P squarefree of degree 3 or 4 that splits into linear factors, letters allowed.

Legendre's reduction. A Moebius function u of t takes four zeros of P (one may be at infinity) to 0, oo, 1, 1/m; with s^2 = u
        dt/y = C ds/((1 - s^2)(1 - m s^2))^(1/2),        C locally constant,
B becomes a rational function of s^2, and partial fractions with the recurrences of Byrd and Friedman (Handbook of Elliptic Integrals, 1971,
310-341; DLMF 19.7, 19.14, 19.25) leave F, E and Pi. For even P and B the map is u = t^2/alpha.
C is kept as a product of roots, so that the derivative is right on every interval and for every sign of the letters (the device of Rubi's rules
for elliptic integrands, section 1.2 of its rule book; MIT, see the file NOTICE)."""
import itertools
import sympy as sp
from sympy import S, oo


class Fail(Exception):
    pass


F_, E_, P_ = sp.elliptic_f, sp.elliptic_e, sp.elliptic_pi


def linear_factors(P, t, deg=2):
    """[(root, multiplicity)] of a polynomial, quadratic factors by square roots"""
    o = []
    for f, k in sp.factor_list(P, t)[1]:
        p = sp.Poly(f, t)
        if p.degree() == 1:
            a, b = p.all_coeffs()
            o.append((sp.cancel(-b / a), k))
        elif p.degree() == 2:
            a, b, c = p.all_coeffs()
            r = sp.sqrt(sp.factor(sp.expand(b * b - 4 * a * c)))
            o += [(sp.expand((-b + r) / (2 * a)), k), (sp.expand((-b - r) / (2 * a)), k)]
        elif deg > 2 and p.degree() == 4 and p.coeff_monomial(p.gen) == 0 and p.coeff_monomial(p.gen ** 3) == 0:
            a, b, c = p.coeff_monomial(p.gen ** 4), p.coeff_monomial(p.gen ** 2), p.coeff_monomial(1)
            r = sp.sqrt(sp.factor(sp.expand(b * b - 4 * a * c)))
            o += [(e * sp.sqrt(sp.cancel((-b + q * r) / (2 * a))), k) for q in (1, -1) for e in (1, -1)]
        elif p.degree() == 3 and not p.free_symbols_in_domain:
            rs = sp.roots(p)
            if sum(rs.values()) != 3 or any(r.count_ops() > 30 for r in rs):
                raise Fail
            o += [(r, k) for r in rs]
        else:
            raise Fail
    return o


class Legendre:
    """int G(u) ds/D, u = s^2, D = ((1-u)(1-mu))^(1/2): (algebraic part A(u) with s*D*A the function, {'F': , 'E': , p: coefficient of Pi(1/p)})"""

    def __init__(self, m):
        self.m, self.J = sp.cancel(m), {}

    def powers(self, k):
        """int u^k: (A, F, E)"""
        m = self.m
        if (k,) in self.J:
            return self.J[(k,)]
        if k == 0:
            r = (S.Zero, S.One, S.Zero)
        elif k == 1:
            r = (S.Zero, 1 / m, -1 / m)
        else:
            u = U
            a, b = self.powers(k - 1), self.powers(k - 2)
            d = m * (2 * k - 1)
            r = tuple(sp.cancel(((1 + m) * (2 * k - 2) * p - (2 * k - 3) * q) / d) for p, q in zip(a, b))
            r = (sp.expand(r[0] + u ** (k - 2) / d), r[1], r[2])
        self.J[(k,)] = r
        return r

    def pole(self, p, n):
        """int (u-p)^(-n): (A, F, E, Pi)"""
        if (p, n) in self.J:
            return self.J[(p, n)]
        m, v = self.m, sp.Dummy('v')
        if n <= 0:                                                      # polynomial in u
            A = [S.Zero] * 4
            for (k,), c in sp.Poly(sp.expand((U - p) ** (-n)), U).terms():
                q = self.powers(k)
                for i in range(3):
                    A[i] += c * q[i]
            return tuple(A)
        u = v + p
        R = (1 - u) * (1 - m * u)
        Ru = -(1 + m) + 2 * m * u

        def step(n):                                                    # d/ds [s D/(u-p)^n] = sum c_i (u-p)^(i-n-1) / D
            q = sp.Poly(sp.expand((R + u * Ru) * v - 2 * n * u * R), v)
            return [sp.cancel(q.coeff_monomial(v ** i)) for i in range(4)]
        special = zero(sp.cancel(p * (1 - p) * (1 - m * p)))
        if not special and n == 1:
            r = (S.Zero, S.Zero, S.Zero, -1 / p)
        else:
            j = n if special else n - 1                                 # which derivative brings (u-p)^(-n) as its lowest term
            c = step(j)
            low = 1 if special else 0
            o = [U_POLE(p) ** j, S.Zero, S.Zero, S.Zero]
            for i in range(low + 1, 4):
                if c[i] != 0:
                    q = self.pole(p, j + 1 - i)
                    o = [a - c[i] * b for a, b in zip(o, q)]
            r = tuple(a / c[low] if k == 0 else sp.cancel(a / c[low]) for k, a in enumerate(o))
        self.J[(p, n)] = r
        return r


U = sp.Symbol('u_')


def U_POLE(p):
    return 1 / (U - p)


def zero(e):
    if e == 0:
        return True
    return sp.simplify(e) == 0 if e.count_ops() < 60 else False


def legendre(G, m):
    """{'A': rational in U, 'F': c, 'E': c, 'P': {n: c}} for int G(U) ds/D"""
    G = sp.cancel(sp.together(G))
    n, d = sp.fraction(G)
    L = Legendre(m)
    out = {'A': S.Zero, 'F': S.Zero, 'E': S.Zero, 'P': {}}

    def put(c, q, p=None):
        out['A'] += c * q[0]
        out['F'] += c * q[1]
        out['E'] += c * q[2]
        if len(q) > 3 and q[3] != 0:
            out['P'][1 / p] = out['P'].get(1 / p, 0) + c * q[3]
    if not d.has(U):
        for (k,), c in sp.Poly(sp.expand(n / d), U).terms():
            put(c, L.powers(k))
        return out
    q, r = sp.div(sp.Poly(n, U), sp.Poly(d, U))
    for (k,), c in q.terms():
        if c != 0:
            put(c, L.powers(k))
    lc = sp.Poly(d, U).LC()
    ps = linear_factors(d, U)
    r = r.as_expr() / lc
    for p, k in ps:                                                     # principal part at p by Taylor's formula
        h = r / sp.Mul(*[(U - q) ** j for q, j in ps if q != p])
        for i in range(k):
            c = sp.cancel(sp.together(h.subs(U, p))) / sp.factorial(i)
            if c != 0:
                put(sp.radsimp(c) if c.count_ops() < 100 else c, L.pole(p, k - i), p)
            if i < k - 1:
                h = sp.diff(h, U)
    return out


def maps(roots, even, score):
    """(u(t), m, [e1..e4]) for the orders of the four zeros, best score first"""
    o = []
    t = T
    for e1, e2, e3, e4 in itertools.permutations(roots):
        if e1 == oo:
            continue
        if e2 == oo:
            k = 1 / (e3 - e1)
            u, m = k * (t - e1), (e3 - e1) / (e4 - e1)
        elif e3 == oo:
            u, m = (t - e1) / (t - e2), (e4 - e2) / (e4 - e1)
        elif e4 == oo:
            k = (e3 - e2) / (e3 - e1)
            u, m = k * (t - e1) / (t - e2), 1 / k
        else:
            k = (e3 - e2) / (e3 - e1)
            u, m = k * (t - e1) / (t - e2), (e3 - e1) * (e4 - e2) / ((e3 - e2) * (e4 - e1))
        o.append((score(u, m), len(o), u, m))
    if even is not None:
        a, b = even
        for a, b in ((a, b), (b, a)):
            o.append((score(t ** 2 / a, a / b) - 2, len(o), t ** 2 / a, a / b))
    o.sort(key=lambda q: q[:2])
    return o


T = sp.Symbol('t_')


def integrate(B, P, y, tx, score, phi=None, tries=3):
    """candidates for int B(T)/y dT, y^2 = kappa*P(T), y and tx trees in x (T = tx(x)). phi: tree with sin(phi)^2 = u for a certain map, given as
    {u(T): (phi, sin(phi)cos(phi), cos(phi))}. Yields trees in x"""
    P = sp.Poly(P, T)
    d = P.degree()
    rs = linear_factors(P.as_expr(), T, 4)
    if any(k > 1 for _, k in rs) or d not in (3, 4):
        raise Fail
    roots = [r for r, _ in rs] + ([oo] if d == 3 else [])
    even = None
    if d == 4 and P.coeff_monomial(T) == 0 and P.coeff_monomial(T ** 3) == 0 and sp.cancel(B - B.subs(T, -T)) == 0:
        a, b, c = P.coeff_monomial(T ** 4), P.coeff_monomial(T ** 2), P.coeff_monomial(1)
        sq = dict.fromkeys(sp.cancel(sp.expand(r ** 2)) for r in roots)
        if len(sq) == 2:
            even = tuple(sq)
        else:
            q = sp.sqrt(sp.factor(b * b - 4 * a * c))
            even = ((-b + q) / (2 * a), (-b - q) / (2 * a))
    L = maps(roots, even, score)
    if phi:
        ks = list(phi)
        L.sort(key=lambda q: not any(sp.cancel(q[2] - k) == 0 for k in ks))
    done = 0
    for _, _, u, m in L:
        if done >= tries:
            return
        done += 1
        m = sp.cancel(sp.together(m)) if not m.has(sp.sqrt) else sp.radsimp(sp.together(m)) if m.count_ops() < 60 else m
        try:
            yield one(B, P.as_expr(), y, tx, u, m, phi, even)
        except (Fail, ZeroDivisionError, sp.PolynomialError, NotImplementedError):
            continue


def one(B, P, y, tx, u, m, phi, even):
    sq = sp.cancel(u - u.subs(T, -T)) == 0 and u.is_polynomial(T)
    if sq:                                                              # u = T^2/a
        a = sp.cancel(T ** 2 / u)
        s = T / sp.sqrt(a)
        G = sp.expand(sp.cancel(B))
        n, d = sp.fraction(sp.cancel(B))
        z = sp.Dummy('z')
        G = (sp.expand(n).subs(T ** 2, z) if n.has(T) else n) / (sp.expand(d).subs(T ** 2, z) if d.has(T) else d)
        n, d = (sp.Poly(q, T) for q in sp.fraction(sp.cancel(B)))
        if any(k[0] % 2 for k in n.monoms()):
            n, d = n * sp.Poly(T, T), d * sp.Poly(T, T)
        if any(k[0] % 2 for k in n.monoms() + d.monoms()):
            raise Fail
        G = sum(c * (a * U) ** (k // 2) for (k,), c in n.terms()) / sum(c * (a * U) ** (k // 2) for (k,), c in d.terms())
        du = None
        ds = 1 / sp.sqrt(a)                                             # ds/dt
        C = sp.sqrt(1 - u) * sp.sqrt(1 - m * u) / (Y * ds)
        alg = lambda A: A * s * (1 - u) * (1 - m * u) / (Y * ds)        # s D A(u) C with D C = D^2/(y s')
    else:
        inv = sp.solve(sp.numer(sp.together(u - U)), T)
        if len(inv) != 1:
            raise Fail
        G = B.subs(T, inv[0])
        du = sp.cancel(sp.diff(u, T))
        s = sp.sqrt(u)
        C = 2 * sp.sqrt(u) * sp.sqrt(1 - u) * sp.sqrt(1 - m * u) / (du * Y)
        alg = lambda A: A * 2 * u * (1 - u) * (1 - m * u) / (du * Y)
    r = legendre(G, m)
    A = r['A'].subs(U, u)
    alg = sp.factor(sp.cancel(sp.together(alg(A)))) if A != 0 else S.Zero
    ang = sp.asin(s)
    if phi:
        for k, (p, sc, cs) in phi.items():                              # u = sin(p)^2 exactly
            if sp.cancel(u - k) == 0:
                ang = p
                C = sc * 2 * sp.sqrt(1 - m * u) / (du * Y) if not sq else cs * sp.sqrt(1 - m * u) / (Y * ds)
    D = simple(1 - m * u)
    C = C.xreplace({sp.sqrt(1 - m * u): sp.sqrt(D)})
    back = lambda e: e.xreplace({Y: y}).subs(T, tx)
    f, e = (sp.factor_terms(sp.cancel(sp.together(r[k]))) if r[k].count_ops() < 400 else r[k] for k in 'FE')
    tot = f * F_(ang, m) + e * E_(ang, m) + sum(c * P_(n, ang, m) for n, c in r['P'].items())
    return back(alg) + back(C) * back(tot)


Y = sp.Symbol('y_')


def simple(e):
    n, d = sp.fraction(sp.cancel(sp.together(e)))
    return sp.factor_terms(n) / sp.factor_terms(d)
