"""Rational functions of one generator with symbolic constants, and the pieces every rule builds its answer from.
Hermite reduction, Rothstein-Trager (Bronstein, Symbolic Integration I, 2005, sec. 2.2 to 2.5); quartics over a quadratic
extension by the resolvent cubic (Descartes; van der Waerden, Algebra I, sec. 64); otherwise a sum over the roots."""
from fractions import Fraction
from math import gcd
import sympy as sp
from sympy import S
from . import _num as N
from ._field import El, up, up_add, up_neg, up_scale, up_mul, up_divmod, up_gcd, up_inv, up_diff, up_el

try:
    from ..lang import rootsum
except ImportError:
    class rootsum(sp.Function):
        """rootsum(p(t), t, g(t)): sum of g over the roots of p"""
        nargs = 3

        @classmethod
        def eval(cls, p, t, g):
            return None

        @property
        def free_symbols(self):
            return (self.args[0].free_symbols | self.args[2].free_symbols) - {self.args[1]}

        def _eval_derivative(self, s):
            p, t, g = self.args
            if p.has(s):
                return sp.Function._eval_derivative(self, s)
            return rootsum(p, t, sp.diff(g, s))


class NotDone(Exception):
    """this rule has no answer"""


class Res:
    """an antiderivative: element g plus pieces whose derivatives add up to the element s"""

    def __init__(self, F, g=None, s=None, pieces=()):
        self.F, self.g, self.s, self.pieces = F, F.zero if g is None else g, F.zero if s is None else s, list(pieces)
        self.left = []                      # trees whose integral is still to be found (only when F.partial is set)

    def add(self, o):
        self.g, self.s = self.g + o.g, self.s + o.s
        self.pieces += o.pieces
        self.left += o.left
        return self

    def scale(self, c):
        """times a constant element"""
        self.g, self.s = self.g * c, self.s * c
        self.pieces = [(p[0], p[1] * c) + tuple(p[2:]) for p in self.pieces]
        self.left = [self.F.to_expr(c) * t for t in self.left]
        return self

    def tree(self, alt=0):
        F = self.F
        o = [trees(F, self.g)]
        for p in pairs(F, merge(F, self.pieces)):
            o.append(piece_tree(F, p, alt))
        return sp.Add(*o)


def merge(F, ps):
    """equal logarithms together"""
    o = []
    for p in ps:
        for i, q in enumerate(o):
            if p[0] == q[0] and p[0] != 'tree' and len(p) == len(q) and all(a == b for a, b in zip(p[2:], q[2:])):
                o[i] = (p[0], p[1] + q[1]) + tuple(p[2:])
                break
        else:
            o.append(p)
    return [p for p in o if p[0] == 'tree' or p[1]]


def trees(F, a):
    """an element as a sum: polynomial part term by term, the rest over its denominator"""
    if not a:
        return S.Zero
    if a.d.is_constant() or not F.pused(a.d):
        us = F.used(a)
        if not us:
            return F.to_expr(a)
        parts = {}
        for m, c in a.n.to_dict().items():
            parts.setdefault(tuple(m[i] for i in us), {})[m] = c
        if len(parts) <= 8:
            return sp.Add(*[F.to_expr(El(F, F.ctx.from_dict(d), a.d)) for d in parts.values()])
    return F.to_expr(a)


def sgn(F, m):
    """sign of a constant: 1, -1 or None"""
    r = m.rat()
    if r is not None:
        return 1 if r > 0 else -1
    k = ('sgn', m)
    if k not in F.memo:
        e = F.to_expr(m)
        s = N.sign_of(e, F.x, F.assume)
        if s is None and F.real is not None:                 # where the integrand is real it may have one sign
            a, b, o = F.real.signs(e)
            s = 1 if a > 2 and not b + o else -1 if b > 2 and not a + o else None
        F.memo[k] = s
    return F.memo[k]


def positive_share(F, e):
    """is e more often positive than negative at real points?"""
    if F.real is not None:
        p, q, o = F.real.signs(e)
        if p + q:
            return p >= q
    pts = N.Points(e, F.x, F.assume, seed=5, n=9)
    p = q = 0
    for i in range(9):
        v = pts.f(i, e, 53)
        if v is not None and v.imag.contains(0):
            if v.real > 0:
                p += 1
            elif v.real < 0:
                q += 1
    return p >= q


def looks_negative(F, m):
    """for constants whose sign is not known: -4*p counts as negative"""
    return m.n.leading_coefficient() * m.d.leading_coefficient() < 0


def piece_tree(F, p, alt=0):
    k, c = p[0], p[1]
    if k == 'tree':
        return F.to_expr(c) * p[2]
    if k == 'log':
        return F.to_expr(c) * log_tree(F, p[2])
    if k == 'one':
        L = sum_tree(F, p[2].n) / F.to_expr(El(F, p[2].d))
        if not positive_share(F, L):
            L = sum_tree(F, -p[2].n) / F.to_expr(El(F, p[2].d))
        return F.to_expr(c) * sp.log(L)
    if k == 'rs':                                   # sum over the roots of q: M/q' log(b - r)
        _, c, q, M, b = p
        t = sp.Symbol('_t')
        dq = up_diff(q)
        ex, F.expr[b] = F.expr[b], t
        try:
            qe, w = F.pexpr(up_el(F, q, b).n), F.to_expr(up_el(F, M, b) / up_el(F, dq, b))
        finally:
            F.expr[b] = ex
        return F.to_expr(c) * rootsum(qe, t, w * sp.log(ex - t))
    if k == 'T':                                    # artanh(sqrt(m) W)/sqrt(m)
        _, c, m, W = p
        r = F.sqrt(m, False)
        s = sgn(F, m)
        if r is None or s == -1:
            neg = s == -1 or s is None and r is None and (looks_negative(F, m) != bool(alt))
            r = F.sqrt(-m) if neg else F.sqrt(m)
            if neg:
                return atan_tree(F, c, W, r)
        if any(F.kind[i] == 'w' for i in F.used(W)) or rooted(F) and F.used(W) == [F.b]:
            L = norm_log(F, W, r, m)
            if L is not None:
                return F.to_expr(c) / (2 * F.to_expr(r)) * L
        U, V = El(F, W.n), El(F, W.d)
        if (m * W).size() < W.size() or (m * W).d.is_constant() and not W.d.is_constant():
            U, V = m * W, r                                 # artanh(r W) = artanh(m W / r)
            U, V = El(F, U.n), V * El(F, U.d)
            n = gcd(content(F, U), content(F, V)) or 1
            A, B = (U - V) / n, (U + V) / n
            L = F.to_expr(A, False) / F.to_expr(B, False)
            return -F.to_expr(c) / (2 * F.to_expr(r)) * sp.log(L)
        A, B = V + r * U, V - r * U
        g = El(F, A.n.gcd(B.n))
        L = F.to_expr(A / g) / F.to_expr(B / g)
        if not positive_share(F, L):
            L = F.to_expr(-A / g) / F.to_expr(B / g) if len(A.n) == 1 else F.to_expr(A / g) / F.to_expr(-B / g)
        return F.to_expr(c) / (2 * F.to_expr(r)) * sp.log(L)
    if k == 'A':                                    # log(U + sqrt(a) V)/sqrt(a)
        _, c, a, U, V = p
        r = F.sqrt(a, False)
        s = sgn(F, a)
        if r is None or s == -1:
            if s == -1 or s is None and r is None and (looks_negative(F, a) != bool(alt)):
                r = F.sqrt(-a)
                return atan_tree(F, -c, U / (r * r * V), r)
            r = F.sqrt(a)
        A = U + r * V
        A = A * F.el(A.d) / content(F, A)
        return F.to_expr(c) / F.to_expr(r) * sp.log(flip(F, F.to_expr(A, False)))
    raise NotDone


def rooted(F):
    """is the base variable itself a square root?"""
    e = F.expr[F.b]
    return e.is_Pow and e.exp == S.Half


def pairs(F, ps):
    """c log(t - r) - c log(t + r) with t a square root: one logarithm without a difference of nearly equal numbers"""
    if not rooted(F):
        return ps
    o, b = list(ps), F.gen(F.b)
    for i in range(len(o)):
        for j in range(len(o)):
            if i != j and o[i] and o[j] and o[i][0] == o[j][0] == 'log' and not o[i][1] + o[j][1]:
                l, k = [up(F, p[2].n, F.b) for p in (o[i], o[j])]
                if len(l) == len(k) == 2 and l[0] and F.used(o[i][2]) == F.used(o[j][2]) == [F.b]:
                    r1, r2 = l[0] / l[1], k[0] / k[1]
                    if not r1 + r2 and sgn(F, r2) != -1:            # t - r and t + r, r = r2
                        A = moving(F, (b + r2) ** 2 / (b * b - r2 * r2))
                        o[i], o[j] = ('one', -o[i][1], A), None
    return [p for p in o if p]


def norm_log(F, W, r, m):
    """log((V + r U)/(V - r U)) as log((V + r U)^2/(V^2 - m U^2)): no difference of nearly equal numbers where both terms have one sign"""
    U, V = El(F, W.n), El(F, W.d)
    N2 = V * V - m * U * U
    if any(F.kind[i] == 'w' for i in F.used(N2)) or any(F.kind[i] == 'w' for i in F.used(V)):
        return None
    if F.real is not None and F.real.points():
        p, q, _ = F.real.signs(F.to_expr(V) * F.to_expr(r * U))
        sign = -1 if q > p else 1
    else:
        sign = 1
    A = V + sign * r * U
    cn, fn = F.factor(N2.n)
    cd, fd = F.factor(N2.d)
    ex = [(q, e) for q, e in fn if F.pused(q)] + [(q, -e) for q, e in fd if F.pused(q)]
    if ex and all(e % 2 == 0 for _, e in ex):
        P = F.one
        for q, e in ex:
            P = P * El(F, q) ** (e // 2)
        t, k = A / P, 2
    else:
        P = F.one
        for q, e in ex:
            P = P * El(F, q) ** e
        t, k = A * A / P, 1
    t = moving(F, t)
    L = sum_tree(F, t.n) / F.to_expr(El(F, t.d))
    if not positive_share(F, L):
        L = sum_tree(F, -t.n) / F.to_expr(El(F, t.d))
    return sign * k * sp.log(L)


def moving(F, t):
    """t without its constant factors"""
    r = []
    for p in (t.n, t.d):
        o = F.one_p
        for q, e in F.factor(p)[1]:
            if F.pused(q):
                o = o * q ** e
        r.append(o)
    return El(F, r[0], r[1])


def sum_tree(F, p):
    return F.pexpr(p)


def content(F, A):
    c = 0
    for v in A.n.to_dict().values():
        c = gcd(c, int(v))
    return c


def atan_tree(F, c, W, r):
    """c*atan(r W)/r for a constant r, without a pole inside when the reciprocal has none"""
    k = r * r
    roots_ = lambda p: any(F.kind[i] == 'w' for i in F.pused(p))
    s, inv = F.one, False
    if F.pused(W.d) and (not F.pused(W.n) or roots_(W.n) and not roots_(W.d)):
        s, inv = -s, True                                   # atan(r W) = const - atan(1/(r W))
        W = 1 / (k * W)                                     # 1/(r W) = r * (1/(k W))
    if W.n.leading_coefficient() < 0:
        s, W = -s, -W
    X = k * W                                               # r W = X/r
    ce, re = F.to_expr(c * s), F.to_expr(r)
    n = Fraction(content(F, r), int(r.d.leading_coefficient()) if r.d.is_constant() else 1)
    if X.size() < W.size() or X.d.is_constant() and not W.d.is_constant():
        e = F.to_expr(X / n) / F.to_expr(r / n)
    elif r.rat() is None and not W.d.is_constant() and (W * r).size() > W.size():
        e = re * F.to_expr(W)
    else:
        e = F.to_expr(r * W)
    if isinstance(e, sp.tan):
        return ce / re * e.args[0]
    return ce / re * sp.atan(e)


def log_tree(F, A):
    """log of an element: constants dropped, powers of one generator in front"""
    cn, fn = F.factor(A.n)
    cd, fd = F.factor(A.d)
    fs = [(q, e) for q, e in fn if F.pused(q)] + [(q, -e) for q, e in fd if F.pused(q)]
    if not fs:
        return S.Zero
    t = F.expr[F.b]
    if isinstance(t, sp.exp):                                # log(exp(u)) = u up to a constant
        for q, e in fs:
            if q == F.g[F.b]:
                rest = A / F.gen(F.b) ** e
                return e * t.exp + (log_tree(F, rest) if len(fs) > 1 else 0)
    if len(fs) == 1 or all(e == fs[0][1] for q, e in fs) and False:
        q, e = fs[0]
        return e * lg(flip(F, F.pexpr(q)))
    if all(F.pused(q) == [F.b] for q, e in fs):
        return sp.Add(*[e * lg(flip(F, F.pexpr(q))) for q, e in fs])
    return sp.log(flip(F, sp.Mul(*[F.pexpr(q) ** e for q, e in fs])))


def lg(e):
    return e.exp * sp.log(e.base) if e.is_Pow and e.exp == -2 else sp.log(e)


def flip(F, e):
    """-e when e is negative everywhere; 1 + tan(u)^2 goes back to the cosine"""
    t = F.expr[F.b]
    if isinstance(t, sp.tan) and e == 1 + t ** 2:
        return sp.cos(t.args[0]) ** -2
    if e.is_Add:
        if F.real is not None and len(F.real.points()) > 3:
            p, q, o = F.real.signs(e)
            if q > p and (not p or not F.real.f.is_rational_function(F.x)):
                return sp.expand(-e)
            return e
        if N.sign_of(e, F.x, F.assume) == -1:
            return sp.expand(-e)
    return e


# ---------------------------------------------------------------- partial fractions
def split_parts(F, f, b):
    """f as rational function of generator b: (polynomial list, [(q, e, A)]) with f = P + sum A/q^e, deg A < deg q^e"""
    if f.d.degrees()[b] > 300:
        raise NotDone('degree')
    n, d = up(F, f.n, b), up(F, f.d, b)
    P, r = up_divmod(F, n, d) if len(n) >= len(d) else ([], n)
    fs = [(q, e) for q, e in F.factor(f.d)[1] if q.degrees()[b] > 0]
    if not r:
        return P, []
    if len(fs) == 1:
        q, e = fs[0]
        qe = up(F, q, b)
        c = d[-1] / (qe[-1] ** e)
        return P, [(qe, e, up_scale(r, F.one / c))]
    o = []
    for q, e in fs:
        Q = up(F, q ** e, b)
        co = up_divmod(F, d, Q)[0]
        A = up_divmod(F, up_mul(F, up_divmod(F, r, Q)[1], up_inv(F, co, Q)), Q)[1]
        if A:
            o.append((up(F, q, b), e, A))
    return P, o


def poly_int(F, P, b):
    return up_el(F, [F.zero] + [c / (i + 1) for i, c in enumerate(P)], b)


def ratint(F, f, b):
    """integral of a rational function of generator b, whose derivative is 1"""
    P, parts = split_parts(F, f, b)
    R = Res(F, poly_int(F, P, b))
    for q, e, A in parts:
        dq = up_diff(q)
        if e > 1:
            iv = up_inv(F, dq, q)
        for j in range(e, 1, -1):
            B = up_divmod(F, up_mul(F, up_divmod(F, A, q)[1], up_scale(iv, F.el(-1) / (j - 1))), q)[1]
            R.g = R.g + up_el(F, B, b) / up_el(F, q, b) ** (j - 1)
            A = up_add(up_add(A, up_neg(up_mul(F, up_diff(B), q))), up_scale(up_mul(F, B, dq), F.el(j - 1)))
            A, r = up_divmod(F, A, q)
            if r:
                raise NotDone('hermite')
        if A:
            R.add(simple_part(F, q, A, b))
    return R


def algebraic_constants(F, p):
    d = p.degrees()
    return any(d[i] > 0 for i in F.rel)


def simple_part(F, q, A, b):
    """integral of A/q, q squarefree and irreducible over the parameters"""
    s = up_el(F, A, b) / up_el(F, q, b)
    if algebraic_constants(F, s.n) and len(q) > 2:
        g = up_gcd(F, q, A)
        if len(g) > 1:
            q, A = up_divmod(F, q, g)[0], up_divmod(F, A, g)[0]
    dq = up_diff(q)
    R = Res(F, None, s)
    c = proportional(F, A, dq)
    if c is not None:
        R.pieces.append(('log', c, up_el(F, q, b)))
        return R
    if len(q) == 3:
        R.pieces += quadratic(F, q, A, b)
        return R
    r = rothstein(F, q, A, b) if len(q) <= 13 else None
    if r is None and len(q) == 5:
        r = quartic(F, q, A, b)
    if r is not None:
        R.pieces += r
        return R
    R.pieces.append(('rs', F.one, q, A, b))
    return R


def proportional(F, a, b):
    if len(a) != len(b):
        return None
    c = a[-1] / b[-1]
    return c if all(s == c * t for s, t in zip(a, b)) else None


def quadratic(F, q, A, b):
    """integral of A/q for a quadratic q: logarithm and arctangent (or a second logarithm)"""
    q0, q1, q2 = q
    a0, a1 = (A + [F.zero, F.zero])[:2]
    D = q1 * q1 - 4 * q0 * q2
    c = a1 / (2 * q2)
    k = a0 - c * q1
    lin = 2 * q2 * F.gen(b) + q1
    r = F.sqrt(D, False)
    if r is not None and k and (F.imag_ is None or sgn(F, D) != -1):
        return [p for p in (('log', c + k / r, lin - r), ('log', c - k / r, lin + r)) if p[1]]
    o = []
    if c:
        o.append(('log', c, up_el(F, q, b)))
    if k:
        o.append(('T', -2 * k, D, lin / D))
    return o


def zgen(F):
    if 'z' not in F.memo:
        F.memo['z'] = F.new('k', sp.Symbol('_z'))
    return F.memo['z']


def conj_logs(F, c0, c1, D, w0, w1):
    """sum over both roots d of d^2 = D of (c0 + c1 d) log(w0 + w1 d)"""
    o = []
    if c0:
        o.append(('log', c0, w0 * w0 - D * w1 * w1))
    if c1:
        o.append(('T', 2 * c1 * D, D, w1 / w0))
    return o


def rothstein(F, q, A, b):
    """residues of degree 1 or 2 over the parameters: logarithms with coefficients there (Rothstein-Trager)"""
    a, qq = up_el(F, A, b), up_el(F, q, b)
    if algebraic_constants(F, a.n) or algebraic_constants(F, qq.n) or a.size() + qq.size() > 60:
        return None
    z = zgen(F)
    dq = up_el(F, up_diff(q), b)
    m = a.n * dq.d - F.g[z] * dq.n * a.d
    R = m.resultant(qq.n, b)
    if R.is_zero():
        return None
    fs = [(p, e) for p, e in F.factor(R)[1] if p.degrees()[z] > 0]
    if len(fs) != 1:
        return None
    p, _ = fs[0]
    if p.degrees()[z] != 2:
        return None
    p0, p1, p2 = up(F, p, z)
    D = p1 * p1 - 4 * p0 * p2
    # work over K(d), d^2 = D
    d = F.sqrt(D)
    c0, c1 = -p1 / (2 * p2), F.one / (2 * p2)
    M = up_add(A, up_scale(up_diff(q), -(c0 + c1 * d)))
    G = up_gcd(F, q, M)
    if len(G) != (len(q) - 1) // 2 + 1:
        return None
    G2 = up_gcd(F, q, up_add(A, up_scale(up_diff(q), -(c0 - c1 * d))))
    g1, g2 = up_el(F, G, b), up_el(F, G2, b)
    if sgn(F, D) == 1:
        return [('log', c0 + c1 * d, g1), ('log', c0 - c1 * d, g2)]
    return conj_logs(F, c0, c1, D, (g1 + g2) / 2, (g1 - g2) / (2 * d))


def quartic(F, q, A, b):
    """q as a product of two quadratics over a real quadratic extension, then each half by itself"""
    a4 = q[4]
    a0, a1, a2, a3 = [c / a4 for c in q[:4]]
    h = a3 / 4
    p = a2 - 6 * h * h
    q1 = a1 - 2 * a2 * h + 8 * h ** 3
    r = a0 - a1 * h + a2 * h * h - 3 * h ** 4
    if algebraic_constants(F, (p * p + q1 + r).n) or p.size() + q1.size() + r.size() > 40:
        return None
    z = F.gen(zgen(F))
    res = z ** 3 + 2 * p * z * z + (p * p - 4 * r) * z - q1 * q1
    cand = []
    for f, _ in F.factor(res.n)[1]:
        if f.degrees()[zgen(F)] == 1:
            c = up(F, f, zgen(F))
            e = -c[0] / c[1]
            if e:
                cand.append((0 if sgn(F, e) == 1 else 1 if sgn(F, e) is None else 3, e))
    if not q1:
        e = p * p - 4 * r
        s = sgn(F, e)
        if s == 1:
            cand.append((.5, None))
    if not cand:
        return None
    k, e = min(cand, key=lambda t: t[0])
    if k > 2:
        return None
    if e is None:
        s = F.sqrt(p * p - 4 * r)
        u, v, w = F.zero, (p - s) / 2, (p + s) / 2
    else:
        u = F.sqrt(e)
        v, w = (p + e - q1 / u) / 2, (p + e + q1 / u) / 2
    y = [h, F.one]
    y2 = up_mul(F, y, y)
    Q1 = up_add(up_add(y2, up_scale(y, u)), [v])
    Q2 = up_add(up_add(y2, up_scale(y, -u)), [w])
    o = []
    M = up_scale(A, F.one / a4)
    for X, Y in ((Q1, Q2), (Q2, Q1)):
        B = up_divmod(F, up_mul(F, M, up_inv(F, Y, X)), X)[1]
        if B:
            c = proportional(F, B, up_diff(X))
            o += [('log', c, up_el(F, X, b))] if c is not None else quadratic(F, X, B, b)
    return o


def integrate(F, f):
    """rule: f holds the base variable only"""
    us = F.used(f)
    if us and us != [F.b]:
        raise NotDone
    if not us:
        return Res(F, f * F.gen(F.b))
    return ratint(F, f, F.b)
