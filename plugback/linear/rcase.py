"""Second-order equations w'' + R(z) w = 0 with R rational in z over K.
Sources: Kovacic, J. Symb. Comput. 2 (1986) (cases 1, 2, in the symmetric-square form of Ulmer-Weil 1996);
Riemann P-equation and 2F1: DLMF 15.10-15.11; Bessel/Whittaker by polar parts: Debeerst, van Hoeij, Koepf (2008),
Yuan, van Hoeij (2010); Heun and confluent Heun: DLMF 31.2, 31.12; Mathieu: DLMF 28.2;
quotients by Moebius symmetries: pullback (Klein) idea as in van Hoeij, Weil (2005)."""
import itertools
import os
import sympy as sp
from sympy import S, Rational
from ..field import El, NoField, degs, factor
from ..linalg import nullspace
from ..lang import SF
from .. import integ

half = Rational(1, 2)
DEBUG = bool(os.environ.get('ODE2_DEBUG'))


class Ctx:
    """deadline and helpers shared by one run"""

    def __init__(self, clock=None):
        self.clock = clock or (lambda: False)
        self.fr = {}

    def integrate(self, f, x, timeout=10):
        k = (f, x)
        if k not in self.fr:
            self.fr[k] = [a.expr for a in integ.antiderivative(f, x, timeout, want=9, who='linear')]
        return self.fr[k]


# ---------- polynomials in z with coefficients in K ----------
def coeffs(F, p, zi):
    return [El(F, c) for c in F.coef_list(p, zi)]


def deg(F, p, zi):
    return -1 if p.is_zero() else degs(p)[zi]


def dz(a, zi):
    """partial derivative in z"""
    F = a.F
    n, d = El(F, a.n.derivative(zi)), El(F, a.d.derivative(zi))
    if not d:
        return n / El(F, a.d)
    return (n * El(F, a.d) - d * El(F, a.n)) / El(F, a.d * a.d)


def canon(a, zi):
    """numerator and denominator as coefficient lists without common factor, denominator monic (needed when algebraic
    numbers occur, because FLINT's gcd does not know their relations)"""
    F = a.F
    n, d = coeffs(F, a.n, zi), coeffs(F, a.d, zi)

    def trim(p):
        while p and not p[-1]:
            p.pop()
        return p

    def rem(u, v):
        u = list(u)
        iv = v[-1].inv()
        q = [F.zero] * max(0, len(u) - len(v) + 1)
        while len(u) >= len(v):
            c = u[-1] * iv
            k = len(u) - len(v)
            q[k] = c
            for i in range(len(v)):
                u[i + k] = u[i + k] - c * v[i]
            u.pop()
            trim(u)
        return q, u
    n, d = trim(n), trim(d)
    alg = [i for i in F.rel if degs(a.n)[i] or degs(a.d)[i]]
    if alg and n and len(n) > 1 and len(d) > 1:
        g, h = (n, d) if len(n) >= len(d) else (d, n)
        while h:
            g, h = h, rem(g, h)[1]
        if len(g) > 1:
            n, d = rem(n, g)[0], rem(d, g)[0]
    iv = d[-1].inv()
    return [c * iv for c in n], [c * iv for c in d]


def order_inf(R, zi):
    return deg(R.F, R.d, zi) - deg(R.F, R.n, zi)


class Bad(Exception):
    pass


def linear_factors(F, p, zi, big=None):
    """[(root, multiplicity)] of p in z; quadratics through square roots; higher irreducible factors go to the list
    big, or raise Bad"""
    out = []
    c, fs = factor(p)
    for f, m in fs:
        m = int(m)
        d = deg(F, f, zi)
        if d <= 0:
            continue
        a = coeffs(F, f, zi)
        if d == 1:
            out.append((-a[0] / a[1], m))
        elif d == 2:
            D = a[1] * a[1] - 4 * a[0] * a[2]
            if not D:
                out.append((-a[1] / (2 * a[2]), 2 * m))
                continue
            r = F.perfect(D)
            if r is None:
                r = F.sqrt(D)
            if r is None:
                raise Bad('root')
            out.append(((-a[1] + r) / (2 * a[2]), m))
            out.append(((-a[1] - r) / (2 * a[2]), m))
        else:
            # z^2 -> pure biquadratic
            if d == 4 and not a[1] and not a[3]:
                D = a[2] * a[2] - 4 * a[0] * a[4]
                r = F.sqrt(D)
                for s in (r, -r):
                    q = F.sqrt((-a[2] + s) / (2 * a[4]))
                    if q is None:
                        raise Bad('root')
                    out += [(q, m), (-q, m)]
                continue
            if big is not None:
                big.append((f, m))
                continue
            raise Bad('factor of degree %d' % d)
    # merge equal roots
    res = []
    for r, m in out:
        for i, (s, k) in enumerate(res):
            if s == r:
                res[i] = (s, k + m)
                break
        else:
            res.append((r, m))
    return res


def taylor_shift(F, cs, s):
    cs = list(cs)
    n = len(cs)
    for i in range(n):
        for j in range(n - 2, i - 1, -1):
            cs[j] = cs[j] + s * cs[j + 1]
    return cs


def laurent(R, zi, s, N):
    """(order, coefficients) of R at z=s; s None: in 1/z"""
    F = R.F
    n, d = coeffs(F, R.n, zi), coeffs(F, R.d, zi)
    if s is None:
        n, d = n[::-1], d[::-1]
        off = len(d) - len(n)
    else:
        n, d = taylor_shift(F, n, s), taylor_shift(F, d, s)
        off = 0
    i = 0
    while i < len(n) and not n[i]:
        i += 1
    if i == len(n):
        return 10 ** 6, []
    j = 0
    while not d[j]:
        j += 1
    n, d = n[i:], d[j:]
    out = []
    inv = d[0].inv()
    for k in range(N):
        t = n[k] if k < len(n) else F.zero
        for l in range(1, min(k, len(d) - 1) + 1):
            t = t - d[l] * out[k - l]
        out.append(t * inv)
    return off + i - j, out


class Point:
    """one singular point: s (None = infinity), o = pole order of the quadratic differential R dz^2,
    regular: D = exponent difference; irregular even: a = polar part of sqrt(-R)"""

    def __init__(self, F, R, zi, s):
        self.s = s
        self.m = 1
        if s is None:
            v, _ = laurent(R, zi, None, 1)
            self.o = 4 - v
        else:
            v, _ = laurent(R, zi, s, 1)
            self.o = -v
        self.irr = self.o > 2
        self.D = None
        if self.o == 2:
            _, c = laurent(R, zi, s, 1)
            D = F.sqrt(1 - 4 * c[0])
            if D is None:
                raise Bad('exponent')
            q = D.rat()
            if q is not None and q < 0:
                D = -D
            self.D = D
            self.c = c[0]
        elif self.o <= 1:
            self.D = F.one
        elif self.o % 2 == 0:
            k = self.o // 2
            _, c = laurent(R, zi, s, k + 1)
            c = [-t for t in c]
            a = [F.sqrt(c[0])]
            if a[0] is None:
                raise Bad('irregular root')
            for i in range(1, k + 1):
                t = c[i]
                for j in range(1, i):
                    t = t - a[j] * a[i - j]
                a.append(t / (2 * a[0]))
            # finite s: sqrt(-R) = a0/(z-s)^k + ... + a_{k-1}/(z-s) + ...; infinity: a0 z^(k-2)+...+a_{k-1}/z
            self.a = a
            self.k = k


class Group:
    """all roots of an irreducible factor f of degree > 2, double poles with one common exponent difference"""
    irr = False
    s = 'group'
    o = 2

    def __init__(self, F, R, zi, f, m):
        if m > 2:
            raise Bad('irregular at a big factor')
        fe = El(F, f)
        from .tower import mod_const
        c = mod_const(F, R * (fe / dz(fe, zi)) ** 2, f)
        if c is None:
            raise Bad('exponents differ')
        self.D = F.sqrt(1 - 4 * c)
        q = self.D.rat() if self.D is not None else None
        if q is None:
            raise Bad('exponent')
        if q < 0:
            self.D = -self.D
        self.f = fe
        self.m = deg(F, f, zi)


def base_of(F, p, zi):
    return p.f if isinstance(p, Group) else F.gen(zi) - p.s


def analyse(F, R, zi):
    big = []
    pts = [Point(F, R, zi, r) for r, m in linear_factors(F, R.d, zi, big)]
    pts += [Group(F, R, zi, f, m) for f, m in big]
    pts.append(Point(F, R, zi, None))
    return pts


# ---------- helpers ----------
def zgen(F, zi):
    return F.gen(zi)


def moebius_to(F, zi, p0, p1, p2):
    """map sending p0,p1,p2 (None = infinity) to 0,1,infinity, as element in z and its inverse coefficients"""
    z = F.gen(zi)

    def fac(p):
        return F.one if p is None else z - p
    m = fac(p0) / fac(p2)
    # scale so that p1 -> 1
    if p1 is None:
        v = F.one
    else:
        n = F.one if p0 is None else p1 - p0
        d = F.one if p2 is None else p1 - p2
        v = n / d
    return m / v


def inverse_moebius(F, m, zi, zj):
    """z as function of t (generator zj) for t = m(z)"""
    n, d = canon(m, zi)
    a = n[1] if len(n) > 1 else F.zero
    b = n[0]
    c = d[1] if len(d) > 1 else F.zero
    e = d[0]
    t = F.gen(zj)
    return (e * t - b) / (a - c * t)


def schwarz(F, d1, D):
    """{g;.} from g' = d1 and the derivation D"""
    l = D(d1) / d1
    return D(l) - l * l / 2


def pull(R, zi, h, zj):
    """equation in t=zj after z = h(t): R(h) h'^2 + {h,t}/2"""
    F = R.F
    h1 = dz(h, zj)
    return F.subs(R, zi, h) * h1 * h1 + schwarz(F, h1, lambda a: dz(a, zj)) / 2


def other(F, zi):
    for j in F.zidx:
        if j != zi:
            return j


def ex(a):
    return a.expr()


def powprod(facs):
    """product of base^exponent from (El base, El exponent)"""
    out = []
    for b, e in facs:
        if e:
            out.append(sp.Pow(b.expr() if isinstance(b, El) else b, simp_const(e)))
    return sp.Mul(*out)


def simp_const(e):
    r = e.expr(False) if isinstance(e, El) else e
    r2 = sp.expand(r)
    return r2 if sp.count_ops(r2) <= sp.count_ops(r) else r


def nice_int(e, ctx=None):
    return e


# ---------- Kovacic ----------
def integrate_theta(F, zi, parts):
    """exp of the integral: parts = [('pow', root, exponent El)], [('pole', root, i, a)], [('poly', i, a)]"""
    z = F.exprs[zi]
    P = []
    E = []
    for p in parts:
        if p[0] == 'pow':
            if p[2]:
                P.append((p[1], p[2]))
        elif p[0] == 'pole':
            _, s, i, a = p
            if a:
                E.append(-(a / (i - 1)) / (F.gen(zi) - s) ** (i - 1))
        else:
            _, i, a = p
            if a:
                E.append(a / (i + 1) * F.gen(zi) ** (i + 1))
    # conjugate linear factors: keep as they are; sum the exponential part
    e = F.zero
    for t in E:
        e = e + t
    return sp.exp(sp.expand(e.expr()) if e else S.Zero) * join_powers(F, zi, P)


def join_powers(F, zi, P):
    """multiply factors with equal exponents first (removes conjugate square roots)"""
    groups = []
    for b, e in P:
        for g in groups:
            if g[1] == e:
                g[0] = g[0] * b
                break
        else:
            groups.append([b, e])
    out = S.One
    for b, e in groups:
        q = e.rat()
        be = b.expr()
        # numeric constant factors do not matter
        c, r = be.as_independent(F.exprs[zi], as_Add=False)
        if c.is_number and c != 1:
            be = r
        out = out * sp.Pow(be, simp_const(e))
    return out


def kovacic1(F, R, zi, pts, ctx, maxdeg=40):
    """all solutions P*exp(int theta); returns list of (expression, theta El, P El)"""
    opts = []
    for p in pts:
        if p.s is None:
            continue
        if p.o == 1:
            opts.append([(p, 1, F.one)])
        elif p.o == 2:
            a = (1 + p.D) / 2
            b = (1 - p.D) / 2
            opts.append([(p, 1, a), (p, -1, b)] if p.D else [(p, 1, a)])
        elif p.o % 2:
            return []
        elif p.o > 2:
            t = p.a[p.k - 1] * 1
            # alpha = (+-b/a + k)/2 with b = 2 a0 a_{k-1}: residue of sqrt(-R) is a_{k-1}
            opts.append([(p, 1, t + F.el(p.k) / 2), (p, -1, -t + F.el(p.k) / 2)])
    pin = pts[-1]
    if pin.o % 2 and pin.o > 2:
        return []
    if pin.o <= 1:
        oi = [(pin, 1, F.zero), (pin, -1, F.one)]
    elif pin.o == 2:
        oi = [(pin, 1, (1 + pin.D) / 2), (pin, -1, (1 - pin.D) / 2)]
        if not pin.D:
            oi = oi[:1]
    else:
        k = pin.k - 2
        t = pin.a[pin.k - 1]
        oi = [(pin, 1, t - F.el(k) / 2), (pin, -1, -t - F.el(k) / 2)]
    sols = []
    n = 1
    for o in opts:
        n *= len(o)
    if n > 300:
        return []
    z = F.gen(zi)
    cand = []
    for combo in itertools.product(*opts):
        sm = F.zero
        for c in combo:
            sm = sm + c[2] * c[0].m
        for q in oi:
            d = (q[2] - sm).rat()
            if d is None or int(d.q) != 1 or d < 0 or d > maxdeg:
                continue
            cand.append((int(d.p), combo, q))
    cand.sort(key=lambda t: t[0])
    for d, combo, q in cand:
        if ctx.clock():
            break
        th = F.zero
        parts = []
        for p, sg, al in combo:
            b = base_of(F, p, zi)
            th = th + al * dz(b, zi) / b
            parts.append(('pow', b, al))
            if p.irr:
                for i in range(p.k - 1):
                    th = th + sg * p.a[i] / (z - p.s) ** (p.k - i)
                    parts.append(('pole', p.s, p.k - i, sg * p.a[i]))
        p, sg, al = q
        if p.irr:
            for i in range(p.k - 1):
                e = p.k - 2 - i
                th = th + sg * p.a[i] * z ** e
                parts.append(('poly', e, sg * p.a[i]))
        c0 = dz(th, zi) + th * th + R
        cols = []
        for i in range(d + 1):
            t = c0 * z ** i
            if i >= 1:
                t = t + 2 * th * (i * z ** (i - 1))
            if i >= 2:
                t = t + F.el(i * (i - 1)) * z ** (i - 2)
            cols.append(t)
        for v in nullspace(F, cols):
            P = F.zero
            for i, c in enumerate(v):
                P = P + c * z ** i
            E = integrate_theta(F, zi, parts)
            r = dz(P, zi) / P + th
            if any(r == s[1] for s in sols):
                continue
            sols.append((P.expr() * E, r, P))
            if len(sols) >= 2:
                return sols
    return sols


def second_by_integral(F, zi, v1, ctx):
    """v2 = v1 int v1^-2 (reduction of order)"""
    z = F.exprs[zi]
    f = sp.powsimp(sp.expand_power_base(v1 ** -2, force=True), force=True)
    out = []
    for g in ctx.integrate(sp.powdenest(f, force=True), z):
        out.append(v1 * g)
    return out


def case2(F, R, zi, pts, ctx, maxdeg=30):
    """W = v1 v2 solves W'''+4RW'+2R'W=0; W = prod (z-s)^e * P; then v = sqrt(W) exp(+-w/2 int 1/W)"""
    opts = []
    for p in pts:
        if p.s is None:
            continue
        if p.o == 1:
            opts.append([(p, F.el(2)), (p, F.one)])
        elif p.o == 2:
            opts.append([(p, F.one), (p, 1 + p.D), (p, 1 - p.D)] if p.D else [(p, F.one)])
        else:
            opts.append([(p, F.el(p.o) / 2)])
    pin = pts[-1]
    if pin.o <= 1:
        oi = [F.zero, F.one, F.el(2)]
    elif pin.o == 2:
        oi = [F.one, 1 + pin.D, 1 - pin.D]
    else:
        oi = [F.el(4 - pin.o) / 2]
    n = 1
    for o in opts:
        n *= len(o)
    if n > 250:
        return
    z = F.gen(zi)
    cand = []
    for combo in itertools.product(*opts):
        sm = F.zero
        for c in combo:
            sm = sm + c[1] * c[0].m
        for q in oi:
            d = (q - sm).rat()
            if d is not None and int(d.q) == 1 and 0 <= d <= maxdeg and not any(c[0] == d and c[1] is combo for c in cand):
                cand.append((int(d.p), combo))
    cand.sort(key=lambda t: t[0])
    dR = dz(R, zi)
    seen = 0
    for d, combo in cand[:60]:
        if ctx.clock():
            return
        th = F.zero
        for p, e in combo:
            b = base_of(F, p, zi)
            th = th + e * dz(b, zi) / b
        # E = exp(int th): E'=th E, E''=(th'+th^2)E, E'''=...
        t1 = th
        t2 = dz(th, zi) + th * th
        t3 = dz(t2, zi) + t2 * th
        cols = []
        for i in range(d + 1):
            m0 = z ** i
            m1 = i * z ** (i - 1) if i >= 1 else F.zero
            m2 = i * (i - 1) * z ** (i - 2) if i >= 2 else F.zero
            m3 = i * (i - 1) * (i - 2) * z ** (i - 3) if i >= 3 else F.zero
            W1 = m1 + t1 * m0
            W3 = m3 + 3 * t1 * m2 + 3 * t2 * m1 + t3 * m0
            cols.append(W3 + 4 * R * W1 + 2 * dR * m0)
        for v in nullspace(F, cols):
            P = F.zero
            for i, c in enumerate(v):
                P = P + c * z ** i
            l1 = dz(P, zi) / P + th           # W'/W
            l2 = dz(l1, zi) + l1 * l1          # W''/W
            # w^2/W^2 = l1^2 - 2 l2 - 4R
            q = l1 * l1 - 2 * l2 - 4 * R
            E = join_powers(F, zi, [(base_of(F, p, zi), e) for p, e in combo])
            W = P.expr() * E
            seen += 1
            yield W, q, l1
            if seen > 4:
                return


def case2_solutions(F, R, zi, pts, ctx):
    zs = F.exprs[zi]
    for W, q, l1 in case2(F, R, zi, pts, ctx):
        if not q:
            continue
        # q = w^2/W^2 -> w^2 = q W^2, constant
        w2 = sp.powdenest(sp.expand_power_base(q.expr() * W ** 2, force=True), force=True)
        w2 = sp.simplify(sp.cancel(sp.powsimp(w2)))
        if w2.has(zs):
            w2 = sp.simplify(sp.powsimp(sp.powdenest(w2, force=True), force=True))
            if w2.has(zs):
                continue
        neg = w2.could_extract_minus_sign() or (w2.is_number and sp.re(w2.evalf()) < 0)
        k = sp.sqrt(-w2 if neg else w2) / 2
        k = sp.simplify(k)
        root = sp.sqrt(W)
        fints = ctx.integrate(sp.powdenest(1 / W, force=True), zs)
        for g in fints[:3]:
            a = sp.expand_mul(k * g)
            if neg:
                yield root * sp.cos(a), root * sp.sin(a)
            else:
                yield expform(root, a), expform(root, -a)


def expform(root, a):
    """root*exp(a) with logs turned to powers"""
    P = []
    rest = []
    for t in sp.Add.make_args(sp.expand_mul(a)):
        ls = [u for u in sp.Mul.make_args(t) if isinstance(u, sp.log)]
        if len(ls) == 1 and (t / ls[0]).is_constant():
            P.append(ls[0].args[0] ** (t / ls[0]))
        else:
            rest.append(t)
    return root * sp.Mul(*P) * sp.exp(sp.Add(*rest))


# ---------- 2F1 ----------
def is_int(D):
    q = D.rat()
    return q is not None and int(q.q) == 1


def realness(F, m):
    """0 when the element is free of I"""
    if ('i',) not in F.roots:
        return 0
    i = [k for k in F.rel if F.exprs[k] is S.ImaginaryUnit][0]
    return 1 if degs(m.n)[i] or degs(m.d)[i] else 0


def gauss_sols(F, zi, p0, p1, p2, fresh=None):
    """u at p0 with both exponents: returns function of sign"""
    m = moebius_to(F, zi, p0.s, p1.s, p2.s)
    m1 = dz(m, zi)

    def sol(sg):
        D0, D1, D2 = p0.D * sg, p1.D, p2.D
        c = 1 - D0
        a = (1 - D0 - D1 + D2) / 2
        b = (1 - D0 - D1 - D2) / 2
        t = m.expr()
        pre = join_powers(F, zi, [(m, (1 - D0) / 2), (1 - m, (1 - D1) / 2), (m1, F.el(-1) / 2)])
        return pre * SF['hyp2f1'](simp_const(a), simp_const(b), simp_const(c), t)
    return sol, m


def gauss(F, R, zi, pts, ctx):
    sing = [p for p in pts if p.o >= 1]
    sing = [p for p in pts if p.o >= 1 or (p.s is None and p.o >= 1)]
    if any(p.irr for p in sing) or len(sing) > 3 or len(sing) < 2:
        return
    if len(sing) == 2:
        # simple poles only happen with a third regular point; add an ordinary point
        z = [p for p in pts if p not in sing]
        q = Point.__new__(Point)
        q.s = None if all(p.s is not None for p in sing) else F.zero
        while any(p.s is not None and q.s is not None and p.s == q.s for p in sing):
            q.s = q.s + 1
        q.o, q.irr, q.D = 0, False, F.one
        sing = sing + [q]
    out = []
    for perm in itertools.permutations(sing):
        p0, p1, p2 = perm
        if is_int(p0.D):
            continue
        sol, m = gauss_sols(F, zi, p0, p1, p2)
        cost = (realness(F, m), len(str(m)))
        out.append((cost, sol))
    if out:
        out.sort(key=lambda t: t[0])
        for c, sol in out[:2]:
            yield sol(1), sol(-1)
        return
    best = None
    for perm in itertools.permutations(sing):
        sol, m = gauss_sols(F, zi, *perm)
        sol2, m2 = gauss_sols(F, zi, perm[1], perm[0], perm[2])
        out.append(((realness(F, m), len(str(m))), sol, sol2))
    out.sort(key=lambda t: t[0])
    for c, s1, s2 in out[:3]:
        yield s1(-1), s2(-1)


# ---------- Bessel / Whittaker ----------
def polar_primitive(F, zi, p):
    """2*sqrt(-R) polar part integrated (no residue)"""
    z = F.gen(zi)
    g = F.zero
    for i in range(p.k - 1):
        if p.s is None:
            e = p.k - 2 - i
            g = g + 2 * p.a[i] * z ** (e + 1) / (e + 1)
        else:
            e = p.k - i
            g = g - 2 * p.a[i] / ((e - 1) * (z - p.s) ** (e - 1))
    return g


def whittaker(F, R, zi, pts, ctx):
    irr = [p for p in pts if p.irr]
    if not irr or any(p.o % 2 for p in irr) or len(irr) > 4:
        return
    gs = [polar_primitive(F, zi, p) for p in irr]
    for signs in itertools.product([1, -1], repeat=len(irr) - 1):
        g = gs[0]
        for s, h in zip(signs, gs[1:]):
            g = g + s * h
        g1 = dz(g, zi)
        Rh = (R - schwarz(F, g1, lambda a: dz(a, zi)) / 2) / (g1 * g1) + F.el(1) / 4
        cs = []
        if not Rh:
            continue
        try:
            for r, m in linear_factors(F, Rh.d, zi):
                try:
                    v = F.subs(g, zi, r)
                except ZeroDivisionError:
                    continue
                if not any(-v == c for c in cs):
                    cs.append(-v)
            # value of g at infinity when finite there
            if deg(F, g.n, zi) <= deg(F, g.d, zi) and order_inf(Rh, zi) < 0:
                a, b = coeffs(F, g.n, zi), coeffs(F, g.d, zi)
                v = (a[len(b) - 1] if len(a) >= len(b) else F.zero) / b[-1]
                cs.append(-v)
        except Bad:
            continue
        for c in cs[:3]:
            T = g + c
            for v in nullspace(F, [Rh * T * T, -T, F.el(-1)]):
                if not v[0]:
                    continue
                k = v[1] / v[0]
                m2 = F.el(1) / 4 - v[2] / v[0]
                mu = F.sqrt(m2)
                if mu is None:
                    continue
                q = mu.rat()
                if q is not None and q < 0:
                    mu = -mu
                yield from whit_sols(F, zi, T, g1, k, mu)


def split_imag(F, T):
    """T = i*U with U free of i -> (True, U); else (False, T)"""
    if ('i',) not in F.roots:
        return False, T
    U = T / F.imag()
    if realness(F, U) == 0 and realness(F, T):
        return True, U
    return False, T


def whit_sols(F, zi, T, g1, k, mu):
    pre = join_powers(F, zi, [(g1, F.el(-1) / 2)])
    # drop constant factors by using T and g1 only up to constants
    if not k:
        im, U = split_imag(F, T)
        a = U / 2
        q = a.expr()
        if sp.sympify(q).could_extract_minus_sign():
            a = -a
        n = simp_const(mu)
        s = join_powers(F, zi, [(U, F.el(1) / 2)])
        nm = ('besselj', 'bessely') if im else ('besseli', 'besselk')
        yield pre * s * SF[nm[0]](n, a.expr()), pre * s * SF[nm[1]](n, a.expr())
        return
    for sg in (1, -1):
        t = (T * sg)
        if sg == 1 and sp.sympify(t.expr()).could_extract_minus_sign():
            t = -t
            sg2 = -1
        else:
            sg2 = sg
        kk = simp_const(k * sg2)
        mm = simp_const(mu)
        yield (pre * SF['whittakerm'](kk, mm, t.expr()), pre * SF['whittakerw'](kk, mm, t.expr()))
        yield (pre * SF['whittakerw'](kk, mm, t.expr()), pre * SF['whittakerw'](simp_const(-k * sg2), mm, (-t).expr()))


def airy(F, R, zi, pts):
    if len(pts) == 1 and pts[0].o == 5:
        c = coeffs(F, R.n, zi)
        d = El(F, R.d)
        a, b = -c[1] / d, -c[0] / d
        e = a.expr()
        neg = sp.sympify(e).could_extract_minus_sign()
        r = -sp.cbrt(-e) if neg else sp.cbrt(e)
        if e.free_symbols and all(s.is_positive is not True for s in e.free_symbols):       # the real cube root whatever the sign of the parameters
            c, u = sp.factor(e).as_coeff_Mul()
            r = sp.real_root(c, 3) * sp.sign(u) * sp.cbrt(sp.Abs(u))
        t = r * (F.gen(zi) + b / a).expr()
        yield SF['airyai'](t), SF['airybi'](t)


# ---------- ramification for odd irregular points ----------
def ramify(F, R, zi, pts, ctx, depth):
    odd = [p for p in pts if p.irr and p.o % 2]
    if not odd or len(odd) > 2 or depth > 3:
        return
    if len(odd) == 2:
        pairs = [(odd[1].s, odd[0].s)]
    else:
        b = odd[0].s
        cand = [p.s for p in pts if p is not odd[0] and p.o >= 1]
        try:
            cand += [r for r, m in linear_factors(F, R.n, zi)]
        except Bad:
            pass
        if b is not None and not any(c is None for c in cand):
            cand.append(None)
        pairs = [(c, b) for c in cand[:5]]
    zj = other(F, zi)
    t = F.gen(zj)
    z = F.gen(zi)
    for a, b in pairs:
        # m(z)=t^2, a->0, b->infinity
        m = (F.one if a is None else z - a) / (F.one if b is None else z - b)
        h = F.subs(inverse_moebius(F, m, zi, zj), zj, t * t)
        R2 = pull(R, zi, h, zj)
        try:
            p2 = analyse(F, R2, zj)
        except Bad:
            continue
        zs, ts = F.exprs[zi], F.exprs[zj]
        h1 = dz(h, zj)
        back = sp.sqrt(m.expr())
        for w1, w2 in rcase(F, R2, zj, ctx, depth + 1, p2, only=('kov', 'whit')):
            # w(z) = (dz/dt)^(1/2) u(t)
            f = join_powers(F, zj, [(h1, F.el(1) / 2)])
            yield tuple((f * w).subs(ts, back) for w in (w1, w2))


# ---------- Moebius symmetries ----------
def modular_period(F, R, zi):
    """quick test modulo a prime: is t^2 R(t) invariant under t -> zeta t for zeta of order 2 or 3?"""
    p, vals = F.modmap(5, 12)
    ev = lambda a: F.evalp(a.n, vals, p) * pow(F.evalp(a.d, vals, p), -1, p) % p
    N = [F.evalp(c, vals, p) for c in F.coef_list(R.n, zi)]
    D = [F.evalp(c, vals, p) for c in F.coef_list(R.d, zi)]
    g = 2
    while pow(g, (p - 1) // 2, p) == 1 or pow(g, (p - 1) // 3, p) == 1:
        g += 1
    z3 = pow(g, (p - 1) // 3, p)

    def S(t, a, b):
        if a is None:
            z, z1 = (b + pow(t, -1, p)) % p, -pow(t * t, -1, p)
        elif b is None:
            z, z1 = (a + t) % p, 1
        else:
            i = pow(1 - t, -1, p)
            z, z1 = (a - b * t) * i % p, (a - b) * i * i % p
        n = d = 0
        for c in reversed(N):
            n = (n * z + c) % p
        for c in reversed(D):
            d = (d * z + c) % p
        return n * pow(d, -1, p) * z1 * z1 * t * t % p

    def test(a, b):
        try:
            a, b = None if a is None else ev(a), None if b is None else ev(b)
            t = 123456789123
            s = S(t, a, b)
            return s == S(p - t, a, b) or s == S(t * z3 % p, a, b)
        except ValueError:
            return True
    return test


def power_quotient(F, R, zi, ctx, depth, only=None):
    """R z^2 is a function of z^g: go to z^g before any roots are needed"""
    z = F.gen(zi)
    zj = other(F, zi)
    t = F.gen(zj)
    cn, cd = canon(R * z * z, zi)
    e = [k for k, c in enumerate(cn) if c] + [k for k, c in enumerate(cd) if c]
    g = 0
    for k in e:
        g = sp.igcd(g, k)
    g = int(g)
    if g < 2 or depth > 3:
        return
    red = lambda p: sum((c * t ** (k // g) for k, c in enumerate(p) if c), F.zero)
    R2 = (red(cn) / red(cd) - F.el(1 - g * g) / 4) / (g * g * t * t)
    for w1, w2 in rcase(F, R2, zj, ctx, depth + 1, None, only):
        pre = F.exprs[zi] ** Rational(1 - g, 2)
        yield tuple(pre * w.subs(F.exprs[zj], F.exprs[zi] ** g) for w in (w1, w2))


def quotients(F, R, zi, pts, ctx, depth, only=None):
    """coordinate t=(z-a)/(z-b) in which R dz^2 is a function of t^n: go to t^n"""
    if depth > 3:
        return
    sing = [p for p in pts if p.o >= 1]
    n = len(sing)
    if n < 2 or n > 8:
        return
    P = [p.s for p in sing]
    z = F.gen(zi)
    zj = other(F, zi)
    t = F.gen(zj)
    pairs = []

    def add(a, b):
        for c, d in pairs:
            same = lambda u, v: (u is None and v is None) or (u is not None and v is not None and u == v)
            if (same(a, c) and same(b, d)) or (same(a, d) and same(b, c)):
                return
        pairs.append((a, b))
    add(F.zero, None)
    for i in range(n):
        for j in range(i + 1, n):
            add(P[i], P[j])
    # involutions exchanging points of equal type
    ty = lambda p: (p.o if p.irr else 0)

    def eqv(p, q):
        return p.o == q.o and p.irr == q.irr and (p.irr or p.D == q.D or p.D == -q.D)

    def fixed(a, b, c, d):
        """fixed points of the involution a<->b, c<->d (c==d: c fixed)"""
        # involution: A z w + B (z + w) + C = 0
        rows = []
        for u, v in ((a, b), (c, d)):
            if u is None and v is None:
                rows.append((F.one, F.zero, F.zero))
            elif u is None or v is None:
                w = v if u is None else u
                rows.append((w, F.one, F.zero))
            else:
                rows.append((u * v, u + v, F.one))
        (a1, b1, c1), (a2, b2, c2) = rows
        A, B, C = b1 * c2 - c1 * b2, c1 * a2 - a1 * c2, a1 * b2 - b1 * a2
        # A z^2 + 2 B z + C = 0
        if not A:
            if not B:
                return None
            return (-C / (2 * B), None)
        D = B * B - A * C
        if not D:
            return None
        r = F.perfect(D)
        if r is None:
            r = F.sqrt(D)
        if r is None:
            return None
        return ((-B + r) / A, (-B - r) / A)
    inv = []
    if n <= 6:
        for i in range(n):
            for j in range(i + 1, n):
                if not eqv(sing[i], sing[j]):
                    continue
                for k in range(n):
                    if k in (i, j):
                        continue
                    if n % 2 or True:
                        inv.append((P[i], P[j], P[k], P[k]))
                    for l in range(k + 1, n):
                        if l not in (i, j) and k > i and eqv(sing[k], sing[l]):
                            inv.append((P[i], P[j], P[k], P[l]))
    for q in inv[:40]:
        if ctx.clock():
            return
        try:
            f = fixed(*q)
        except (ZeroDivisionError, NoField):
            f = None
        if f:
            add(*f)
    done = 0
    periodic = modular_period(F, R, zi)
    for a, b in pairs:
        if ctx.clock() or done >= 2:
            return
        if not periodic(a, b):
            continue
        m = (F.one if a is None else z - a) / (F.one if b is None else z - b)
        h = inverse_moebius(F, m, zi, zj)
        Rt = pull(R, zi, h, zj) * t * t
        cn, cd = canon(Rt, zj)
        ns = [k for k, c in enumerate(cn) if c]
        ds = [k for k, c in enumerate(cd) if c]
        if not ns:
            continue
        g = 0
        for k in ns + ds:
            g = sp.igcd(g, k)
        g = int(g)
        if g < 2:
            continue
        done += 1
        # Rt = t^2 R(t) = S(t^g); equation in y=t^g: R_y y^2 g^2 = S - (1-g^2)/4
        red = lambda p: sum((c * t ** (k // g) for k, c in enumerate(p) if c), F.zero)
        Sy = red(cn) / red(cd)
        R2 = (Sy - F.el(1 - g * g) / 4) / (g * g * t * t)
        ts, zs = F.exprs[zj], F.exprs[zi]
        y = (m ** g)
        y1 = dz(y, zi)
        try:
            p2 = analyse(F, R2, zj)
        except (Bad, NoField):
            continue
        for w1, w2 in rcase(F, R2, zj, ctx, depth + 1, p2, only):
            pre = join_powers(F, zi, [(y1, F.el(-1) / 2)])
            yield tuple(pre * w.subs(ts, y.expr()) for w in (w1, w2))


# ---------- Heun ----------
def heun_local(F, R, zi, p0, p1, pa, p2, sg):
    """solution at p0 with exponent (1-sg*D0)/2"""
    m = moebius_to(F, zi, p0.s, p1.s, p2.s)
    a = m_at(F, m, zi, pa.s)
    zj = other(F, zi)
    t = F.gen(zj)
    J = pull(R, zi, inverse_moebius(F, m, zi, zj), zj)
    D0 = p0.D * sg
    ga, de, ep = 1 - D0, 1 - p1.D, 1 - pa.D
    P = ga / t + de / (t - 1) + ep / (t - a)
    Q = (J + dz(P, zj) / 2 + P * P / 4) * t * (t - 1) * (t - a)
    c, qd = canon(Q, zj)
    if len(qd) > 1 or len(c) > 2:
        return None
    c = c + [F.zero] * (2 - len(c))
    q = -c[0]
    s = ga + de + ep - 1
    al, be = (s + p2.D) / 2, (s - p2.D) / 2
    m1 = dz(m, zi)
    pre = join_powers(F, zi, [(m, ga / 2), (1 - m, de / 2), (m - a, ep / 2), (m1, F.el(-1) / 2)])
    args = [simp_const(v) for v in (a, q, al, be, ga, de)]
    cost = realness(F, m) * 10 + realness(F, a) * 10 + len(str(m)) / 50
    ra = a.rat()
    if ra is not None:
        cost += 0 if abs(ra) > 1 else 1
    return pre * SF['heung'](*args, m.expr()), cost


def m_at(F, m, zi, s):
    if s is not None:
        return F.subs(m, zi, s)
    n, d = canon(m, zi)
    k = max(len(n), len(d)) - 1
    return (n[k] if k < len(n) else F.zero) / d[k]


def heun(F, R, zi, pts, ctx):
    sing = [p for p in pts if p.o >= 1]
    if any(p.irr for p in sing) or len(sing) != 4:
        return
    order = []
    for perm in itertools.permutations(sing):
        p0, p1, pa, p2 = perm
        m = moebius_to(F, zi, p0.s, p1.s, p2.s)
        a = m_at(F, m, zi, pa.s)
        cost = realness(F, m) * 10 + realness(F, a) * 10 + len(str(m)) / 50
        ra = a.rat()
        if ra is not None:
            cost += 0 if abs(ra) > 1 else 1
        if is_int(p0.D):
            cost += 20
        order.append((cost, perm))
    order.sort(key=lambda t: t[0])
    for cost, perm in order[:3]:
        if ctx.clock():
            return
        p0, p1, pa, p2 = perm
        if is_int(p0.D):
            r = heun_local(F, R, zi, p0, p1, pa, p2, -1)
            s = heun_local(F, R, zi, p1, p0, pa, p2, -1)
        else:
            r = heun_local(F, R, zi, p0, p1, pa, p2, 1)
            s = heun_local(F, R, zi, p0, p1, pa, p2, -1)
        if r and s:
            yield r[0], s[0]


def heunc_local(F, R, zi, p0, p1, p2, sg, se=1):
    m = moebius_to(F, zi, p0.s, p1.s, p2.s)
    zj = other(F, zi)
    t = F.gen(zj)
    J = pull(R, zi, inverse_moebius(F, m, zi, zj), zj)
    D0 = p0.D * sg
    ga, de = 1 - D0, 1 - p1.D
    v, c = laurent(J, zj, None, 1)
    if v == 0:
        ep = F.sqrt(-4 * c[0])
        if ep is None:
            return None
        ep = ep * se
    else:
        ep = F.zero
    P = ga / t + de / (t - 1) + ep
    Q = (J + dz(P, zj) / 2 + P * P / 4) * t * (t - 1)
    c, qd = canon(Q, zj)
    if len(qd) > 1 or len(c) > 2:
        return None
    c = c + [F.zero] * (2 - len(c))
    al = c[1]
    q = -c[0]
    m1 = dz(m, zi)
    pre = join_powers(F, zi, [(m, ga / 2), (1 - m, de / 2), (m1, F.el(-1) / 2)]) * sp.exp((ep * m / 2).expr())
    args = [simp_const(v) for v in (q, al, ga, de, ep)]
    return pre * SF['heunc'](*args, m.expr()), realness(F, m) * 10 + len(str(m)) / 50


def mathieu_alg(F, R, zi, pts):
    """two regular points with difference 1/2 and an irregular point of order 3: t = cos(u)^2 gives Mathieu"""
    reg = [p for p in pts if p.o >= 1 and not p.irr]
    irr = [p for p in pts if p.irr]
    if len(reg) != 2 or len(irr) != 1 or irr[0].o != 3:
        return
    if any(p.D.rat() is None or p.D * 2 != F.one for p in reg):
        return
    for p0, p1 in ((reg[0], reg[1]), (reg[1], reg[0])):
        m = moebius_to(F, zi, p0.s, p1.s, irr[0].s)
        zj = other(F, zi)
        t = F.gen(zj)
        J = pull(R, zi, inverse_moebius(F, m, zi, zj), zj)
        # u'' + J u = 0, t = cos(x)^2: a - 2 q cos 2x = J*(2 cos sin)^2 + {t,x}/2
        # with u = t: (dt/dx)^2 = 4t(1-t), {t,x}/2 = -(1 + 3/(4 t(1-t)) ... ) computed through c = cos 2x
        d2 = 4 * t * (1 - t)
        # t'' = 2-4t =: b(t); t'''= -4 t'
        b = 2 - 4 * t
        sch = F.el(-4) - F.el(3) / 2 * b * b / d2
        A = J * d2 + sch / 2
        c, qd = canon(A, zj)
        if len(qd) > 1 or len(c) > 2:
            continue
        c = c + [F.zero] * (2 - len(c))
        # A = c0 + c1 t, t = (1+cos 2x)/2
        a = c[0] + c[1] / 2
        q = -c[1] / 4
        m1 = dz(m, zi)
        pre = join_powers(F, zi, [(m, F.el(1) / 4), (1 - m, F.el(1) / 4), (m1, F.el(-1) / 2)])
        x = sp.acos(sp.sqrt(m.expr()))
        a, q = simp_const(a), simp_const(q)
        yield pre * SF['mathieuc'](a, q, x), pre * SF['mathieus'](a, q, x)


def mathieu_exp(F, R, zi, pts):
    """R z^2 = A + B z^k + C z^-k: with z = exp(h) this is Mathieu's equation in i(k h + phi)/2 (DLMF 28.2, 28.20)"""
    irr = [p for p in pts if p.o >= 1]
    if len(irr) != 2 or not all(p.irr for p in irr) or irr[0].o != irr[1].o:
        return
    a, b = irr[0].s, irr[1].s
    k = irr[0].o - 2
    z = F.gen(zi)
    zj = other(F, zi)
    t = F.gen(zj)
    m = (F.one if a is None else z - a) / (F.one if b is None else z - b)
    J = pull(R, zi, inverse_moebius(F, m, zi, zj), zj) * t * t - F.el(1) / 4
    n, d = canon(J, zj)
    if len(d) != k + 1 or any(d[:-1]) or len(n) != 2 * k + 1:
        return
    if any(c for i, c in enumerate(n) if i % k):
        return
    C, A, B = n[0], n[k], n[2 * k]
    q0 = F.sqrt(B * C)
    if q0 is None:
        return
    aa, qq = simp_const(-4 * A / (k * k)), simp_const(4 * q0 / (k * k))
    m1 = dz(m, zi)
    pre = join_powers(F, zi, [(m, F.el(1) / 2), (m1, F.el(-1) / 2)])
    u = sp.I / 2 * (sp.log(m.expr()) * k + sp.log((B / q0).expr()))
    yield pre * SF['mathieuc'](aa, qq, u), pre * SF['mathieus'](aa, qq, u)


def heunc(F, R, zi, pts, ctx):
    sing = [p for p in pts if p.o >= 1]
    irr = [p for p in sing if p.irr]
    reg = [p for p in sing if not p.irr]
    if len(irr) != 1 or irr[0].o not in (3, 4) or len(reg) != 2:
        return
    p2 = irr[0]
    out = []
    for p0, p1 in (reg, reg[::-1]):
        for se in (1, -1):
            if is_int(p0.D):
                a = heunc_local(F, R, zi, p0, p1, p2, -1, se)
                b = heunc_local(F, R, zi, p1, p0, p2, -1, se)
                pen = 5
            else:
                a = heunc_local(F, R, zi, p0, p1, p2, 1, se)
                b = heunc_local(F, R, zi, p0, p1, p2, -1, se)
                pen = 0
            if a and b:
                out.append((a[1] + pen, a[0], b[0]))
    out.sort(key=lambda t: t[0])
    for c, a, b in out[:3]:
        yield a, b


# ---------- all together ----------
def rcase(F, R, zi, ctx, depth=0, pts=None, only=None):
    """yields pairs of solutions of w''+R w=0 as SymPy expressions in F.exprs[zi]"""
    z = F.exprs[zi]
    if not R:
        yield S.One, z
        return
    if pts is None:
        try:
            pts = analyse(F, R, zi)
        except Bad:
            pts = None
    if pts is None or any(isinstance(p, Group) for p in pts):
        k = 0
        for w in power_quotient(F, R, zi, ctx, depth, only):
            k = 1
            yield w
        if k or pts is None:
            return
    use = lambda t: only is None or t in only
    if R.is_const():
        s = F.sqrt(R)
        im = sp.sympify(R.expr())
        if ('i',) in F.roots and realness(F, s) and not realness(F, R):
            k = (s / F.imag()).expr()
            yield sp.exp(k * z), sp.exp(-k * z)
        else:
            k = s.expr()
            yield sp.cos(k * z), sp.sin(k * z)
        return
    for st in stages(F, R, zi, ctx, depth, pts, only, use):
        try:
            yield from st()
        except (Bad, NoField, ZeroDivisionError):
            if DEBUG:
                import traceback
                traceback.print_exc()
        if ctx.clock():
            return


def stages(F, R, zi, ctx, depth, pts, only, use):
    def kov():
        k1 = kovacic1(F, R, zi, pts, ctx)
        if len(k1) == 2:
            yield k1[0][0], k1[1][0]
        elif len(k1) == 1:
            for v2 in second_by_integral(F, zi, k1[0][0], ctx):
                yield k1[0][0], v2
        else:
            yield from case2_solutions(F, R, zi, pts, ctx)
    out = []
    if use('kov'):
        out.append(kov)
    if any(isinstance(p, Group) for p in pts):
        return out
    out.append(lambda: airy(F, R, zi, pts))
    if use('whit'):
        out.append(lambda: whittaker(F, R, zi, pts, ctx))
        out.append(lambda: gauss(F, R, zi, pts, ctx))
    if use('ram'):
        out.append(lambda: ramify(F, R, zi, pts, ctx, depth))
    if use('quo'):
        out.append(lambda: quotients(F, R, zi, pts, ctx, depth, ('kov', 'whit', 'ram', 'quo')))
    if use('heun'):
        out.append(lambda: mathieu_alg(F, R, zi, pts))
        out.append(lambda: mathieu_exp(F, R, zi, pts))
        out.append(lambda: heun(F, R, zi, pts, ctx))
        out.append(lambda: heunc(F, R, zi, pts, ctx))
        if use('quo'):
            out.append(lambda: quotients(F, R, zi, pts, ctx, depth, None))
    return out


def realpair(F, a, b):
    return a, b
