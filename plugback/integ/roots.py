"""Integrands with roots: K(b, w1, ..., wm), wi^ki in K(b, w1, ..., w(i-1)).
Ways, in this order: b = u^k when only powers of b^k occur (Chebyshev's cases); a root of a linear expression or of a quotient of
two linear ones becomes the variable; the rest is a sum of terms R*W, W a product of roots (trace over the abelian Galois group),
each reduced by itself: Hermite reduction for one root (Trager 1984, ch. 4; Bronstein 1998, sec. 3), logarithms for square roots of
quadratics (Gradshteyn and Ryzhik 2.25-2.28 for the shape), Euler's substitution when other roots lie above."""
from fractions import Fraction
from math import gcd
import sympy as sp
from ._field import El, NoField, lcm, up, up_add, up_neg, up_scale, up_mul, up_divmod, up_gcd, up_inv, up_diff, up_el, up_at
from .rational import Res, NotDone, ratint, split_parts, sgn, algebraic_constants


def used_roots(F, f):
    """roots in f and below them, in order of creation"""
    s = set(i for i in F.used(f) if F.kind[i] == 'w')
    todo = list(s)
    while todo:
        i = todo.pop()
        for j in F.pused(F.rel[i][1]):
            if F.kind[j] == 'w' and j not in s:
                s.add(j)
                todo.append(j)
    return sorted(s)


def above(F, f):
    """exponentials exp(a) in f"""
    return [i for i in F.used(f) if F.kind[i] == 'e' and F.info[i][0] == 'exp']


def only(F, f, base):
    """does f hold nothing but the generators 'base', roots of them and exponentials of them?"""
    seen, todo = set(), list(F.used(f))
    while todo:
        i = todo.pop()
        if i in base or i in seen:
            continue
        seen.add(i)
        if F.kind[i] == 'w':
            todo += F.pused(F.rel[i][1])
        elif F.kind[i] == 'e' and F.info[i][0] == 'exp':
            todo += F.used(F.info[i][1])
        else:
            return False
    return True


def change(F, f, tree, vals, factor, back=None):
    """new base variable with tree 'tree'. vals: generator -> function (G, t) for its value; factor(G, t): old differential over dt.
    back: the new variable as an element of F. Roots without a value are rebuilt over the new variable. Returns (G, integrand)"""
    ws = used_roots(F, f)
    G = F.clone()
    t = G.new('b', tree)
    for i in range(t):
        if G.kind[i] in 'bwelsc':
            G.kind[i] = 'k'
    rel = {w: G.rel.pop(w) for w in [i for i in G.rel if F.kind[i] == 'w']}
    G.b, G.der, G.xsq, G.info = t, {t: G.one}, [], {i: v for i, v in G.info.items() if v[0] == 'cexp'}
    G.root = (F, t, back)
    T = G.gen(t)
    val = {i: v(G, T) for i, v in vals.items()}
    for w in sorted(set(ws) | set(above(F, f))):
        if w in val:
            continue
        if F.kind[w] == 'e':                                # exp(a) with a in the new variable
            a = compose(G, F.info[w][1].n, val) / compose(G, F.info[w][1].d, val)
            val[w] = G.expgen(a, 'x') if not a.is_const() else G.conv(F.expr[w])
        else:
            k, rhs = rel[w]
            val[w] = G.radical(compose(G, rhs, val), k, F.expr[w])
    g = compose(G, f.n, val) / compose(G, f.d, val) * factor(G, T, val)
    left = [i for i in range(t) if F.kind[i] in 'bwelsc' and (g.n.degrees()[i] > 0 or g.d.degrees()[i] > 0)]
    if left:
        raise NotDone
    return G, g


def base_change(F, f, tree, phi, given=None, back=None):
    """the base variable is phi(G, t)"""
    v = {F.b: phi}
    v.update(given or {})
    return change(F, f, tree, v, lambda G, T, val: G.D(val[F.b]), back)


def compose(G, p, val):
    """polynomial p with generators replaced by elements of G"""
    idx = [i for i in val if p.degrees()[i] > 0]
    if not idx:
        return El(G, p)
    parts = {}
    for m, c in p.to_dict().items():
        k = tuple(m[i] for i in idx)
        m = list(m)
        for i in idx:
            m[i] = 0
        parts.setdefault(k, {})[tuple(m)] = c
    pw = {}

    def power(i, k):
        if (i, k) not in pw:
            pw[i, k] = G.one if k == 0 else power(i, k - 1) * val[i]
        return pw[i, k]
    G.tick()
    # common denominator of the powers
    r = G.zero
    for k, d in parts.items():
        t = El(G, G.ctx.from_dict(d))
        for i, e in zip(idx, k):
            if e:
                t = t * power(i, e)
        r = r + t
    return r


def linear_in(F, p, b):
    """p = a b + c with constant a, c: (a, c)"""
    l = up(F, p, b)
    return (l[1], l[0]) if len(l) == 2 and l[0].is_const() and l[1].is_const() else None


def power_sub(F, f):
    """b^k as new variable: every term of f*b and of the roots (after taking a power of b out) lies in b^k"""
    b = F.b
    ws = used_roots(F, f)
    if any(F.kind[j] == 'w' for w in ws for j in F.pused(F.rel[w][1])):
        return None
    shape = {}
    g = 0
    for w in ws:
        k, rhs = F.rel[w]
        es = sorted({int(m[b]) for m in rhs.to_dict()})
        for e in es:
            g = gcd(g, e - es[0])
        shape[w] = (k, es[0])
    exps = []
    for p in (f.n, f.d):
        exps.append([(int(m[b]), [m[w] for w in ws]) for m in p.to_dict()])
    if not ws:
        for l in exps:
            for m, _ in l:
                g = gcd(g, m - l[0][0])
    if g < 2:
        if g == 0 and ws:                       # roots of pure powers cannot happen here: taken out before
            return None
        return None
    for k in sorted((d for d in range(2, g + 1) if g % d == 0), reverse=True):
        # w = b^j * v with v^n = b^(s - n j) * (series in b^k): the order s - n j must be a multiple of k
        sh = {}
        for w in ws:
            n, s = shape[w]
            j = next((j for j in range(0, k) if (s - n * j) % k == 0), None)
            if j is None:
                break
            sh[w] = j
        if len(sh) < len(ws):
            continue
        ok, base = True, []
        for l in exps:
            v = {(m + sum(int(a) * sh[w] for a, w in zip(c, ws))) % k for m, c in l}
            ok = ok and len(v) == 1
            base.append(v.pop() if v else 0)
        ok = ok and (base[0] - base[1] + 1) % k == 0
        if ok:
            return do_power(F, f, k, ws, sh)
    return None


def do_power(F, f, k, ws, sh):
    b = F.b
    G = F.clone()
    x = F.expr[b]
    t = G.new('b', x ** k)
    G.root = (F, t, F.gen(b) ** k)
    G.b, G.der, G.xsq, G.info = t, {t: G.one}, [], {}
    G.kind[b] = 'k'
    rel = {w: G.rel.pop(w) for w in ws}
    for w in [i for i in G.rel if G.kind[i] == 'w'] + ws:
        G.rel.pop(w, None)
        G.kind[w] = 'k'
    T = G.gen(t)

    def down(p, shift):
        """b^shift * p(b) in t"""
        r = G.zero
        for m, c in p.to_dict().items():
            e = int(m[b]) + shift
            if e % k:
                raise NotDone
            r = r + El(G, G.ctx.from_dict({m[:b] + (0,) + m[b + 1:]: c})) * T ** (e // k)
        return r
    val = {}
    for w in ws:
        n, rhs = rel[w]
        val[w] = G.radical(down(rhs, -n * sh[w]), n, F.expr[w] * x ** (-sh[w]))     # w = b^sh * value

    def full(p):
        r, by = {}, {}
        for m, c in p.to_dict().items():
            key = tuple(m[w] for w in ws)
            mm = list(m)
            for w in ws:
                mm[w] = 0
            mm[b] = int(mm[b]) + sum(int(a) * sh[w] for a, w in zip(key, ws))
            by.setdefault(key, []).append((tuple(mm), c))
        return by
    out = []
    first = None
    for p in (f.n, f.d):
        by = full(p)
        if first is None:
            first = min(int(m[b]) for l in by.values() for m, _ in l) % k
            sh0 = -first
        else:
            sh0 = -(min(int(m[b]) for l in by.values() for m, _ in l) % k)
        r = G.zero
        for key, l in by.items():
            t1 = down(G.ctx.from_dict(dict(l)), sh0)
            for a, w in zip(key, ws):
                t1 = t1 * val[w] ** a
            r = r + t1
        out.append((r, sh0))
    # f = b^(s0-s1) n/d, db = dt/(k b^(k-1))
    e = -out[0][1] + out[1][1] + 1 - k
    if e % k:
        raise NotDone
    return G, out[0][0] / out[1][0] * T ** (e // k) / k


def integrate(F, f, depth=0):
    """integral of f in K(b, roots)"""
    F.tick()
    ws = used_roots(F, f)
    us = F.used(f)
    if any(F.kind[i] not in 'bw' for i in us) or any(F.kind[j] not in 'bw' for w in ws for j in F.pused(F.rel[w][1])):
        raise NotDone
    if not us:
        return Res(F, f * F.gen(F.b))
    if not ws:
        return ratint(F, f, F.b)
    if depth > 6:
        raise NotDone
    b = F.b

    def on(p):
        G, g = p
        return lift(F, f, integrate(G, g, depth + 1))
    p = power_sub(F, f)
    if p is not None:
        return on(p)
    nested = {j for w in ws for j in F.pused(F.rel[w][1]) if F.kind[j] == 'w'}
    top = [w for w in ws if w in F.used(f)]
    # two different linear expressions: term by term when every term has a quotient of them under its root
    if len(ws) > 1 and not nested and any(F.rel[w][0] > 2 for w in ws):
        try:
            R = Res(F)
            for W, C in components(F, f, ws):
                R.add(one_root(F, W, C))
            return R
        except NotDone:
            pass
    # a root of a linear expression as variable
    for w in ws:
        k, rhs = F.rel[w]
        l = linear_in(F, rhs, b) if F.pused(rhs) == [b] else None
        if l and (len(ws) == 1 or w in nested or k > 2 or not any(linear_in(F, F.rel[v][1], b) for v in ws if v != w) or F.deg(El(F, f.d), w)):
            a, c = l
            return on(base_change(F, f, F.expr[w], lambda G, t: (t ** k - G.imp(c)) / G.imp(a), {w: lambda G, t: t}, F.gen(w)))
    # ((b-p)(b-q)^(k-1))^(1/k): the root of a quotient
    for w in ws:
        k, rhs = F.rel[w]
        if k > 2 and F.pused(rhs) == [b]:
            fs = [(q, e) for q, e in F.factor(rhs)[1] if q.degrees()[b] > 0]
            if len(fs) == 2 and all(q.degrees()[b] == 1 for q, e in fs) and sum(e for q, e in fs) % k == 0:
                p = quotient_root(F, f, w, k, fs)
                if p is not None:
                    return on(p)
    # Euler's substitution when another root needs it
    for w in ws:
        k, rhs = F.rel[w]
        if k == 2 and F.pused(rhs) == [b] and rhs.degrees()[b] == 2 and w in nested:
            return on(euler(F, f, w))
    if nested:
        raise NotDone
    R = Res(F)
    for W, C in components(F, f, ws):
        R.add(one_root(F, W, C))
    return R


def lift(F, f, R):
    """a result over another base variable is kept as it is, with its own field"""
    if R.left:
        raise NotDone
    return Outer(F, f, R)


class Outer(Res):
    """result in another field; as seen from F it is one closed piece with derivative f"""

    def __init__(self, F, f, inner):
        Res.__init__(self, F, None, f, [])
        self.inner = inner

    def scale(self, c):
        r = Res(self.F, None, self.s * c, [('tree', c, self.tree())])
        return r

    def tree(self, alt=0):
        return self.inner.tree(alt)


def as_res(R):
    """the same result with its field part inside the field of the integrand, where that is possible"""
    if not isinstance(R, Outer):
        return R
    F, I = R.F, as_res(R.inner)
    G = I.F
    try:
        if getattr(G, 'root', (None,))[0] is not F or G.root[2] is None:
            raise NoField
        g = carry(F, G, I.g)
        rest = Res(G, None, I.s, I.pieces)
        s = R.s - F.D(g)
        return Res(F, g, s, [('tree', F.one, rest.tree())] if I.pieces else [])
    except (NoField, KeyError, ZeroDivisionError):
        return Res(F, None, R.s, [('tree', F.one, R.tree())])


def carry(F, G, a):
    """element of G as an element of F"""
    dn, dd = a.n.degrees(), a.d.degrees()
    val = {}
    for i, k in enumerate(G.kind):
        if dn[i] > 0 or dd[i] > 0:
            if i == G.root[1]:
                val[i] = G.root[2]
            elif G.kind[i] == 'e' and G.info.get(i, ('',))[0] == 'exp':
                val[i] = F.expgen(carry(F, G, G.info[i][1]), 'x')
            elif i >= len(F.kind) or F.kind[i] != k or F.expr[i] != G.expr[i]:
                val[i] = F.conv(G.expr[i])
    return compose(F, a.n, val) / compose(F, a.d, val)


def quotient_root(F, f, w, k, fs):
    (p, e1), (q, e2) = fs
    P, Q = up(F, p, F.b), up(F, q, F.b)
    rhs = F.rel[w][1]
    if gcd(e1, k) != 1:
        return None
    # w^k = c p^e1 q^(k-e1); s e1 = 1 mod k; t = w^s / (p^i q^j) with t^k = c^s p/q
    s = pow(e1, -1, k)
    i, j = (s * e1 - 1) // k, (s * e2 + 1) // k
    c = El(F, rhs) / (El(F, p) ** e1 * El(F, q) ** e2)
    cs = c ** s
    back = F.gen(w) ** s / (El(F, p) ** i * El(F, q) ** j)

    def phi(G, t):
        u = t ** k / G.imp(cs)                            # p/q
        return (G.imp(Q[0]) * u - G.imp(P[0])) / (G.imp(P[1]) - G.imp(Q[1]) * u)

    def val(G, t):
        # w = from t: w^s known, and w^k; s*e1 - k*i' = 1 gives w = (w^s)^e1 / (w^k)^i'
        b = phi(G, t)
        pp, qq = G.imp(P[0]) + G.imp(P[1]) * b, G.imp(Q[0]) + G.imp(Q[1]) * b
        ws = t * pp ** i * qq ** j
        wk = G.imp(c) * pp ** e1 * qq ** e2
        return ws ** e1 / wk ** ((s * e1 - 1) // k)
    return base_change(F, f, F.to_expr(back), phi, {w: val}, back)


def mono_(F, W):
    m = F.one
    for w, e in W.items():
        m = m * F.gen(w) ** e
    return m


def two_linear(F, C, W):
    """C * W with W^k = c p^e1 q^e2, p and q linear, e1 + e2 divisible by k: t with t^k = c' p/q is the new variable"""
    k = 1
    for w in W:
        k = lcm(k, F.rel[w][0])
    v, c = {}, F.one
    for w, e in W.items():
        n, rhs = F.rel[w]
        c0, fs = F.factor(rhs)
        c = c * F.el(c0) ** (e * k // n)
        for q, m in fs:
            if F.pused(q):
                v[str(q)] = (q, v.get(str(q), (q, 0))[1] + m * e * k // n)
            else:
                c = c * El(F, q) ** (m * e * k // n)
    vs = [t for t in v.values() if t[1]]
    if len(vs) != 2 or any(q.degrees()[F.b] != 1 for q, _ in vs) or (vs[0][1] + vs[1][1]) % k:
        return None
    (p, e1), (q, e2) = vs
    g = gcd(gcd(e1, e2), k)
    if g > 1:                                               # W^(k/g) = jump * ...: not needed so far
        return None
    P, Q, pe, qe = up(F, p, F.b), up(F, q, F.b), El(F, p), El(F, q)
    s = pow(e1, -1, k)
    i, j = (s * e1 - 1) // k, (s * e2 + 1) // k
    m = mono_(F, W)
    back = m ** s / (pe ** i * qe ** j)                     # back^k = c^s p/q
    cs = c ** s

    def phi(G, t):
        u = t ** k / G.imp(cs)
        return (G.imp(Q[0]) * u - G.imp(P[0])) / (G.imp(P[1]) - G.imp(Q[1]) * u)

    def factor(G, t, val):
        b = val[F.b]
        pp, qq = G.imp(P[0]) + G.imp(P[1]) * b, G.imp(Q[0]) + G.imp(Q[1]) * b
        w1 = (t * pp ** i * qq ** j) ** e1 / (G.imp(c) * pp ** e1 * qq ** e2) ** i if e1 >= 0 else None
        if w1 is None:
            w1 = (G.imp(c) * pp ** e1 * qq ** e2) ** (-i) * (t * pp ** i * qq ** j) ** e1
        return w1 * G.D(b)
    return change(F, C, F.to_expr(back), {F.b: phi}, factor, back)


def euler(F, f, w):
    """sqrt(a b^2 + c1 b + c0) = t - sqrt(a) b, or t b + sqrt(c0) (Euler)"""
    c0, c1, a = up(F, F.rel[w][1], F.b)
    ra, rc = F.sqrt(a, False), F.sqrt(c0, False)
    x, we = F.expr[F.b], F.expr[w]
    if (ra is None or F.imag_ is not None and sgn(F, a) == -1) and rc is not None and rc and sgn(F, c0) != -1:
        phi = lambda G, t: (G.imp(c1) - 2 * G.imp(rc) * t) / (t * t - G.imp(a))
        return base_change(F, f, (we - F.to_expr(rc)) / x, phi, {w: lambda G, t: t * phi(G, t) + G.imp(rc)},
                           (F.gen(w) - rc) / F.gen(F.b))
    if ra is None:
        ra = F.sqrt(a)
    phi = lambda G, t: (t * t - G.imp(c0)) / (G.imp(c1) + 2 * G.imp(ra) * t)
    return base_change(F, f, we + F.to_expr(ra) * x, phi, {w: lambda G, t: t - G.imp(ra) * phi(G, t)}, F.gen(w) + ra * F.gen(F.b))


def components(F, f, ws):
    """f as a sum of W * C, W a monomial in the roots (dictionary index -> exponent), C in K(b)"""
    for w in ws:
        if F.rel[w][0] > 2:
            f = F.clear(f, w)
    o = {}
    for m, c in f.n.to_dict().items():
        key = tuple(m[w] for w in ws)
        mm = list(m)
        for w in ws:
            mm[w] = 0
        o.setdefault(key, {})[tuple(mm)] = c
    if any(f.d.degrees()[w] > 0 for w in ws):
        raise NotDone
    return [({w: e for w, e in zip(ws, k) if e}, El(F, F.ctx.from_dict(d), f.d)) for k, d in sorted(o.items())]


def one_root(F, W, C):
    """integral of C * W"""
    b = F.b
    if not W:
        return ratint(F, C, b)
    if any(F.rel[w][0] != 2 for w in W):
        p = two_linear(F, C, W)
        if p is not None:
            return as_res(lift(F, C * mono_(F, W), integrate(*p, 1)))
        from .exppoly import rational_factor
        eta, m = F.zero, F.one
        for w, e in W.items():
            eta = eta + F.dgen(w) / F.gen(w) * e
            m = m * F.gen(w) ** e
        y = rational_factor(F, eta, C)
        return Res(F, y * m)
    # square roots: W = P * s, s^2 = Q squarefree
    H, m = F.one_p, F.one
    for w in W:
        H, m = H * F.rel[w][1], m * F.gen(w)
    c, fs = F.factor(H)
    P, Q = F.one, F.el(c)
    for q, e in fs:
        P = P * El(F, q ** (e // 2))
        if e % 2:
            Q = Q * El(F, q)
    s = m / P
    if not F.pused(Q.n):
        return ratint(F, C * P, b).scale(s) if not F.used(s) else _const_root(F, C, P, s)
    return root_hermite(F, C * P * Q, Q, s)


def _const_root(F, C, P, s):
    raise NotDone


def root_hermite(F, C, Q, s):
    """integral of C/s, s^2 = Q squarefree in K[b]"""
    b = F.b
    q_ = up(F, Q.n, b)
    dQ = up_scale(up_diff(q_), F.el(1) / 2)                 # Q'/2
    P, parts = split_parts(F, C, b)
    g = F.zero                                              # algebraic part is g*s
    simple = []
    for q, e, A in parts:
        dq = up_diff(q)
        w, r = up_divmod(F, q_, q)
        qe = up_el(F, q, b)
        if not r:                                           # q divides Q
            iv = up_inv(F, up_mul(F, dq, w), q)
            for j in range(e, 0, -1):
                B = up_divmod(F, up_mul(F, up_divmod(F, A, q)[1], up_scale(iv, F.el(Fraction(2, 1 - 2 * j)))), q)[1]
                g = g + up_el(F, B, b) / qe ** j
                X = up_add(up_mul(F, up_diff(B), up_mul(F, w, q)), up_mul(F, B, dQ))
                X = up_add(X, up_scale(up_mul(F, up_mul(F, B, dq), w), F.el(-j)))
                A, r = up_divmod(F, up_add(A, up_neg(X)), q)
                if r:
                    raise NotDone('hermite')
            P = up_add(P, A)
            continue
        if e > 1:
            iv = up_inv(F, up_mul(F, dq, q_), q)
        for j in range(e, 1, -1):
            B = up_divmod(F, up_mul(F, up_divmod(F, A, q)[1], up_scale(iv, F.el(Fraction(-1, j - 1)))), q)[1]
            g = g + up_el(F, B, b) / qe ** (j - 1)
            X = up_mul(F, up_add(up_mul(F, up_diff(B), q_), up_mul(F, B, dQ)), q)
            X = up_add(X, up_scale(up_mul(F, up_mul(F, B, dq), q_), F.el(1 - j)))
            A, r = up_divmod(F, up_add(A, up_neg(X)), q)
            if r:
                raise NotDone('hermite')
        A0, A = up_divmod(F, A, q)
        P = up_add(P, A0)
        if A:
            simple.append((q, A))
    m = len(q_) - 1
    top = F.zero
    while len(P) - 1 >= m - 1 and P:                        # (b^k s)' s = k b^(k-1) Q + b^k Q'/2
        k = len(P) - m
        c = P[-1] / (q_[-1] * (F.el(k) + F.el(Fraction(m, 2)))) if k + Fraction(m, 2) else None
        X = up_mul(F, [F.zero] * k + [c], dQ)
        if k:
            X = up_add(X, up_mul(F, [F.zero] * (k - 1) + [c * k], q_))
        top = top + c * F.gen(b) ** k
        P = up_add(P, up_neg(X))
    R = Res(F, (g + top) * s)
    if P:
        if m > 2:
            raise NotDone('elliptic')
        lam = P[0]
        a, c1 = q_[2], q_[1]
        R.add(Res(F, None, lam / s, [('A', lam, a, 2 * a * F.gen(b) + c1, 2 * s)]))
    if simple and m > 2:
        raise NotDone('third kind')
    for q, A in simple:
        ps = even_case(F, q, A, q_, s) if len(q) > 3 else None
        R.add(Res(F, None, up_el(F, A, b) / up_el(F, q, b) / s, ps or root_logs(F, q, A, q_, s)))
    return R


def even_case(F, q, A, q_, s):
    """A/(q s) with q and s^2 = Q0 + Q2 b^2 even: s for the odd part of A, b/s for the even part as new variable"""
    if q_[1] or any(q[1::2]) or len(q_) != 3:
        return None
    b, o = F.b, []
    odd, evn = [F.zero if i % 2 == 0 else c for i, c in enumerate(A)], [F.zero if i % 2 else c for i, c in enumerate(A)]
    for part, back in ((odd, s), (evn, F.gen(b) / s)):
        if not any(part):
            continue
        G, _ = change(F, F.one, F.to_expr(back), {}, lambda G, t, v: G.one, back)
        T, Q0, Q2 = G.gen(G.b), G.imp(q_[0]), G.imp(q_[2])
        y2 = (T * T - Q0) / Q2 if part is odd else Q0 * T * T / (1 - Q2 * T * T)

        def ev(l):
            r = G.zero
            for c in reversed(l):
                r = r * y2 + G.imp(c)
            return r
        h = ev(part[1::2]) / ev(q[::2]) / Q2 if part is odd else ev(part[::2]) / ev(q[::2]) / (1 - Q2 * T * T)
        o.append(('tree', F.one, ratint(G, h, G.b).tree()))
    return o


def pole(F, r, c, q_, s):
    """c/((b - r) s): -c T(Q(r), 2 s/(2 Q(r) + Q'(r)(b - r)))"""
    Qr = up_at(F, q_, r)
    u = 2 * Qr + up_at(F, up_diff(q_), r) * (F.gen(F.b) - r)
    return ('T', -c, Qr, 2 * s / u)


def root_logs(F, q, A, q_, s):
    """pieces for the integral of A/(q s), q irreducible and prime to Q = s^2, deg Q <= 2"""
    b = F.b
    if algebraic_constants(F, up_el(F, A, b).n) and len(q) > 2:
        g = up_gcd(F, q, A)
        if len(g) > 1:
            q, A = up_divmod(F, q, g)[0], up_divmod(F, A, g)[0]
    if len(q) == 2:
        return [pole(F, -q[0] / q[1], A[0] / q[1], q_, s)]
    if len(q) == 3:
        a0, a1 = (A + [F.zero, F.zero])[:2]
        q0, q1, q2 = q
        D = q1 * q1 - 4 * q0 * q2
        r0, r1 = -q1 / (2 * q2), F.one / (2 * q2)
        c0, c1 = a1 / (2 * q2), (a0 + a1 * r0) / D
        Q2 = q_[2] if len(q_) == 3 else F.zero
        Qa = up_at(F, q_, r0) + Q2 * r1 * r1 * D
        Qb = up_at(F, up_diff(q_), r0) * r1
        y = F.gen(b) - r0
        if not Qb and Q2:
            o = []
            if c0:
                o.append(('T', -2 * c0, Qa, s / Qa))
            if c1:
                E = up_at(F, q, r0)
                o.append(('T', c1 * D / E, -q2 * Qa / E, y / s))
            return o
        d = F.sqrt(D, False)
        if d is None and sgn(F, D) == 1:
            d = F.sqrt(D)
        if d is not None and sgn(F, D) != -1:
            return [pole(F, r0 + r1 * d, c0 + c1 * d, q_, s), pole(F, r0 - r1 * d, c0 - c1 * d, q_, s)]
        # e = e0 + e1 d, e^2 = Q(r)
        N_ = F.sqrt(Qa * Qa - D * Qb * Qb)
        n2 = (Qa + N_) / 2
        e0 = F.sqrt(n2)
        e1 = Qb / (2 * e0)
        nn = e0 * e0 - D * e1 * e1
        k0, k1 = (c0 * e0 - D * c1 * e1) / nn, (c1 * e0 - c0 * e1) / nn
        dq0, dq1 = up_at(F, up_diff(q_), r0), 2 * Q2 * r1
        u0, u1 = 2 * Qa + dq0 * y - dq1 * r1 * D, 2 * Qb + dq1 * y - dq0 * r1
        w0, w1 = u0 + 2 * e0 * s, u1 + 2 * e1 * s
        o = []
        if k0:
            o.append(('log', -k0, (w0 * w0 - D * w1 * w1) / up_el(F, q, b)))
        if k1:
            z = (w1 * y + r1 * w0) / (w0 * y + D * r1 * w1)
            o.append(('T', -2 * k1 * D, D, z))
        return o
    # sum over the roots of q
    t = sp.Symbol('_t')
    x = F.expr[b]
    F.expr[b] = t
    try:
        qt = F.pexpr(up_el(F, q, b).n)
        res = F.to_expr(up_el(F, A, b) / up_el(F, up_diff(q), b))
        Qt, dQt = F.to_expr(up_el(F, q_, b)), F.to_expr(up_el(F, up_diff(q_), b))
    finally:
        F.expr[b] = x
    from .rational import rootsum
    rt = sp.sqrt(Qt)
    lg = sp.log((2 * Qt + dQt * (x - t) + 2 * rt * F.to_expr(s)) / (x - t))
    return [('tree', F.one, rootsum(qt, t, -res / rt * lg))]
