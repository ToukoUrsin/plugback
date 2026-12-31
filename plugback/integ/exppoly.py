"""Exponential factors: integrals of R(b)*W with W'/W in K(b). The antiderivative is y*W with y rational or it is not elementary
(Liouville; Rosenlicht 1972); y' + eta*y = R is solved by bounds for the poles and the degree (Risch 1969; Bronstein 2005, ch. 6)."""
import sympy as sp
from ._field import El, Slow, Field, up, up_add, up_neg, up_scale, up_mul, up_divmod, up_inv, up_diff, up_el
from .rational import Res, NotDone


def rational_factor(F, eta, R):
    """y in K(b) with y' + eta y = R, else NotDone"""
    y, rest = rde(F, eta, R)
    if rest:
        raise NotDone
    return y


def _int(c):
    r = c.rat()
    return int(r) if r is not None and r.denominator == 1 else None


def rde(F, eta, R):
    """(y, rest) with y' + eta y + rest = R"""
    b = F.b
    if not R:
        return F.zero, F.zero
    F.tick()
    fr = {str(q): (q, e) for q, e in F.factor(R.d)[1] if q.degrees()[b] > 0}
    fe = {str(q): (q, e) for q, e in F.factor(eta.d)[1] if q.degrees()[b] > 0}
    E = F.one
    for k in sorted(set(fr) | set(fe)):
        q = (fr.get(k) or fe.get(k))[0]
        eR, ee = fr.get(k, (0, 0))[1], fe.get(k, (0, 0))[1]
        if ee >= 2:
            n = eR - ee
        else:
            n = eR - 1
            if ee == 1:
                # residue of eta at q: constant integer?
                Q = up(F, q, b)
                rest = El(F, eta.d) / El(F, q)
                den = up_mul(F, up(F, rest.n, b), up_diff(Q))
                r = up_divmod(F, up_mul(F, up_divmod(F, up(F, eta.n, b), Q)[1], up_inv(F, den, Q)), Q)[1]
                r = up_scale(r, El(F, rest.d))
                c = _int(r[0]) if len(r) == 1 else None
                if c is not None and c > n:
                    n = c
        if n > 0:
            E = E * El(F, q) ** n
    # y = P/E: P' + (eta - E'/E) P = R E
    h = eta - F.D(E) / E if E.n.degrees()[b] > 0 else eta
    c = R * E
    a = El(F, h.d) * (El(F, c.d) / El(F, h.d.gcd(c.d)))
    A, B, C = up(F, a.n, b), up(F, (h * a).n, b), up(F, (c * a).n, b)
    ka, kb, kc = El(F, a.d), El(F, (h * a).d), El(F, (c * a).d)
    B, C = up_scale(B, ka / kb), up_scale(C, ka / kc)
    da, db, dc = len(A) - 1, len(B) - 1, len(C) - 1
    if db > da - 1:
        n = dc - db
    elif db < da - 1:
        n = dc - da + 1
    else:
        n = dc - db
        k = _int(-B[-1] / A[-1])
        if k is not None and k > n:
            n = k
    if n < 0 and db < da - 1 and dc == db:
        n = 0
    s = max(da - 1, db)
    if n > 80:
        raise Slow
    def image(k, v):
        """A P' + B P for P = v b^k"""
        X = up_scale([F.zero] * k + B, v)
        return up_add(X, up_scale([F.zero] * (k - 1) + A, v * k)) if k else X
    n = max(n, -1)
    P, H, CH, stuck = [F.zero] * (n + 1), None, None, False
    for k in range(n, -1, -1):
        piv, at = F.zero, k + s if k else db
        if k and da - 1 == s:
            piv = piv + A[-1] * k
        if db == s or not k:
            piv = piv + B[-1]
        t = C[at] if at < len(C) else F.zero
        if not piv:
            if t:
                stuck = True
                break
            if H is None:                                   # P may hold a free multiple of a polynomial with this top term
                H = [F.zero] * (n + 1)
                H[k] = F.one
                CH = up_neg(image(k, F.one))
            continue
        if t:
            P[k] = t / piv
            C = up_add(C, up_neg(image(k, P[k])))
        if H is not None and at < len(CH) and CH[at]:
            H[k] = CH[at] / piv
            CH = up_add(CH, up_neg(image(k, H[k])))
    if C and CH and not stuck:
        c = -C[-1] / CH[-1]
        if not up_add(C, up_scale(CH, c)):
            P, C = [p + c * h for p, h in zip(P, H)], []
    rest = up_el(F, C, b) / (a * E) if C else F.zero
    return up_el(F, P, b) / E, rest


def factors(F, f):
    """f as a sum of C * W: W a monomial in exponentials, powers and roots; [(dictionary, C in K(b))]"""
    es = [i for i in F.used(f) if F.kind[i] == 'e']
    ws = [i for i in F.used(f) if F.kind[i] == 'w']
    for w in ws:
        if F.rel[w][0] > 2:
            f = F.clear(f, w)
    d = f.d
    dm = {}
    for i in es:                                            # the denominator may hold a monomial in the exponentials
        v = [m[i] for m in d.monoms()]
        dm[i] = min(v)
        if max(v) != min(v):
            raise NotDone
    if any(d.degrees()[w] > 0 for w in ws):
        raise NotDone
    if es:
        d = F.ctx.from_dict({tuple(0 if i in dm else e for i, e in enumerate(m)): c for m, c in d.to_dict().items()})
    o = {}
    idx = es + ws
    for m, c in f.n.to_dict().items():
        key = tuple(int(m[i]) - dm.get(i, 0) for i in idx)
        mm = tuple(0 if i in idx else e for i, e in enumerate(m))
        o.setdefault(key, {})[mm] = c
    r = [({i: e for i, e in zip(idx, k) if e}, El(F, F.ctx.from_dict(p), d)) for k, p in sorted(o.items())]
    if any(j != F.b for _, C in r for j in F.used(C)):
        raise NotDone
    return r


def eta_of(F, W):
    eta = F.zero
    for i, e in W.items():
        eta = eta + F.dgen(i) / F.gen(i) * e
    if any(j != F.b for j in F.used(eta)):
        raise NotDone
    return eta


def mono(F, W):
    m = F.one
    for i, e in W.items():
        m = m * F.gen(i) ** e
    return m


def rest_tree(F, t):
    """R(b)*W with all exponentials under one exp"""
    a = F.zero
    for i in F.used(t):
        if F.kind[i] == 'e' and F.info[i][0] == 'exp':
            k = int(t.n.degrees()[i]) - int(t.d.degrees()[i])
            a, t = a + F.info[i][1] * k, t / F.gen(i) ** k
    return F.to_expr(t) * sp.exp(sp.expand(F.to_expr(a, False)))


def integrate(F, f):
    """sum of terms R*W; terms without exponential go to roots.py"""
    from . import roots
    R = Res(F)
    alg = F.zero
    for W, C in factors(F, f):
        if any(F.kind[i] == 'e' for i in W):
            eta = eta_of(F, W)
            if not eta:                                     # x^p * x^(-p): cannot happen in one field, kept for safety
                raise NotDone
            y, rest = rde(F, eta, C)
            if rest:
                if not F.partial:
                    raise NotDone
                R.left.append(rest_tree(F, rest * mono(F, W)))
            R.g = R.g + y * mono(F, W)
        else:
            alg = alg + C * mono(F, W)
    if alg:
        R.add(roots.as_res(roots.integrate(F, alg)))
    return R


def split_imag(F, a):
    """a = u + i v for an argument"""
    i = F.iidx()
    if i is None:
        return a, F.zero
    l = F.coef_list(a.n, i)
    return El(F, l[0], a.d), El(F, l[1], a.d) if len(l) > 1 else F.zero


def real_tree(F, g, pieces=()):
    """element of a field with exp(i u): written with sine and cosine"""
    kern = {i: t[1] for i, t in F.info.items() if t[0] in ('exp', 'cexp')}
    use = [i for i in kern if g.n.degrees()[i] > 0 or g.d.degrees()[i] > 0]
    d, low = g.d, {}
    for i in use:
        v = [m[i] for m in d.monoms()]
        if max(v) != min(v):
            return F.to_expr(g)
        low[i] = v[0]
    d = F.ctx.from_dict({tuple(0 if i in low else e for i, e in enumerate(m)): c for m, c in d.to_dict().items()})
    o = {}
    for m, c in g.n.to_dict().items():
        key = tuple(int(m[i]) - low[i] for i in use)
        o.setdefault(key, {})[tuple(0 if i in low else e for i, e in enumerate(m))] = c
    acc, order = {}, []
    for k, p in o.items():
        c = El(F, F.ctx.from_dict(p), d)
        a = F.zero
        for i, e in zip(use, k):
            a = a + kern[i] * e
        u, v = split_imag(F, a)
        s = 1
        if v and v.n.leading_coefficient() < 0:
            v, s = -v, -1
        key = (u, v)
        if key not in acc:
            acc[key] = [F.zero, F.zero]
            order.append(key)
        acc[key][0] = acc[key][0] + c
        if v:
            acc[key][1] = acc[key][1] + F.imag() * c * s
    out = []
    for u, v in order:
        C, D = acc[u, v]
        eu, ev = sp.exp(sp.expand(F.to_expr(u, False))), sp.expand(F.to_expr(v, False))
        out.append(eu * (F.to_expr(C) * sp.cos(ev) + F.to_expr(D) * sp.sin(ev)) if v else eu * F.to_expr(C))
    return sp.Add(*out)


def by_exponentials(e, x, assume, clock, solve=None):
    """polynomials in sine and cosine through exp(i u), read back in real form"""
    F = Field(x, assume, len(e.free_symbols), True, clock)
    F.prepare([e])
    f = F.conv(e)
    try:
        R = integrate(F, f)
    except NotDone:
        if solve is None or not any(F.kind[i] == 'l' for i in F.used(f)):
            raise
        R = solve(F, f)
    rest = Res(F, None, R.s, R.pieces)
    return real_tree(F, R.g) + rest.tree()


def with_rest(e, x, assume, clock, cplx, solve, ask):
    """the elementary part by the rules; what no rule can do goes to ask(tree) -> tree or None"""
    F = Field(x, assume, len(e.free_symbols), cplx, clock)
    F.partial = True
    F.prepare([e])
    R = solve(F, F.conv(e))
    if not R.left or len(R.left) > 6:
        raise NotDone
    o = [(real_tree(F, R.g) if cplx else F.to_expr(R.g)) + Res(F, None, R.s, R.pieces).tree()]
    for t in R.left:
        r = ask(t)
        if r is None:
            raise NotDone
        o.append(r)
    return sp.Add(*o)
