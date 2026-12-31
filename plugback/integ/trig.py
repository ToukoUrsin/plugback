"""Rational (or algebraic) functions of sine and cosine of one argument, times the derivative of the argument.
Bioche's rules choose sin, cos, tan or tan of the half angle as the new variable (Fichtenholz II, sec. 286-288)."""
from ._field import El
from .rational import NotDone
from .roots import above, change, compose, only, used_roots


def pair(F, f):
    """the sine/cosine pair that f is a function of"""
    us = F.used(f)
    us = us + [j for i in above(F, f) for j in F.used(F.info[i][1])]
    ts = {F.info[i] for i in us if F.kind[i] in 'sc'}
    for w in used_roots(F, f):
        ts |= {F.info[i] for i in F.pused(F.rel[w][1]) if F.kind[i] in 'sc'}
    if len(ts) > 1:                                         # sin(sin(x)) cos(x): the pair whose argument's derivative divides out
        for t in sorted(ts, key=lambda t: -t[2]):
            if only(F, f / F.D(t[1]), t[2:4]):
                return t
    if len(ts) != 1:
        raise NotDone
    return ts.pop()


def flipped(F, p, i):
    """p with generator i negated"""
    return F.ctx.from_dict({m: (-c if m[i] % 2 else c) for m, c in p.to_dict().items()})


def parity(F, f, s, c, ws):
    """signs of f under (s -> -s), (c -> -c); None when neither even nor odd or when a root is not unchanged"""
    def one(idx):
        def fl(p):
            for i in idx:
                p = flipped(F, p, i)
            return p
        for w in ws:
            if fl(F.rel[w][1]) != F.rel[w][1]:
                return None
        for i in above(F, f):
            u = F.info[i][1]
            if El(F, fl(u.n), fl(u.d)) != u:
                return None
        g = El(F, fl(f.n), fl(f.d))
        return 1 if g == f else -1 if g == -f else None
    return one([s]), one([c]), one([s, c])


def double(F, f, a, s, c):
    """f unchanged under (s, c) -> (-s, -c): written with sine and cosine of the double angle"""
    S, C = F.triggen(2 * a, 'x')
    es = above(F, f)
    val = {}

    def ev(p):
        r = F.zero
        for m, k in p.to_dict().items():
            i, j = int(m[s]), int(m[c])
            if (i + j) % 2:
                raise NotDone
            mm = list(m)
            mm[s] = mm[c] = 0
            t = F.one
            for e in es:
                if mm[e]:
                    t = t * val[e] ** int(mm[e])
                    mm[e] = 0
            h = ((1 - C) / 2) ** (i // 2) * ((1 + C) / 2) ** (j // 2)
            r = r + El(F, F.ctx.from_dict({tuple(mm): k})) * t * (h * S / 2 if i % 2 else h)
        return r

    def both(e):
        try:
            return ev(e.n) / ev(e.d)
        except NotDone:                                     # odd over odd
            return ev(F.red(e.n * F.g[c])) / ev(F.red(e.d * F.g[c]))
    for i in es:
        val[i] = F.expgen(both(F.info[i][1]), 'x')
    return both(f)


def new_variable(F, f, poly_ok=True):
    """(G, integrand) over the new variable"""
    import sympy as sp
    F0, up_ = F, {}

    def home(R, back):
        """the new variable as an element of the field we came from"""
        G, h = R
        if F is not F0:
            G.root = (F0, G.root[1], None if back is None else compose(F0, back.n, up_) / compose(F0, back.d, up_))
        return G, h
    for _ in range(5):
        _, a, s, c = pair(F, f)
        g = f / F.D(a)
        ws = used_roots(F, g)
        if not only(F, g, (s, c)):
            raise NotDone
        es = above(F, g)
        if not poly_ok and not es and not ws and F.used(a) == [F.b] and g.d.is_constant() and parity(F, g, s, c, ws)[2] == 1:
            raise NotDone                                   # polynomial: exponentials give the shorter answer
        ps, pc, both = parity(F, g, s, c, ws)
        half_angle = int(a.d.leading_coefficient()) % 2 == 0
        if both != 1 or ws or (ps, pc) == (-1, -1) and not es and not half_angle:
            break
        H = F.clone()
        s0, c0 = [compose(F0, H.g[i], up_) for i in (s, c)]
        f = double(H, H.imp(f), H.imp(a), s, c)
        if not H.used(f):
            raise NotDone
        S, C = H.triggen(2 * H.imp(a), 'x')
        up_[[i for i, m in enumerate(S.n.degrees()) if m > 0][0]] = 2 * s0 * c0
        up_[[i for i, m in enumerate(C.n.degrees()) if m > 0][0]] = 1 - 2 * s0 * s0
        F = H
    u = sp.expand(F.to_expr(a, False))
    h1 = g / F.gen(c) if pc == -1 else None             # g = h1(s) c
    h2 = even(F, -g / F.gen(s), s, c) if ps == -1 and not ws and not es else None      # g = -h2(c) s
    if h1 is not None and (h2 is None or F.deg(h1, s) <= F.deg(h2, c)):
        return home(change(F, h1, F.expr[s], {s: lambda G, t: t}, lambda G, t, v: G.one, F.gen(s)), F.gen(s))
    if h2 is not None:
        return home(change(F, h2, F.expr[c], {c: lambda G, t: t}, lambda G, t, v: G.one, F.gen(c)), F.gen(c))
    if ps == -1 and es and pc != -1 and not ws:
        return home(cosine(F, g, s, c), F.gen(c))
    return home(half(F, g, s, c, u), (1 - F.gen(c)) / F.gen(s))


def cosine(F, g, s, c):
    """cos as variable when exponentials hold it: s^2 = 1 - c^2 through the other relation"""
    G = F.clone()
    del G.rel[c]
    G.rel[s] = (2, 1 - G.g[c] ** 2)
    h = El(G, g.n, g.d)
    h = -h / G.gen(s)
    G.info = {i: ((v[0], El(G, v[1].n, v[1].d)) if v[0] == 'exp' else v) for i, v in G.info.items()}
    if any(j == s for j in G.used(h)) or any(j == s for i in above(G, h) for j in G.used(G.info[i][1])):
        raise NotDone
    r = change(G, h, F.expr[c], {c: lambda H, t: t}, lambda H, t, v: H.one, None)
    r[0].root = (F, r[0].root[1], F.gen(c))
    return r


def half(F, g, s, c, u):
    import sympy as sp
    return change(F, g, sp.tan(u / 2), {s: lambda G, t: 2 * t / (1 + t * t), c: lambda G, t: (1 - t * t) / (1 + t * t)},
                  lambda G, t, v: 2 / (1 + t * t), (1 - F.gen(c)) / F.gen(s))


def even(F, h, s, c):
    """h even in s: written with c alone"""
    def one(p):
        r = F.zero_p
        for m, k in p.to_dict().items():
            i = int(m[s])
            mm = list(m)
            mm[s] = 0
            r = r + F.ctx.from_dict({tuple(mm): k}) * (1 - F.g[c] ** 2) ** (i // 2)
        return r
    if any(int(m[s]) % 2 for m in h.n.to_dict()) or any(int(m[s]) % 2 for m in h.d.to_dict()):
        n, d = h.n * F.g[s], h.d * F.g[s]
    else:
        n, d = h.n, h.d
    # raw: the relation c^2 = 1 - s^2 must not be used here
    n, d = one(n), one(d)
    g = n.gcd(d)
    return El(F, n / g, d / g, True)
