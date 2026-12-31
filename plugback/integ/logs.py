"""Logarithms, inverse trigonometric functions and other primitives t (t' in the field below): Hermite reduction and residues for
the part with t in the denominator, and integration of polynomials in t from the top coefficient down
(Bronstein, Symbolic Integration I, 2005, sec. 5.3, 5.6, 5.8; by parts is the first step of it)."""
from fractions import Fraction
from ._field import El, up, up_add, up_neg, up_scale, up_mul, up_divmod, up_inv, up_el
from .rational import NotDone, Res, split_parts
from .roots import as_res
from .exppoly import rest_tree


def below(F, i, j):
    """does generator j stand in the derivative or relation of i?"""
    seen, todo = set(), [i]
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        if F.kind[k] == 'w':
            nxt = F.pused(F.rel[k][1])
        elif F.kind[k] in 'elsc':
            nxt = F.used(F.dgen(k))
            if F.info[k][0] == 'exp':
                nxt = nxt + F.used(F.info[k][1])
        else:
            nxt = []
        if j in nxt:
            return True
        todo += nxt
    return False


def tops(F, f):
    """primitives of f on which nothing else in f depends"""
    us = F.used(f)
    return [i for i in reversed(us) if F.kind[i] == 'l' and not any(below(F, j, i) for j in us if j != i)]


def combination(F, s, ds):
    """constants c with s = sum c_i ds_i, or None"""
    if not s:
        return [F.zero] * len(ds)
    for i, d in enumerate(ds):
        c = s / d
        if c.is_const():
            return [c if j == i else F.zero for j in range(len(ds))]
    if len(ds) < 2:
        return None
    den = s.d
    for d in ds:
        den = den * (d.d / den.gcd(d.d))
    us = [i for i, k in enumerate(F.kind) if k in 'bwelsc']
    rows = {}
    for j, a in enumerate(ds + [s]):
        for m, c in F.red(a.n * (den / a.d)).to_dict().items():
            key = tuple(m[i] for i in us)
            mm = list(m)
            for i in us:
                mm[i] = 0
            rows.setdefault(key, {}).setdefault(j, {})[tuple(mm)] = c
    n = len(ds)
    M = [[El(F, F.ctx.from_dict(r[j])) if j in r else F.zero for j in range(n + 1)] for r in rows.values()]
    piv, at = [], 0
    for j in range(n):
        k = next((i for i in range(at, len(M)) if M[i][j]), None)
        if k is None:
            continue
        M[at], M[k] = M[k], M[at]
        iv = F.one / M[at][j]
        M[at] = [iv * v for v in M[at]]
        for i in range(len(M)):
            if i != at and M[i][j]:
                c = M[i][j]
                M[i] = [v - c * w for v, w in zip(M[i], M[at])]
        piv.append(j)
        at += 1
    if any(M[i][n] for i in range(at, len(M))):
        return None
    out = [F.zero] * n
    for i, j in enumerate(piv):
        out[j] = M[i][n]
    return out


def fractions(F, parts, t):
    """part with t in the denominator: (Res, polynomial in t left over)"""
    R, P = Res(F), []
    for q, e, A in parts:
        qe = up_el(F, q, t)
        Dq = F.D(qe)
        if t not in F.used(qe) or any(Dq.d.degrees()[i] > 0 for i in (t,)):
            raise NotDone
        dq = up_scale(up(F, Dq.n, t), F.one / El(F, Dq.d))
        dm = up_divmod(F, dq, q)[1]
        if not dm:
            raise NotDone('special')
        iv = up_inv(F, dm, q)
        for j in range(e, 1, -1):
            B = up_divmod(F, up_mul(F, up_divmod(F, A, q)[1], up_scale(iv, F.el(Fraction(-1, j - 1)))), q)[1]
            Be = up_el(F, B, t)
            R.g = R.g + Be / qe ** (j - 1)
            X, r = up_divmod(F, up_add(A, up_scale(up_mul(F, B, dq), F.el(j - 1))), q)
            if r:
                raise NotDone
            DB = F.D(Be)
            A = up_add(X, up_neg(up_scale(up(F, DB.n, t), F.one / El(F, DB.d))))
            Q = q
            for _ in range(j - 2):
                Q = up_mul(F, Q, q)
            p, A = up_divmod(F, A, Q)
            P = up_add(P, p)
        if not A:
            continue
        c = up_divmod(F, up_mul(F, A, iv), q)[1]
        s = up_el(F, A, t) / qe
        if len(c) == 1 and c[0].is_const():
            R.pieces.append(('log', c[0], qe))
            d = c[0] * Dq / qe
        elif len(q) == 3:
            # residues c0 +- sqrt(k): k constant
            k1 = c[1] / (2 * q[2]) if len(c) == 2 else F.zero
            c0 = c[0] - k1 * q[1]
            D = q[1] * q[1] - 4 * q[0] * q[2]
            k = k1 * k1 * D
            if not c0.is_const() or not k.is_const() or not k:
                raise NotDone
            W = 1 / (k1 * (2 * q[2] * F.gen(t) + q[1]))
            if c0:
                R.pieces.append(('log', c0, qe))
            R.pieces.append(('T', -2 * k, k, W))
            d = c0 * Dq / qe - 2 * k * F.D(W) / (1 - k * W * W)
        else:
            raise NotDone('residues')
        R.s = R.s + d
        p, r = up_divmod(F, up_add(up(F, (s - d).n, t), []), [El(F, x) for x in F.coef_list((s - d).d, t)]) if s != d else ([], [])
        if r:
            raise NotDone
        P = up_add(P, p)
    return R, P


def polynomial(F, P, t, low):
    """integral of a polynomial in the primitive t; low integrates coefficients"""
    R = Res(F)
    Dt = F.D(F.gen(t))
    ls = [i for i, k in enumerate(F.kind) if k == 'l' and i != t]
    P = list(P)
    for k in range(len(P) - 1, -1, -1):
        F.tick()
        a = P[k]
        if not a:
            continue
        try:
            r = as_res(low(F, a))
        except NotDone:
            if k or not F.partial:
                raise
            R.left.append(rest_tree(F, a))
            return R
        if k == 0:
            return R.add(r)
        if r.left:
            raise NotDone
        co = combination(F, r.s, [Dt] + [F.dgen(i) for i in ls])
        if co is None:
            raise NotDone('polylogarithm')
        g = r.g
        for c, i in zip(co[1:], ls):
            if c:
                g = g + c * F.gen(i)
        R.g = R.g + g * F.gen(t) ** k + co[0] * F.gen(t) ** (k + 1) / (k + 1)
        P[k - 1] = P[k - 1] - k * g * Dt
    return R


def integrate(F, f, low):
    last = NotDone()
    for t in tops(F, f)[:3]:
        try:
            P, parts = split_parts(F, f, t)
            R, P2 = fractions(F, parts, t)
            return R.add(polynomial(F, up_add(P, P2), t, low))
        except (NotDone, ZeroDivisionError) as z:
            last = z
    raise NotDone from last
