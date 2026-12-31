"""Linear equations over a field with exp, log, trigonometric, power and arbitrary functions.
Sources: change of variable and normal form: Kamke, Differentialgleichungen I, C.2; choice of the new variable by
testing membership in K(g) with linear algebra; parallel integration with a linear ansatz: Risch-Norman,
Bronstein's pmint description; first-order right factors: Bronstein, Symbolic Integration I, ch. 6 (idea), here as
linear ansatz with indicial exponents."""
import itertools
import sympy as sp
from sympy import S, Rational
from ..field import El, NoField, common, degs, factor
from ..linalg import express_first, nullspace
from ..lang import SF, rootof
from . import rcase as RC
from .rcase import simp_const


def factors(F, p):
    try:
        c, fs = factor(p)
    except Exception:
        return []
    return [(f, int(m)) for f, m in fs if not F.constp(f)]


def exp_of(F, facs, G, k=1):
    """prod P^(k c) * exp(k G)"""
    groups = {}
    out = S.One
    for P, c in facs:
        e = simp_const(c * k)
        groups.setdefault(e, []).append(P.expr() if isinstance(P, El) else P)
    for e, bs in groups.items():
        if e == 0:
            continue
        b = tidy_base(sp.Mul(*bs))
        out *= sp.Pow(b, e)
    g = sp.expand(G.expr()) * k if isinstance(G, El) else G * k
    return out * sp.exp(sp.expand(g))


def tidy_base(b):
    """(sin x-1)(sin x+1) -> cos(x)^2 (up to a constant sign)"""
    e = sp.expand(b)
    for s in e.atoms(sp.sin):
        u = s.args[0]
        if sp.expand(e - s ** 2 + 1) == 0 or sp.expand(e + s ** 2 - 1) == 0:
            return sp.cos(u) ** 2
    return b


def monomials_like(F, p, extra=1, cap=220):
    """monomials of p, those times x, and everything below them in the x direction"""
    out = set()
    xi = 0
    tidx = [i for i in F.vidx]
    for m in p.to_dict():
        mm = tuple(m[i] if i in set(tidx) else 0 for i in range(F.nv))
        out.add(mm)
    more = set(out)
    for m in out:
        for k in range(m[xi] + extra + 1):
            more.add(m[:xi] + (k,) + m[xi + 1:])
    # logs: lower powers and one more
    for i in tidx:
        if F.names[i].startswith(('l', 'o')):
            for m in list(more):
                for k in range(m[i] + 2):
                    more.add(m[:i] + (k,) + m[i + 1:])
        if F.names[i].startswith('s'):
            for m in list(more):
                a, b = m[i], m[i + 1]
                for k in range(a + b + 1):
                    for l in (0, 1):
                        if k + l <= a + b:
                            n = list(m)
                            n[i], n[i + 1] = k, l
                            more.add(tuple(n))
        if F.names[i].startswith('f') and i + 1 in F.der or False:
            for m in list(more):
                if m[i] and i - 1 in F.vidx and F.names[i - 1].startswith('f'):
                    n = list(m)
                    n[i] -= 1
                    n[i - 1] += 1
                    more.add(tuple(n))
    more = sorted(more, key=lambda m: (sum(m), m))
    return more[:cap]


def mono(F, m):
    return El(F, F.ctx.from_dict({tuple(m): 1}))


def logint(F, p):
    """p = sum c_i P_i'/P_i + G': returns ([(P_i, c_i)], G) or None"""
    if not p:
        return [], F.zero
    P = []
    den = F.one_p
    for f, m in factors(F, p.d):
        P.append(El(F, f))
        if m > 1:
            den = den * f ** (m - 1)
    P0 = [q for q in P if F.D(q)]
    for q in getattr(F, 'hints', []):
        if not any(q == t for t in P0):
            P0.append(q)
    if F.x is not None and not any(q == F.gen(0) for q in P0) and any(F.names[i][0] == 'p' for i in F.vidx):
        P0.append(F.gen(0))
    iden = El(F, den).inv()
    cols = [p] + [-F.D(q) / q for q in P0]
    # quadratic factors: atan type terms
    atn = []
    for q in P0:
        if degs(q.n)[0] == 2 and not any(degs(q.n)[i] for i in F.vidx if i != 0):
            a = [El(F, c) for c in F.coef_list(q.n, 0)]
            D = 4 * a[0] * a[2] - a[1] * a[1]
            r = F.sqrt(D)
            if r is None:
                continue
            u = (2 * a[2] * F.gen(0) + a[1]) / r
            atn.append((q, 2 / r, u))
            cols.append(-q.inv())
    ms = monomials_like(F, p.n)
    good = []
    for m in ms:
        if not any(m) and den.is_one():
            continue
        try:
            t = mono(F, m) * iden
            cols.append(-F.D(t))
            good.append(t)
        except NoField:
            pass
    v = express_first(F, cols)
    if v is not None:
        if v[0]:
            c = [-t / v[0] * F.el(-1) for t in v]
            k = 1
            fac = []
            for q in P0:
                if c[k]:
                    fac.append((q, c[k]))
                k += 1
            G = F.zero
            xtra = S.Zero
            for q, s, u in atn:
                if c[k]:
                    xtra += (c[k] * s).expr() * sp.atan(u.expr())
                k += 1
            for t in good:
                if c[k]:
                    G = G + c[k] * t
                k += 1
            if xtra != 0:
                return fac, G, xtra
            return fac, G
    return None


def expint(F, p, k, ctx):
    """exp(k * int p) as an expression"""
    r = logint(F, p)
    if r is not None:
        e = exp_of(F, r[0], r[1], k)
        if len(r) > 2:
            e *= sp.exp(sp.expand(k * r[2]))
        return e, r
    if arbitrary(F, p):
        return sp.exp(k * sp.Integral(p.expr(), F.x)), None
    for g in ctx.integrate(p.expr(), F.x):
        return RC.expform(S.One, sp.expand_mul(k * g)), None
    return None, None


def arbitrary(F, p):
    d = [a + b for a, b in zip(degs(p.n), degs(p.d))]
    return any(d[i] and F.names[i][0] == 'f' for i in F.vidx)


def constant_after_change(F, I, p, q, ctx):
    """new variable g with g'^2 = h2: equation gets constant coefficients (Kamke I, C.2.? 't = int sqrt(q)')"""
    seen = []
    cand = [q, I]
    for i in F.vidx:
        if F.names[i][0] == 'f':
            cand += [F.gen(i) ** 2]
        h = sqrt_poly(F, I, i) if degs(I.n)[i] else None
        if h is not None:
            cand.append(h * h)
    for h2 in cand:
        if not h2 or ctx.clock() or h2.is_const() or any((h2 / s).is_const() for s in seen):
            continue
        seen.append(h2)
        try:
            l = F.D(h2) / h2 / 2                     # g''/g'
            R = (I - (F.D(l) - l * l / 2) / 2) / h2
        except NoField:
            continue
        if not R.is_const():
            continue
        e = expform_root(h2)
        gs = [sp.Integral(e, F.x)] if arbitrary(F, h2) else ctx.integrate(e, F.x)
        for g in gs[:2]:
            pre = h2.expr() ** Rational(-1, 4)
            for w1, w2 in RC.rcase(F, R, F.zidx[0], ctx):
                yield tuple(pre * w.subs(F.exprs[F.zidx[0]], g) for w in (w1, w2))


def expform_root(h2):
    return sp.powdenest(sp.sqrt(h2.expr()), force=True)


def integral(F, p, ctx, timeout=10):
    """closed antiderivatives of an element"""
    r = logint(F, p)
    if r is not None:
        g = sp.expand(r[1].expr()) + sum((simp_const(c) * sp.log(P.expr()) for P, c in r[0]), S.Zero)
        if len(r) > 2:
            g += r[2]
        return [g]
    if arbitrary(F, p):
        return [sp.Integral(p.expr(), F.x)]
    return ctx.integrate(p.expr(), F.x, timeout)


# ---------- new variable ----------
def express(F, R, g, zj, ctx, degsq=((1, 1), (3, 3), (6, 6))):
    """R as a rational function of g with constant coefficients (as element in zj), or None"""
    if not R:
        return F.zero
    if R.is_const():
        return R
    t = F.gen(zj)
    pw = [F.one]
    for a, b in degsq:
        if ctx.clock():
            return None
        while len(pw) <= max(a, b):
            pw.append(pw[-1] * g)
        cols = [pw[i] for i in range(a + 1)] + [-R * pw[i] for i in range(b + 1)]
        if max(len(c.n.to_dict()) for c in cols) > 3000:
            return None
        ns = nullspace(F, cols, 1)
        for v in ns:
            n = sum((v[i] * t ** i for i in range(a + 1)), F.zero)
            d = sum((v[a + 1 + i] * t ** i for i in range(b + 1)), F.zero)
            if d:
                return n / d
    return None


def candidates(F, I, ctx, p=None):
    x = F.gen(0)
    out = []

    def add(g):
        try:
            if g is None or not F.D(g):
                return
        except NoField:
            return
        for h in out:
            if h == g:
                return
        out.append(g)
    used = [i for i in F.vidx if degs(I.n)[i] or degs(I.d)[i]]
    kinds = {i: F.names[i][0] for i in used}
    for i in used:
        if kinds[i] in 'sc':
            j = i if kinds[i] == 's' else i - 1
            s, c = F.gen(j), F.gen(j + 1)
            for g in (s * s, s, c, s / c, (F.one - c) / s, (F.one + s) / c):
                add(g)
    for i in used:
        if kinds[i] in 'elpwo' or kinds[i] == 'f':
            add(F.gen(i))
    # monomials: exponent lattice of I and x^2 I
    for J in (I * x * x, I):
        ms = list(J.n.to_dict()) + list(J.d.to_dict())
        vs = []
        idx = [0] + [i for i in used if i and kinds[i] in 'ep']
        if J.n.is_zero():
            continue
        b = list(J.d.to_dict())[0]
        for m in ms:
            v = tuple(int(m[i]) - int(b[i]) for i in idx)
            if any(v):
                vs.append(v)
        if vs and sp.Matrix(vs).rank() == 1:
            g0 = 0
            v = vs[0]
            for u in vs:
                for a in u:
                    g0 = sp.igcd(g0, a)
            # primitive direction, multiplied by the gcd of all multiples
            d0 = sp.igcd(*v) if len(v) > 1 else abs(v[0])
            prim = [a // d0 for a in v]
            k = next(j for j, a in enumerate(prim) if a)
            mult = 0
            for u in vs:
                mult = sp.igcd(mult, u[k] // prim[k])
            g = F.one
            for i, a in zip(idx, prim):
                g = g * F.gen(i) ** int(a * mult)
            add(g)
            if len(out) > 1:
                out.insert(0, out.pop())
    add(x)
    # denominators and numerators show f - const as factors
    facs = []
    for q in (I.d, I.n):
        for f, m in factors(F, q):
            if sum(1 for i in F.vidx if degs(f)[i]) > 1 and len(f.to_dict()) < 12:
                facs.append(El(F, f))
    for f in facs[:5]:
        add(f)
        # constant term does not matter, a monomial factor may be missing
        for i in used:
            if kinds[i] in 'ep':
                add(f / F.gen(i))
    for i in used:
        if kinds[i] == 'e':
            e = F.gen(i)
            for g in (e - 1 / e, e + 1 / e):
                add(g)
    late = []
    two = [i for i in used if kinds[i] in 'elp']
    if two:
        for i in two:
            for j in [0] + two:
                if j != i and not (j in two and j > i):
                    u, v = F.gen(i), F.gen(j)
                    late += [u * v, u + v, u - v, u / v, v / u]
    for i in [0] + used:
        h = sqrt_poly(F, I, i)
        if h is not None:
            G = closed_integral(F, h)
            if G is not None:
                add(G)
    ln, ld = F.coef_list(I.n, 0), F.coef_list(I.d, 0)
    if len(ln) > len(ld) and len(used) > 1:
        h = root_mod_const(F, El(F, ln[-1]) / El(F, ld[-1]))
        G = closed_integral(F, h) if h is not None else None
        if G is not None:
            add(G)
    # f' from the leading coefficient in an exp or log
    for i in used:
        if kinds[i] in 'el' or kinds[i] == 'f':
            ln, ld = F.coef_list(I.n, i), F.coef_list(I.d, i)
            r = len(ln) - len(ld)
            lead = El(F, ln[-1]) / El(F, ld[-1])
            if kinds[i] == 'e':
                if r <= 0:
                    # lowest power
                    nl = next(k for k, c in enumerate(ln) if not c.is_zero())
                    dl = next(k for k, c in enumerate(ld) if not c.is_zero())
                    r = nl - dl
                    lead = El(F, ln[nl]) / El(F, ld[dl])
                    if r >= 0:
                        continue
                if r % 2:
                    continue
                lead = lead * F.gen(i) ** r
            elif r <= 0:
                continue
            h = root_mod_const(F, lead)
            if h is None:
                continue
            q = logint(F, h)
            if q is None or len(q) > 2:
                continue
            G = q[1]
            okk = True
            for P, c in q[0]:
                g = log_gen(F, P)
                if g is None:
                    okk = False
                    break
                G = G + c * g
            if okk:
                add(G)
                for k in (2, 3):
                    w = power_root(F, G, k)
                    if w is not None:
                        add(w)
                        if k == 3:
                            add(w * w)
    for g in late[:15]:
        add(g)
    return out


def sqrt_poly(F, a, i):
    """polynomial part of sqrt(a) (up to a constant) with respect to generator i, even degree difference"""
    n = [El(F, c) for c in F.coef_list(a.n, i)][::-1]
    d = [El(F, c) for c in F.coef_list(a.d, i)][::-1]
    r = len(n) - len(d)
    if r < 0 or r % 2 or r > 6:
        return None
    k = r // 2
    out = []
    for j in range(k + 1):
        t = n[j] if j < len(n) else F.zero
        for l in range(1, min(j, len(d) - 1) + 1):
            t = t - d[l] * out[j - l]
        out.append(t / d[0])
    if not out[0]:
        return None
    h0 = root_mod_const(F, out[0])
    if h0 is None or not h0:
        return None
    c = out[0] / (h0 * h0)          # constant
    a0 = [F.one]
    q = [t / out[0] for t in out]
    for j in range(1, k + 1):
        t = q[j]
        for l in range(1, j):
            t = t - a0[l] * a0[j - l]
        a0.append(t / 2)
    g = F.gen(i)
    return h0 * sum((a0[j] * g ** (k - j) for j in range(k + 1)), F.zero)


def closed_integral(F, h):
    """integral of h inside the field, or None"""
    try:
        q = logint(F, h)
    except NoField:
        return None
    if q is None or len(q) > 2:
        return None
    G = q[1]
    for P, c in q[0]:
        g = log_gen(F, P)
        if g is None:
            return None
        G = G + c * g
    return G


def log_gen(F, P):
    for i in F.vidx:
        if F.names[i][0] == 'l' and F.D(P) / P == F.deriv(i):
            return F.gen(i)
    return None


def root_mod_const(F, a):
    """square root up to a constant factor"""
    try:
        out = F.one
        for p, sg in ((a.n, 1), (a.d, -1)):
            for f, m in factors(F, p):
                if m % 2:
                    return None
                out = out * El(F, f) ** (sg * m // 2)
        return out
    except Exception:
        return None


def power_root(F, a, k):
    out = F.one
    try:
        for p, sg in ((a.n, 1), (a.d, -1)):
            for f, m in factors(F, p):
                if m % k:
                    return None
                out = out * El(F, f) ** (sg * (m // k))
        return out
    except Exception:
        return None


def normal_solutions(F, I, ctx):
    """v'' + I v = 0 over the tower: yields pairs of expressions"""
    xi = 0
    used = [i for i in F.vidx if degs(I.n)[i] or degs(I.d)[i]]
    tried = []
    if not used or used == [xi]:
        yield from RC.rcase(F, I, xi, ctx)
        return
    direct = mathieu_direct(F, I)
    if direct:
        yield direct
    zi = F.zidx[0]
    for g in candidates(F, I, ctx):
        if ctx.clock():
            return
        try:
            g1 = F.D(g)
            R = (I - RC.schwarz(F, g1, F.D) / 2) / (g1 * g1)
            Rz = express(F, R, g, zi, ctx)
        except (NoField, ZeroDivisionError):
            continue
        if Rz is None or any(Rz == r for r in tried):
            continue
        tried.append(Rz)
        ge = g.expr()
        pre = exp_of(F, [(El(F, f), F.el(-m) / 2) for f, m in factors(F, g1.n)] +
                     [(El(F, f), F.el(m) / 2) for f, m in factors(F, g1.d)], F.zero)
        for w1, w2 in RC.rcase(F, Rz, zi, ctx):
            yield tuple(pre * w.subs(F.exprs[zi], ge) for w in (w1, w2))


def mathieu_direct(F, I):
    """I = h'^2 (A + B cos 2h + C sin 2h), h' constant: Mathieu functions of h plus a phase (DLMF 28.2)"""
    for i in F.vidx:
        if F.names[i][0] != 's':
            continue
        s, c = F.gen(i), F.gen(i + 1)
        h1 = F.D(s) / c
        pre = S.One
        if h1.is_const():
            J = I / (h1 * h1)
        else:
            J = (I - RC.schwarz(F, h1, F.D) / 2) / (h1 * h1)
            pre = 1 / sp.sqrt(h1.expr())
        h = F.exprs[i].args[0]
        used = [k for k in F.vidx if degs(J.n)[k] or degs(J.d)[k]]
        if any(k not in (i, i + 1) for k in used):
            continue
        # frequencies: 1, 2, 4 times h
        for k in (1, 2, 4):
            if k == 1:
                C, S1 = c, s
            elif k == 2:
                C, S1 = 1 - 2 * s * s, 2 * s * c
            else:
                C2, S2 = 1 - 2 * s * s, 2 * s * c
                C, S1 = 1 - 2 * S2 * S2, 2 * S2 * C2
            for v in nullspace(F, [J, -F.one, -C, -S1], 1):
                if not v[0]:
                    continue
                A, B, Cc = [t / v[0] for t in v[1:]]
                # variable u = k h/2: w_uu + (A + B cos 2u + C sin 2u)*4/k^2 w = 0
                sc = F.el(4) / (k * k)
                A, B, Cc = A * sc, B * sc, Cc * sc
                u = h * Rational(k, 2)
                if not Cc:
                    a, q = simp_const(A), simp_const(-B / 2)
                elif not B:
                    a, q = simp_const(A), simp_const(Cc / 2)
                    u = u + sp.pi / 4       # sin 2u = -cos(2u + pi/2)
                else:
                    r = F.sqrt(B * B + Cc * Cc)
                    a, q = simp_const(A), simp_const(-r / 2)
                    # B cos + C sin = r cos(2u - phi)
                    u = u - 2 * sp.atan((Cc / (r + B)).expr()) / 2
                if q == 0:
                    continue
                return pre * SF['mathieuc'](a, q, u), pre * SF['mathieus'](a, q, u)
    return None


def hom2(F, p, q, ctx):
    """y''+p y'+q y=0: yields pairs"""
    I = q - F.D(p) / 2 - p * p / 4
    M, info = expint(F, p, Rational(-1, 2), ctx)
    if M is None:
        return
    if not I.is_const():
        for v1, v2 in constant_after_change(F, I, p, q, ctx):
            yield M * v1, M * v2
    for v1, v2 in normal_solutions(F, I, ctx):
        yield M * v1, M * v2


# ---------- linear ansatz for any order ----------
def apply_op(F, cs, m, r):
    """sum cs[i] (d + r)^i m"""
    out = F.zero
    t = m
    for i, c in enumerate(cs):
        if i:
            t = F.D(t) + r * t if r else F.D(t)
        if c:
            out = out + c * t
    return out


def mod_const(F, u, P):
    """constant c with u = c on P=0, else None"""
    try:
        lc = int(P.leading_coefficient())
        n, d = u.n, u.d
        if abs(lc) != 1:
            k = n.total_degree() + d.total_degree() + 1
            n, d = n * lc ** int(k), d * lc ** int(k)
        rn, rd = divmod(n, P)[1], divmod(d, P)[1]
        if rd.is_zero():
            return None
        if rn.is_zero():
            return F.zero
        for v in nullspace(F, [El(F, rn), -El(F, rd)], 1):
            if v[0]:
                return v[1] / v[0]
    except Exception:
        return None
    return None


def indicial(F, cs, P):
    """exponents e of P^e at the factor P for the operator sum cs[i] d^i (monic at the top)"""
    n = len(cs) - 1
    Pe = El(F, P)
    P1 = F.D(Pe)
    if not P1:
        return []
    e = sp.Symbol('e')
    poly = S.Zero
    for i in range(n + 1):
        u = cs[i] / cs[n] * (Pe / P1) ** (n - i)
        c = mod_const(F, u, P)
        if c is None:
            return []
        poly += c.expr() * sp.ff(e, i)
    try:
        r = sp.roots(sp.Poly(sp.expand(sp.expand_func(poly)), e))
    except Exception:
        return []
    return [k for k in r if k.is_Rational]


def growth(F, cs, t):
    """numbers k such that exp(k t) can be the leading behaviour of a solution where t grows fastest: roots of the
    leading part of sum cs[i] (k t')^i (first step of the Newton polygon, Ince ch. XVII)"""
    n = len(cs) - 1
    used = [i for i in F.vidx if degs(t.n)[i] or degs(t.d)[i]]
    if not used:
        return None
    ex = [i for i in used if F.names[i][0] == 'e']
    i = ex[0] if ex else used[0]
    if F.names[i][0] not in 'ex':
        return None
    up = degs(t.n)[i] > degs(t.d)[i]
    t1 = F.D(t)
    den = F.one_p
    L = [c * t1 ** k for k, c in enumerate(cs)]
    for c in L:
        den = common(den, c.d)
    pol = [F.red(c.n * (den / c.d)) for c in L]

    def lead(ps, j, top):
        ds = []
        for p in ps:
            if p.is_zero():
                ds.append(None)
                continue
            e = [m[j] for m in p.to_dict()]
            ds.append(max(e) if top else min(e))
        k = (max if top else min)(d for d in ds if d is not None)
        out = []
        for p, d in zip(ps, ds):
            if d != k:
                out.append(F.zero_p)
            else:
                out.append(F.coef_list(p, j)[k])
        return out
    pol = lead(pol, i, up)
    for j in F.vidx:
        if j != i and (F.names[j][0] in 'lo' or j == 0) and any(degs(p)[j] for p in pol):
            pol = lead(pol, j, True)
    lam = sp.Symbol('k_')
    parts = {}
    for k, p in enumerate(pol):
        for m, c in p.to_dict().items():
            key = tuple(m[j] for j in F.vidx)
            cc = El(F, F.ctx.from_dict({tuple(0 if j in F.vidx else m[j] for j in range(F.nv)): c})).expr(False)
            parts[key] = parts.get(key, S.Zero) + cc * lam ** k
    g = S.Zero
    for q in parts.values():
        g = sp.gcd(g, q) if g != 0 else q
    if not g.has(lam):
        return [S.Zero] if g != 0 else None
    out = {S.Zero}
    r = sp.roots(sp.Poly(g, lam))
    for v in r:
        if v.is_Rational:
            out.add(v)
    return sorted(out, key=lambda v: (abs(v), v))[:5]


def indicial_mod(F, cs, P):
    """exponents at a simple zero P of the leading coefficient when P holds an algebraic generator: the needed residue is
    read off modulo a prime at two points of P=0"""
    n = len(cs) - 1
    den = F.one_p
    for c in cs:
        den = common(den, c.d)
    pol = [F.red(c.n * (den / c.d)) for c in cs]
    q, r = divmod(pol[n], P)
    if not r.is_zero():
        return []
    dP = F.D(El(F, P))
    lin = [i for i in F.vidx if degs(P)[i] == 1 and i not in F.rel and not any(degs(F.rel[j][1])[i] for j in F.rel)]
    if not lin or n < 2:
        return []
    i = lin[0]
    a = F.coef_list(P, i)
    got = []
    for seed in (3, 4):
        p, v = F.modmap(100)
        import random
        rnd = random.Random(seed)
        for k in F.vidx:
            if k not in F.rel:
                v[k] = rnd.randrange(2, p)
        ok = True
        for k in F.rel:
            if k in F.vidx:
                e, rhs = F.rel[k]
                if e != 2:
                    return []
                for _ in range(60):
                    w = F.evalp(rhs, v, p)
                    if pow(w, (p - 1) // 2, p) == 1:
                        v[k] = sp.sqrt_mod(w, p)
                        break
                    for l in F.vidx:
                        if l not in F.rel:
                            v[l] = rnd.randrange(2, p)
        try:
            v[i] = -F.evalp(a[0], v, p) * pow(F.evalp(a[1], v, p), -1, p) % p
            u = F.evalp(pol[n - 1], v, p) * F.evalp(dP.d, v, p) * pow(F.evalp(q, v, p) * F.evalp(dP.n, v, p), -1, p) % p
        except ValueError:
            return []
        for d in range(1, 13):
            t = u * d % p
            t = t - p if t > p // 2 else t
            if abs(t) < 200:
                got.append(Rational(t, d))
                break
        else:
            return []
    if len(set(got)) != 1:
        return []
    return [sp.Integer(k) for k in range(n - 1)] + [n - 1 - got[0]]


def ansatz_monomials(F, used, size, cap=160):
    """products of the active generators, graded"""
    ranges = []
    for i in F.vidx:
        k = F.names[i][0]
        if i == 0:
            ranges.append((i, range(0, 3 * size + 2)))
        elif i not in used:
            continue
        elif k == 's':
            ranges.append((i, range(0, size + 1)))
        elif k == 'c':
            ranges.append((i, range(0, 2)))
        elif k == 'e':
            ranges.append((i, range(-size, size + 1)))
        elif k == 'l' or k == 'o':
            ranges.append((i, range(0, size + 1)))
        elif k == 'p':
            ranges.append((i, range(-size, size + 1)))
        elif k == 'w':
            ranges.append((i, range(0, F.rel[i][0])))
        elif k == 'f':
            ranges.append((i, range(-1, 2) if F.names[i] == 'f' else range(0, 2)))
    out = []
    for c in itertools.product(*[r for i, r in ranges]):
        w = sum(abs(a) * (1 if ranges[j][0] == 0 else 2) for j, a in enumerate(c))
        out.append((w, c))
        if len(out) > 60000:
            break
    out.sort(key=lambda t: t[0])
    res = []
    for w, c in out[:cap]:
        m = F.one
        for (i, r), a in zip(ranges, c):
            if a:
                m = m * F.gen(i) ** a
        res.append(m)
    return res


def hom_ansatz(F, cs, ctx, sizes=(1, 2), cap=110):
    """solutions E*sum c m of sum cs[i] y^(i)=0; returns list of (expression, logarithmic derivative)"""
    n = len(cs) - 1
    used = set()
    for c in cs:
        for i in F.vidx:
            if degs(c.n)[i] or degs(c.d)[i]:
                used.add(i)
    p = cs[n - 1] / cs[n]
    info = logint(F, p)
    # singular factors and their exponents
    P = []
    seen = set()
    for c in cs[:-1]:
        for f, m in factors(F, (c / cs[n]).d):
            if str(f) not in seen:
                seen.add(str(f))
                P.append(f)
    expo = []
    for f in P[:4]:
        es = sorted(set(indicial(F, cs, f)), key=lambda t: t)
        if len(es) < 2 and info is not None:
            # irregular point or exponents hidden: classes from the residue of the next coefficient
            for q, c in info[0]:
                r = c.rat()
                if q.n == f and r is not None:
                    r = Rational(int(r.p), int(r.q))
                    k0 = min(es) if es else 0
                    for h in (S.Zero, -r / n, (1 - r) / n):
                        h = sp.Rational(h)
                        h = h - sp.floor(h)
                        if h.q <= 6 and not any((h - t).is_integer for t in es):
                            es.append(h)
        # keep the smallest of each class modulo 1
        cl = {}
        for e in es:
            cl.setdefault(e - sp.floor(e), e)
        es = list(cl.values()) or [S.Zero]
        expo.append([(f, e) for e in es])
    for q in getattr(F, 'hints', []):
        es = [e for e in indicial_mod(F, cs, q.n)]
        cl = {}
        for e in sorted(es):
            cl.setdefault(e - sp.floor(e), e)
        if cl and set(cl.values()) != {S.Zero}:
            expo.append([(q.n, e) for e in cl.values()])
    Gs = [F.zero]
    if info is not None:
        terms = []
        G = info[1]
        for m, c in G.n.to_dict().items():
            terms.append(-El(F, F.ctx.from_dict({m: c}), G.d))
        have = []
        for t in terms[:4]:
            ks = growth(F, cs, t)
            have.append(t)
            if ks is None:
                ks = (S.Zero, S.One, S.Half) if len(terms) <= 2 else (S.Zero, S.One)
            Gs = [g + t * k for g in Gs for k in ks]
        X = F.gen(0)
        for t in (X, X * X / 2, X.inv()):
            if any((t / h).is_const() for h in have) or len(Gs) > 6:
                continue
            ks = growth(F, cs, t)
            if ks and any(k != 0 for k in ks) and len(ks) <= 3:
                Gs = [g + t * k for g in Gs for k in ks]
        Gs = Gs[:20]
    found = []
    basis = {}
    for size in sizes:
        if size not in basis:
            basis[size] = ansatz_monomials(F, used, size, cap if size == 1 else cap + 60)
        for G in Gs:
            for combo in itertools.product(*expo):
                if ctx.clock():
                    return found
                r = F.D(G)
                for f, e in combo:
                    if e:
                        r = r + F.el(e) * F.D(El(F, f)) / El(F, f)
                try:
                    cols = [apply_op(F, cs, m, r) for m in basis[size]]
                except NoField:
                    continue
                for v in nullspace(F, cols, n):
                    y = F.zero
                    for c, m in zip(v, basis[size]):
                        if c:
                            y = y + c * m
                    ld = F.D(y) / y + r
                    if any(ld == t[1] for t in found):
                        continue
                    E = exp_of(F, [(El(F, f), F.el(e)) for f, e in combo], G)
                    found.append((y.expr() * E, ld, y, [(El(F, f), e) for f, e in combo], G))
                if len(found) >= n:
                    return independent(F, found, n)
        if len(found) >= 1:
            break
    return independent(F, found, n)


def independent(F, sols, n):
    """largest independent start: Wronskian through logarithmic derivatives"""
    out = []
    rows = []
    for s in sols:
        l = s[1]
        # y^(k)/y
        r = [F.one]
        for k in range(1, n):
            r.append(F.D(r[-1]) + r[-1] * l)
        rows.append(r)
        if det_rank(F, rows) == len(rows):
            out.append(s)
        else:
            rows.pop()
        if len(out) == n:
            break
    return out


def det_rank(F, rows):
    A = [list(r) for r in rows]
    rk = 0
    m = len(A[0])
    for c in range(m):
        pv = next((i for i in range(rk, len(A)) if A[i][c]), None)
        if pv is None:
            continue
        A[rk], A[pv] = A[pv], A[rk]
        iv = A[rk][c].inv()
        for i in range(rk + 1, len(A)):
            if A[i][c]:
                f = A[i][c] * iv
                A[i] = [a - f * b for a, b in zip(A[i], A[rk])]
        rk += 1
        if rk == len(A):
            break
    return rk


def characteristic(g, v):
    """roots of the polynomial g(v) for real solutions: [(root, multiplicity, None) | (real part, multiplicity, imaginary part) for a pair].
    Factors without a formula: rootof, real roots first, then the pairs (order of SPEC section 1)"""
    P = sp.Poly(g, v)
    rt = sp.roots(P)
    out = []
    for r, m in rt.items():
        re, im = r.expand(complex=True).as_real_imag() if r.is_number else (r, S.Zero)
        if im != 0 and any(sp.expand(q - (re - sp.I * im)) == 0 for q in rt):
            if not im.could_extract_minus_sign():
                out.append((re, m, im))
        else:
            out.append((r, m, None))
    if sum(rt.values()) == P.degree():
        return out
    for f, m in P.factor_list()[1]:
        if sum(sp.roots(f).values()) == f.degree():
            continue
        t = sp.Dummy('t')
        p, d = f.as_expr().subs(v, t), f.degree()
        real = d
        if not f.free_symbols_in_domain:
            real = f.count_roots()
        out += [(rootof(p, t, sp.Integer(k)), m, None) for k in range(real)]
        for k in range(real + 1, d, 2):         # of a pair the one with the positive imaginary part comes second
            r = rootof(p, t, sp.Integer(k))
            out.append((sp.re(r, evaluate=False), m, sp.im(r, evaluate=False)))
    return out


def common_exponentials(F, cs):
    """exp(l x) and x^l that solve the equation identically in all other functions: common roots of the coefficients"""
    n = len(cs) - 1
    lam = sp.Symbol('lam_')
    out = []
    den = F.one_p
    for c in cs:
        den = common(den, c.d)
    vs = [i for i in F.vidx if i not in F.cidx]
    for kind in ('exp', 'pow'):
        polys = {}
        for i, c in enumerate(cs):
            u = F.red(c.n * (den / c.d))
            for m, k in u.to_dict().items():
                key = [m[j] for j in vs]
                if kind == 'pow':
                    key[0] -= i
                cc = El(F, F.ctx.from_dict({tuple(0 if j in vs else m[j] for j in range(F.nv)): k})).expr(False)
                key = tuple(key)
                polys[key] = polys.get(key, S.Zero) + cc * (lam ** i if kind == 'exp' else sp.expand(sp.expand_func(sp.ff(lam, i))))
        g = S.Zero
        for q in polys.values():
            g = sp.gcd(g, sp.expand(q)) if g != 0 else sp.expand(q)
            if not g.has(lam):
                break
        if not g.has(lam):
            continue
        for r, m, im in characteristic(g, lam):
            u = F.x if kind == 'exp' else sp.log(F.x)
            pair = im is not None
            re = r
            grow = sp.exp(re * F.x) if kind == 'exp' else F.x ** re
            for j in range(m):
                if pair:
                    out += [u ** j * grow * sp.cos(im * u), u ** j * grow * sp.sin(im * u)]
                elif kind == 'exp':
                    out.append(F.x ** j * sp.exp(r * F.x))
                else:
                    out.append(F.x ** r * sp.log(F.x) ** j)
        if len(out) >= n:
            break
    return out


def riccati_small(F, p, q):
    """r'+r^2+p r+q=0 with r a short combination of functions of the field, unknown constants from a polynomial system"""
    ms = [F.one, F.gen(0).inv(), F.gen(0)]
    for i in F.vidx:
        if F.names[i][0] == 'f':
            e = F.exprs[i]
            if not isinstance(e, sp.Derivative):
                g = F.gen(i)
                ms += [g, F.D(g) / g, g * F.gen(0)]
    ms = ms[:7]
    n = len(ms)
    out = []
    import itertools as it
    for size in (1, 2):
        for c in it.combinations(ms, size):
            us = sp.symbols('u0:%d' % size)
            # evaluate as polynomial in u through products
            terms = {(0,) * size: q}

            def add(k, v):
                terms[k] = terms.get(k, F.zero) + v
            for a in range(size):
                k = [0] * size
                k[a] = 1
                add(tuple(k), F.D(c[a]) + p * c[a])
                for b in range(size):
                    k2 = list(k)
                    k2[b] += 1
                    add(tuple(k2), c[a] * c[b])
            den = F.one_p
            for v in terms.values():
                den = common(den, v.d)
            eqs = {}
            for k, v in terms.items():
                w = F.red(v.n * (den / v.d))
                mon = sp.Mul(*[u ** e for u, e in zip(us, k)])
                for m, z in w.to_dict().items():
                    key = tuple(m[j] for j in F.vidx)
                    cc = El(F, F.ctx.from_dict({tuple(0 if j in F.vidx else m[j] for j in range(F.nv)): z})).expr(False)
                    eqs[key] = eqs.get(key, S.Zero) + cc * mon
            es = [sp.expand(e) for e in eqs.values()]
            if any(not e.has(*us) and e != 0 for e in es):
                continue
            try:
                sol = sp.solve(es, us, dict=True)
            except Exception:
                continue
            for s in sol:
                if len(s) == size:
                    out.append([(s[u], m) for u, m in zip(us, c)])
        if out:
            return out
    return out


def particular_ansatz(F, cs, rhs, ctx):
    """y = sum c_k m_k with monomials built from the right-hand side"""
    if not rhs:
        return F.zero
    used = set()
    for c in list(cs) + [rhs]:
        for i in F.vidx:
            if degs(c.n)[i] or degs(c.d)[i]:
                used.add(i)
    q = rhs / cs[-1]
    dens = [F.one_p]
    d = F.one_p
    for f, m in factors(F, q.d):
        d = d * f ** max(0, m - (len(cs) - 1))
    dens.append(d)
    dens.append(q.d)
    ld = F.one_p
    for f, m in factors(F, cs[-1].n):
        ld = ld * f
    dens.append(ld)
    seen = set()
    for den in dens:
        if str(den) in seen or ctx.clock():
            continue
        seen.add(str(den))
        iden = El(F, den).inv()
        for src in (rhs.n, q.n * 1):
            ms = set()
            for m in monomials_like(F, src, 2, 140):
                ms.add(m)
            z = [0] * F.nv
            for k in range(5):
                z[0] = k
                ms.add(tuple(z))
            ms = sorted(ms, key=lambda m: (sum(m), m))[:150]
            cols = [rhs]
            good = []
            for m in ms:
                try:
                    t = mono(F, m) * iden
                    cols.append(-apply_op(F, cs, t, F.zero))
                    good.append(t)
                except NoField:
                    pass
            v = express_first(F, cols)
            if v is not None:
                if v[0]:
                    y = F.zero
                    for c, t in zip(v[1:], good):
                        if c:
                            y = y + c / v[0] * t
                    return y
    return None
