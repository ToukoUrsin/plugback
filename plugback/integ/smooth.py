"""The form of an antiderivative: real where the integrand is real, and without jumps that the integrand does not have.

real_form   Re F is an antiderivative too when f is real: log(p + I q) -> log(p^2 + q^2)/2 + I atan(q/p) (Rioboo 1991; Bronstein, Symbolic
            Integration I, 2.8), Ei(I t) -> Ci(t) + I Si(t) (DLMF 6.2, 6.5), exp and hyperbolic functions of imaginary arguments
no_jumps    atan(N/D) with N, D homogeneous in cos w, sin w: the vector (D, N) turns with w; m w is taken out so that the rest stays within a
            half turn (Jeffrey, Integration to obtain expressions valid on domains of maximum extent, 1993; Jeffrey and Rich, The evaluation
            of trigonometric integrals avoiding spurious discontinuities, ACM TOMS 1994)
corners     abs, sign, floor, piecewise: one antiderivative for each side, joined without a jump
Every new form passes the numeric test of the integrator before it replaces the old one."""
import sympy as sp
from ._order import srt
from sympy import S, I, pi
from .. import clock as ck
from . import _num as N


def fine(F, f, x, assume):
    """F' = f at every sample point, and F has a value wherever f has one"""
    if F.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
        return False
    ok, bad, _, no = N.compare(F, f, x, N.Points(f, x, assume))
    return ok >= 4 and not bad and not no


# ---------------------------------------------------------------- real
def real_form(F, f, x, assume=None):
    if not F.has(I) or f.has(I) or F.count_ops() > 900:
        return F
    try:
        with ck.limit(2.5, ck.Timeout):
            G = real_part(F)
            if G is not None and fine(G, f, x, assume):
                return G
    except (ck.Timeout, ValueError, TypeError, NotImplementedError, AttributeError, RecursionError, sp.PolynomialError):
        pass
    return F


def parts(z):
    """real and imaginary part of a tree in real letters, or None: algebra, exp, sin .., log, atan, Ei of I t"""
    if not z.has(I):
        return z, S.Zero
    if z is I:
        return S.Zero, S.One
    if z.is_Add:
        o = [parts(a) for a in z.args]
        return None if None in o else (sp.Add(*[a for a, _ in o]), sp.Add(*[b for _, b in o]))
    if z.is_Mul:
        re, im = S.One, S.Zero
        for a in z.args:
            q = parts(a)
            if q is None:
                return None
            re, im = re * q[0] - im * q[1], re * q[1] + im * q[0]
            if im == 0 or re == 0:
                continue
            re, im = sp.expand(re), sp.expand(im)
        return re, im
    if isinstance(z, sp.exp):
        q = parts(sp.expand(z.exp))
        if q is None:
            return None
        return sp.exp(q[0]) * sp.cos(q[1]), sp.exp(q[0]) * sp.sin(q[1])
    if z.is_Pow and z.exp.is_Integer:
        q = parts(z.base)
        if q is None:
            return None
        if z.exp < 0:
            d = q[0] ** 2 + q[1] ** 2
            q = q[0] / d, -q[1] / d
        n = abs(int(z.exp))
        if n > 12:
            return None
        re, im = S.One, S.Zero
        for _ in range(n):
            re, im = sp.expand(re * q[0] - im * q[1]), sp.expand(re * q[1] + im * q[0])
        return re, im
    if z.is_Pow and z.is_number:
        w = sp.expand(z, complex=True)
        a, b = w.as_real_imag()
        return None if a.has(sp.re, sp.im, sp.arg, sp.atan2) else (a, b)
    n = z.func.__name__
    if n in ('sin', 'cos', 'sinh', 'cosh', 'tan', 'tanh'):
        return parts(z.args[0]) and parts(sp.expand(z.rewrite(sp.exp)))
    if n == 'log':
        q = parts(z.args[0])
        if q is None:
            return None
        if q[1] == 0:
            return sp.log(q[0]), S.Zero
        if q[0] == 0:
            return sp.log(q[1]), S.Zero
        return sp.log(sp.factor(sp.expand(q[0] ** 2 + q[1] ** 2))) / 2, sp.atan(sp.cancel(q[1] / q[0]) if q[0].is_polynomial() else q[1] / q[0])
    if n in ('atan', 'atanh', 'acot', 'acoth'):
        u = z.args[0]
        w = {'atan': lambda: (sp.log(1 + I * u) - sp.log(1 - I * u)) / (2 * I), 'acot': lambda: (sp.log(u + I) - sp.log(u - I)) / (2 * I),
             'atanh': lambda: (sp.log(1 + u) - sp.log(1 - u)) / 2, 'acoth': lambda: (sp.log(u + 1) - sp.log(u - 1)) / 2}[n]()
        return parts(w)
    if n in ('Ei', 'uppergamma', 'expint') and z.args[-1] is not None:
        u = z.args[-1]
        if n != 'Ei':
            if not (n == 'uppergamma' and z.args[0] == 0 or n == 'expint' and z.args[0] == 1):
                return None
            q = parts(sp.Ei(-u))
            return None if q is None else (-q[0], -q[1])
        q = parts(sp.expand(u))
        if q is None or q[0] != 0:
            return None
        t, s = q[1], 1
        if t.could_extract_minus_sign():
            t, s = -t, -1
        return sp.Ci(t), s * sp.Si(t)
    return None


def real_part(F):
    m = {s: sp.Dummy(s.name, real=True) for s in srt(F.free_symbols)}
    back = {d: s for s, d in m.items()}
    q = parts(F.xreplace(m))
    if q is None:
        return None
    G = sp.expand(q[0]).xreplace(back)
    if G.has(sp.sin, sp.cos) and G.has(sp.Si, sp.Ci):
        G = sp.factor_terms(G)
    return G


# ---------------------------------------------------------------- no jumps
def turn(u, x):
    """(N, D, w): u = N/D with N, D polynomials in cos w and sin w, homogeneous of one degree"""
    trig = {t for t in srt(u.atoms(sp.tan, sp.cot, sp.sin, sp.cos, sp.sec, sp.csc)) if t.has(x)}
    if not trig:
        return None
    ws = sorted(srt({t.args[0] for t in trig}), key=sp.count_ops)
    w0 = ws[0]
    ks = [sp.cancel(w / w0) for w in ws]
    if not all(k.is_Rational for k in ks):
        return None
    from ._ends import lcm
    n = lcm(k.q for k in ks)
    for g in (w0 / n, w0 / (2 * n)):
        v, T = sp.Dummy('v'), sp.Dummy('T')
        h = u.xreplace({t: sp.expand_trig(t.func(sp.cancel(t.args[0] / g) * v)) for t in trig})
        h = h.replace(lambda t: isinstance(t, (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)), lambda t: {sp.tan: sp.sin(v) / sp.cos(v), sp.cot: sp.cos(v) / sp.sin(v), sp.sec: 1 / sp.cos(v), sp.csc: 1 / sp.sin(v)}.get(t.func, t))
        c = sp.Dummy('c')
        a, b = sp.fraction(sp.together(h.xreplace({sp.sin(v): T * c, sp.cos(v): c})))
        if a.has(v, x) or b.has(v, x):
            return None
        try:
            A, B = sp.Poly(sp.expand(a), T, c), sp.Poly(sp.expand(b), T, c)
        except sp.PolynomialError:
            return None
        k = max(sum(0 if i == 0 else 1 for i in ()) or 0, 0)
        da, db = {m[1] for m in A.monoms()}, {m[1] for m in B.monoms()}
        d = max(da | db)
        if any((d - e) % 2 for e in da | db):
            continue                                                    # odd and even degrees: half the angle
        Q = 1 + T ** 2                                                  # c^2 (1 + T^2) = 1
        a = sp.Add(*[q * T ** m[0] * Q ** ((d - m[1]) // 2) for m, q in A.terms()])
        b = sp.Add(*[q * T ** m[0] * Q ** ((d - m[1]) // 2) for m, q in B.terms()])
        r = sp.cancel(a / b)
        a, b = sp.fraction(r)
        return sp.Poly(a, T), sp.Poly(b, T), g
    return None


def no_jumps(F, f, x, assume=None):
    ts = [t for t in srt(F.atoms(sp.atan, sp.acot)) if t.has(x) and t.args[0].has(sp.tan, sp.cot, sp.sin, sp.cos, sp.sec, sp.csc)]
    if not ts or len(ts) > 8 or f.count_ops() > 400:
        return F
    new = {}
    for t in ts:
        try:
            with ck.limit(1.0, ck.Timeout):
                r = straight(t.args[0] if isinstance(t, sp.atan) else 1 / t.args[0], x, f, assume)
        except (ck.Timeout, ValueError, TypeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError):
            r = None
        if r is not None:
            new[t] = r
    if not new:
        return F
    G = F.xreplace(new)
    G = sp.expand_mul(G) if G.count_ops() < 200 else G
    return G if fine(G, f, x, assume) else F


def straight(u, x, f, assume):
    """atan(u) = m w + atan(rest) up to a constant, the rest without poles; None when there is no such form or none is needed"""
    q = turn(u, x)
    if q is None:
        return None
    A, B, w = q
    d = max(A.degree(), B.degree())
    if d < 1 or d > 6:
        return None
    s, c = sp.sin(w), sp.cos(w)
    Nn = sp.Add(*[k * s ** m[0] * c ** (d - m[0]) for m, k in A.terms()])
    D = sp.Add(*[k * s ** m[0] * c ** (d - m[0]) for m, k in B.terms()])
    W = sp.Symbol('w_')
    n_, d_ = Nn.subs(w, W), D.subs(w, W)
    if positive(d_, W, x, f, assume):
        return None                                                     # no pole: nothing jumps
    if d == 1:                                                          # the ellipse (D, N) = M (cos, sin): M = rotation * positive matrix
        a, b, p, r = A.coeff_monomial(A.gen), A.coeff_monomial(1), B.coeff_monomial(A.gen), B.coeff_monomial(1)
        for e in (1, -1):                                               # turning with w or against it
            C, Z = r + e * a, b - e * p                                 # polar decomposition: angle of the rotation
            den = sp.expand((D * C + Nn * Z) * c + e * (Nn * C - D * Z) * s)
            num = sp.expand((Nn * C - D * Z) * c - e * (D * C + Nn * Z) * s)
            if positive(den.subs(w, W), W, x, f, assume):
                return e * w + sp.atan(double(num, den, w))
        return None
    for m in range(d, 0, -1):
        if (d - m) % 2:
            continue
        for e in (m, -m):
            cm, sm = sp.expand_trig(sp.cos(m * W)), sp.expand_trig(sp.sin(m * W)) * (1 if e > 0 else -1)
            den = sp.expand(d_ * cm + n_ * sm)
            num = sp.expand(n_ * cm - d_ * sm)
            if positive(den, W, x, f, assume):
                return e * w + sp.atan(double(num.subs(W, w), den.subs(W, w), w))
    return None


def double(num, den, w):
    """num/den, written with the double angle when it is shorter"""
    a = sp.factor_terms(num) / sp.factor_terms(den)
    try:
        g = lambda e: sp.expand(e).replace(lambda t: t.is_Pow and t.exp == 2 and t.base == sp.sin(w), lambda t: (1 - sp.cos(2 * w)) / 2).replace(lambda t: t.is_Pow and t.exp == 2 and t.base == sp.cos(w), lambda t: (1 + sp.cos(2 * w)) / 2)
        h = lambda e: sp.expand(sp.expand(g(e)).subs(sp.sin(w) * sp.cos(w), sp.sin(2 * w) / 2))
        n, d = h(num), h(den)
        if not n.has(sp.sin(w), sp.cos(w)) and not d.has(sp.sin(w), sp.cos(w)):
            k = sp.gcd_terms(n / d)
            return min((a, k, n / d), key=lambda e: e.count_ops())
    except (sp.PolynomialError, TypeError):
        pass
    return a


def positive(e, W, x, f, assume):
    """one sign, never zero, for all W: looked up at many angles and for several draws of the parameters where f is real"""
    ps = sorted(e.free_symbols - {W}, key=lambda s: s.name)
    R = N.Real(f, x, assume, want=6)
    envs = [R.pts.q[i] for i in R.points()] if ps else [{}]
    if not envs:
        return False
    if ps:                                                              # signs unknown: positive parameters decide, the derivative is right for all
        plus = [q for q in envs if all(q[s] > 0 for s in ps if s in q)]
        envs = plus or [{s: abs(v) for s, v in q.items()} for q in envs]
    fn = sp.lambdify([W] + ps, e, 'math')
    import math
    for q in envs[:6]:
        v = []
        for j in range(48):
            try:
                y = fn(j * math.pi / 24 + 0.013, *[float(q[s].p) / float(q[s].q) if s in q else 1.3 for s in ps])
            except (ValueError, ZeroDivisionError, OverflowError, TypeError):
                return False
            if isinstance(y, complex):
                return False
            v.append(y)
        if not (min(v) > 1e-9 * max(abs(t) for t in v) or max(v) < -1e-9 * max(abs(t) for t in v)):
            return False
    return True


# ---------------------------------------------------------------- corners
def corners(f, x, assume, clock, anti):
    """an antiderivative for integrands with abs, sign, floor, piecewise when the integrator has none that holds on every side:
    sides are cut at the zeros of the arguments; joined without jumps. anti(g) -> tree or None"""
    from ._ends import Names, Zeros, Limits, Unknown, Many
    from .definite import Job, No
    fl = {t: sp.Dummy('n', integer=True) for t in srt(f.atoms(sp.floor, sp.ceiling)) if t.has(x)}
    if fl and not f.has(sp.Abs, sp.sign, sp.Piecewise):                  # between two jumps a constant
        F = anti(f.xreplace(fl))
        if F is None:
            return None
        return F.xreplace({d: t for t, d in fl.items()})
    job = Job(x, Names(f.free_symbols - {x}, assume), clock, assume)
    at = [t for t in srt(f.atoms(sp.Abs, sp.sign, sp.Piecewise, sp.Max, sp.Min)) if t.has(x)]
    us = []
    for t in at:
        us += [t.args[0]] if isinstance(t, (sp.Abs, sp.sign)) else [c.lhs - c.rhs for _, c in t.args if c not in (True, S.true)] if isinstance(t, sp.Piecewise) else [p - q for i, p in enumerate(t.args) for q in t.args[:i]]
    try:
        cuts = []
        for u in us:
            if u.has(sp.Abs, sp.sign, sp.Piecewise):
                return None
            cuts += [p for p in job.Z.between(u, -S.Infinity, S.Infinity) if not any(job.N.same(p, q) for q in cuts)]
        if not cuts or len(cuts) > 6:
            return None
        cuts.sort(key=lambda p: job.N.real(p))
        ends = [-S.Infinity] + cuts + [S.Infinity]
        got = {}

        def side(p, q):
            m = job.inside(p, q)
            new = {}
            for t in at:
                if isinstance(t, (sp.Abs, sp.sign)):
                    v = job.N.real(t.args[0].subs(x, m))
                    if not v:
                        raise No
                    new[t] = sp.Integer(1 if v > 0 else -1) * (1 if isinstance(t, sp.sign) else t.args[0])
                elif isinstance(t, sp.Piecewise):
                    for e, c in t.args:
                        if c in (True, S.true) or (job.N.real((c.lhs - c.rhs).subs(x, m)) > 0) == isinstance(c, (sp.StrictGreaterThan, sp.GreaterThan)):
                            new[t] = e
                            break
                    else:
                        raise No
                else:
                    v = sorted(t.args, key=lambda e: job.N.real(e.subs(x, m)))
                    new[t] = v[-1] if isinstance(t, sp.Max) else v[0]
            g = f.xreplace(new)
            if g not in got:
                got[g] = S.Zero if g == 0 else anti(g)
            if got[g] is None:
                raise No
            return got[g]
        out, shift, last = [], S.Zero, None
        for p, q in zip(ends, ends[1:]):
            F = side(p, q)
            if last is not None:
                try:
                    shift = sp.simplify(job.L.limit(last, p, -1) - job.L.limit(F, p, 1))
                except (Unknown, ck.Timeout):
                    shift = S.Zero
            last = F + shift
            out.append((last, x < q))
        return sp.Piecewise(*out[:-1], (out[-1][0], True))
    except (No, Unknown, Many, ValueError, TypeError):
        return None


def holds(F, f, x, assume):
    """has F a value on both sides of every corner where f has one? Points with exact binary numbers"""
    import random
    from flint import acb, arb
    rnd = random.Random(9)
    ps = sorted((f.free_symbols | F.free_symbols) - {x}, key=str)
    for i in range(24):
        env = {s: acb(arb(rnd.randrange(300, 3000)) / 1024 * (1 if N.positive(s, assume) or i % 3 else -1)) for s in ps}
        env[x] = acb(arb(rnd.randrange(50, 6000)) / 1024 * (-1) ** i)
        try:
            v = N.Ev(env, x).val(f)
        except (N.NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
            continue
        try:
            d = N.Ev(env, x)(F)[1]
            if not d.is_finite() or abs(d - v) > 1e-9 * (1 + abs(v)):
                return False
        except (N.NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
            return False
    return True


def joined(F, f, x, assume, clock):
    """F with constant terms added so that it does not jump at the corners of a continuous f; None when that needs one form for each side,
    F itself when it does not jump. Corners that come back with a period get a term with floor"""
    from ._ends import Names, Zeros, Limits, Unknown, Many
    N_ = Names((f.free_symbols | F.free_symbols) - {x}, assume)
    Z, L = Zeros(x, N_), Limits(x, N_)
    us = srt({t.args[0] for t in f.atoms(sp.Abs, sp.sign) if t.has(x)})
    add = S.Zero
    try:
        fam = []
        for u in us:
            fam += [q for q in Z.solve(u) if not any(N_.same(q[0], r[0]) for r in fam)]
        for p, T in fam:
            if N_.real(p) is None:
                continue
            if any(N_.num(v.subs(x, p)) is None for v in [f]) and not f.has(sp.sign):
                return F
            J = sp.simplify(L.limit(F, p, 1) - L.limit(F, p, -1))
            if N_.num(J) == 0 or J == 0:
                continue
            if T is None:
                return None
            add -= J * sp.floor((x - p) / T)
    except (Unknown, Many, ck.Timeout, ValueError, TypeError):
        return F
    return F + add


# ---------------------------------------------------------------- the choice
def best(F, f, x, assume=None, clock=None):
    """real and without jumps where that is possible"""
    G = real_form(F, f, x, assume)
    try:
        return no_jumps(G, f, x, assume)
    except (ck.Timeout, ValueError, TypeError, AttributeError, NotImplementedError, sp.PolynomialError):
        return G
