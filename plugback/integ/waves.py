"""Rational functions of x against exponentials, sines and hyperbolic functions of linear arguments:
    R(x) cos(w x + p), R(x) exp(a x + b)     partial fractions, by parts down to simple poles, there Ci and Si, or Ei (DLMF 6.2, 6.5; the rules
                                             4.1.10 and 6.1.1 of Rubi do the same; MIT, see the file NOTICE)
    x^n R(exp(k x))                          partial fractions in z = exp(k x); int x^n z/(p - z) dx by parts with Li_1, Li_2, .. (DLMF 25.12;
                                             Lewin, Polylogarithms and Associated Functions, 1981, ch. 1 and 7)"""
import sympy as sp
from ._order import srt
from sympy import S, I
from .elliptic import linear_factors, Fail

TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
HYP = (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)


def linear(u, x):
    u = sp.expand(u)
    k = u.coeff(x, 1)
    r = sp.expand(u - k * x)
    if k == 0 or k.has(x) or r.has(x):
        raise Fail
    return k, r


def poles(R, x):
    """(polynomial part, [(p, n, c)]) with R = poly + sum c/(x - p)^n"""
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    if not d.has(x):
        return sp.expand(n / d), []
    P, D = sp.Poly(n, x), sp.Poly(d, x)
    q, r = sp.div(P, D)
    ds, o = linear_factors(d, x, 4), []
    if sum(k for _, k in ds) != D.degree():
        raise Fail
    for p, k in ds:
        h = r.as_expr() / D.LC() / sp.Mul(*[(x - u) ** j for u, j in ds if u != p])
        for i in range(k):
            c = h.subs(x, p)
            c = sp.radsimp(sp.cancel(sp.together(c))) if c.count_ops() < 200 else c
            if c != 0:
                o.append((p, k - i, c / sp.factorial(i)))
            if i < k - 1:
                h = sp.diff(h, x)
    return q.as_expr(), o


# ---------------------------------------------------------------- R(x) against one wave
def wave(R, kind, u, x):
    """int R(x) kind(u) dx, kind one of 'sin', 'cos', 'exp'"""
    w, _ = linear(u, x)
    s, c, e = sp.sin(u), sp.cos(u), sp.exp(u)
    d = {'sin': ('cos', 1), 'cos': ('sin', -1), 'exp': ('exp', 1)}          # derivative
    a = {'sin': ('cos', -1), 'cos': ('sin', 1), 'exp': ('exp', 1)}          # antiderivative
    val = {'sin': s, 'cos': c, 'exp': e}
    P, ps = poles(R, x)
    F, k, sg = S.Zero, kind, S.One
    while P != 0:                                                       # int P f = P f_1/w - P' f_2/w^2 + ..
        k, j = a[k]
        sg = sg * j / w
        F += P * sg * val[k]
        P, sg = sp.diff(P, x), -sg
    for p, n, q in ps:
        k, v = kind, x - p
        while n > 1:                                                    # f/v^n = -(f/v^(n-1))'/(n-1) + f'/((n-1) v^(n-1))
            F -= q * val[k] / ((n - 1) * v ** (n - 1))
            k, j = d[k]
            q, n = q * j * w / (n - 1), n - 1
        u0 = sp.expand(u.subs(x, p))
        z = sp.factor_terms(sp.expand(w * v))
        if kind == 'exp':
            F += q * sp.exp(u0) * sp.Ei(z)
        elif k == 'sin':
            F += q * (sp.sin(u0) * sp.Ci(z) + sp.cos(u0) * sp.Si(z))
        else:
            F += q * (sp.cos(u0) * sp.Ci(z) - sp.sin(u0) * sp.Si(z))
    return F


def separate(f, x):
    """f = sum R kind(u): [(R, kind, u)], constants as (R, None, None)"""
    fs = {a for a in srt(f.atoms(*TRIG, *HYP, sp.exp)) if a.has(x)}
    if not fs:
        raise Fail
    n, d = sp.fraction(sp.together(f))
    if any(d.has(a) for a in fs):
        raise Fail
    if any(isinstance(a, HYP) for a in fs) or any(isinstance(a, sp.exp) for a in fs):
        n = n.replace(lambda t: isinstance(t, HYP + TRIG) and t.has(x), lambda t: t.rewrite(sp.exp))
        g = sp.expand(sp.powsimp(sp.expand(n), combine='exp'))
    else:
        from sympy.simplify.fu import TR8
        g = sp.expand(TR8(sp.expand(n)))
    o = {}
    for t in sp.Add.make_args(g):
        c, r = t.as_independent(x, as_Add=False)
        R, k, u = c, None, S.Zero
        for q in sp.Mul.make_args(r):
            if isinstance(q, sp.exp):
                if k not in (None, 'exp'):
                    raise Fail
                k, u = 'exp', u + q.exp
            elif isinstance(q, (sp.sin, sp.cos)):
                if k is not None:
                    raise Fail
                k, u = q.func.__name__, q.args[0]
            else:
                R *= q
        if not R.is_rational_function(x):
            raise Fail
        u = sp.expand(u)
        if k == 'exp' and not u.has(x):
            R, k, u = R * sp.exp(u), None, S.Zero
        o[(k, u)] = o.get((k, u), 0) + R
    return [(R / d, k, u) for (k, u), R in o.items()]


def ratio(f, x):
    ts = separate(f, x)
    F = S.Zero
    if len(ts) > 40:
        raise Fail
    for R, k, u in ts:
        if k is None:
            from .front import _all, Till
            r = _all(sp.cancel(R), x, Till(None, 2), None, 1, 1, True)
            if not r:
                raise Fail
            F += r[0].expr
        else:
            F += wave(R, k, u, x)
    return F


# ---------------------------------------------------------------- x^n against a rational function of exp(k x)
Z = sp.Symbol('z_')


def base(us, x):
    """(u0, multiples): every exponent is a whole multiple of u0; or z = exp(k x) with constants outside: (k x, [(m, constant)])"""
    from ._ends import lcm
    from math import gcd
    k0 = linear(us[0], x)[0]
    q = [sp.cancel(sp.expand(linear(u, x)[0] / k0)) for u in us]
    if not all(r.is_Rational for r in q):
        raise Fail
    n = lcm(r.q for r in q)
    g = sp.Rational(gcd(*[int(r * n) for r in q]), n)
    for u, r in zip(us, q):
        u0 = sp.expand(u * g / r)
        if all(sp.expand(v - u0 * s / g) == 0 for v, s in zip(us, q)):
            return u0, [(int(s / g), S.One) for s in q]
    u0 = k0 * g * x
    return u0, [(int(s / g), sp.exp(sp.expand(v - u0 * s / g))) for v, s in zip(us, q)]


def powers(f, x):
    g = f.replace(lambda t: isinstance(t, HYP + TRIG) and t.has(x), lambda t: t.rewrite(sp.exp))
    g = g.replace(lambda t: t.is_Pow and not isinstance(t, sp.exp) and isinstance(t.base, sp.exp) and t.exp.is_Integer, lambda t: sp.exp(sp.expand(t.base.exp * t.exp)))
    es = sorted({a for a in g.atoms(sp.exp) if a.has(x)}, key=sp.default_sort_key)
    if not es or len(es) > 20:
        raise Fail
    u0, ms = base([a.exp for a in es], x)
    h = g.xreplace({a: c * Z ** m for a, (m, c) in zip(es, ms)})
    if not h.is_rational_function(x, Z):
        raise Fail
    k = linear(u0, x)[0]
    n, d = sp.fraction(sp.cancel(sp.together(h)))
    if d.has(x):
        c, r = sp.factor_terms(d).as_independent(x, as_Add=False)
        n, d = sp.expand(n), d
        if sp.factor_list(d, x)[1] and not all(not p.has(Z) or not p.has(x) for p, _ in sp.factor_list(d, x, Z)[1]):
            raise Fail
        raise Fail                                                      # 1/x with exponentials below: no closed form in general
    try:
        P = sp.Poly(n, x)
    except sp.PolynomialError:
        raise Fail
    F = S.Zero
    z = sp.exp(u0)
    li = lambda s, u: -sp.log(1 - u) if s == 1 else LI(s, u)
    LI = _polylog()
    for (j,), R in P.terms():
        q, ps = poles(R / d, Z) if sp.fraction(sp.cancel(R / d))[1].has(Z) else (sp.expand(R / d), [])
        F += sum((by_powers(j, c, m, k, z, x) for (m,), c in sp.Poly(q, Z).terms()), S.Zero)
        todo = [(j, p, n, c) for p, n, c in ps]
        while todo:
            j_, p, n, c = todo.pop()
            if c == 0:
                continue
            if p == 0:
                F += by_powers(j_, c, -n, k, z, x)
                continue
            if n > 1:                                                   # (z-p)^(-n) = -((z-p)^(1-n))'/((n-1) k p) - (z-p)^(1-n)/p
                F -= c * x ** j_ * (z - p) ** (1 - n) / ((n - 1) * k * p)
                if j_:
                    todo.append((j_ - 1, p, n - 1, c * j_ / ((n - 1) * k * p)))
                todo.append((j_, p, n - 1, -c / p))
                continue
            F -= c / p * x ** (j_ + 1) / (j_ + 1)                       # 1/(z-p) = -(1 + Li_0(z/p))/p
            w = z / p
            F -= c / p * sum((-1) ** i * sp.ff(j_, i) * x ** (j_ - i) * li(i + 1, w) / k ** (i + 1) for i in range(j_ + 1))
    return F


def by_powers(j, c, m, k, z, x):
    if m == 0:
        return c * x ** (j + 1) / (j + 1)
    return c * z ** m * sum((-1) ** i * sp.ff(j, i) * x ** (j - i) / (m * k) ** (i + 1) for i in range(j + 1))


def _polylog():
    from .. import lang
    return lang.NATIVE['polylog']


def antiderivative(f, x, clock=None, assume=None, want=1):
    if not any(a.has(x) for a in f.atoms(*TRIG, *HYP, sp.exp)) or f.count_ops() > 250:
        return
    if any(a.has(x) and not (a.exp.is_Integer or isinstance(a, sp.exp)) for a in f.atoms(sp.Pow)) or f.has(sp.log, sp.Abs, sp.sign):
        return
    if any(a.has(x) for a in f.atoms(sp.Function) if not isinstance(a, TRIG + HYP + (sp.exp,))):
        return
    for way in (ratio, powers):
        try:
            F = way(f, x)
        except (Fail, sp.PolynomialError, ZeroDivisionError, NotImplementedError, TypeError, ValueError):
            continue
        if not F.has(S.NaN, S.ComplexInfinity):
            yield F
            if F.has(I) and way is ratio:
                yield sp.simplify(F) if F.count_ops() < 80 else F
