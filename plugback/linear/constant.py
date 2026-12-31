"""A particular solution of an equation with constant coefficients when the right side is a sum of R(x) exp(b x) with rational R.

1/p(D) in partial fractions over the characteristic roots r (Ince, Ordinary Differential Equations, 6.2):
    (D - r)^(-m) f = exp(r x) int (x - s)^(m-1)/(m-1)! exp(-r s) f(s) ds
and int exp(s x) R(x) dx by the exponential integral at every pole (DLMF 6.2): poles without a formula stay as a sum over the roots."""
import sympy as sp
from sympy import S

from ..lang import SF, rootsum


def off_the_cut(e, x):
    """Ei(z) jumps where z crosses the negative real axis. For z = p x + q with complex p, q that is one point at most, and -E1(-z), the same up to a
    constant, jumps on the positive axis only (DLMF 6.2, 6.5)"""
    def f(u):
        z = sp.expand(u.args[0])
        p, q = z.coeff(x, 1), z.coeff(x, 0)
        if not (p.is_number and q.is_number) or sp.im(p) == 0:
            return u
        at = sp.N(z.subs(x, -sp.im(q) / sp.im(p)), 20)
        return -SF['expint'](S.One, -u.args[0]) if sp.re(at) < 0 else u
    return e.replace(lambda u: isinstance(u, SF['Ei']), f)


def split(f, x):
    """f = sum R_b(x) exp(b x): {b: R_b}, or None"""
    f = sp.powsimp(sp.expand(f.rewrite(sp.exp)), combine='exp') if f.has(sp.exp, sp.sin, sp.cos, sp.sinh, sp.cosh) else f
    es, out = {}, {}
    for u in f.atoms(sp.exp):
        if u.has(x):
            g = sp.expand(u.args[0])
            k = g.coeff(x, 1)
            c = sp.expand(g - k * x)
            if c.has(x) or k.has(x):
                return None
            es[u] = (sp.Dummy(), k, c)
    n, d = sp.fraction(sp.together(f.xreplace({u: v[0] for u, v in es.items()})))
    v = list(es.values())
    if not v:
        return {S.Zero: sp.together(f)} if f.is_rational_function(x) else None
    ds = sp.factor(d).as_powers_dict()
    shift = [ds.pop(z, S.Zero) for z, _, _ in v]                # exp(-u) may stand below
    d = sp.Mul(*[b ** e for b, e in ds.items()])
    if d.has(*[z for z, _, _ in v]) or not n.is_polynomial(*[z for z, _, _ in v]):
        return None
    for ms, c in sp.Poly(n, *[z for z, _, _ in v]).terms():
        b = sp.expand(sum((m - s) * k for m, s, (_, k, _) in zip(ms, shift, v)))
        out[b] = out.get(b, S.Zero) + c * sp.exp(sum((m - s) * q for m, s, (_, _, q) in zip(ms, shift, v))) / d
    out = {b: sp.together(R) for b, R in out.items()}
    return out if all(R.is_rational_function(x) for R in out.values()) else None


def integral(R, s, x):
    """int exp(s x) R(x) dx, s not zero"""
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    q, n = sp.div(sp.Poly(n, x), sp.Poly(d, x))
    out, k = S.Zero, 0
    while not q.is_zero:                            # by parts
        out += (-1) ** k * q.as_expr() * sp.exp(s * x) / s ** (k + 1)
        q, k = q.diff(x), k + 1
    if n.is_zero:
        return out

    def at(t, e):
        J = [sp.exp(s * t) * SF['Ei'](s * (x - t))]
        for m in range(2, e + 1):
            J.append(-sp.exp(s * x) / ((m - 1) * (x - t) ** (m - 1)) + s * J[-1] / (m - 1))
        return J
    return out + over_poles(n, sp.Poly(d, x), x, at)


def over_poles(n, d, x, at):
    """sum c_m(t) at(t, e)[m-1] over the poles t of n/d (order e), c_m the coefficient of (x - t)^(-m); poles without a formula: a sum over roots"""
    out, t = S.Zero, sp.Dummy('t')
    lc, fs = d.factor_list()
    n = n.as_expr() / lc
    for f, e in fs:
        other = sp.Mul(*[g.as_expr() ** k for g, k in fs if g != f])
        p = f.as_expr().subs(x, t)
        q1 = sp.cancel((f.as_expr() - p) / (x - t))         # f(x) / (x - t) for a root t of f
        g = n / (other * q1 ** e)
        term = S.Zero
        for m, J in enumerate(at(t, e), 1):
            c = sp.together(sp.diff(g, x, e - m).subs(x, t) / sp.factorial(e - m))
            a, b = [sp.Poly(sp.expand(u), t) for u in sp.fraction(c)]
            P = sp.Poly(p, t)
            c = (a.rem(P) * sp.invert(b.rem(P), P)).rem(P).as_expr() if f.degree() > 1 else c.subs(t, sp.solve(p, t)[0])
            term += c * J
        if f.degree() < 3:
            out += sum(term.subs(t, r) for r in sp.roots(P))
        else:
            out += rootsum(p, t, term)
    return out


def exponentials(cs, rhs, x, always=False):
    """rhs = sum of x^k exp(a x) with fixed cs: undetermined coefficients with every frequency by itself (Ince, 6.2); for frequencies like 1 and 51/50, whose
    common angle x/50 would give polynomials of degree 100"""
    A = sorted({sp.diff(t.args[0], x) for t in rhs.atoms(sp.sin, sp.cos) if t.has(x)}, key=str)
    if any(sp.sympify(c).has(x) for c in cs) or not always and (not A or any(a.has(x) or not a.is_Rational for a in A)):
        return None
    if not always and sp.ilcm(1, *[a.q for a in A]) < 5 and max(abs(a.p) for a in A) < 12:
        return None
    f, out = sp.expand(rhs.rewrite(sp.exp)), S.Zero
    f = sp.expand(sp.powsimp(f))
    for t in sp.Add.make_args(f):
        c, r = t.as_independent(x, as_Add=False)
        a, m = S.Zero, 0
        for g in sp.Mul.make_args(r):
            if isinstance(g, sp.exp) and sp.diff(g.args[0], x).has(x) is False:
                a, c = a + sp.diff(g.args[0], x), c * sp.exp(g.args[0].subs(x, 0))
            elif g.is_Pow and g.base == x and g.exp.is_Integer and g.exp > 0 or g == x:
                m += int(g.as_base_exp()[1])
            elif g != 1:
                return None
        lam = sp.Dummy('l')
        p = sp.Poly(sp.expand(sum(k * (lam + a) ** i for i, k in enumerate(cs))), lam)
        b = [sp.simplify(p.coeff_monomial(lam ** i)) for i in range(len(cs))]
        r = next(i for i, k in enumerate(b) if k != 0)          # so often is a a root
        u = [S.Zero] * (m + r + 1)
        for j in range(m, -1, -1):                              # sum b_i u^(i) = x^m from the highest power down
            s = S.One if j == m else S.Zero
            s -= sum(b[i] * u[j + i] * sp.ff(j + i, i) for i in range(r + 1, len(b)) if j + i <= m + r)
            u[j + r] = s / (b[r] * sp.ff(j + r, r))
        out += c * sp.exp(a * x) * sum(k * x ** i for i, k in enumerate(u))
    out = sp.expand(out.replace(lambda e: isinstance(e, sp.exp) and e.has(sp.I), lambda e: sp.exp(sp.re(sp.expand(e.args[0].subs(x, sp.Symbol('_r', real=True)))).subs(sp.Symbol('_r', real=True), x)) * (
        sp.cos(sp.im(sp.expand(e.args[0].subs(x, sp.Symbol('_r', real=True)))).subs(sp.Symbol('_r', real=True), x)) + sp.I * sp.sin(sp.im(sp.expand(e.args[0].subs(x, sp.Symbol('_r', real=True)))).subs(sp.Symbol('_r', real=True), x)))))
    return None if out.has(sp.I) else out


def shifts(cs, x):
    """solutions Y_k of sum cs[i] y^(i) = 0 with Y_k^(i)(0) = 1 for i = k, else 0; None when the roots have no short name"""
    n, lam = len(cs) - 1, sp.Dummy('l')
    if n == 1:
        return [sp.exp(-cs[0] / cs[1] * x)]
    if any(sp.sympify(c).free_symbols for c in cs):
        return None
    rt = sp.roots(sp.Poly(sum(c * lam ** i for i, c in enumerate(cs)), lam))
    if sum(rt.values()) != n or any(sp.count_ops(r) > 12 for r in rt):
        return None
    B = []
    for r, m in sorted(rt.items(), key=lambda t: sp.default_sort_key(t[0])):
        a, b = [sp.simplify(t) for t in r.as_real_imag()]
        if b.is_zero:
            B += [x ** j * sp.exp(a * x) for j in range(m)]
        elif b.is_positive:
            B += [x ** j * sp.exp(a * x) * t(b * x) for j in range(m) for t in (sp.cos, sp.sin)]
        elif not b.is_negative:
            return None
    if len(B) != n:
        return None
    V = sp.Matrix(n, n, lambda i, j: (sp.diff(B[j], x, i) if i else B[j]).subs(x, 0)).inv()
    return [sum(sp.simplify(V[j, k]) * B[j] for j in range(n)) for k in range(n)]


def through(cs, rhs, x, at, vals):
    """the solution of sum cs[k] y^(k) = rhs with y^(k)(at) = vals[k], in closed form at once, or None"""
    Y = shifts(cs, x)
    y = undetermined(cs, rhs, x, at) if Y else None
    if y is None:
        return None
    return y + sum((v - (sp.diff(y, x, k) if k else y).subs(x, at)) * Y[k].subs(x, x - at) for k, v in enumerate(vals))


def undetermined(cs, rhs, x, at=S.Zero):
    """a particular solution, from the right side in x or in x - at, whichever is shorter"""
    if rhs == 0:
        return S.Zero
    if at != 0 and rhs.has(x):
        r = sp.powsimp(sp.expand(sp.expand(rhs.subs(x, x + at), power_exp=False, trig=False)))
        if sp.count_ops(r) < sp.count_ops(rhs):
            y = exponentials(cs, r, x, True)
            return None if y is None else y.subs(x, x - at)
    return exponentials(cs, rhs, x, True)


def system_through(A, b, x, at, vals):
    """z' = A z + b, z(at) = vals for a 2 x 2 matrix of numbers: exp(A u) by Cayley and Hamilton; p(D) v = b gives z = v' - tr(A) v + A v"""
    if A.shape != (2, 2) or A.free_symbols:
        return None
    m, d = A.trace() / 2, A.det()
    D, J = sp.simplify(m ** 2 - d), A - A.trace() / 2 * sp.eye(2)
    u = x - at
    if D == 0:
        M = sp.exp(m * u) * (sp.eye(2) + u * J)
    elif D.is_positive:
        r = sp.sqrt(D)
        M = (sp.exp(sp.simplify(m + r) * u) * (r * sp.eye(2) + J) + sp.exp(sp.simplify(m - r) * u) * (r * sp.eye(2) - J)) / (2 * r)
    elif D.is_negative:
        w = sp.sqrt(-D)
        M = sp.exp(m * u) * (sp.cos(w * u) * sp.eye(2) + sp.sin(w * u) / w * J)
    else:
        return None
    v = [undetermined([d, -2 * m, S.One], f, x, at) for f in b]
    if None in v:
        return None
    v = sp.Matrix(v)
    z = v.diff(x) - 2 * m * v + A * v
    return list(z + M * (sp.Matrix(vals) - z.subs(x, at)))


def particular(cs, rhs, x, integrate):
    """cs[k] y^(k) summed = rhs; integrate(f): antiderivatives of a rational function"""
    n = len(cs) - 1
    if any(sp.sympify(c).has(x) for c in cs) or not rhs.has(x):
        return None
    f = split(rhs / cs[n], x)
    if f is None or all(sp.denom(R).has(x) is False for R in f.values()):
        return None
    lam = sp.Dummy('l')
    p = sp.Poly(sum(c * lam ** k for k, c in enumerate(cs)) / cs[n], lam)
    rt, out, open_ = {}, S.Zero, []
    for q, k in p.factor_list()[1]:
        if q.degree() < 3 or k > 1:
            rt.update({r: m * k for r, m in sp.roots(q).items()})
        else:
            open_.append(q)
    if sum(rt.values()) + sum(q.degree() for q in open_) != n:
        return None
    for q in open_:                                 # simple roots without a formula: a sum over them
        r = sp.Dummy('t')
        P = sp.Poly(q.as_expr().subs(lam, r), r)
        a = sp.invert(sp.Poly(p.diff(lam).as_expr().subs(lam, r), r), P).as_expr()
        out += rootsum(P.as_expr(), r, a * sp.exp(r * x) * sum(integral(R, b - r, x) for b, R in f.items()))
    rest = sp.Mul(*[q.as_expr() for q in open_])
    for r, M in rt.items():
        h = 1 / sp.Mul(rest, *[(lam - q) ** k for q, k in rt.items() if q != r])
        for m in range(1, M + 1):
            a = sp.radsimp(sp.simplify(sp.diff(h, lam, M - m).subs(lam, r) / sp.factorial(M - m)))
            if a == 0:
                continue
            for b, R in f.items():
                s = sp.expand(b - r)
                for j in range(m):
                    g = R * (-x) ** j
                    if s == 0:
                        I = integrate(sp.cancel(g))
                        if not I:
                            return None
                        I = I[0]
                    else:
                        I = integral(g, s, x)
                    out += a * sp.exp(r * x) * sp.binomial(m - 1, j) * x ** (m - 1 - j) / sp.factorial(m - 1) * I
    return off_the_cut(out, x)


# ---------------------------------------------------------------- Euler's equation
def power_integral(R, s, x):
    """int x^s R(x) dx, s no integer: a Gauss function at every pole (DLMF 15.6.1)
    int x^s/(x - t)^m dx = x^(s+1)/((s+1) (-t)^m) 2F1(m, s+1; s+2; x/t)"""
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    P, k = sp.Poly(d, x), 0
    while P.eval(0) == 0:                           # the pole at 0 goes into the power
        P, k = sp.Poly(sp.cancel(P.as_expr() / x), x), k + 1
    s -= k
    q, n = sp.div(sp.Poly(n, x), P)
    out = sum((c * x ** (s + m + 1) / (s + m + 1) for (m,), c in q.terms()), S.Zero)
    if n.is_zero:
        return out

    def at(t, m):
        return x ** (s + 1) / ((s + 1) * (-t) ** m) * SF['hyp2f1'](sp.Integer(m), s + 1, s + 2, x / t)
    return out + over_poles(n, P, x, lambda t, e: [at(t, m) for m in range(1, e + 1)])


def euler(cs, rhs, x, integrate):
    """x^k y^(k) with constant factors: y = sum x^r / p'(r) int s^(-r-1) f(s) ds over the simple roots r of the indicial polynomial p"""
    n = len(cs) - 1
    a = [sp.cancel(sp.together(c * x ** (n - k) / cs[n])) for k, c in enumerate(cs)]
    f = sp.cancel(sp.together(rhs * x ** n / cs[n]))
    if any(c.has(x) for c in a) or not f.is_rational_function(x) or not sp.denom(f).has(x):
        return None
    lam = sp.Dummy('l')
    p = sp.Poly(sum(c * sp.expand(sp.expand_func(sp.ff(lam, k))) for k, c in enumerate(a)), lam)
    rt = sp.roots(p)
    if sum(rt.values()) != n or any(m > 1 or sp.count_ops(r) > 25 for r, m in rt.items()):
        return None
    out = S.Zero
    for r in rt:
        I = integrate(sp.cancel(f * x ** (-r - 1)) if r.is_integer else f * x ** (-r - 1)) if r.is_rational else None
        if I:
            I = I[0]
        elif r.is_integer:
            return None
        else:
            I = power_integral(f, -r - 1, x)
        out += x ** r / p.diff(lam).as_expr().subs(lam, r) * I
    return out
