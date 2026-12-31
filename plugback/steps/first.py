"""First order, the ways of the textbooks: separable, linear, Bernoulli, exact, integrating factor, homogeneous, a x + b y + c, Riccati with a known solution,
x as the unknown, Clairaut. Sources: Boyce and DiPrima, chapter 2; Ince, Ordinary Differential Equations, chapter II.

Every way gets one equation U' = f(v, U) and returns a Result, or raises NoSteps when it does not fit or a line fails its test (base.py)."""
import sympy as sp
from sympy import S

from .base import NoSteps, antiderivative, tidy


class Result:
    """const: tree in v and U that keeps its value; explicit: [tree in v and K]; K: the free constant"""
    def __init__(self, const, explicit, K, lost=()):
        self.const, self.explicit, self.K, self.lost = const, list(explicit), K, list(lost)


class One:
    """U' = f(v, U); s stands for U"""
    def __init__(self, w, U, v, f, s=None):
        self.w, self.U, self.v, self.f = w, U, v, f
        self.s = s or sp.Symbol(U.func.__name__, real=True)
        self.dU = sp.Derivative(U, v)

    def eq(self, f=None):
        return self.dU - (self.f if f is None else f).xreplace({self.s: self.U})

    def anti(self, f, v=None):
        return antiderivative(f, v or self.v, self.w.clock, self.w.assume)

    def solves(self, e, where=None):
        return ('solves', self.eq(), [(self.U, e)]) + ((where,) if where is not None else ())


def nice(e):
    """the shortest of a few forms"""
    o = [e]
    for f in (sp.expand, sp.factor_terms, lambda t: sp.factor(t) if t.count_ops() < 60 else t, lambda t: sp.simplify(t) if t.count_ops() < 40 else t):
        try:
            o.append(f(e))
        except Exception:
            pass
    return min(o, key=lambda t: (t.count_ops() + len(str(t)) / 12))


def log_product(L):
    """c*ln|P| with a rational P, when L is a sum of logarithms with commensurable factors: (c, P) or None"""
    t, o = sp.expand(L), []
    for a in sp.Add.make_args(t):
        c, g = a.as_independent(sp.log, as_Add=False)
        if g.func is not sp.log or c.has(sp.log):
            return None
        a0 = g.args[0]
        o.append((c, a0.args[0] if a0.func is sp.Abs else a0))
    c0 = o[0][0]
    q = [sp.nsimplify(sp.cancel(c / c0)) for c, _ in o]
    if not all(r.is_Rational for r in q):
        return None
    d = sp.ilcm(1, *[r.q for r in q])
    n = [int(r * d) for r in q]
    g = sp.igcd(0, *n)
    c, n = c0 * g / d, [k // g for k in n]
    if c.could_extract_minus_sign() and all(k < 0 for k in n) or n[0] < 0 and sum(n) <= 0:
        c, n = -c, [-k for k in n]
    return c, sp.Mul(*[a ** k for (_, a), k in zip(o, n)])


def exp_of(P):
    """e^P without logarithms in the exponent (signs of the bars left out): for integrating factors"""
    r = S.One
    for a in sp.Add.make_args(sp.expand(P)):
        c, g = a.as_independent(sp.log, as_Add=False)
        if g.func is sp.log and not c.has(sp.log):
            b = g.args[0].args[0] if g.args[0].func is sp.Abs else g.args[0]
            r *= b ** c
        else:
            r *= sp.exp(a)
    return sp.powsimp(r)


INVERSE = {sp.atan: sp.tan, sp.asin: sp.sin, sp.acos: sp.cos, sp.tan: sp.atan, sp.sin: sp.asin, sp.asinh: sp.sinh, sp.sinh: sp.asinh, sp.atanh: sp.tanh, sp.tanh: sp.atanh, sp.acosh: sp.cosh, sp.exp: sp.log}


def solve_for(q, H, G, C):
    """from H(U) = G(v) + C towards U = ..; writes the lines; (explicit list, constant)"""
    w, s, v = q.w, q.s, q.v
    lp = log_product(H) if H.has(sp.log) else None
    if lp:
        c, P = lp
        g = sp.expand(G / c)
        E = exp_of(g)
        K = w.constant('K')
        if K == C:
            K = sp.Symbol(w.fresh('A', 'B', 'c'), real=True)
        W = K * E
        w.step('Take the exponential of both sides. The factor $\\pm e^{%s}$ is again a constant; call it $%s$.' % (w.T(C / c), w.T(K)),
               ('%s = %s' % (w.T(P), w.T(W)), ('const', P / E)))
        n, d = sp.fraction(sp.together(P))
        t = sp.expand(n - W * d)
        if P == s:
            return [W], K
        if t.is_polynomial(s) and sp.degree(t, s) == 1:
            r = -t.coeff(s, 0) / t.coeff(s, 1)
            r = min((r, sp.factor(r), nice(r)), key=lambda a: a.count_ops())
            w.step('Solve for $%s$.' % w.T(s), ('%s = %s' % (w.T(s), w.T(r)), q.solves(r)))
            return [r], K
        b, e = P.as_base_exp()
        if e.is_Rational and b.has(s) and not e.has(s):
            return finish_power(q, b, e, W, K)
        return [], K
    # c*phi(s) + d
    d, r = sp.expand(H).as_independent(s, as_Add=True)
    c, phi = r.as_independent(s, as_Add=False)
    R = sp.expand((G - d) / c)
    if phi.is_Add or not (phi == s or phi.is_Pow or phi.func in INVERSE or phi.func is sp.exp):
        n = sp.together(H)
        return [], C
    if c != 1 or d != 0:
        if phi == s:
            r = R + C
            w.step('Divide; the constant takes the new value along.', ('%s = %s' % (w.T(s), w.T(r)), q.solves(r)))
            return [r], C
        w.step('%s The constant is renamed.' % ('Divide by $%s$.' % w.T(c) if c != 1 else 'Move the number to the other side.'), ('%s = %s' % (w.T(phi), w.T(R + C)), ('const', phi - R)))
    return peel(q, phi, R + C, C)


def finish_power(q, b, e, W, K):
    """b^e = W with b linear in s"""
    w, s = q.w, q.s
    if not (b.is_polynomial(s) and sp.degree(b, s) == 1):
        return [], K
    a1, a0 = b.coeff(s, 1), sp.expand(b).coeff(s, 0)
    even = e.p % 2 == 0
    root = W ** (1 / e)
    rs = [sp.cancel((z * root - a0) / a1) if a0 != 0 or a1 != 1 else z * root for z in ((1, -1) if even else (1,))]
    if e == -1:
        rs = [sp.factor(sp.together(r)) if not W.has(sp.exp) else r for r in rs]
    lines = []
    if e.q % 2 == 0:                                        # a square root is not negative
        r = nice(sp.expand(rs[0])) if a0 != 0 else rs[0]
        w.step('Solve for $%s$. A root is not negative, so this holds where the bracket is positive.' % w.T(s), (r'%s = %s,\quad %s > 0' % (w.T(s), w.T(r), w.T(W)), q.solves(r, W)))
        w.where = W
        return [r], K
    for r in rs:
        lines.append(('%s = %s' % (w.T(s), w.T(r)), q.solves(r)))
    w.step('Solve for $%s$.' % w.T(s) + (' Both signs are possible.' if len(rs) > 1 else ''), *lines)
    return rs, K


def peel(q, phi, R, C):
    w, s = q.w, q.s
    if phi == s:
        return [R], C
    if phi.is_Pow and phi.exp.is_Rational and phi.base.has(s):
        return finish_power(q, phi.base, phi.exp, R, C)
    f = phi.func
    if f is sp.exp:
        inner, r = phi.args[0], sp.log(R)
    elif f in INVERSE:
        inner, r = phi.args[0], INVERSE[f](R)
    else:
        return [], C
    if not (inner.is_polynomial(s) and sp.degree(inner, s) == 1):
        return [], C
    a1, a0 = sp.expand(inner).coeff(s, 1), sp.expand(inner).coeff(s, 0)
    r = sp.expand((r - a0) / a1) if a0 != 0 or a1 != 1 else r
    if f in (sp.asin, sp.acos):                             # the values of the inverse function are limited
        lo, hi = (-sp.pi / 2, sp.pi / 2) if f is sp.asin else (S.Zero, sp.pi)
        ok = (R - lo) * (hi - R)
        w.step('Solve for $%s$. This holds as long as the right side lies between $%s$ and $%s$, for the inverse function takes only such values.' % (w.T(s), w.T(lo), w.T(hi)),
               (r'%s = %s,\quad %s < %s < %s' % (w.T(s), w.T(r), w.T(lo), w.T(R), w.T(hi)), q.solves(r, ok)))
        w.where = ok
        return [r], C
    w.step('Solve for $%s$.' % w.T(s), ('%s = %s' % (w.T(s), w.T(r)), q.solves(r)))
    return [r], C


# ---------------------------------------------------------------- the ways
def direct(q):
    """U' = f(v)"""
    w = q.w
    if q.f.has(q.s):
        raise NoSteps('not direct')
    F, C = q.anti(q.f), w.constant()
    w.step('The right side holds only $%s$. Integrate both sides.' % w.T(q.v), (r'%s = \int %s \,d%s = %s' % (w.T(q.U), bracket(w, q.f), w.T(q.v), w.T(F + C)), ('anti', q.f, F, q.v), q.solves(F + C)))
    return Result(q.s - F, [F + C], C)


def bracket(w, e):
    t = w.T(e)
    return r'\left(%s\right)' % t if e.is_Add else t


def split(f, v, s):
    """f = g(v) h(s) or NoSteps"""
    f = sp.factor(sp.together(f)) if f.count_ops() < 150 else f
    r = sp.separatevars(sp.powsimp(f), [v, s], dict=True, force=False)
    if not r:
        r = sp.separatevars(sp.expand_log(sp.expand_power_base(sp.expand_power_exp(f))), [v, s], dict=True, force=False)
    if not r:
        raise NoSteps('not separable')
    g, h, c = r[v], r[s], r['coeff']
    n, d = sp.fraction(sp.together(h))
    k, h2 = h.as_independent(s, as_Add=False)
    g, h = g * c * k, h2
    if h.could_extract_minus_sign():
        g, h = -g, -h
    return (S.One, g * h) if g.is_number and g != 1 and g.could_extract_minus_sign() else (g, h)


def separable(q):
    w, v, s = q.w, q.v, q.s
    if not q.f.has(s):
        return direct(q)
    g, h = split(q.f, v, s)
    if sp.simplify(g * h - q.f) != 0 and not w.holds(('ident', g * h, q.f)):
        raise NoSteps('not separable')
    H, G, C = q.anti(1 / h, s), q.anti(g), w.constant()
    U, one = w.T(s), sp.cancel(1 / h) if h.is_rational_function(s) else 1 / h
    if g != 1:
        w.step('The right side is a product: one factor holds only $%s$, the other only $%s$. The equation is separable.' % (w.T(v), U),
               ('%s = %s' % (w.T(q.dU), product(w, g, h)), ('along', q.dU, g * h)))
    else:
        w.step('The right side holds only $%s$. The equation is separable.' % U, ('%s = %s' % (w.T(q.dU), w.T(h)), ('along', q.dU, h)))
    zeros = constants_of(q, h)
    w.step('Bring everything with $%s$ to one side and everything with $%s$ to the other.' % (U, w.T(v))
           + (' This divides by $%s$; the case $%s = 0$ is looked at below.' % (w.T(h), w.T(h)) if zeros else ''),
           (r'%s = %s' % (dterm(w, one, U), dterm(w, g, w.T(v))), ('along', q.dU / h, g)))
    w.step('Integrate both sides. One constant is enough.',
           (r'%s = %s' % (w.T(H), w.T(G + C)), ('anti', 1 / h, H, s), ('anti', g, G, v), ('const', H - G)))
    ex, K = solve_for(q, H, G, C)
    lost = []
    for z in zeros:
        inside = any(e.subs(K, 0).equals(z) for e in ex) if ex else False
        w.step('The case $%s = 0$: the constant function $%s = %s$ is a solution too%s.' % (w.T(h), U, w.T(z), ' (it is the one with $%s = 0$)' % w.T(K) if inside else ''),
               ('%s = %s' % (U, w.T(z)), q.solves(z)))
        if not inside:
            lost.append(z)
    return Result(H - G, ex, K, lost)


def product(w, g, h):
    a, b = w.T(g), w.T(h)
    if g.is_Add:
        a = r'\left(%s\right)' % a
    if h.is_Add or h.could_extract_minus_sign():
        b = r'\left(%s\right)' % b
    n = g.is_number and h.is_Number
    return a + (r' \cdot ' if n or h.is_Pow and h.exp.is_negative or g.has(sp.exp) or True else ' ') + b


def constants_of(q, h):
    """constant solutions that are lost when h stands below the line"""
    n = sp.fraction(sp.together(h))[0]
    o = []
    if n.is_polynomial(q.s):
        try:
            for r in sp.roots(sp.Poly(n, q.s)):
                if r.is_real and not r.has(sp.Pow) or r.is_real and r.count_ops() < 6:
                    if q.w.holds(q.solves(r)):
                        o.append(r)
        except Exception:
            pass
    return sorted(o, key=str)[:3]


def linear(q, given=False):
    w, v, s = q.w, q.v, q.s
    f = sp.expand(q.f)
    p = -sp.diff(f, s)
    p = sp.simplify(p) if p.has(s) else p
    if p.has(s):
        raise NoSteps('not linear')
    r = sp.simplify(f + p * s)
    if r.has(s):
        raise NoSteps('not linear')
    p = sp.cancel(p) if p.is_rational_function(v) else nice(p)
    r = nice(r)
    if p == 0:
        return direct(q)
    left = '%s %s %s' % (w.T(q.dU), '-' if p.could_extract_minus_sign() else '+', times(w, abs_sign(p), s))
    if not given:
        w.step('The equation is linear in $%s$. Standard form:' % w.T(s), ('%s = %s' % (left, w.T(r)), ('along', q.dU + p * q.U, r)))
    P = q.anti(p)
    mu = nice(exp_of(P))
    if mu.has(sp.log) and not p.has(sp.log):
        mu = exp_of(P)
    if mu.could_extract_minus_sign():
        mu = -mu
    w.step('The integrating factor is $e$ to the integral of the coefficient of $%s$.' % w.T(s),
           (r'\mu = e^{\int %s \,d%s} = %s' % (bracket(w, p), w.T(v), w.T(mu)), ('ident', sp.diff(mu, v), p * mu)))
    m = nice(mu * r)
    C = w.constant()
    w.step('Multiply the equation by $\\mu$. The left side becomes the derivative of a product.',
           (r"\left(%s\right)' = %s" % (times(w, mu, s), w.T(m)), ('along', sp.Derivative(mu * q.U, v).doit(), m)))
    Q = q.anti(m)
    w.step('Integrate.', (r'%s = \int %s \,d%s = %s' % (times(w, mu, s), bracket(w, m), w.T(v), w.T(Q + C)), ('anti', m, Q, v), ('const', mu * s - Q)))
    a, b = nice(sp.expand(Q / mu)), nice(1 / mu)
    if a.count_ops() > 1.5 * (Q / mu).count_ops():
        a = Q / mu
    e = a + C * b
    w.step('Divide by $%s$.' % w.T(mu), ('%s = %s' % (w.T(s), w.T(e)), q.solves(e)))
    return Result(mu * s - Q, [e], C)


def abs_sign(p):
    return -p if p.could_extract_minus_sign() else p


def times(w, m, t):
    """m times t, a letter or a text"""
    if not isinstance(t, str):
        return w.T(m * t)
    if m == 1:
        return t
    a = w.T(m)
    return (r'\left(%s\right)' % a if m.is_Add else a) + r'\,' + t


def bernoulli(q):
    w, v, s = q.w, q.v, q.s
    f, by = sp.expand(sp.powsimp(sp.expand(q.f))), {}
    for t in sp.Add.make_args(f):
        c, g = t.as_independent(s, as_Add=False)
        b, n = g.as_base_exp() if g != 1 else (s, S.Zero)
        if b != s or n.has(s, v):
            raise NoSteps('not Bernoulli')
        by[n] = by.get(n, 0) + c
    ns = [n for n in by if n != 1]
    if len(ns) != 1 or ns[0] == 0 or 1 not in by:
        raise NoSteps('not Bernoulli')
    n, p, r = ns[0], nice(-by[S.One]), nice(by[ns[0]])
    sn = w.T(s ** n)
    w.step('This is a Bernoulli equation: linear up to the power $%s$.' % sn,
           ('%s %s %s = %s' % (w.T(q.dU), '-' if p.could_extract_minus_sign() else '+', times(w, abs_sign(p), s), w.T(r * s ** n)), ('along', q.dU + p * q.U, r * q.U ** n)))
    un = w.fresh('u', 'w', 'z')
    U = sp.Function(un, real=True)(v)
    w.hidden[un] = v.name
    m = 1 - n
    w.defs.append((U, (v, s ** m)))
    u, mp_ = sp.Symbol(un, real=True), nice(m * p)          # the sign is read from the same tree that is shown
    w.step("%s and take $%s = %s$ as the new unknown. Then $%s' = %s$, and the equation becomes linear." % ('Divide by $%s$' % sn if not n.is_negative else 'Multiply by $%s$' % w.T(s ** -n), un, w.T(s ** m), un, times(w, m, w.T(s ** (-n)) + r"\,%s'" % w.T(s))),
           ("%s' %s %s = %s" % (un, '-' if mp_.could_extract_minus_sign() else '+', times(w, abs_sign(mp_), un), w.T(nice(m * r))), ('along', sp.Derivative(U, v) + mp_ * U, m * r),
            ('along', sp.Derivative(U, v), m * s ** (-n) * q.dU)))
    R = linear(One(w, U, v, sp.expand(-m * p * u + m * r)), True)
    e = R.explicit[0]
    lines, out = [('%s = %s' % (w.T(s ** m), w.T(e)), ('const', R.const))], []
    if m.is_Rational:
        for z in ((1, -1) if m.p % 2 == 0 else (1,)):
            y = z * (nice(e) if not nice(e).is_Add else sp.factor(sp.together(e)) if m == -1 and not e.has(sp.exp) else e) ** (1 / m)
            out.append(y)
            if m.p == 1 and m.q % 2 == 0:                   # s^(1/2) = e needs e > 0
                lines.append((r'%s = %s,\quad %s > 0' % (w.T(s), w.T(y), w.T(e)), q.solves(y, e)))
                w.where = e
            else:
                lines.append(('%s = %s' % (w.T(s), w.T(y)), q.solves(y)))
    w.step('Go back to $%s$.%s' % (w.T(s), ' Both signs are possible.' if len(out) > 1 else ''), *lines)
    lost = []
    if n.is_positive and w.holds(q.solves(S.Zero)):
        w.step('The division left out one solution.', ('%s = 0' % w.T(s), q.solves(S.Zero)))
        lost = [S.Zero]
    return Result(R.const.subs(u, s ** m), out, R.K, lost)


def homogeneous(q, h=0, k=0):
    """U' = phi((U - k)/(v - h))"""
    w, v, s = q.w, q.v, q.s
    t = sp.Dummy('t', real=True)
    X = v - h
    pos = sp.Dummy('X', positive=True)
    g = sp.simplify(sp.powsimp(q.f.subs(s, k + t * X).subs(v, pos + h), force=True))
    g = sp.simplify(sp.cancel(g)) if g.has(pos) else g
    if g.has(pos) or not g.has(t):
        raise NoSteps('not homogeneous')
    un = w.fresh('u', 'w', 'z')
    U, u = sp.Function(un, real=True)(v), sp.Symbol(un, real=True)
    phi = g.subs(t, u)
    w.hidden[un] = v.name
    if h == 0 and k == 0:
        w.step('The right side depends only on the quotient $%s/%s$: the equation is homogeneous. Take that quotient as the new unknown.' % (w.T(s), w.T(v)),
               ('%s = %s' % (w.T(q.dU), w.T(phi.subs(u, s / v))), ('along', q.dU, phi.subs(u, s / v))))
    w.defs.append((U, (v, (s - k) / X)))
    w.step("With $%s = %s$ we have $%s' = %s + %s$." % (un, w.T((s - k) / X), w.T(s), un, times(w, X, un + "'")),
           ("%s + %s = %s" % (un, times(w, X, un + "'"), w.T(phi)), ('along', U + X * sp.Derivative(U, v), phi), ('along', q.dU, U + X * sp.Derivative(U, v))),
           ("%s = %s" % (times(w, X, un + "'"), w.T(nice(sp.together(phi - u)))), ('along', X * sp.Derivative(U, v), phi - u)))
    f = sp.factor(sp.together(phi - u)) / X
    if sp.simplify(phi - u) == 0:
        raise NoSteps('u constant')
    R = separable(One(w, U, v, f))
    back = (s - k) / X
    lines, out = [], []
    for e in R.explicit:
        y = nice(sp.expand(k + X * e))
        out.append(y)
        lines.append(('%s = %s' % (w.T(s), w.T(y)), q.solves(y)))
    if not out:
        c = R.const.subs(u, back)
        a, b = sides(c, s)
        R.const = a - b
        try_product(w, R, a - b, lines)
        if not lines:
            lines.append(('%s = %s' % (w.T(a), w.T(b + R.K)), ('const', a - b)))
    else:
        R.const = R.const.subs(u, back)
    w.step('Put $%s = %s$ back.' % (un, w.T(back)), *lines)
    lost = []
    for z in R.lost:
        y = sp.expand(k + X * z)
        if w.holds(q.solves(y)):
            lost.append(y)
            w.step('The solution $%s = %s$ gives one more.' % (un, w.T(z)), ('%s = %s' % (w.T(s), w.T(y)), q.solves(y)))
    return Result(R.const, out, R.K, lost)


def sides(c, s):
    """tree -> (part with s, minus the rest)"""
    b, a = sp.expand(c).as_independent(s, as_Add=True) if not c.has(sp.log) else c.as_independent(s, as_Add=True)
    return a, -b


def try_product(w, R, c, lines):
    """a sum of logarithms is nicer as a product"""
    lp = log_product(sp.expand_log(c, force=True).replace(lambda t: t.func is sp.log and t.args[0].func is not sp.Abs, lambda t: sp.log(sp.Abs(t.args[0]))))
    if lp:
        P = sp.factor(sp.cancel(sp.together(lp[1]))) if lp[1].count_ops() < 80 else lp[1]
        n, d = sp.fraction(P)
        K = R.K
        try:
            ok = w.holds(('const', P))
        except NoSteps:
            ok = False
        if ok:
            lines.append(('%s = %s' % (w.T(n), w.T(K * d)), ('const', P)))


def shifted(q):
    """(a x + b y + c)/(d x + e y + g): move the crossing of the two lines to the origin"""
    v, s, w = q.v, q.s, q.w
    n, d = sp.fraction(sp.together(q.f))
    for t in (n, d):
        if not t.is_polynomial(v, s) or sp.Poly(t, v, s).total_degree() != 1:
            raise NoSteps('no quotient of lines')
    r = sp.solve([n, d], [v, s], dict=True)
    if len(r) != 1 or len(r[0]) != 2 or r[0][v] == 0 == r[0][s]:
        raise NoSteps('no crossing')
    h, k = r[0][v], r[0][s]
    w.step('Numerator and denominator are straight lines. They cross where both are 0:', ('%s = %s,\\quad %s = %s' % (w.T(v), w.T(h), w.T(s), w.T(k)), ('ident', n.subs({v: h, s: k}), S.Zero), ('ident', d.subs({v: h, s: k}), S.Zero)))
    return homogeneous(q, h, k)


def line_inside(q):
    """U' = g(a v + U)"""
    w, v, s = q.w, q.v, q.s
    fs = sp.diff(q.f, s)
    if fs == 0:
        raise NoSteps('no s')
    a = sp.simplify(sp.diff(q.f, v) / fs)
    if a.has(v, s) or a == 0:
        raise NoSteps('no line inside')
    n = sp.denom(sp.together(a)) if a.is_Rational else 1
    un = w.fresh('u', 'w', 'z')
    U, u = sp.Function(un, real=True)(v), sp.Symbol(un, real=True)
    g = sp.simplify(q.f.subs(s, (u - n * a * v) / n))
    if g.has(v):
        raise NoSteps('no line inside')
    w.hidden[un] = v.name
    L = n * a * v + n * s
    w.defs.append((U, (v, L)))
    f = sp.factor(sp.together(n * a + n * g))
    w.step("The right side depends only on $%s$. Take it as the new unknown: $%s = %s$, so $%s' = %s$." % (w.T(L), un, w.T(L), un, w.T(n * a + n * q.dU)),
           ("%s' = %s" % (un, w.T(f)), ('along', sp.Derivative(U, v), f), ('along', sp.Derivative(U, v), n * a + n * q.dU)))
    R = separable(One(w, U, v, f))
    lines, out = [], []
    for e in R.explicit:
        y = nice(sp.expand((e - n * a * v) / n))
        out.append(y)
        lines.append(('%s = %s' % (w.T(s), w.T(y)), q.solves(y)))
    R.const = R.const.subs(u, L)
    if not out:
        x_, y_ = sides(R.const, s)
        lines.append(('%s = %s' % (w.T(x_), w.T(y_ + R.K)), ('const', x_ - y_)))
    w.step('Put $%s = %s$ back.' % (un, w.T(L)), *lines)
    return Result(R.const, out, R.K, [sp.expand((z - n * a * v) / n) for z in R.lost])


def dterm(w, e, v):
    return 'd' + v if e == 1 else '-d' + v if e == -1 else bracket(w, e) + r'\,d' + v


def forms_of(w, M, v, N, s):
    minus = N.could_extract_minus_sign() and not N.is_Add
    return '%s %s %s = 0' % (dterm(w, M, w.T(v)), '-' if minus else '+', dterm(w, -N if minus else N, w.T(s)))


def exact(q, forms):
    """M dv + N dU = 0; forms: ways to write it, the typed one first"""
    w, v, s = q.w, q.v, q.s
    for M, N in forms:
        diff = sp.simplify(sp.diff(M, s) - sp.diff(N, v)) if (sp.diff(M, s) - sp.diff(N, v)).count_ops() < 400 else 1
        if diff == 0:
            w.step('Write the equation with differentials.', (forms_of(w, M, v, N, s), ('along', M + N * q.dU, S.Zero)))
            return potential(q, M, N)
    raise NoSteps('not exact')


def potential(q, M, N):
    w, v, s = q.w, q.v, q.s
    My = nice(sp.diff(M, s))
    w.step(r'It is exact: with $M = %s$ and $N = %s$ the two mixed derivatives agree.' % (w.T(M), w.T(N)),
           (r'\frac{\partial M}{\partial %s} = %s = \frac{\partial N}{\partial %s}' % (w.T(s), w.T(My), w.T(v)), ('ident', sp.diff(M, s), My), ('ident', sp.diff(N, v), My)))
    try:
        A, first, second, a, b = q.anti(M, v), 'M', 'N', v, s
        rest = sp.simplify(N - sp.diff(A, s))
        if rest.has(v):
            raise NoSteps('rest')
        g = q.anti(rest, s) if rest != 0 else S.Zero
    except NoSteps:
        A, first, second, a, b = q.anti(N, s), 'N', 'M', s, v
        rest = sp.simplify(M - sp.diff(A, v))
        if rest.has(s):
            raise NoSteps('rest')
        g = q.anti(rest, v) if rest != 0 else S.Zero
    A = nice(A)
    m, n = (M, N) if first == 'M' else (N, M)
    w.step('So there is a function $F$ with $F_{%s} = M$ and $F_{%s} = N$. Integrate $%s$ over $%s$; the "constant" may depend on $%s$.' % (w.T(v), w.T(s), first, w.T(a), w.T(b)),
           (r'F = \int %s \,d%s = %s + g(%s)' % (bracket(w, m), w.T(a), w.T(A), w.T(b)), ('anti', m, A, a)))
    w.step('The other condition gives $g$.', (r"%s + g'(%s) = %s" % (w.T(nice(sp.diff(A, b))) if sp.diff(A, b) != 0 else '0', w.T(b), w.T(n)), ('ident', sp.diff(A, b) + rest, n)),
           (r"g'(%s) = %s,\quad g(%s) = %s" % (w.T(b), w.T(rest), w.T(b), w.T(g)), ('anti', rest, g, b)))
    F, C = A + g, w.constant()
    w.step('The solutions are the curves on which $F$ is constant.', ('%s = %s' % (w.T(F), w.T(C)), ('const', F)))
    return Result(F, [], C)


def factor(q, forms):
    """integrating factor that depends on one variable, or x^a y^b"""
    w, v, s = q.w, q.v, q.s
    for M, N in forms:
        if (M + N).count_ops() > 200:
            continue
        D = sp.diff(M, s) - sp.diff(N, v)
        for a, b, c, sign, other in ((v, s, N, 1, 'N'), (s, v, M, -1, 'M')):
            r = sp.simplify(sign * D / c)
            if r.has(b) or r == 0:
                continue
            mu = nice(exp_of(q.anti(r, a)))
            if mu.could_extract_minus_sign():
                mu = -mu
            top = r'\frac{M_{%s} - N_{%s}}{N}' % (w.T(s), w.T(v)) if sign == 1 else r'\frac{N_{%s} - M_{%s}}{M}' % (w.T(v), w.T(s))
            w.step('Write the equation with differentials: $M\\,d%s + N\\,d%s = 0$.' % (w.T(v), w.T(s)), (forms_of(w, M, v, N, s), ('along', M + N * q.dU, S.Zero)))
            w.step('It is not exact, but this quotient holds only $%s$:' % w.T(a), ('%s = %s' % (top, w.T(r)), ('ident', sign * D / c, r)))
            w.step('So there is an integrating factor in $%s$ alone.' % w.T(a), (r'\mu = e^{\int %s \,d%s} = %s' % (bracket(w, r), w.T(a), w.T(mu)), ('ident', sp.diff(mu, a), r * mu)))
            M2, N2 = nice(sp.expand(mu * M)), nice(sp.expand(mu * N))
            w.step('Multiply by it.', (forms_of(w, M2, v, N2, s), ('along', M2 + N2 * q.dU, S.Zero)))
            return potential(q, M2, N2)
        # x^a y^b: x M_y - .. is linear in a, b
        a, b = sp.symbols('a_ b_', real=True)
        e = sp.expand(sp.expand(v * s * D + b * v * M - a * s * N))
        if e.is_polynomial(v, s):
            sol = sp.solve(sp.Poly(e, v, s).coeffs(), [a, b], dict=True)
            if sol and len(sol[0]) == 2 and all(t.is_number for t in sol[0].values()):
                mu = v ** sol[0][a] * s ** sol[0][b]
                M2, N2 = sp.expand(mu * M), sp.expand(mu * N)
                w.step('Write the equation with differentials.', (forms_of(w, M, v, N, s), ('along', M + N * q.dU, S.Zero)))
                w.step(r'It is not exact. Try an integrating factor $%s^a %s^b$; the condition for exactness gives $a = %s$, $b = %s$.' % (w.T(v), w.T(s), w.T(sol[0][a]), w.T(sol[0][b])),
                       (r'\mu = %s' % w.T(mu), ('ident', sp.diff(M2, s), sp.diff(N2, v))))
                w.step('Multiply by it.', (forms_of(w, M2, v, N2, s), ('along', M2 + N2 * q.dU, S.Zero)))
                return potential(q, M2, N2)
    raise NoSteps('no simple integrating factor')


def riccati(q, hints=()):
    """a particular solution, then U = y1 + 1/z"""
    w, v, s = q.w, q.v, q.s
    f = sp.expand(q.f)
    if not f.is_polynomial(s) or sp.degree(f, s) != 2:
        raise NoSteps('not Riccati')
    a, b, c = f.coeff(s, 2), f.coeff(s, 1), f.coeff(s, 0)
    y1 = None
    tries = [z for z in hints if z.count_ops() < 12]
    for z in [S.Zero, S.One, -S.One, v, -v, 1 / v, -1 / v, 2 / v, -2 / v, 2 * v, -2 * v, v ** 2, sp.exp(v), sp.exp(-v), sp.tan(v), sp.cot(v), v + 1, 1 - v, v - 1, 2 * S.One, -2 * S.One] + tries:
        if sp.simplify(sp.diff(z, v) - f.subs(s, z)) == 0:
            y1 = z
            break
    if y1 is None or c == 0:
        raise NoSteps('no simple particular solution')
    w.step('This is a Riccati equation: quadratic in $%s$.' % w.T(s), ('%s = %s' % (w.T(q.dU), w.T(sp.collect(f, s))), ('along', q.dU, f)))
    w.step('One solution can be found by trying simple functions. Put it in to see that it fits.', ('%s_1 = %s' % (w.T(s), w.T(y1)), q.solves(y1)))
    zn = w.fresh('z', 'u', 'w')
    Z, z = sp.Function(zn, real=True)(v), sp.Symbol(zn, real=True)
    w.hidden[zn] = v.name
    w.defs.append((Z, (v, 1 / (s - y1))))
    p, r = nice(-(2 * a * y1 + b)), nice(-a)
    w.step('Every other solution is written as $%s = %s$. This turns the equation into a linear one for $%s$.' % (w.T(s), (w.T(y1) + ' + ' if y1 != 0 else '') + r'\frac{1}{%s}' % zn, zn),
           ("%s' = %s" % (zn, w.T(sp.collect(sp.expand(p * z + r), z))), ('along', sp.Derivative(Z, v), p * z + r)))
    q2 = One(w, Z, v, p * z + r)
    R = linear(q2, True) if p != 0 else direct(q2)
    e = nice(sp.together(R.explicit[0]))
    y = y1 + 1 / e
    alt = nice(sp.together(y))
    y = alt if alt.count_ops() < y.count_ops() else y
    w.step('Go back to $%s$.' % w.T(s), ('%s = %s' % (w.T(s), w.T(y)), q.solves(y)))
    return Result(R.const.subs(z, 1 / (s - y1)), [y], R.K, [y1])


def swapped(q):
    """x as function of y: linear or Bernoulli"""
    w, v, s = q.w, q.v, q.s
    if q.U != w.y:
        raise NoSteps('only for the first unknown')
    g = nice(sp.expand(sp.simplify(1 / q.f)))
    ge = sp.expand(g)
    V = sp.Function(v.name, real=True)(s)
    if sp.simplify(sp.diff(ge, v, 2)) != 0:
        t = One(w, V, s, ge, v)
        by = {a.as_independent(v, as_Add=False)[1] for a in sp.Add.make_args(ge)}
        if len(by) > 2 or v not in by:
            raise NoSteps('not linear in x')
    w.defs.append((V, (s, v)))
    save = dict(w.hidden)
    w.hidden = {v.name: s.name}
    w.step('Solved for $%s$ this looks bad, but the roles can be exchanged: take $%s$ as a function of $%s$. From here on a prime means the derivative over $%s$.' % (w.T(s), w.T(v), w.T(s), w.T(s)),
           (r'\frac{d%s}{d%s} = %s' % (w.T(v), w.T(s), w.T(ge)), ('along', sp.Derivative(V, s), ge)))
    w.prime = r'\frac{d%s}{d%s}' % (v.name, s.name)
    o = One(w, V, s, ge, v)
    R = linear(o, True) if sp.simplify(sp.diff(ge, v, 2)) == 0 else bernoulli(o)
    w.hidden = save
    return Result(R.const, [], R.K)


def clairaut(w):
    """y = x y' + g(y')"""
    x, y, p = w.x, sp.Symbol(w.name, real=True), sp.Symbol('p', real=True)
    if 'p' in w.used:
        raise NoSteps('p is taken')
    e = w.eq.xreplace({w.d(w.y): p}).xreplace({w.y: y})
    e = sp.expand(sp.numer(sp.together(e)))
    if not e.is_polynomial(y) or sp.degree(e, y) != 1:
        s = [t for t in sp.solve(e, y) if not t.has(y)] if e.count_ops() < 60 else []
        if len(s) not in (1, 2):
            raise NoSteps('not Clairaut')
    else:
        s = [sp.cancel(-e.coeff(y, 0) / e.coeff(y, 1))]
    gs = [sp.simplify(sp.expand(t) - x * p) for t in s]
    if any(g.has(x, sp.I) or not g.has(p) for g in gs):
        return lagrange(w, [nice(sp.expand(t)) for t in s], p)
    if len(gs) == 2:
        return clairaut_two(w, gs, p)
    g = gs[0]
    C = w.constant()
    P = w.d(w.y)
    w.step("This is a Clairaut equation: $%s$ equals $%s\\,%s'$ plus a function of $%s'$. Write $p = %s'$." % (w.name, x.name, w.name, w.name, w.name),
           ('%s = %s' % (w.T(y), plus(w, x * p, g)), ('along', w.y, x * P + g.subs(p, P))))
    dg = sp.diff(g, p)
    s = sp.expand(x + dg)
    w.step("Differentiate. Since $%s' = p$, the terms $p$ cancel and a product is left." % w.name, (r"0 = p'\left(%s\right)" % w.T(s), ('ident', sp.diff(x * p + g, p), s)))
    yc = C * x + g.subs(p, C)
    w.step("First factor: $p' = 0$, so $p = %s$ is constant. These are straight lines." % w.T(C), ('%s = %s' % (w.T(y), w.T(yc)), ('solves', w.eq, [(w.y, yc)])))
    lost = []
    try:
        for r in sp.solve(s, p)[:2]:
            ys = nice(sp.simplify(x * r + g.subs(p, r)))
            if w.holds(('solves', w.eq, [(w.y, ys)])):
                lost.append((r, ys))
    except (NotImplementedError, NoSteps):
        pass
    if lost:
        w.step('Second factor: $%s = 0$. This gives the envelope of the lines, a solution without a constant.' % w.T(s),
               *[('p = %s,\\quad %s = %s' % (w.T(r), w.T(y), w.T(t)), ('solves', w.eq, [(w.y, t)])) for r, t in lost])
    else:
        r = x * p + g
        w.step('Second factor: $%s = 0$. With $p$ as a parameter it describes the envelope of the lines.' % w.T(s),
               (r'%s = %s,\quad %s = %s' % (w.T(x), w.T(-dg), w.T(y), w.T(nice(g - p * dg))), ('ident', sp.diff(nice(g - p * dg), p), p * sp.diff(-dg, p))))
    return Result(None, [yc], C, [t for _, t in lost])


def plus(w, a, b):
    """a + b in this order"""
    m = b.could_extract_minus_sign() and not b.is_Add
    return w.T(a) + (' - ' if m else ' + ') + bracket(w, -b if m else b)


def clairaut_two(w, gs, p):
    """y = x p + g(p) for two functions g"""
    x, y, C = w.x, sp.Symbol(w.name, real=True), w.constant()
    if not w.zero_on(sp.expand(sp.Mul(*[y - x * p - g for g in gs])).subs(y, w.Y[0]).subs(p, w.Y[1]), w.points()):
        raise NoSteps('not Clairaut')
    w.step("Solved for $%s$, this is a pair of Clairaut equations. Write $p = %s'$; one of the two holds:" % (w.name, w.name), *[('%s = %s' % (w.T(y), plus(w, x * p, g)), ('along', sp.expand(sp.Mul(*[w.y - x * w.d(w.y) - h.subs(p, w.d(w.y)) for h in gs])), S.Zero)) for g in gs])
    ys = [C * x + g.subs(p, C) for g in gs]
    w.step("Differentiate: $p'$ times a factor is 0. With $p' = 0$, $p = %s$ is constant. These are straight lines." % w.T(C), *[('%s = %s' % (w.T(y), w.T(t)), ('solves', w.eq, [(w.y, t)])) for t in ys])
    lost, lines = [], []
    for g in gs:
        try:
            for r in sp.solve(x + sp.diff(g, p), p)[:2]:
                t = nice(sp.simplify(x * r + g.subs(p, r)))
                if t not in lost and not t.has(sp.I) and w.holds(('solves', w.eq, [(w.y, t)])):
                    lost.append(t)
                    lines.append(('%s = %s' % (w.T(y), w.T(t)), ('solves', w.eq, [(w.y, t)])))
        except (NotImplementedError, NoSteps, ValueError, TypeError):
            pass
    if lines:
        w.step('The other factor gives the envelope of the lines, a solution without a constant.', *lines)
    return Result(None, ys, C, lost)


def lagrange(w, s, p):
    """y = x a(p) + b(p), Lagrange's (d'Alembert's) equation: a linear equation for x as a function of p. Source: Ince, section 2.43"""
    from .base import Work
    x, y = w.x, sp.Symbol(w.name, real=True)
    if len(s) != 1:
        raise NoSteps('not Lagrange')
    r = sp.expand(s[0])
    a = sp.simplify(sp.diff(r, x))
    b = sp.simplify(r - a * x)
    if a.has(x) or b.has(x) or not a.has(p) or sp.simplify(a - p) == 0:
        raise NoSteps('not Lagrange')
    P = w.d(w.y)
    w.step("Solved for $%s$, the equation is linear in $%s$: a Lagrange equation. Write $p = %s'$." % (w.name, x.name, w.name), ('%s = %s' % (w.T(y), w.T(x * nice(a) + nice(b))), ('along', w.y, x * a.subs(p, P) + b.subs(p, P))))
    da, db = sp.diff(a, p), sp.diff(b, p)
    f = nice(sp.factor(sp.together(da / (p - a)))) * x + nice(sp.factor(sp.together(db / (p - a))))
    w.step("Differentiate; the left side becomes $p$. Take $%s$ as a function of $p$: this is a linear equation." % x.name,
           (r'p = %s + \left(%s\right) \frac{dp}{d%s}' % (w.T(nice(a)), w.T(nice(da) * x + nice(db)), x.name), ('ident', sp.diff(x * a + b, p), da * x + db)),
           (r'\frac{d%s}{dp} = %s' % (x.name, w.T(f)), ('ident', f * (p - a), da * x + db)))
    fn = sp.Function(x.name, real=True)(p)
    v = Work({'type': 'ode', 'equation': 'diff(%s(p),p) = %s(p)' % (x.name, x.name), 'function': x.name, 'variable': 'p', 'assume': w.assume}, w.clock)
    v.eq = sp.Derivative(fn, p) - f.subs(x, fn)
    v.used |= w.used
    o = One(v, v.y, v.x, f, x)
    try:
        R = linear(o)
    except NoSteps:
        v.steps, v.defs = [], []
        R = separable(o)
    if not R.explicit:
        raise NoSteps('x(p) not found')
    w.steps += v.steps
    X = R.explicit[0]
    Y = nice(sp.expand(X * a + b))
    w.step('With $p$ as a parameter the solutions are the curves', (r'%s = %s,\quad %s = %s' % (w.T(x), w.T(X), w.T(y), w.T(Y)), ('ident', sp.diff(Y, p), p * sp.diff(X, p)), ('curve', w.eq, X, Y, p)))
    q = Result(None, [], R.K)
    q.parametric = (X, Y, p)
    return q


def slopes(w):
    """the equation solved for y': [f]"""
    y, p = sp.Symbol(w.name, real=True), sp.Dummy('p', real=True)
    e = w.eq.xreplace({w.d(w.y): p}).xreplace({w.y: y})
    n = sp.numer(sp.together(e))
    if n.is_polynomial(p) and sp.degree(n, p) == 1:
        n = sp.expand(n)
        f = sp.cancel(-n.coeff(p, 0) / n.coeff(p, 1)) if n.is_rational_function(w.x, y) else nice(-n.coeff(p, 0) / n.coeff(p, 1))
        return [f], e, p
    if n.is_polynomial(p) and sp.degree(n, p) == 2:
        r = sp.solve(n, p)
        return [nice(sp.simplify(t)) for t in r], e, p
    r = sp.solve(e, p)
    if len(r) == 1:
        return [sp.simplify(r[0])], e, p
    raise NoSteps('cannot solve for the slope')


WAYS = (('separable', separable), ('linear, integrating factor', linear), ('exact', None), ('homogeneous', homogeneous), ('Bernoulli', bernoulli), ('substitution of a straight line', line_inside),
        ('homogeneous after a shift', shifted), ('integrating factor', None), ('Riccati with a known solution', riccati), ('x as the unknown', swapped))


def explain(w, hints=()):
    """(name of the way, Result) with w.steps filled, or NoSteps"""
    notes = []
    try:
        fs, e, p = slopes(w)
    except NoSteps:
        fs = []
    mark = (len(w.steps), len(w.defs), dict(w.hidden), set(w.used))

    def reset():
        del w.steps[mark[0]:]
        del w.defs[mark[1]:]
        w.hidden, w.used = dict(mark[2]), set(mark[3])
    if len(fs) != 1 or not w.eq.is_polynomial(w.d(w.y)) or sp.degree(w.eq, w.d(w.y)) != 1:
        try:
            r = clairaut(w)
            return 'Lagrange' if getattr(r, 'parametric', None) else 'Clairaut', r
        except NoSteps as z:
            notes.append('Clairaut: %s' % z)
            reset()
    if len(fs) != 1:
        raise NoSteps('; '.join(notes) or 'several slopes')
    f, y = fs[0], sp.Symbol(w.name, real=True)
    q = One(w, w.y, w.x, f)
    forms = []
    if e.is_polynomial(p) and sp.degree(e, p) == 1:
        N, M = sp.expand(e).coeff(p, 1) if not e.is_Add else sp.collect(sp.expand(e), p, evaluate=False).get(p, 0), e.subs(p, 0)
        forms.append((nice(M), nice(N)))
        n = sp.expand(sp.numer(sp.together(e)))
        forms.append((nice(n.coeff(p, 0)), nice(n.coeff(p, 1))))
        forms = [a for i, a in enumerate(forms) if a not in forms[:i]]
    for name, way in WAYS:
        if w.clock and w.clock.left() < .3:
            raise NoSteps('time')
        try:
            if name == 'exact':
                r = exact(q, forms)
            elif name == 'integrating factor':
                r = factor(q, forms)
            elif name.startswith('Riccati'):
                r = riccati(q, hints)
            else:
                r = way(q)
            return name, r
        except NoSteps as z:
            notes.append('%s: %s' % (name, z))
        except (TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError, IndexError, KeyError, RecursionError) as z:
            notes.append('%s: %s %s' % (name, type(z).__name__, str(z)[:80]))
        reset()
    raise NoSteps('; '.join(notes))
