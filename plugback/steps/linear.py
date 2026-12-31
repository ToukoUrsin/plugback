"""Linear equations of order 2 and more: constant coefficients, undetermined coefficients, Euler, variation of parameters, reduction of order; and the two
nonlinear cases that lead back to first order (y missing, x missing). Source: Boyce and DiPrima, chapters 3 and 4; Coddington and Levinson, chapter 3."""
import sympy as sp
from sympy import S
from sympy.simplify.fu import TR7, TR8

from . import first
from .base import NoSteps, Work, antiderivative
from .first import nice


class Lin:
    """sum a[i] y^(i) = g"""
    def __init__(self, w):
        self.w, x, n = w, w.x, w.n
        E = sp.expand(w.low_plain(w.eq))
        Y = w.Y
        if not E.is_polynomial(*Y[:n + 1]):
            raise NoSteps('not linear')
        P = sp.Poly(E, *Y[:n + 1])
        if P.total_degree() != 1:
            raise NoSteps('not linear')
        self.a = [P.coeff_monomial(Y[i]) for i in range(n + 1)]
        self.g = -P.coeff_monomial(1)
        if self.a[n].could_extract_minus_sign():
            self.a, self.g = [-c for c in self.a], -self.g
        self.a = [sp.factor(c) for c in self.a]
        self.g = first.nice(self.g) if self.g != 0 else S.Zero

    def L(self, e):
        return sum(c * sp.diff(e, self.w.x, i) for i, c in enumerate(self.a))

    def left(self):
        return sum(c * (self.w.d(self.w.y, i) if i else self.w.y) for i, c in enumerate(self.a) if c != 0)

    def shown(self, rhs):
        """highest derivative first"""
        w, o = self.w, ''
        for i in range(w.n, -1, -1):
            c = self.a[i]
            if c == 0:
                continue
            y = w.T(w.d(w.y, i) if i else w.y)
            m = c.could_extract_minus_sign() and not c.is_Add
            c = -c if m else c
            t = y if c == 1 else (r'\left(%s\right)' % w.T(c) if c.is_Add else w.T(c)) + r'\,' + y
            o += (' - ' if m else ' + ') + t if o else ('-' if m else '') + t
        return '%s = %s' % (o, w.T(rhs))

    def solves(self, e, rhs):
        return ('solves', self.left() - rhs, [(self.w.y, e)])


def constants(w, n):
    return [sp.Symbol('C%d' % (i + 1), real=True) for i in range(n)]


def combine(C, basis):
    return sum(c * b for c, b in zip(C, basis))


def roots_of(P, r):
    """[(root, multiplicity)], all of them in simple form"""
    d = sp.roots(sp.Poly(P, r))
    if sum(d.values()) != sp.degree(P, r) or any(t.count_ops() > 22 or t.has(sp.Piecewise, sp.cos, sp.acos) or any(q.exp.is_Rational and q.exp.q > 2 for q in t.atoms(sp.Pow)) for t in d):
        raise NoSteps('roots not in simple form')
    return d


def real_factors(P, r, d):
    """P as product of (r - a)^m and ((r - a)^2 + b^2)^m; list of (a, b, m)"""
    out, seen = [], set()
    for t, m in d.items():
        if t in seen:
            continue
        a, b = (sp.simplify(q) for q in t.as_real_imag()) if t.has(sp.I) else (t, S.Zero)
        if b == 0:
            out.append((t, S.Zero, m))
            seen.add(t)
            continue
        c = [u for u in d if u != t and u not in seen and sp.simplify(u - (a - sp.I * b)) == 0]
        if not c or d[c[0]] != m:
            raise NoSteps('complex roots without a partner')
        seen |= {t, c[0]}
        out.append((a, -b if b.could_extract_minus_sign() else b, m))
    out.sort(key=lambda q: (q[1] != 0, not q[0].is_number, float(q[0]) if q[0].is_number else 0))
    f = sp.Poly(P, r).LC()
    shown = [((r - a) ** 2 + b ** 2 if b != 0 else r - a) ** m for a, b, m in out]
    return out, f, shown


def characteristic(l):
    w = l.w
    r = sp.Symbol(w.fresh('r', 'm', 'lambda'), real=True)
    P = sum(c * r ** i for i, c in enumerate(l.a))
    if l.g != 0:
        w.step('The equation is linear with constant coefficients. First the homogeneous equation:', (l.shown(S.Zero), ('ident', l.L(sp.exp(r * w.x)) * sp.exp(-r * w.x), P)))
        say = 'Try $%s = e^{%s}$. Every derivative gives a factor $%s$, so $%s$ must be a root of the characteristic equation.' % (w.name, w.T(r * w.x), w.T(r), w.T(r))
    else:
        say = 'The equation is linear and homogeneous with constant coefficients. Try $%s = e^{%s}$: every derivative gives a factor $%s$, so $%s$ must be a root of the characteristic equation.' % (w.name, w.T(r * w.x), w.T(r), w.T(r))
    w.step(say, ('%s = 0' % w.T(P), ('ident', l.L(sp.exp(r * w.x)) * sp.exp(-r * w.x), P)))
    d = roots_of(P, r)
    f, lead, shown = real_factors(P, r, d)
    prod = '' if lead == 1 else (r'\left(%s\right)' % w.T(lead) if lead.is_Add else w.T(lead)) + r'\,'
    text = prod + r'\,'.join(pw(w, q) for q in shown)
    rts = []
    for a, b, m in f:
        t = w.T(a) if b == 0 else (w.T(a) + ' ' if a != 0 else '') + r'\pm ' + ('' if b == 1 else w.T(b) + r'\,') + 'i'
        rts.append(t + (r'\ (\text{%d times})' % m if m > 1 else ''))
    lines = [('%s = 0' % text, ('ident', P, lead * sp.Mul(*shown)))] if len(shown) > 1 or shown and shown[0].is_Pow or lead != 1 else []
    w.step('Its roots:', *lines, (r'%s = %s' % (w.T(r), r',\quad '.join(rts)), ('ident', P, lead * sp.Mul(*shown))))
    x, basis = w.x, []
    for a, b, m in f:
        for k in range(m):
            if b == 0:
                basis.append(x ** k * sp.exp(a * x))
            else:
                basis += [x ** k * sp.exp(a * x) * sp.cos(b * x), x ** k * sp.exp(a * x) * sp.sin(b * x)]
    why = []
    if any(b == 0 for a, b, m in f):
        why.append('A real root $a$ gives $e^{a%s}$.' % x.name)
    if any(b != 0 for a, b, m in f):
        why.append(r'A pair $a \pm b\,i$ gives $e^{a%s}\cos b%s$ and $e^{a%s}\sin b%s$.' % ((x.name,) * 4))
    if any(m > 1 for a, b, m in f):
        why.append('A root that occurs several times gives further solutions with the factors $%s, %s^2, \\ldots$' % (x.name, x.name))
    yh = combine(constants(w, w.n), basis)
    w.step(' '.join(why), ('%s = %s' % (w.name + ('_h' if l.g != 0 else ''), w.T(yh)), l.solves(yh, S.Zero), ('indep', basis)))
    return basis, f


def pw(w, q):
    b, e = q.as_base_exp() if q.is_Pow and q.exp.is_Integer and q.base.is_Add else (q, 1)
    t = r'\left(%s\right)' % w.T(b) if b.is_Add else w.T(b)
    return t if e == 1 else '%s^{%s}' % (t, e)


# ---------------------------------------------------------------- undetermined coefficients
def term(t, x):
    """c x^k e^(a x) cos or sin (b x) -> (c, k, a, b, 'cos' | 'sin' | None)"""
    c, k, a, b, kind = S.One, 0, S.Zero, S.Zero, None
    for f in sp.Mul.make_args(t):
        if not f.has(x):
            c *= f
        elif f == x or f.is_Pow and f.base == x and f.exp.is_Integer and f.exp > 0:
            k += 1 if f == x else int(f.exp)
        elif f.func is sp.exp or f.is_Pow and not f.base.has(x):
            e = sp.expand(f.args[0] if f.func is sp.exp else f.exp * sp.log(f.base))
            if not e.is_polynomial(x) or sp.degree(e, x) != 1:
                raise NoSteps('right side')
            a, c = a + e.coeff(x, 1), c * sp.exp(e.coeff(x, 0))
        elif f.func in (sp.sin, sp.cos) and kind is None:
            e = sp.expand(f.args[0])
            if not e.is_polynomial(x) or sp.degree(e, x) != 1 or e.coeff(x, 0) != 0:
                raise NoSteps('right side')
            b, kind = e.coeff(x, 1), f.func.__name__
            if b.could_extract_minus_sign():
                b, c = -b, -c if kind == 'sin' else c
        else:
            raise NoSteps('right side')
    return c, k, a, b, kind


def undetermined(l, roots):
    w, x = l.w, l.w.x
    g = l.g.rewrite(sp.exp) if l.g.has(sp.sinh, sp.cosh, sp.tanh) else l.g
    G = {}
    ex = sp.expand(sp.expand_trig(g) if any(sp.expand(t.args[0]).as_independent(x)[0] != 0 and sp.expand(t.args[0]).is_Add for t in g.atoms(sp.sin, sp.cos)) else g)
    if any(len([f for f in sp.Mul.make_args(t) if f.has(sp.sin, sp.cos)]) > 1 or any(p.is_Pow and p.base.func in (sp.sin, sp.cos) for p in t.atoms(sp.Pow)) for t in sp.Add.make_args(ex)):
        ex = sp.expand(TR8(TR7(ex)))
    ex = sp.expand(sp.powsimp(ex))
    for t in sp.Add.make_args(ex):
        c, k, a, b, kind = term(t, x)
        G.setdefault((a, b), []).append((t, k))
    if len(G) > 4:
        raise NoSteps('too many kinds of terms')
    if sp.expand(ex - l.g) != 0 and ex != l.g:
        w.step('Write the right side as a sum.', ('%s = %s' % (w.T(l.g), w.T(ex)), ('ident', l.g, ex)))
    total, parts = S.Zero, []
    for (a, b), ts in sorted(G.items(), key=str):
        rhs, k = sum(t for t, _ in ts), max(q for _, q in ts)
        m = sum(q for ra, rb, q in roots if sp.simplify(ra - a) == 0 and sp.simplify(rb - b) == 0)
        count = (k + 1) * (2 if b != 0 else 1)
        if count > 8:
            raise NoSteps('too many unknowns')
        letters = [q for q in ('A', 'B', 'D', 'F', 'G', 'H', 'M', 'N', 'P', 'Q') if q not in w.used][:count]
        U = [sp.Symbol(q, real=True) for q in letters]
        if len(U) < count:
            raise NoSteps('no letters')
        p1 = sum(U[i] * x ** (k - i) for i in range(k + 1))
        ans = sp.exp(a * x) * p1 if b == 0 else sp.exp(a * x) * (p1 * sp.cos(b * x) + sum(U[k + 1 + i] * x ** (k - i) for i in range(k + 1)) * sp.sin(b * x))
        body = ans
        ans = x ** m * ans
        z = w.T(a) if b == 0 else (w.T(a) + ' ' if a != 0 else '') + r'\pm ' + ('' if b == 1 else w.T(b) + r'\,') + 'i'
        why = '' if not m else ' Here $%s$ is a root of the characteristic equation%s, so the trial is multiplied by $%s$.' % (z, '' if m == 1 else ' (%d times)' % m, w.T(x ** m))
        say = ('Now one solution of the full equation. The right side suggests the trial' if len(G) == 1 else 'For the part $%s$ of the right side take the trial' % w.T(rhs)) + ' below, with unknown numbers.' + why
        res = sp.expand(sp.expand(l.L(ans) - rhs) * sp.exp(-a * x))
        res = sp.expand(sp.powsimp(res))
        eqs = []
        if b != 0:
            cs, sn = sp.Dummy('c'), sp.Dummy('s')
            q = res.subs({sp.cos(b * x): cs, sp.sin(b * x): sn})
            for z in (cs, sn):
                eqs += sp.Poly(q.coeff(z, 1), x).all_coeffs()
            if q.subs({cs: 0, sn: 0}) != 0:
                raise NoSteps('comparison')
        else:
            eqs = sp.Poly(res, x).all_coeffs()
        eqs = [e for e in (sp.expand(e) for e in eqs) if e != 0]
        sol = sp.solve(eqs, U, dict=True)
        if len(sol) != 1 or len(sol[0]) != count:
            raise NoSteps('comparison')
        sol = {u: sp.factor(v) for u, v in sol[0].items()}
        yp = nice(ans.subs(sol))
        w.step(say, ('%s_p = %s' % (w.name, w.T(ans)), ('ident', ans, x ** m * body)))
        shown = []
        for e in eqs:
            c0 = e.subs({u: 0 for u in U})
            shown.append(('%s = %s' % (w.T(e - c0), w.T(-c0)), ('ident', (e - c0).subs(sol), -c0)))
        w.step('Put it in and compare the coefficients on both sides.', *shown)
        w.step('Solve this.', (r',\quad '.join('%s = %s' % (w.T(u), w.T(sol[u])) for u in U), *[('ident', e.subs(sol), S.Zero) for e in eqs]),
               ('%s_p = %s' % (w.name, w.T(yp)), l.solves(yp, rhs)))
        w.used -= set()
        total += yp
        parts.append(yp)
    return nice(total) if len(parts) == 1 else total


# ---------------------------------------------------------------- variation of parameters
def variation(l, basis):
    w, x, n = l.w, l.w.x, l.w.n
    if n > 4:
        raise NoSteps('order')
    g = nice(l.g / l.a[n])
    M = sp.Matrix([[sp.diff(b, x, i) for b in basis] for i in range(n)])
    Wr = nice(sp.simplify(M.det()))
    if Wr == 0:
        raise NoSteps('Wronskian')
    names = ', '.join('%s_%d = %s' % (w.name, i + 1, w.T(b)) for i, b in enumerate(basis))
    w.step('One solution of the full equation by variation of parameters: replace the constants by functions, $%s_p = %s$, with $%s$. Divided by the first coefficient, the right side is $g = %s$.'
           % (w.name, ' + '.join('u_%d %s_%d' % (i + 1, w.name, i + 1) for i in range(n)), names, w.T(g)),
           ('W = %s = %s' % (r'\begin{vmatrix} %s \end{vmatrix}' % r' \\ '.join(' & '.join(w.T(M[i, j]) for j in range(n)) for i in range(n)), w.T(Wr)), ('ident', M.det(), Wr)))
    lines, yp = [], S.Zero
    us = []
    for j in range(n):
        A = M.copy()
        for i in range(n):
            A[i, j] = g if i == n - 1 else 0
        d = nice(sp.simplify(A.det() / Wr))
        u = antiderivative(d, x, w.clock, w.assume)
        us.append(u)
        sym = '-%s_2 g / W' % w.name if n == 2 and j == 0 else '%s_1 g / W' % w.name if n == 2 else 'W_%d / W' % (j + 1)
        lines.append((r"u_%d' = %s = %s,\quad u_%d = %s" % (j + 1, sym, w.T(d), j + 1, w.T(u)), ('ident', A.det(), d * Wr), ('anti', d, u, x)))
        yp += u * basis[j]
    w.step("The conditions for $u_1', u_2'%s$ are linear equations with the determinant $W$ (the Wronskian)." % (''.join(", u_%d'" % (i + 1) for i in range(2, n))), *lines)
    o = [yp, sp.expand(yp)]
    try:
        o.append(sp.simplify(yp))
    except Exception:
        pass
    y2 = min(o, key=lambda t: t.count_ops())
    # parts that solve the homogeneous equation can go
    e = sp.expand(y2)
    keep = [t for t in sp.Add.make_args(e) if not any(sp.simplify(t / b).is_number for b in basis)]
    e2 = nice(sp.Add(*keep))
    y3 = e2 if len(keep) < len(sp.Add.make_args(e)) else y2
    w.step('Put together%s.' % (', without the terms that solve the homogeneous equation' if y3 is e2 else ''), ('%s_p = %s' % (w.name, w.T(y3)), l.solves(y3, l.g)))
    return y3


# ---------------------------------------------------------------- Euler, reduction of order
def euler(l):
    w, x, n = l.w, l.w.x, l.w.n
    q = sp.factor(l.a[n])
    h = S.Zero
    c = [sp.cancel(l.a[i] / q * x ** (n - i)) for i in range(n + 1)]
    if any(t.has(x) for t in c):
        r = [t for t in sp.roots(sp.Poly(q, x))] if q.is_polynomial(x) else []
        r = [t for t in r if t.is_real]
        if len(r) != 1:
            raise NoSteps('not Euler')
        h = r[0]
        c = [sp.cancel(l.a[i] / q * (x - h) ** (n - i)) for i in range(n + 1)]
        if any(t.has(x) for t in c):
            raise NoSteps('not Euler')
    X = x - h
    lead = sp.ilcm(1, *[sp.denom(t) for t in c if t.is_Rational]) if all(t.is_Rational for t in c) else 1
    c = [lead * t for t in c]
    m = sp.Symbol(w.fresh('m', 'r', 'k'), real=True)
    P = sp.expand(sum(c[i] * sp.ff(m, i) for i in range(n + 1)))
    P = sp.expand(P)
    lhs = l.L(X ** m) / q * X ** n * lead / X ** m
    w.step('This is an Euler equation: every derivative carries its own power of $%s$. Try $%s = %s$%s; $%s$ must solve' % (w.T(X), w.name, w.T(X ** m), ' for $%s > 0$' % w.T(X), w.T(m)),
           ('%s = 0' % w.T(P), ('ident', sp.expand(sum(c[i] * sp.ff(m, i) for i in range(n + 1))), P), ('ident', sp.powsimp(sp.expand(lhs)), P)))
    d = roots_of(P, m)
    f, ld, shown = real_factors(P, m, d)
    rts = []
    for a, b, k in f:
        rts.append((w.T(a) if b == 0 else (w.T(a) + ' ' if a != 0 else '') + r'\pm ' + ('' if b == 1 else w.T(b) + r'\,') + 'i') + (r'\ (\text{%d times})' % k if k > 1 else ''))
    w.step('Its roots:', (r'%s = %s' % (w.T(m), r',\quad '.join(rts)), ('ident', P, ld * sp.Mul(*shown))))
    basis, lg = [], sp.log(X)
    for a, b, k in f:
        for j in range(k):
            basis += [X ** a * lg ** j] if b == 0 else [X ** a * lg ** j * sp.cos(b * lg), X ** a * lg ** j * sp.sin(b * lg)]
    why = []
    if any(b == 0 for a, b, k in f):
        why.append('A real root $a$ gives the power $%s^a$.' % ('(%s)' % w.T(X) if h != 0 else w.T(X)))
    if any(b != 0 for a, b, k in f):
        why.append(r'A pair $a \pm b\,i$ gives the power times $\cos(b \ln %s)$ and $\sin(b \ln %s)$.' % ((w.T(X),) * 2 if h == 0 else (r'(%s)' % w.T(X),) * 2))
    if any(k > 1 for a, b, k in f):
        why.append(r'A double root gives a second solution with the factor $\ln %s$.' % (w.T(X) if h == 0 else r'(%s)' % w.T(X)))
    yh = combine(constants(w, n), basis)
    w.step(' '.join(why), ('%s = %s' % (w.name + ('_h' if l.g != 0 else ''), w.T(yh)), l.solves(yh, S.Zero), ('indep', basis)))
    return basis


def simple_solutions(l, hints):
    x = l.w.x
    o = [x, x ** 2, S.One, sp.exp(x), sp.exp(-x), 1 / x, x + 1, x - 1, sp.exp(2 * x), sp.exp(-2 * x), sp.sqrt(x), x ** 3, x * sp.exp(x), x * sp.exp(-x), x ** -2, sp.sin(x), sp.cos(x), sp.exp(x) / x, sp.exp(-x) / x, sp.sin(x) / x]
    return o + sorted([t for t in hints if t != 0 and t.has(x) and t.count_ops() < 25], key=lambda t: t.count_ops())


def reduction(l, hints):
    """second order, one solution known"""
    w, x = l.w, l.w.x
    if w.n != 2:
        raise NoSteps('order')
    y1 = None
    for t in simple_solutions(l, hints):
        if w.holds(('ident', l.L(t), S.Zero)):
            y1 = t
            break
    if y1 is None:
        raise NoSteps('no simple solution')
    p = nice(sp.cancel(l.a[1] / l.a[2])) if (l.a[1] / l.a[2]).is_rational_function(x) else nice(l.a[1] / l.a[2])
    w.step('The equation is linear, but its coefficients are not constant. One solution%s can be found by trying simple functions. Put it in to see that it fits.' % (' of the homogeneous equation' if l.g != 0 else ''),
           ('%s_1 = %s' % (w.name, w.T(y1)), l.solves(y1, S.Zero)))
    vn = w.fresh('v', 'u', 'w')
    q = nice(sp.simplify(2 * sp.diff(y1, x) / y1 + p))
    w.step("Reduction of order: put $%s = %s\\,%s$. The terms with $%s$ itself cancel, and $%s'$ solves an equation of first order." % (w.name, vn, w.T(y1), vn, vn),
           ("%s'' + %s\\,%s' = 0" % (vn, first.bracket(w, q), vn) if q != 0 else "%s'' = 0" % vn, ('ident', q * y1, 2 * sp.diff(y1, x) + p * y1)))
    Q = antiderivative(q, x, w.clock, w.assume) if q != 0 else S.Zero
    d = nice(first.exp_of(-Q))
    if d.could_extract_minus_sign():
        d = -d
    w.step('It is separable; one solution is enough.', (r"%s' = e^{-\int %s \,d%s} = %s" % (vn, first.bracket(w, q), x.name, w.T(d)), ('ident', sp.diff(d, x), -q * d)))
    V = antiderivative(d, x, w.clock, w.assume)
    y2 = nice(sp.expand(V * y1))
    k = y2.as_independent(x, as_Add=False)[0]
    k = k if k.is_Rational and k != 0 else 1
    y2 = nice(y2 / k)
    # parts that repeat y1 can go
    e = sp.expand(y2)
    keep = [t for t in sp.Add.make_args(e) if not sp.simplify(t / y1).is_number]
    if keep and len(keep) < len(sp.Add.make_args(e)):
        y2 = nice(sp.Add(*keep))
    w.step('Integrate once more and multiply by $%s_1$%s.' % (w.name, '; constant factors and multiples of $%s_1$ do not matter' % w.name),
           ('%s = %s' % (vn, w.T(V)), ('anti', d, V, x)), ('%s_2 = %s' % (w.name, w.T(y2)), l.solves(y2, S.Zero)))
    basis = [y1, y2]
    yh = combine(constants(w, 2), basis)
    w.step('Both together:', ('%s = %s' % (w.name + ('_h' if l.g != 0 else ''), w.T(yh)), l.solves(yh, S.Zero), ('indep', basis)))
    return basis


def known_basis(l, hints):
    """order three and more with coefficients that are not constant: all solutions are simple functions"""
    w, x, n = l.w, l.w.x, l.w.n
    if n < 3:
        raise NoSteps('order')
    basis = []
    for t in simple_solutions(l, hints):
        if t.count_ops() > 14 or not w.holds(('ident', l.L(t), S.Zero)):
            continue
        M = sp.Matrix([[sp.diff(b, x, i) for b in basis + [t]] for i in range(len(basis) + 1)])
        if sp.simplify(M.det()) != 0:
            basis.append(t)
        if len(basis) == n:
            break
    if len(basis) < n:
        raise NoSteps('no simple solutions')
    w.step('The equation is linear, but its coefficients are not constant. %d solutions%s can be found by trying simple functions. Put them in to see that they fit.' % (n, ' of the homogeneous equation' if l.g != 0 else ''),
           *[('%s_%d = %s' % (w.name, i + 1, w.T(b)), l.solves(b, S.Zero)) for i, b in enumerate(basis)])
    M = sp.Matrix([[sp.diff(b, x, i) for b in basis] for i in range(n)])
    d = nice(sp.simplify(M.det()))
    w.step('They are independent, because their Wronskian is not 0:', ('W = %s = %s' % (r'\begin{vmatrix} %s \end{vmatrix}' % r' \\ '.join(' & '.join(w.T(M[i, j]) for j in range(n)) for i in range(n)), w.T(d)), ('ident', M.det(), d)))
    yh = combine(constants(w, n), basis)
    w.step('So all solutions%s are' % (' of the homogeneous equation' if l.g != 0 else ''), ('%s = %s' % (w.name + ('_h' if l.g != 0 else ''), w.T(yh)), l.solves(yh, S.Zero), ('indep', basis)))
    return basis


def integrate_often(l):
    w, x, n = l.w, l.w.x, l.w.n
    if any(c != 0 for c in l.a[:n]):
        raise NoSteps('not only the highest derivative')
    f, C = nice(l.g / l.a[n]), constants(w, n)
    if f == 0:
        raise NoSteps('zero')
    say = 'Only the highest derivative occurs. Integrate %s.' % ('twice' if n == 2 else 'step by step, %d times' % n)
    lines, F, K = [], f, []
    for i in range(n):
        F2 = nice(sp.expand(antiderivative(F, x, w.clock, w.assume)))
        c = C[n - 1 - i]
        K = [antiderivative(k, x, w.clock) for k in K] + [c]
        whole = F2 + sum(K)
        d = w.T(w.d(w.y, n - 1 - i) if n - 1 - i else w.y)
        lines.append(('%s = %s' % (d, w.T(whole)), ('anti', F, F2, x)))
        F = F2
    # the constants take new names so that x^k/k! has a free factor
    y = F + sum(c * x ** i for i, c in enumerate(C))
    lines.append(('%s = %s' % (w.name, w.T(y)), l.solves(y, l.g)))
    w.step(say + (' Fixed factors go into the constants.' if n > 2 else ''), *(lines if lines[-1][0] != lines[-2][0] else lines[:-2] + [lines[-2] + lines[-1][1:]]))
    return y


# ---------------------------------------------------------------- lead back to first order
def lower(w):
    """y is missing: p = y'. x is missing: p as a function of y"""
    if w.n != 2:
        raise NoSteps('order')
    x, y, Y = w.x, sp.Symbol(w.name, real=True), w.Y
    E = w.low_plain(w.eq)
    t = sp.Dummy('t', real=True)
    r = sp.solve(E, Y[2])
    if len(r) != 1:
        raise NoSteps('several second derivatives')
    f = r[0]
    pn = w.fresh('p', 'q', 'v')
    p = sp.Symbol(pn, real=True)
    C = constants(w, 2)
    if not f.has(Y[0]):
        P = sp.Function(pn, real=True)(x)
        w.hidden[pn] = x.name
        w.defs.append((P, (x, w.d(w.y))))
        g = sp.factor(f.subs(Y[1], p))
        w.step("$%s$ itself does not occur. Take $%s = %s'$ as the unknown; the equation is then of first order." % (w.name, pn, w.name), ("%s' = %s" % (pn, w.T(g)), ('along', sp.Derivative(P, x), g)))
        R = ways(first.One(w, P, x, g))
        if not R.explicit:
            raise NoSteps('p not explicit')
        out = []
        lines = []
        for e in R.explicit:
            e = e.subs(R.K, C[0])
            F = antiderivative(e, x, w.clock, w.assume)
            y_ = nice(F) + C[1]
            lines.append(('%s = %s' % (w.name, w.T(y_)), ('anti', e, F, x), ('solves', w.eq, [(w.y, y_)])))
            out.append(y_)
        w.step("Integrate $%s' = %s$ once more." % (w.name, pn), *lines)
        return out
    if not f.has(x):
        P = sp.Function(pn, real=True)(y)
        w.defs.append((P, (y, w.d(w.y))))
        w.hidden[pn] = y.name
        g = sp.factor(f.subs({Y[1]: p, Y[0]: y}) / p)
        w.step("$%s$ itself does not occur. Take $%s = %s'$ as a function of $%s$; then $%s'' = %s\\,\\frac{d%s}{d%s}$." % (x.name, pn, w.name, w.name, w.name, pn, pn, w.name),
               (r'\frac{d%s}{d%s} = %s' % (pn, w.name, w.T(g)), ('along', sp.Derivative(P, y), g)))
        hid = dict(w.hidden)
        R = ways(first.One(w, P, y, g))
        w.hidden = hid
        if not R.explicit:
            raise NoSteps('p not explicit')
        out = []
        for e in R.explicit[:2]:
            e = e.subs(R.K, C[0])
            prob = {'type': 'ode', 'equation': 'diff(%s(%s),%s) = 0' % (w.name, x.name, x.name), 'function': w.name, 'variable': x.name}
            w2 = Work(prob, w.clock)
            w2.eq = sp.Derivative(w2.y, x) - e.subs(y, w2.y)
            w2.used |= w.used | {'C1', 'C'}
            w2.used.discard('C')
            w2.step("Now $%s' = %s$ is again an equation of first order, with $C_1$ as a fixed number." % (w.name, pn), ("%s' = %s" % (w.name, w2.T(e)), ('along', sp.Derivative(w2.y, x), e.subs(y, w2.y))))
            R2 = ways(first.One(w2, w2.y, x, e))
            w.steps += w2.steps
            if not R2.explicit:
                raise NoSteps('y not explicit')
            for z in R2.explicit:
                z = z.subs(R2.K, C[1])
                if not w.holds(('solves', w.eq, [(w.y, z)])):
                    raise NoSteps('test failed at the end')
                out.append(z)
        w.step('With the constants named $C_1$ and $C_2$:', *[('%s = %s' % (w.name, w.T(z)), ('solves', w.eq, [(w.y, z)])) for z in out])
        return out
    raise NoSteps('x and y both occur')


def ways(q):
    w = q.w
    keep = (len(w.steps), len(w.defs), dict(w.hidden), set(w.used))
    why = []
    for way in (first.separable, first.linear, first.bernoulli, first.homogeneous):
        try:
            return way(q)
        except NoSteps as z:
            why.append(str(z))
        except (TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError, IndexError, KeyError) as z:
            why.append(type(z).__name__)
        del w.steps[keep[0]:]
        del w.defs[keep[1]:]
        w.hidden, w.used = dict(keep[2]), set(keep[3])
    raise NoSteps('; '.join(why))


def explain(w, hints=()):
    """(name, [explicit general solutions with C1, C2, ..])"""
    try:
        l = Lin(w)
    except NoSteps:
        return 'reduction to first order', lower(w)
    x = w.x
    try:
        return 'integrating %d times' % w.n, [integrate_often(l)]
    except NoSteps:
        del w.steps[:]
    if not any(c.has(x) for c in l.a):
        basis, roots = characteristic(l)
        name = 'constant coefficients'
        if l.g == 0:
            return name, [combine(constants(w, w.n), basis)]
        keep = len(w.steps)
        try:
            yp = undetermined(l, roots)
            name += ', undetermined coefficients'
        except (NoSteps, sp.PolynomialError, TypeError, ValueError, IndexError):
            del w.steps[keep:]
            yp = variation(l, basis)
            name += ', variation of parameters'
    else:
        keep = (len(w.steps), set(w.used))
        try:
            basis, name = euler(l), 'Euler equation'
        except (NoSteps, sp.PolynomialError):
            del w.steps[keep[0]:]
            w.used = set(keep[1])
            basis, name = (reduction(l, hints), 'reduction of order') if w.n == 2 else (known_basis(l, hints), 'solutions found by trying')
        if l.g == 0:
            return name, [combine(constants(w, w.n), basis)]
        yp = variation(l, basis)
        name += ', variation of parameters'
    y = combine(constants(w, w.n), basis) + yp
    w.step('The general solution is the sum of both parts.', ('%s = %s' % (w.name, w.T(y)), l.solves(y, l.g)))
    return name, [y]
