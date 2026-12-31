"""Integrals step by step: linearity, substitution, by parts, partial fractions, trigonometric rewriting and substitution.

The plan comes from SymPy's sympy.integrals.manualintegrate (BSD licence): a tree of rules. Here the tree is turned into sentences and lines; every line is
tested by itself (base.py), so nothing depends on the plan being right."""
import sympy as sp
from sympy import S
from sympy.integrals import manualintegrate as M
from sympy.simplify.fu import TR7, TR8

from .. import clock as ck
from .. import lang
from .base import NoSteps, Work, quadrature, real, tidy
from .first import bracket, nice

LONG = 40


class IntWork(Work):
    def __init__(self, problem, clock=None):
        self.p, self.clock = problem, clock
        self.x = sp.Symbol(problem['variable'], real=True)
        self.f = real(lang.parse(problem['integrand'], (), tuple(problem.get('functions') or ()), heads='sympy'))
        self.name, self.y, self.n = '', None, 0
        self.defs, self.steps, self.pts = [], [], []
        self.hidden, self.assume = {}, problem.get('assume') or {}
        self.used = {s.name for s in self.f.free_symbols}

    def int(self, f, v):
        one = r'\int %s \,d%s' % (bracket(self, f), self.T(v))
        return one if f != 1 else r'\int d%s' % self.T(v)


def size(r):
    return len(str(r))


def pick(r):
    """the shortest of several ways, without 1/x as new variable"""
    a = [q for q in r.alternatives if not q.contains_dont_know()]
    if not a:
        raise NoSteps('no elementary way found')
    return min(a, key=lambda q: size(q) + (4000 if isinstance(q, M.URule) and q.u_func.is_Pow and q.u_func.exp.is_negative else 0) + (900 if isinstance(q, M.PartsRule) else 0))


def value(r):
    """antiderivative of a rule, one generic branch, logarithms with bars"""
    F = r.eval()
    while F.has(sp.Piecewise):
        p = [t for t in F.atoms(sp.Piecewise)][0]
        F = F.xreplace({p: p.args[0][0]})
    if F.has(sp.Integral):
        raise NoSteps('no elementary way found')
    return tidy(F, {t.args[0] for t in r.integrand.atoms(sp.log)} if r.integrand is not None else ())


def is_simple(r):
    """one line of a table is enough"""
    if isinstance(r, M.ConstantTimesRule):
        return is_simple(r.substep)
    if isinstance(r, M.URule):
        d = sp.diff(r.u_func, r.variable)
        return not d.has(r.variable) and is_simple(r.substep) and not isinstance(r.substep, M.URule)
    if isinstance(r, M.AddRule):
        return False
    if isinstance(r, M.AlternativeRule):
        return is_simple(pick(r))
    return isinstance(r, M.AtomicRule) and not isinstance(r, (M.SqrtQuadraticRule, M.SqrtQuadraticDenomRule))


def go(w, r, v, f=None, depth=0):
    """writes the steps for the rule r with variable v; returns the antiderivative"""
    f = r.integrand if f is None else f
    if len(w.steps) > LONG or depth > 14:
        raise NoSteps('too long')
    if w.clock and w.clock.left() < 0:
        raise NoSteps('time')
    if isinstance(r, M.AlternativeRule):
        return go(w, pick(r), v, f, depth)
    if is_simple(r):
        F = tidy_table(value(r))
        w.step('From the table of integrals:' if depth else 'This stands in every table of integrals.', ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
        return F
    if isinstance(r, M.ConstantTimesRule):
        F = go(w, r.substep, v, r.other, depth + 1)
        return r.constant * F
    if isinstance(r, M.AddRule):
        parts = [q for q in r.substeps]
        table = [q for q in parts if is_simple(q)]
        if table:
            lines, T = [], S.Zero
            for q in table:
                F = tidy_table(value(q))
                T += F
                lines.append(('%s = %s' % (w.int(q.integrand, v), w.T(F)), ('anti', q.integrand, F, v)))
            w.step('Integrate term by term.' + (' These are simple:' if len(table) < len(parts) else ''), *lines)
        else:
            T = S.Zero
        for q in parts:
            if q not in table:
                T += go(w, q, v, q.integrand, depth + 1)
        return T
    if isinstance(r, M.RewriteRule):
        g = r.rewritten
        g = sp.Add(*[sp.expand(t) if t.is_Mul and t.args[0].is_Number and any(a.is_Add for a in t.args[1:]) and len(t.args) == 2 else t for t in sp.Add.make_args(sp.expand(g, deep=False) if g.is_Mul and g.args[0].is_Number else g)])
        if len(sp.Add.make_args(g)) > 12:
            raise NoSteps('too many terms')
        same = sp.srepr(g) == sp.srepr(f)
        if not same:
            w.step(why(f, g, v), ('%s = %s' % (w.T(f), w.T(g)), ('ident', f, g)))
        return go(w, r.substep, v, None, depth + 1)
    if isinstance(r, M.URule):
        return substitution(w, r, v, f, depth)
    if isinstance(r, M.PartsRule):
        return parts_(w, r, v, f, depth)
    if isinstance(r, M.CyclicPartsRule):
        return cyclic(w, r, v, f)
    if isinstance(r, M.TrigSubstitutionRule):
        return trig(w, r, v, f, depth)
    if isinstance(r, M.SqrtQuadraticRule):
        q = M.trig_substitution_rule(M.IntegralInfo(f, v))
        if q is None or q.contains_dont_know():
            raise NoSteps('rule')
        return go(w, q, v, f, depth + 1)
    if isinstance(r, M.PiecewiseRule):                       # letters: the case that holds for almost all values
        for q, _ in r.subfunctions:
            mark = len(w.steps)
            try:
                return go(w, q, v, f, depth + 1)
            except NoSteps:
                del w.steps[mark:]
        raise NoSteps('cases')
    if isinstance(r, (M.SqrtQuadraticDenomRule, M.HeavisideRule, M.DontKnowRule)):
        raise NoSteps(type(r).__name__)
    raise NoSteps(type(r).__name__)


def tidy_table(F):
    return F if F.count_ops() < 4 else min((F, nice(F)), key=lambda t: t.count_ops())


def why(f, g, v):
    if f.is_rational_function(v):
        n, d = sp.fraction(sp.together(f))
        if not g.is_Add and not n.has(v):
            return 'Tidy up the denominator.' if v.name != 'x' else 'Complete the square.'
        if sp.Poly(d, v).degree() > 0:
            return 'Split into partial fractions.' if sp.Poly(n, v).degree() < sp.Poly(d, v).degree() else 'Divide, and split into partial fractions.'
        return 'Multiply out.'
    if f.has(sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot):
        return 'Rewrite with a trigonometric identity.'
    return 'Rewrite the integrand.'


def substitution(w, r, v, f, depth):
    u0, g = r.u_var, r.u_func
    n = w.fresh('u', 'w', 's', 'z', 'q', 'h')
    u = sp.Symbol(n, real=True)
    sub = rename(r.substep, u0, u)
    h = sub.integrand
    dg = nice(sp.diff(g, v))
    # the plan sometimes writes the inner integrand with another factor: take the one that fits
    for k in (S.One, S.NegativeOne):
        if w.holds(('ident', f, k * h.subs(u, g) * sp.diff(g, v))):
            break
    else:
        q = sp.simplify(f / (h.subs(u, g) * sp.diff(g, v)))
        if q.has(v):
            raise NoSteps('substitution')
        k = q
    w.step('Substitute $%s = %s$, so $d%s = %s$.' % (n, w.T(g), n, bracket(w, dg) + r'\,d' + w.T(v) if dg != 1 else 'd' + w.T(v)), ('%s = %s' % (w.int(f, v), w.int(k * h, u)), ('ident', f, k * h.subs(u, g) * dg)))
    F = k * go(w, sub, u, h, depth + 1)
    G = F.subs(u, g)
    G = G.replace(lambda t: t.func is sp.log and t.args[0].func is sp.exp, lambda t: t.args[0].args[0])
    G = nice(G) if G.count_ops() < 80 else G
    w.step('Put $%s = %s$ back.' % (n, w.T(g)), ('%s = %s' % (w.int(f, v), w.T(G)), ('anti', f, G, v)))
    w.used.discard(n)
    return G


def rename(r, a, b):
    """the rule tree with the letter b for a"""
    import dataclasses
    if isinstance(r, sp.Basic):
        return r.subs(a, b)
    if isinstance(r, (list, tuple)):
        return type(r)(rename(q, a, b) for q in r)
    if dataclasses.is_dataclass(r):
        return type(r)(**{q.name: rename(getattr(r, q.name), a, b) for q in dataclasses.fields(r)})
    return r


def parts_(w, r, v, f, depth):
    u, dv = r.u, r.dv
    V = nice(value(r.v_step))
    du = nice(sp.diff(u, v))
    rest = nice(du * V)
    if not is_simple(r.v_step):
        V = nice(go(w, r.v_step, v, dv, depth + 1))
        rest = nice(du * V)
    a, b = w.fresh('u', 'p', 'f'), w.fresh('v', 'q', 'g')
    w.used -= {a, b}
    q = r.second_step
    if q is not None and q.integrand is not None and sp.simplify(q.integrand - rest) == 0:
        rest = q.integrand
    minus = rest.could_extract_minus_sign() and not rest.is_Add
    w.step("By parts: $\\int %s\\,%s' = %s\\,%s - \\int %s'\\,%s$ with" % (a, b, a, b, a, b),
           (r"%s = %s,\quad %s' = %s,\quad %s' = %s,\quad %s = %s" % (a, w.T(u), b, w.T(dv), a, w.T(du), b, w.T(V)), ('anti', dv, V, v), ('ident', sp.diff(u, v), du), ('ident', f, u * dv)),
           ('%s = %s - %s' % (w.int(f, v), w.T(u * V), w.int(rest, v) if not minus else r'\int \left(%s\right)\,d%s' % (w.T(rest), w.T(v))), ('ident', f, sp.diff(u * V, v) - rest)))
    if r.second_step is None:
        raise NoSteps('parts')
    k = S.One
    if q.integrand is not None and sp.simplify(q.integrand - rest) != 0:
        k = sp.simplify(rest / q.integrand)
        if k.has(v):
            raise NoSteps('parts')
    I2 = k * go(w, q, v, None, depth + 1)
    F = u * V - I2
    F = min((F, nice(sp.expand(F))), key=lambda t: t.count_ops())
    w.step('Together:', ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
    return F


def cyclic(w, r, v, f):
    name = w.fresh('I', 'J', 'L')
    I = sp.Symbol(name, real=True)
    total, sign, g = S.Zero, 1, f
    for i, p in enumerate(r.parts_rules):
        V, du = nice(value(p.v_step)), nice(sp.diff(p.u, v))
        rest = nice(du * V)
        w.step('By parts%s.' % (', and again' if i else '; call the integral $%s$' % name),
               ('%s = %s - %s' % (w.int(p.u * p.dv, v), w.T(p.u * V), w.int(rest, v)), ('ident', p.u * p.dv, sp.diff(p.u * V, v) - rest)))
        total += sign * p.u * V
        sign, g = -sign, rest
    c = r.coefficient
    total = nice(total)
    F = nice(total / (1 - c))
    w.step('The integral at the beginning has come back. So this is an equation for $%s$.' % name, ('%s = %s %s %s' % (name, w.T(total), '-' if c.could_extract_minus_sign() else '+', ('' if abs(c) == 1 else w.T(abs_(c)) + r'\,') + name), ('ident', sp.diff(total, v) + c * f, f)),
           ('%s = %s' % (name, w.T(F)), ('anti', f, F, v)))
    return F


def abs_(c):
    return -c if c.could_extract_minus_sign() else c


def trig(w, r, v, f, depth):
    n = w.fresh('theta', 't', 'phi')
    t = sp.Symbol(n, real=True)
    sub = rename(r.substep, r.theta, t)
    g = r.func.subs(r.theta, t)
    h = sub.integrand
    dg = nice(sp.diff(g, t))
    w.step('Substitute $%s = %s$, so $d%s = %s\\,d%s$, where the root is positive.' % (w.T(v), w.T(g), w.T(v), bracket(w, dg), w.T(t)),
           ('%s = %s' % (w.int(f, v), w.int(h, t)), ('ident', _on(f.subs(v, g) * dg, t), _on(h, t))))
    go(w, sub, t, h, depth + 1)
    F = value(r)
    F = nice(F)
    w.step('Go back to $%s$.' % w.T(v), ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
    return F


def _on(e, t):
    """only where the angle lies between 0 and pi/2"""
    s = sp.Symbol('_s', real=True)
    return e.subs(t, sp.pi / 2 * s ** 2 / (1 + s ** 2))


def bare(F, v):
    """without an added constant"""
    e = F.as_independent(v, as_Add=True)
    return e[1] if e[0] != 0 and not e[0].has(v) else F


# ---------------------------------------------------------------- own rules, asked when the plan above has none
def run(w, f, v, depth=0, tries=None):
    """steps for the integral of f over v; SymPy's plan first, then the ways below, each undone when it leads nowhere"""
    tries = tries if tries is not None else [0]
    tries[0] += 1
    if depth > 5 or tries[0] > 60 or f.count_ops() > 160:
        raise NoSteps('no elementary way found')
    mark = (len(w.steps), set(w.used))

    def undo():
        del w.steps[mark[0]:]
        w.used = set(mark[1])
    for way in (_powers, _terms) if f.is_rational_function(v) else (_powers,):
        try:
            return way(w, f, v, depth, tries)
        except NoSteps:
            undo()
        except (TypeError, ValueError, sp.PolynomialError, NotImplementedError):
            undo()
    try:
        with ck.limit(2, Long):
            r = M.integral_steps(f, v)
        if not (r.contains_dont_know() and not isinstance(r, M.AlternativeRule)):
            return go(w, r, v, f, depth)
    except (NoSteps, Long):
        undo()
    except (TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError, IndexError, KeyError, RecursionError):
        undo()
    last = 'no elementary way found'
    for way in (_constant, _terms, _inner) if f.is_rational_function(v) else (_constant, _roots, _trial, _sums, _circular, _parts, _inner, _terms, _half, _angle):
        if w.clock and w.clock.left() < .3:
            raise NoSteps('time')
        try:
            F = way(w, f, v, depth, tries)
            if F is not None and w.holds(('anti', f, F, v)):
                return F
        except NoSteps as e:
            last = str(e)
        except (TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError, IndexError, KeyError, RecursionError):
            pass
        undo()
    raise NoSteps(last)


class Long(Exception):
    """SymPy's plan takes too long"""


def _powers(w, f, v, depth, tries):
    """a sum of powers once it is multiplied out"""
    g = sp.powsimp(sp.expand(f))
    parts = sp.Add.make_args(g)
    if len(parts) > 10:
        raise NoSteps('too many terms')
    if not f.is_Mul and not f.is_Pow and not f.is_Add or len(parts) < 2 or f.is_Add and f == g and f.is_polynomial(v):
        raise NoSteps('no sum of powers')
    F = S.Zero
    lines = []
    for t in parts:
        c, p = t.as_independent(v, as_Add=False)
        b, e = p.as_base_exp() if p != 1 else (v, S.Zero)
        if b != v or not e.is_Rational:
            raise NoSteps('no sum of powers')
        T = c * (sp.log(sp.Abs(v)) if e == -1 else v ** (e + 1) / (e + 1))
        F += T
        lines.append(('%s = %s' % (w.int(t, v), w.T(T)), ('anti', t, T, v)))
    if g != f:
        w.step('Multiply out.', ('%s = %s' % (w.T(f), w.T(g)), ('ident', f, g)))
    w.step('Integrate term by term.', *lines)
    return F


def _constant(w, f, v, depth, tries):
    c, g = f.as_independent(v, as_Add=False)
    return None if c == 1 else c * run(w, g, v, depth, tries)


def _change(w, f, v, g, h, depth, tries, note=''):
    """u = g(v): writes the change, does the integral of h(u), goes back"""
    n = w.fresh('u', 'w', 's', 'z', 'q', 'h')
    u = sp.Symbol(n, real=True)
    h = h(u)
    if h.has(v) or h.has(sp.nan, sp.zoo):
        raise NoSteps('no substitution')
    dg = nice(sp.diff(g, v))
    h = nice(sp.factor(sp.together(h))) if h.is_rational_function(u) else nice(h)
    w.step('Substitute $%s = %s$, so $d%s = %s$.%s' % (n, w.T(g), n, bracket(w, dg) + r'\,d' + w.T(v) if dg != 1 else 'd' + w.T(v), note),
           ('%s = %s' % (w.int(f, v), w.int(h, u)), ('ident', f, h.subs(u, g) * dg)))
    F = run(w, h, u, depth + 1, tries)
    G = F.subs(u, g)
    G = G.replace(lambda t: t.func is sp.log and t.args[0].func is sp.exp, lambda t: t.args[0].args[0])
    G = nice(G) if G.count_ops() < 80 else G
    w.step('Put $%s = %s$ back.' % (n, w.T(g)), ('%s = %s' % (w.int(f, v), w.T(G)), ('anti', f, G, v)))
    w.used.discard(n)
    return G


def _inner(w, f, v, depth, tries):
    """an inner function as the new variable"""
    c = []
    for e in sp.preorder_traversal(f):
        if e.is_Function and e.has(v):
            c += [e, e.args[0]]
        elif e.is_Pow and e.base.has(v) and not e.exp.is_Integer:
            c += [e.base] if not e.exp.has(v) else [e]
            if e.exp.is_Rational and e.base.is_polynomial(v) and sp.degree(e.base, v) == 1:
                c.insert(0, e.base ** sp.Rational(1, e.exp.q))
        elif e.is_Pow and e.exp.is_Integer and e.base.is_Add:
            c.append(e.base)
    seen = []
    for g in c:
        if g == v or not g.has(v) or g in seen or g.is_polynomial(v) and sp.degree(g, v) == 1:
            continue
        seen.append(g)
        u = sp.Dummy('u', positive=g.is_positive, real=True)
        q = sp.simplify(f / sp.diff(g, v))
        h = q.subs(g, u)
        if h.has(v):
            h = sp.simplify(sp.powsimp(sp.expand_power_exp(q))).subs(g, u)
        if h.has(v):
            try:
                s = sp.solve(g - u, v)
            except NotImplementedError:
                s = []
            if len(s) != 1:
                s = [t for t in s if g.is_Add and g.is_polynomial(v) and sp.degree(g, v) == 2][:0]
            if g.is_polynomial(v) and h.has(v) and all(e % 2 == 0 for e in [m[0] for m in sp.Poly(g, v).monoms()]):
                x2 = sp.solve(g.subs(v ** 2, sp.Symbol('_t')) - u, sp.Symbol('_t')) if sp.degree(g, v) == 2 else []
                h = sp.expand(h).subs(v ** 4, x2[0] ** 2).subs(v ** 2, x2[0]) if x2 else h
            elif s:
                h = sp.simplify(q.subs(v, s[0]))
        if h.has(v) or h.count_ops() > f.count_ops() + 12 or h.has(sp.Abs) and not f.has(sp.Abs):
            continue
        mark = (len(w.steps), set(w.used))
        try:
            return _change(w, f, v, g, lambda t, h=h, u=u: h.subs(u, t), depth, tries)
        except NoSteps:
            del w.steps[mark[0]:]
            w.used = set(mark[1])
    raise NoSteps('no substitution')


def even(e, s, square):
    """an even polynomial in s with s^2 replaced; None when it is not one"""
    e = sp.expand(e)
    if not e.has(s):
        return e
    if not e.is_polynomial(s):
        return None
    P = sp.Poly(e, s)
    return sum(c * square ** (k // 2) for (k,), c in P.terms()) if all(k % 2 == 0 for (k,) in P.monoms()) else None


def _circular(w, f, v, depth, tries):
    """cos, sin or tan of one angle as the new variable (the rules of Bioche)"""
    a = {e.args[0] for e in f.atoms(sp.Function) if isinstance(e, sp.functions.elementary.trigonometric.TrigonometricFunction)}
    if not a:
        raise NoSteps('no angle')
    a = min(a, key=lambda t: t.count_ops() if not t.is_Mul else abs(t.as_coeff_Mul()[0]))
    if a.has(v) and sp.diff(a, v).has(v):
        raise NoSteps('angle')
    s, c = sp.Symbol('_s', positive=True), sp.Symbol('_c', positive=True)
    g = f.replace(lambda t: isinstance(t, sp.functions.elementary.trigonometric.TrigonometricFunction), lambda t: sp.expand_trig(t) if t.args[0] != a else t)
    R = {sp.tan: s / c, sp.cot: c / s, sp.sec: 1 / c, sp.csc: 1 / s, sp.sin: s, sp.cos: c}
    g = g.replace(lambda t: t.func in R and t.args[0] == a, lambda t: R[t.func])
    if g.has(v):
        raise NoSteps('angle')
    k = sp.diff(a, v)
    for new, rule in ((sp.cos(a), lambda u: ({c: u}, s, 1 - u ** 2, -k * s)), (sp.sin(a), lambda u: ({s: u}, c, 1 - u ** 2, k * c)), (sp.tan(a), None)):
        t = sp.Dummy('u', positive=True)
        if rule:
            sub, odd, square, d = rule(t)
            h = sp.simplify((g / d).subs(sub))
            n, m = (even(q, odd, square) for q in sp.fraction(sp.together(h)))
            if n is None or m is None:
                continue
            h = sp.simplify(n / m)
        else:
            h = sp.simplify(g.subs(s, t * c))
            h = sp.simplify(h.subs(c, 1 / sp.sqrt(1 + t ** 2)) / (k * (1 + t ** 2)))
            odd = sp.sqrt(1 + t ** 2)
            if any(q.exp.is_Rational and not q.exp.is_Integer for q in h.atoms(sp.Pow)):
                continue
        if rule and h.has(odd) or h.has(sp.Abs) and not f.has(sp.Abs) or any(q.exp.is_Rational and not q.exp.is_Integer and q.base != t for q in h.atoms(sp.Pow)):
            continue
        mark = (len(w.steps), set(w.used))
        try:
            return _change(w, f, v, new, lambda u, h=h, t=t: h.subs(t, u), depth, tries, ' With $\\sin^2 + \\cos^2 = 1$ everything can be written in the new letter.')
        except NoSteps:
            del w.steps[mark[0]:]
            w.used = set(mark[1])
    raise NoSteps('no substitution')


def _half(w, f, v, depth, tries):
    """tan(x/2) for a rational function of sin and cos"""
    t = sp.Dummy('t', real=True)
    a = {e.args[0] for e in f.atoms(sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot)}
    if a != {v}:
        raise NoSteps('angle')
    S, C = 2 * t / (1 + t ** 2), (1 - t ** 2) / (1 + t ** 2)
    R = {sp.tan: S / C, sp.cot: C / S, sp.sec: 1 / C, sp.csc: 1 / S, sp.sin: S, sp.cos: C}
    h = sp.cancel(sp.together(f.replace(lambda e: e.func in R, lambda e: R[e.func]) * 2 / (1 + t ** 2)))
    if not h.is_rational_function(t) or h.has(v):
        raise NoSteps('not rational')
    return _change(w, f, v, sp.tan(v / 2), lambda u: h.subs(t, u), depth, tries, ' Then $\\sin %s = \\frac{2u}{1 + u^2}$ and $\\cos %s = \\frac{1 - u^2}{1 + u^2}$.' % (w.T(v), w.T(v)) if 'u' not in w.used else '')


def _angle(w, f, v, depth, tries):
    """sqrt(a^2 - k x^2): x = a sin t; sqrt(a^2 + k x^2): x = a tan t"""
    r = {t.base for t in f.atoms(sp.Pow) if t.has(v) and t.exp.is_Rational and t.exp.q == 2}
    if len(r) != 1 or depth > 2:
        raise NoSteps('no root of a quadratic')
    q = sp.Poly(r.pop(), v)
    if q.degree() != 2 or q.coeff_monomial(v) != 0 or not q.coeff_monomial(1).is_positive:
        raise NoSteps('no root of a quadratic')
    c, k = q.coeff_monomial(1), q.coeff_monomial(v ** 2)
    a = sp.sqrt(c / abs(k))
    n = w.fresh('t', 'theta', 'phi')
    t = sp.Symbol(n, real=True)
    C = sp.Symbol('_c', positive=True)
    g, root = (a * sp.sin(t), sp.sqrt(c) * C) if k.is_negative else (a * sp.tan(t), sp.sqrt(c) / C)
    h = f.replace(lambda e: e.is_Pow and e.exp.is_Rational and e.exp.q == 2 and e.has(v), lambda e: root ** (2 * e.exp))
    h = sp.simplify((h.subs(v, g) * sp.diff(g, t)).subs(C, sp.cos(t)))
    dg = nice(sp.diff(g, t))
    w.step('Substitute $%s = %s$, so $d%s = %s\\,d%s$, where the root is positive.' % (w.T(v), w.T(g), w.T(v), bracket(w, dg), w.T(t)),
           ('%s = %s' % (w.int(f, v), w.int(h, t)), ('ident', _on(f.subs(v, g) * dg, t), _on(h, t))))
    F = run(w, h, t, depth + 1, tries)
    s, co, an = (v / a, sp.sqrt(1 - v ** 2 / a ** 2), sp.asin(v / a)) if k.is_negative else (v / a / sp.sqrt(1 + v ** 2 / a ** 2), 1 / sp.sqrt(1 + v ** 2 / a ** 2), sp.atan(v / a))
    F = sp.expand_trig(F).replace(lambda e: e.func in (sp.tan, sp.cot, sp.sec, sp.csc) and e.args[0] == t, lambda e: {sp.tan: sp.sin(t) / sp.cos(t), sp.cot: sp.cos(t) / sp.sin(t), sp.sec: 1 / sp.cos(t), sp.csc: 1 / sp.sin(t)}[e.func])
    F = F.subs({sp.sin(t): s, sp.cos(t): co}).subs(t, an)
    if F.has(t):
        raise NoSteps('back')
    F = nice(sp.simplify(F))
    w.step('Go back to $%s$.' % w.T(v), ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
    return F


def _sums(w, f, v, depth, tries):
    """products of sines and cosines of different angles become sums"""
    a = {e.args[0] for e in f.atoms(sp.sin, sp.cos)}
    if len(a) < 2 or any(e.func not in (sp.sin, sp.cos) for e in f.atoms(sp.Function)):
        raise NoSteps('no product of angles')
    g = sp.expand(TR8(TR7(sp.expand(f))))
    if not g.is_Add or any(len(t.atoms(sp.sin, sp.cos)) > 1 for t in g.args):
        raise NoSteps('no sum')
    w.step('Write the product as a sum.', ('%s = %s' % (w.T(f), w.T(g)), ('ident', f, g)))
    return sum(run(w, t, v, depth + 1, tries) for t in g.args)


def _terms(w, f, v, depth, tries):
    """partial fractions or multiplying out, then term by term"""
    g = sp.apart(f, v) if f.is_rational_function(v) else sp.expand(f)
    if not g.is_Add and f.is_rational_function(v):
        g = sp.expand(f)
    if f.is_Add and set(g.args) == set(f.args) and all(f.count_ops() <= t.count_ops() for t in g.args):
        raise NoSteps('no sum')
    if not g.is_Add:
        g = sp.expand(sp.expand_trig(f)) if f.has(sp.sin, sp.cos) else g
    if not g.is_Add or len(g.args) > 8:
        raise NoSteps('no sum')
    if g != f:
        w.step(why(f, g, v), ('%s = %s' % (w.T(f), w.T(g)), ('ident', f, g)))
    return sum(run(w, t, v, depth + 1, tries) for t in g.args)


OUTER = (sp.log, sp.atan, sp.asin, sp.acos, sp.acot, sp.acsc, sp.asec, sp.asinh, sp.acosh, sp.atanh)


def _parts(w, f, v, depth, tries):
    """logarithms and inverse functions are differentiated, the rest is integrated"""
    L = [t for t in sp.Mul.make_args(f) if (t.func in OUTER or t.is_Pow and t.base.func in OUTER and t.exp.is_Integer and t.exp > 0) and t.has(v)]
    if len(L) == 1:
        u, dv = L[0], f / L[0]
    else:
        P = [t for t in sp.Mul.make_args(f) if t.is_polynomial(v) and t.has(v)]
        u = sp.Mul(*P)
        dv = f / u
        if not P or not dv.has(v) or depth > 3:
            raise NoSteps('no parts')
    V = antider(w, dv, v)
    du = nice(sp.diff(u, v))
    rest = nice(sp.simplify(du * V))
    a, b = w.fresh('u', 'p', 'f'), w.fresh('v', 'q', 'g')
    w.used -= {a, b}
    minus = rest.could_extract_minus_sign() and not rest.is_Add
    w.step("By parts: $\\int %s\\,%s' = %s\\,%s - \\int %s'\\,%s$ with" % (a, b, a, b, a, b),
           (r"%s = %s,\quad %s' = %s,\quad %s' = %s,\quad %s = %s" % (a, w.T(u), b, w.T(dv), a, w.T(du), b, w.T(V)), ('anti', dv, V, v), ('ident', sp.diff(u, v), du), ('ident', f, u * dv)),
           ('%s = %s - %s' % (w.int(f, v), w.T(u * V), w.int(rest, v) if not minus else r'\int \left(%s\right)\,d%s' % (w.T(rest), w.T(v))), ('ident', f, sp.diff(u * V, v) - rest)))
    F = u * V - run(w, rest, v, depth + 1, tries)
    F = min((F, nice(sp.expand(F))), key=lambda t: t.count_ops())
    w.step('Together:', ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
    return F


def antider(w, f, v):
    from .base import antiderivative
    F = nice(antiderivative(f, v, w.clock, w.assume))
    if F.has(sp.I) or any(lang.word(t)[0] in lang.RULES for t in F.atoms(sp.Function)):
        raise NoSteps('parts')
    return F


def _trial(w, f, v, depth, tries):
    """e^(a x) times cos or sin (b x): the answer has the same form"""
    from .linear import term
    c, k, a, b, kind = term(sp.powsimp(sp.expand(f)), v)
    if k or a == 0 or b == 0 or c != 1:
        raise NoSteps('form')
    A, B = (sp.Symbol(w.fresh(*n), real=True) for n in (('A', 'M'), ('B', 'N')))
    T = sp.exp(a * v) * (A * sp.cos(b * v) + B * sp.sin(b * v))
    d = a ** 2 + b ** 2
    sol = {A: a / d, B: b / d} if kind == 'cos' else {A: -b / d, B: a / d}
    e1, e2 = a * A + b * B, a * B - b * A
    w.step('The derivative of such a product has the same form, so try this with unknown numbers:', ('F = %s' % w.T(T), ('ident', sp.diff(T, v), sp.exp(a * v) * (e1 * sp.cos(b * v) + e2 * sp.sin(b * v)))))
    w.step("Compare $F'$ with the integrand.", ('%s = %d' % (w.T(e1), kind == 'cos'), ('ident', e1.subs(sol), sp.Integer(kind == 'cos'))), ('%s = %d' % (w.T(e2), kind == 'sin'), ('ident', e2.subs(sol), sp.Integer(kind == 'sin'))),
           (r'%s = %s,\quad %s = %s' % (w.T(A), w.T(sol[A]), w.T(B), w.T(sol[B])), ('ident', e1.subs(sol), sp.Integer(kind == 'cos'))))
    F = nice(T.subs(sol))
    w.step('So', ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
    return F


def _roots(w, f, v, depth, tries):
    """P(x)/sqrt(q), q quadratic: Q(x) sqrt(q) plus a multiple of the integral of 1/sqrt(q)"""
    r = [t for t in f.atoms(sp.Pow) if t.has(v) and t.exp.is_Rational and t.exp.q == 2]
    if not r or len({t.base for t in r}) != 1 or not r[0].base.is_polynomial(v) or sp.degree(r[0].base, v) != 2:
        raise NoSteps('no root of a quadratic')
    q = sp.expand(r[0].base)
    P = sp.simplify(sp.expand(f * sp.sqrt(r[0].base)))
    if not P.is_polynomial(v) or f.func is sp.Pow and f.exp == -sp.S.Half:
        raise NoSteps('no polynomial above')
    P = sp.expand(P)
    n = max(int(sp.degree(P, v)), 1)
    if n > 7:
        raise NoSteps('degree')
    un, lam = [sp.Symbol('_a%d' % i) for i in range(n)], sp.Symbol('_l')
    Q = sum(a * v ** i for i, a in enumerate(un))
    e = sp.expand(sp.diff(Q, v) * q + Q * sp.diff(q, v) / 2 + lam - P)
    sol = sp.solve(sp.Poly(e, v).all_coeffs(), un + [lam], dict=True)
    if len(sol) != 1:
        raise NoSteps('comparison')
    Q, l = nice(Q.subs(sol[0])), nice(sp.simplify(sol[0][lam]))
    if Q.free_symbols & set(un) or l.free_symbols & set(un):
        raise NoSteps('comparison')
    s = sp.sqrt(q)
    w.step('A polynomial with the square root of a quadratic: the answer is a polynomial times the root plus a multiple of $%s$. Differentiating and comparing the coefficients gives' % w.int(1 / s, v),
           ('%s = %s' % (w.int(f, v), w.T(Q * s) + ('' if l == 0 else (' - ' if l.could_extract_minus_sign() else ' + ') + ('' if abs_(l) == 1 else w.T(abs_(l)) + r'\,') + w.int(1 / s, v))), ('ident', f, sp.diff(Q * s, v) + l / s)))
    if l == 0:
        return Q * s
    a = sp.LC(sp.Poly(q, v))
    if a.is_negative:
        h = sp.Rational(1, 2) * sp.diff(q, v) / a
        m = sp.simplify(sp.expand(q - a * h ** 2))
        T = sp.asin(sp.simplify(sp.sqrt(-a) * h / sp.sqrt(m))) / sp.sqrt(-a)
        T = T.replace(sp.Abs, lambda t: t)
    else:
        T = sp.log(sp.Abs(sp.expand(2 * sp.sqrt(a) * s + sp.diff(q, v)))) / sp.sqrt(a)
    T = next((t for t in (nice(T), T) if w.holds(('anti', 1 / s, t, v))), None)
    if T is None:
        raise NoSteps('table')
    w.step('The last integral stands in the table.', ('%s = %s' % (w.int(1 / s, v), w.T(T)), ('anti', 1 / s, T, v)))
    return Q * s + l * T


def no_value(problem, clock):
    """an integral that diverges: the antiderivative, and what it does at the bad place"""
    w = IntWork(problem, clock)
    v, f = w.x, w.f
    F = run(w, f, v)
    a, b = (real(lang.parse(problem[t], (), (), heads='sympy')) for t in ('lower', 'upper'))
    bad = []
    for p in {a, b} | {t for t in singular(F, v) if between(a, t, b)}:
        for side in ((1, -1) if p not in (a, b) else (1,) if p == a else (-1,)):
            if p.is_finite is False:
                side = 1 if p == S.Infinity else -1
            s = next((t for t in (1, -1) if w.holds(('unbounded', F, v, p, side, t))), None)
            if s:
                bad.append((r'%s \to %s%s:\quad %s \to %s\infty' % (w.T(v), w.T(p), '' if p.is_finite is False else '^{+}' if side > 0 else '^{-}', w.T(F), '-' if s < 0 else ''), ('unbounded', F, v, p, side, s)))
            elif p.is_finite is False and w.holds(('swings', F, v, side)):
                bad.append((r'%s \to %s:\quad %s\ \text{ has no limit}' % (w.T(v), w.T(p), w.T(F)), ('swings', F, v, side)))
    if not bad:
        raise NoSteps('limit')
    w.step('The integral would be the difference of the values of this function at the bounds, taken as limits%s. Here a limit does not exist as a number:' % (' on both sides of every place where the integrand has no value' if any(t[1][3] not in (a, b) for t in bad if t[1][0] == 'unbounded') else ''), *bad)
    w.step('So the integral has no finite value.')
    return w, 'antiderivative and limit'


def singular(F, v):
    """real zeros of what stands in denominators and logarithms"""
    o = set()
    for t in F.atoms(sp.Pow, sp.log):
        g = t.args[0].args[0] if t.args[0].func is sp.Abs else t.args[0]
        if g.has(v) and (t.func is sp.log or t.exp.is_negative):
            try:
                o |= {r for r in sp.solve(g, v) if r.is_real and r.is_finite}
            except (NotImplementedError, ValueError, TypeError):
                pass
    return o


def between(a, p, b):
    try:
        return bool(a < p) and bool(p < b)
    except TypeError:
        return False


FAULTS = (TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError, IndexError, KeyError, RecursionError, ArithmeticError)


def bounds(w, F, f, v, a, b, val=None):
    """writes F(b) - F(a), limits where a bound cannot be put in; returns the value. With val the difference must be that value"""
    def at(p, side):
        q = F.subs(v, p) if p.is_finite is not False else None
        if q is None or q.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
            q = sp.limit(F, v, p, side)
        return nice(sp.simplify(q))
    with ck.limit(4, Long):
        A, B = at(a, '+'), at(b, '-')
    if any(t.has(S.NaN, S.Infinity, S.NegativeInfinity, S.ComplexInfinity, sp.Limit, sp.AccumBounds) or not t.is_finite and t.is_finite is not None for t in (A, B)):
        raise NoSteps('bounds')
    r = nice(sp.simplify(B - A)) if val is None else val
    if not w.holds(('ident', B - A, r)):
        raise NoSteps('jump')
    if quadrature(f, v, a, b, r) is False:
        raise NoSteps('quadrature')
    head = whole_sign(w, f, v, a, b)
    limit = any(not p.is_finite or F.subs(v, p).has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity) for p in (a, b))
    w.step('Put in the bounds%s: upper minus lower.' % (' (as a limit where the value itself does not exist)' if limit else ''),
           (r'%s = \left[%s\right]_{%s}^{%s} = %s - %s' % (head, w.T(F), w.T(a), w.T(b), bracket(w, B), bracket(w, A) if not A.could_extract_minus_sign() else r'\left(%s\right)' % w.T(A)), ('ident', B - A, r)),
           ('%s = %s' % (head, w.T(r)), ('ident', B - A, r)))
    return r


def whole_sign(w, f, v, a, b):
    return r'\int_{%s}^{%s} %s \,d%s' % (w.T(a), w.T(b), bracket(w, f), w.T(v))


def given(w, f, v):
    """the antiderivative of the engine, stated and tested, when the hand rules find none"""
    from .. import integ
    r = integ.solve({'type': 'integral', 'integrand': lang.show(f.xreplace({s: sp.Symbol(s.name) for s in f.free_symbols})), 'variable': v.name}, max(1.0, min(5.0, w.clock.left() - 1)))
    if not r:
        raise NoSteps('no antiderivative')
    F = bare(tidy(real(lang.parse(r['F'], (), (), heads='sympy')), {t.args[0] for t in f.atoms(sp.log)}), v)
    if F.has(sp.Integral) or F.has(sp.I) or F.count_ops() > 200:
        raise NoSteps('no antiderivative')
    F = min((F, nice(F)), key=lambda t: t.count_ops()) if F.count_ops() < 50 else F
    w.step('The rules used by hand lead to no result here. The program found this antiderivative with its own rules; differentiate it to see that it is right.', ('%s = %s' % (w.int(f, v), w.T(F)), ('anti', f, F, v)))
    return F


def balanced(w, f, v, a, b, val):
    """f odd over a symmetric interval; f(x) + f(a + b - x) constant"""
    if not (a.is_finite and b.is_finite) and a != -b:
        raise NoSteps('symmetry')
    head = whole_sign(w, f, v, a, b)
    name = lambda e: '%s' % w.T(e)
    if a == -b and w.holds(('ident', f.subs(v, -v), -f)):
        w.step('The integrand is odd: $f(-%s) = -f(%s)$.' % (v.name, v.name), ('%s = -%s' % (name(f.subs(v, -v)), bracket(w, f)), ('ident', f.subs(v, -v), -f)))
        w.step('So the part from $%s$ to $0$ and the part from $0$ to $%s$ cancel.' % (w.T(a), w.T(b)), ('%s = 0' % head, ('ident', val, S.Zero)))
        return 'symmetry'
    if a.is_finite and b.is_finite:
        g = f.subs(v, a + b - v)
        mid = f.subs(v, (a + b) / 2)
        c = nice(sp.simplify(2 * mid)) if not mid.has(S.NaN, S.ComplexInfinity) else None
        if c is not None and w.holds(('on', f + g, c, v, a, b)):
            I = w.fresh('I', 'J', 'L')
            w.step('Turn the interval round: put $%s$ for $%s$. The bounds stay the same and the value too. Added to the integrand itself this gives a constant:' % (w.T(a + b - v), v.name),
                   (r'f(%s) + f(%s) = %s' % (v.name, w.T(a + b - v), w.T(c)), ('on', f + g, c, v, a, b)))
            w.step('So twice the integral $%s$ is that constant times the length of the interval.' % I, (r'2\,%s = %s \cdot %s,\quad %s = %s' % (I, bracket(w, c), bracket(w, b - a), I, w.T(val)), ('ident', c * (b - a) / 2, val)))
            return 'symmetry'
    raise NoSteps('symmetry')


def corners(w, f, v, a, b, val):
    """abs, sign and floor: cut where their arguments change sign or pass a whole number"""
    from ..integ import definite as D
    if not f.has(sp.Abs, sp.sign, sp.floor, sp.ceiling) or not (a.is_finite and b.is_finite):
        raise NoSteps('no corners')
    x = sp.Symbol(v.name)
    g = f.xreplace({v: x})
    ps = D.Job(x, D.Names(set(), {}), ck.Clock(4), {}).points(g, a, b)
    if ps is D.Many or len(ps) > 8:
        raise NoSteps('many corners')
    ps = sorted({a, b} | {real(p) for p in ps if between(a, p, b)}, key=lambda p: float(p))
    P = []
    for l, r in zip(ps, ps[1:]):
        m = (l + r) / 2 + (r - l) / 97

        def fix(t):
            u = t.args[0]
            if t.func is sp.Abs:
                return u if sp.N(u.subs(v, m)) > 0 else -u
            return t.subs(v, m) if t.func is sp.sign else sp.Integer(int(sp.N(t.subs(v, m))))
        h = f
        for _ in range(4):
            h = h.replace(lambda t: t.func in (sp.Abs, sp.sign, sp.floor, sp.ceiling) and t.has(v) and not t.args[0].has(sp.Abs, sp.sign, sp.floor, sp.ceiling), fix)
        P.append((l, r, sp.simplify(h)))
    w.step('Cut the interval where the integrand changes its form: at $%s$. On each piece it can be written without %s:' % (',\\ '.join(w.T(p) for p in ps[1:-1]), 'steps' if f.has(sp.floor, sp.ceiling) else 'the bars') if len(ps) > 2 else 'On the whole interval the integrand can be written in a simpler form:',
           *[(r'%s < %s < %s:\quad %s = %s' % (w.T(l), v.name, w.T(r), w.T(f), w.T(h)), ('on', f, h, v, l, r)) for l, r, h in P])
    total, vals = S.Zero, []
    for l, r, h in P:
        if not h.has(v):
            q = nice(sp.simplify(h * (r - l)))
            w.step('Here the integrand is constant.', ('%s = %s' % (whole_sign(w, h, v, l, r), w.T(q)), ('ident', h * (r - l), q)))
        else:
            q = one(w, h, v, l, r)
        total, vals = total + q, vals + [q]
    w.step('Add the pieces.', ('%s = %s' % (' + '.join(bracket(w, q) if not q.could_extract_minus_sign() else r'\left(%s\right)' % w.T(q) for q in vals), w.T(val)), ('ident', total, val)))
    return 'cut into pieces'


def one(w, f, v, a, b, val=None):
    """antiderivative by hand rules, else the engine's, and its bounds"""
    mark = (len(w.steps), set(w.used))
    for way in (lambda: run(w, f, v), lambda: given(w, f, v)):
        try:
            with ck.limit(max(.5, min(5, w.clock.left() - 2)), Long):
                F = way()
                F = min((F, nice(sp.expand(F))), key=lambda t: t.count_ops()) if F.count_ops() < 60 else F
            return bounds(w, F, f, v, a, b, val)
        except (NoSteps, Long, *FAULTS):
            del w.steps[mark[0]:]
            w.used = set(mark[1])
    raise NoSteps('no antiderivative that leads to the value')


def with_limits(w, problem, answer):
    v, f = w.x, w.f
    a, b, val = (real(lang.parse(str(t), (), (), heads='sympy')) for t in (problem['lower'], problem['upper'], answer['value']))
    mark = (len(w.steps), set(w.used))
    for way in (balanced, corners, None):
        try:
            if way is None:
                one(w, f, v, a, b, val)
                hand = not any('with its own rules' in s.say for s in w.steps)
                return w, (method(w, f) if hand else 'antiderivative of the program') + ', bounds put in'
            return w, way(w, f, v, a, b, val)
        except (NoSteps, Long, *FAULTS) as e:
            last = e
            del w.steps[mark[0]:]
            w.used = set(mark[1])
    raise NoSteps(str(last))


def method(w, f):
    said = ' '.join(s.say for s in w.steps)
    name = ', '.join(dict.fromkeys(n for k, n in (('By parts', 'by parts'), ('where the root is positive', 'trigonometric substitution'), ('back.', 'substitution'), ('The derivative of such a product', 'comparison of coefficients'), ('square root of a quadratic', 'comparison of coefficients')) if k in said))
    if 'partial fractions' in said:
        name = 'partial fractions' + (', ' + name if name else '')
    return name or ('trigonometric identity' if 'trigonometric' in said else 'table, term by term')


def explain(problem, answer, clock):
    w = IntWork(problem, clock)
    v, f = w.x, w.f
    if f.count_ops() > 120:
        raise NoSteps('too long')
    if problem['type'] == 'definite':
        return with_limits(w, problem, answer)
    F = run(w, f, v)
    F = min((F, nice(sp.expand(F))), key=lambda t: t.count_ops())
    name = method(w, f)
    C = sp.Symbol('C', real=True)
    if problem['type'] == 'integral':
        E = real(lang.parse(answer['F'], (), tuple(problem.get('functions') or ()), heads='sympy'))
        E = bare(tidy(E, {t.args[0] for t in f.atoms(sp.log)}), v)
        mine, his = w.T(F), w.T(E)
        w.step('With the free constant:', ('%s = %s' % (w.int(f, v), w.T(F) + ' + C'), ('anti', f, F, v)))
        w.final = F
        if E.has(sp.I) and not f.has(sp.I) and not F.has(sp.I):
            w.better = F                                        # the engine's form is complex, this one is not: ask.py tests and shows this one
        elif mine != his:
            w.step('In the form of the answer, which differs by a constant at most:', ('%s = %s' % (w.int(f, v), his + ' + C'), ('anti', f, E, v)))
        return w, name
