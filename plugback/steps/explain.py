"""The steps for one problem and its answer: explain(problem, answer, seconds) -> dict

    {"full": True, "method": .., "steps": [{"say", "lines": [TeX], "sub"}]}      every line was tested, the last one is the answer of the engine
    {"full": False, "method": .., "why": ..}                                     no steps: only how it was found
Order: the general solution, then the start values, then the comparison with the answer."""
import re

import sympy as sp
from sympy import S

from .. import clock as ck
from .. import lang
from . import first, linear, system
from .base import NoSteps, Step, Work
from .first import nice

FAULTS = (TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ZeroDivisionError, IndexError, KeyError, RecursionError, ArithmeticError, AssertionError, NameError)


def smooth(e):
    """derivatives of ln|x| without sign and delta functions: they hold away from the singular point, where no solution lives anyway"""
    if e.has(sp.DiracDelta):
        e = e.replace(sp.DiracDelta, lambda *a: S.Zero)
    if e.has(sp.sign):
        e = e.replace(sp.sign, lambda a: a / sp.Abs(a))
        e = e.replace(lambda t: t.is_Pow and t.base.func is sp.Abs and t.exp.is_Integer and t.exp % 2 == 0, lambda t: t.base.args[0] ** t.exp)
    return e


def conditions(w, texts, names):
    """[(name, order, place, value)]"""
    o = []
    for t in texts:
        m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t)
        if not m:
            raise NoSteps('start values')
        p = lambda s: w.tree(lang.parse(s, tuple(names), heads='sympy'))
        o.append((m.group(2) or m.group(3), int(m.group(1) or 1) if m.group(2) else 0, p(m.group(4)), p(m.group(5))))
    return o


def hints_from(w, sols):
    """simple particular solutions inside the engine's answer"""
    o = []
    for s in sols:
        if s.get('kind') != 'explicit' or 'y' not in s:
            continue
        try:
            e = w.text(s['y'])
        except Exception:
            continue
        C = sorted([c for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)], key=str)
        z = e.subs({c: 0 for c in C})
        if not z.has(S.NaN, S.ComplexInfinity):
            o.append(z)
        ex = sp.expand(e) if e.count_ops() < 300 else e
        for c in C:
            q = sp.diff(ex, c)
            if not any(q.has(d) for d in C):
                o.append(nice(q))
            elif w.n == 1:
                try:
                    o.append(sp.simplify(sp.limit(e, c, sp.oo)))
                except Exception:
                    pass
    return [t for t in o if t.is_finite is not False]


def start_first(w, r, name):
    """one start value for an equation of first order"""
    (_, k, x0, y0), = conditions(w, w.p['conditions'], (w.name,))
    y = sp.Symbol(w.name, real=True)
    at = '%s(%s) = %s' % (w.name, w.T(x0), w.T(y0))
    for e in r.explicit:
        eq = e.subs(w.x, x0)
        if eq.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
            continue
        try:
            cs = sp.solve(eq - y0, r.K)
        except (NotImplementedError, ValueError):
            continue
        for c in cs[:3]:
            if c.has(r.K, sp.I):
                continue
            f = nice(sp.simplify(e.subs(r.K, c))) if e.count_ops() < 60 else e.subs(r.K, c)
            if sp.simplify(f.subs(w.x, x0) - y0) != 0:
                continue
            n = len(w.steps)
            try:
                w.step('Put in the start value $%s$.' % at, ('%s = %s' % (w.T(y0), w.T(eq)), ('ident', y0, eq.subs(r.K, c))), ('%s = %s' % (w.T(r.K), w.T(sp.simplify(c))), ('ident', eq.subs(r.K, sp.simplify(c)), y0)))
                w.step('This gives', ('%s = %s' % (w.name, w.T(f)), near(w, f, x0), ('ident', f.subs(w.x, x0), y0)))
                return f
            except NoSteps:                                     # the other sign of a root: this constant is not shown
                del w.steps[n:]
                continue
    for z in r.lost:
        if sp.simplify(z.subs(w.x, x0) - y0) == 0:
            w.step('The start value $%s$ belongs to this single solution.' % at, ('%s = %s' % (w.name, w.T(z)), ('solves', w.eq, [(w.y, z)]), ('ident', z.subs(w.x, x0), y0)))
            return z
    if r.const is not None:
        G = r.const
        c = G.subs({w.x: x0, y: y0})
        if not c.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity, sp.I):
            c = nice(sp.simplify(c))
            a, b = first.sides(G, y)
            w.step('Put in the start value $%s$ to find the constant.' % at, ('%s = %s' % (w.T(a), w.T(b + c)), ('const', a - b), ('ident', (a - b).subs({w.x: x0, y: y0}), c)))
            w.level = (a - b, c)
            return None
    raise NoSteps('start value')


def near(w, f, x0):
    """solves, tested only near the starting point"""
    if not x0.is_number:
        return ('solves', w.eq, [(w.y, f)])
    return ('solves', w.eq, [(w.y, f)], None, x0)


def start_linear(w, G, names, fs):
    """start values for general solutions that are linear in C1, C2, ..: G list of trees, one for each function"""
    cd = conditions(w, w.p['conditions'], names)
    if len({c[2] for c in cd}) > 1:
        say = 'Put in the given values.'
    else:
        say = 'Put in the start values at $%s = %s$.' % (w.T(w.x), w.T(cd[0][2]))
    C = sorted({c for g in G for c in g.free_symbols if re.fullmatch(r'C\d+', c.name)}, key=str)
    eqs, lines = [], []
    top = max(k for _, k, _, _ in cd)
    for f, g in zip(fs, G):
        for k in range(1, top + 1):
            if any(n == f.func.__name__ and q == k for n, q, _, _ in cd):
                d = nice(sp.expand(smooth(sp.diff(g, w.x, k))))
                if d.has(sp.DiracDelta, sp.sign):
                    raise NoSteps('derivative')
                lines.append(('%s = %s' % (w.T(sp.Derivative(f, (w.x, k)) if k > 1 else sp.Derivative(f, w.x)), w.T(d)), ('ident', sp.diff(g, w.x, k), d)))
    if lines:
        w.step('The derivative%s of the general solution:' % ('s' if len(lines) > 1 else ''), *lines)
    for n, k, x0, v in cd:
        g = G[names.index(n)]
        e = sp.expand(sp.simplify(sp.diff(g, w.x, k).subs(w.x, x0)))
        if e.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
            raise NoSteps('start value at a singular point')
        eqs.append((e, v))
    sol = sp.solve([a - b for a, b in eqs], C, dict=True)
    if len(sol) == 1 and len(sol[0]) < len(C):
        raise NoSteps('more solutions: the given values leave a constant free')
    if len(sol) != 1 or len(sol[0]) != len(C):
        raise NoSteps('constants not determined')
    sol = {c: nice(sp.simplify(t)) for c, t in sol[0].items()}
    w.step(say, *[('%s = %s' % (w.T(a), w.T(b)), ('ident', a.subs(sol), b)) for a, b in eqs],
           (r',\quad '.join('%s = %s' % (w.T(c), w.T(sol[c])) for c in C), *[('ident', a.subs(sol), b) for a, b in eqs]))
    return [nice(sp.expand(g.subs(sol))) for g in G]


def contradiction(w, g):
    """the given values put into the general solution: equations for the constants that cannot hold together"""
    lines, eqs = [], []
    for n, k, x0, v in conditions(w, w.p['conditions'], [w.name]):
        e = sp.simplify(sp.diff(g, w.x, k).subs(w.x, x0))
        if e.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
            raise NoSteps('start value at a singular point')
        e = sp.expand(e)
        eqs.append((e, v))
        lines.append((r"%s%s(%s) = %s:\quad %s = %s" % (w.name, "'" * k, w.T(x0), w.T(v), w.T(e), w.T(v)), ('ident', sp.diff(g, w.x, k).subs(w.x, x0), e)))
    C = sorted({c for c in g.free_symbols if re.fullmatch(r'C\d+', c.name)}, key=str)
    if sp.linsolve([a - b for a, b in eqs], *C) != S.EmptySet:
        raise NoSteps('no contradiction found')
    w.step('Put in the given values. Each gives an equation for the constants.', *lines)
    w.step('These equations contradict each other, so no choice of the constants fits.')
    return w


def constant_free(w, e):
    return sorted([c for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)], key=str)


def renamed(t):
    return re.sub(r'C_\{1\}', 'C', re.sub(r'\bK\b', 'C', t))


def compare(w, sols, mine, x0=None):
    """the last lines: the engine's answer, tested in the same equation; its constants and mine belong to the same family because both solve the equation in general"""
    lines, y = [], sp.Symbol(w.name, real=True)
    for s in sols:
        if s['kind'] == 'explicit':
            e = w.text(s['y'])
            e = sp.sympify(e)
            if x0 is not None and e.has(w.x):
                c = [near(w, e, x0)]
            else:
                c = [('solves', w.eq, [(w.y, e)])]
            lines.append(('%s = %s' % (w.name, w.T(e)), c, e))
        elif s['kind'] == 'implicit':
            R = w.text(s['relation']).xreplace({w.y: y})
            C = constant_free(w, R)
            if len(C) == 0 and x0 is not None:
                lines.append(('%s = 0' % w.T(R), [('const', R)], None))
                continue
            if len(C) != 1 or w.n != 1:
                raise NoSteps('form of the answer')
            A = sp.expand(R).coeff(C[0], 1)
            if A.has(C[0], y, w.x) or sp.expand(R).coeff(C[0], 2) != 0 or not A.is_number:
                raise NoSteps('form of the answer')
            G = -(R - A * C[0]) / A if R.is_Add and not (R - A * C[0]).has(C[0]) else -sp.expand(R).subs(C[0], 0) / A
            a, b = first.sides(G, y)
            lines.append(('%s = %s' % (w.T(a), w.T(b + C[0])), [('const', a - b)], None))
        else:
            raise NoSteps('form of the answer')
    return lines


def finish(w, sols, last, x0=None, exprs=()):
    L = compare(w, sols, last, x0)
    if x0 is not None and exprs and L[0][2] is not None:
        c = ('ident', exprs[0], L[0][2], )
        d = exprs[0] - L[0][2]
        if d != 0 and not w.zero_on(d, w.around(x0) if x0.is_number else [{}] * 48):
            raise NoSteps('another solution')
        del c
    shown = [renamed(t) for t in (last.lines and [q for q, _ in last.lines]) or []]
    new = [renamed(t) for t, _, _ in L]
    if all(t in shown for t in new):
        for t, c, _ in L:                       # the same text: still tested
            for q in c:
                if not w.holds(q):
                    raise NoSteps('test failed: the answer')
        if shown[-1] in new:
            return
    say = 'This is the answer.' if all(t in shown for t in new) else 'In the form of the answer%s.' % (' (the constants have other names)' if not w.p.get('conditions') else '')
    if x0 is not None and L[0][2] is not None and L[0][2].has(sp.Piecewise) and not any(e.has(sp.Piecewise) for e in exprs if e is not None):
        say = 'This formula is the solution on the piece around the start value. Beyond it the solution goes on in another way; the whole answer (tested as a whole):'
    w.step(say, *[(t, *c) for t, c, _ in L])


def ugly(e):
    """complex numbers or hypergeometric series"""
    return bool(e.has(sp.I, sp.hyper)) or any(lang.word(f)[0] in ('hyper', 'hyp2f1', 'hyp1f1', 'hyp0f1') for f in e.atoms(sp.Function))


def end(w, sols, mine, x0=None):
    """the comparison with the engine's answer. When its form is complex or has series where the steps end without, or when the two forms cannot be
    compared, the end of the steps is offered as the answer instead (w.better): ask.py puts it through the full check before it shows it"""
    mine = [e for e in mine if e is not None]
    n = len(w.steps)
    try:
        his = [w.text(s['y']) for s in sols if s.get('kind') == 'explicit' and 'y' in s] + [w.text(s['relation']) for s in sols if s.get('kind') == 'implicit']
        if mine and any(ugly(e) for e in his) and not any(ugly(e) for e in mine) and not w.eq.has(sp.I):
            raise NoSteps('form')
        finish(w, sols, w.steps[-1], x0, mine if x0 is not None else ())
    except NoSteps:
        if not mine:
            raise
        del w.steps[n:]
        w.better = {'solutions': [{'kind': 'explicit', 'y': lang.show(e)} for e in mine]}


def explain(problem, answer, seconds=8.0):
    c = ck.Clock(seconds)
    try:
        with ck.limit(seconds, ck.Timeout):
            kind = problem.get('type')
            if kind in ('integral', 'definite'):
                from . import integral
                w, name = integral.no_value(problem, c) if problem.get('nothing') else integral.explain(problem, answer, c)
            elif kind == 'system':
                w, name = _system(problem, answer, c)
            else:
                from . import pieces
                if not problem.get('conditions') and re.search(r'\b(sign|floor|ceiling|piecewise)\(', problem['equation']):
                    raise NoSteps('the equation jumps, and so do the constants of an integral over a jump')
                if not problem.get('conditions') and re.search(r'\b(abs|min|max)\((?:[^()]|\([^()]*\))*\b%s\(' % re.escape(problem['function']), problem['equation']):
                    raise NoSteps('the corner depends on the unknown')
                try:
                    if not pieces.applies(problem):
                        raise pieces.Elsewhere
                    w, name = pieces.explain(problem, answer, c)
                except pieces.Elsewhere:
                    w, name = _equation(problem, answer, c)
            return {'full': True, 'method': name, 'steps': [s.data() for s in w.steps]}, w
    except ck.Timeout:
        return {'full': False, 'why': 'no time left for the steps'}, None
    except NoSteps as e:
        return {'full': False, 'why': str(e)[:400]}, None
    except FAULTS as e:
        return {'full': False, 'why': '%s: %s' % (type(e).__name__, str(e)[:200])}, None


def _equation(p, answer, c):
    sols = answer['solutions']
    w = Work(p, c)
    if p.get('conditions') and len(sols) != 1:
        raise NoSteps('several solutions')
    if any(len(str(s)) > 3000 for s in sols):
        raise NoSteps('long answer')
    H = hints_from(w, sols)
    if w.n == 1:
        try:
            name, r = first.explain(w, H)
        except NoSteps as e:
            if p.get('conditions') or 'several' not in str(e) and 'Clairaut' not in str(e):
                raise
            return branches(p, sols, c, e)
        if p.get('conditions'):
            f = start_first(w, r, name)
            x0 = conditions(w, p['conditions'], (w.name,))[0][2]
            if f is None:
                s, y = sols[0], sp.Symbol(w.name, real=True)
                if s['kind'] == 'implicit':
                    g = w.text(s['relation']).xreplace({w.y: y})
                    a, b = first.sides(g, y)
                    y0 = conditions(w, p['conditions'], (w.name,))[0][3]
                    w.step('In the form of the answer:', ('%s = %s' % (w.T(a), w.T(b)), ('const', a - b), ('ident', g.subs({w.x: x0, y: y0}), S.Zero)))
                    return w, name
                if s['kind'] != 'explicit':
                    raise NoSteps('form of the answer')
                e = w.text(s['y'])
                G, v = w.level
                t = G.subs(y, e) - v
                if not w.zero_on(t, w.around(x0) if x0.is_number else [{}] * 48):
                    raise NoSteps('another branch')
                w.step('Solved for $%s$ this is the answer.' % w.name, ('%s = %s' % (w.name, w.T(e)), near(w, e, x0)))
            else:
                w.explicit = [f]
                end(w, sols, [f], x0)
        elif getattr(r, 'parametric', None):
            X, Y, q = r.parametric
            s, P_ = sols[0], sp.Symbol('_p', real=True)
            if len(sols) == 1 and s['kind'] == 'parametric':
                X2, Y2 = (w.text(s[k]).subs(P_, q) for k in ('x', 'y'))
                if w.holds(('ident', sp.diff(Y2, q), q * sp.diff(X2, q))) and w.holds(('curve', w.eq, X2, Y2, q)):
                    w.step('In the form of the answer (the constants have other names):', (r'%s = %s,\quad %s = %s' % (w.T(w.x), w.T(X2), w.name, w.T(Y2)), ('ident', sp.diff(Y2, q), q * sp.diff(X2, q)), ('curve', w.eq, X2, Y2, q)))
                    return w, name
            C1 = sp.Symbol('C1', real=True)
            w.better = {'solutions': [{'kind': 'parametric', 'x': lang.show(X.subs(r.K, C1).subs(q, P_)), 'y': lang.show(Y.subs(r.K, C1).subs(q, P_))}]}
        else:
            C1 = sp.Symbol('C1', real=True)
            w.explicit = [e.subs(r.K, C1) for e in r.explicit] + list(r.lost) if r.explicit and not getattr(w, 'where', None) else []
            end(w, sols, w.explicit)
        return w, name
    try:
        name, G = linear.explain(w, H)
    except NoSteps as e:
        if not p.get('conditions') or 'no simple' not in str(e) or c.left() < 3:
            raise
        from ..solve import solve                           # the general solution shows simple solutions
        q = {k: v for k, v in p.items() if k != 'conditions'}
        a = solve({**q, 'type': 'ode'}, min(3, c.left() / 2), {'fricas': False})
        w = Work(p, c)
        name, G = linear.explain(w, H + hints_from(w, a['solutions'] if a else []))
    if p.get('nothing'):
        return contradiction(w, G[0]), name
    if p.get('conditions'):
        if len(G) != 1:
            raise NoSteps('several solutions')
        F = start_linear(w, G, [w.name], [w.y])
        x0 = conditions(w, p['conditions'], (w.name,))[0][2]
        w.step('This gives', ('%s = %s' % (w.name, w.T(F[0])), near(w, F[0], x0)))
        end(w, sols, F, x0)
    else:
        end(w, sols, G)
    return w, name


def branches(p, sols, c, why):
    """the equation is quadratic in y': each root is an equation of its own"""
    w = Work(p, c)
    try:
        fs, e, _ = first.slopes(w)
    except NoSteps:
        raise why
    if len(fs) != 2 or any(f.has(sp.I) for f in fs):
        raise why
    y = sp.Symbol(w.name, real=True)
    dy = w.d(w.y)
    lines = [("%s' = %s" % (w.name, w.T(f)), ('slope', f)) for f in fs]
    for f in fs:
        if not w.zero_on(sp.expand(w.low_plain(w.eq).subs(w.Y[1], w.low_plain(f))), [{}] * 30):
            raise why
    w.step("The equation is quadratic in $%s'$. Solved for $%s'$ it gives two equations. Each is solved by itself." % (w.name, w.name), *lines)
    names, left, used = [], list(sols), []
    for i, f in enumerate(fs):
        q = {**p, 'type': 'ode'}
        v = Work(q, c)
        v.eq = dy - f.subs(y, w.y)
        v.pts = None
        v.used |= {'p'} if 'p' in w.used else set()
        v.step('%s equation:' % ('First' if i == 0 else 'Second'), ("%s' = %s" % (w.name, v.T(f)), ('along', dy, f)))
        try:
            n, r = first.explain(v, [])
        except NoSteps:
            raise why
        names.append(n)
        got = []
        for s in list(left):
            try:
                got += [(s, t, k) for t, k, _ in compare(v, [s], None) if all(v.holds(z) for z in k)]
            except NoSteps:
                continue
        if not got:
            raise NoSteps('no answer fits this branch')
        v.step('In the form of the answer (the constants have other names):', *[(t, *k) for _, t, k in got])
        used += [s for s, _, _ in got]
        w.steps += v.steps
    if any(s not in used for s in sols):
        raise NoSteps('one answer belongs to no branch')
    return w, 'solved for the slope: ' + ', '.join(dict.fromkeys(names))


def _system(p, answer, c):
    sols = answer['solutions']
    if len(sols) != 1 or sols[0]['kind'] != 'explicit':
        raise NoSteps('form of the answer')
    w = system.SysWork(p, c)
    name, G = system.explain(w)
    f = getattr(w, 'f', None)
    if p.get('conditions'):
        F = start_linear(w, G, list(w.names), w.fs)
        w.step('This gives', *[('%s = %s' % (w.T(a), w.T(b)), *(w.solves(F, f) if i == 0 else [])) for i, (a, b) in enumerate(zip(w.fs, F))])
    E = [w.tree(lang.parse(sols[0]['values'][n], tuple(w.names), heads='sympy')) for n in w.names]
    if p.get('conditions'):
        for a, b in zip(E, F):
            if a != b and not w.holds(('ident', a, b)):
                raise NoSteps('another solution')
    L = [('%s = %s' % (w.T(a), w.T(b)), *(w.solves(E, f) if i == 0 else [])) for i, (a, b) in enumerate(zip(w.fs, E))]
    if [t for t, *_ in L] != [t for t, _ in w.steps[-1].lines]:
        w.step('In the form of the answer%s.' % ('' if p.get('conditions') else ' (the constants have other names)'), *L)
    return w, name
