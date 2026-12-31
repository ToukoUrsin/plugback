"""The one door to every integrator.

    antiderivative(f, x, clock, assume, want=1) -> [Anti(expr, by, where)], best first, [] when nothing was found
        clock   a clock.Clock, a number of seconds, or None
        assume  {"a": "positive", ...} as in SPEC section 2, or None
        want    how many different forms are welcome
        where   "everywhere" | "locally constant factor" | "untested"
    who=...     which part asks (linear, order2, symmetry, classes): the answer comes in its heads for special functions and has passed
                its own numeric test

The engine is ONE setting: use(name), or options={"integ": name} of plugback.solve, or python -m plugback.problem --integ name
    old       every part gets the integrator it had (integ/old.py)
    shared    old; when that gives up, the integrators of the other parts are asked
    new       only integ/front.py
    new+old   front.py first, the old one when it gives up          (new+shared: the same with shared)"""
from collections import namedtuple

Anti = namedtuple('Anti', 'expr by where')
EVERYWHERE, LOCAL, UNTESTED = 'everywhere', 'locally constant factor', 'untested'
ENGINES = ('old', 'shared', 'new', 'new+old', 'new+shared')
_engine = ['old']
_assume = [{}]          # of the problem at hand, for callers that do not say


def use(name):
    if name not in ENGINES:
        raise ValueError('integ is one of ' + ', '.join(ENGINES))
    _engine[0] = name


def engine():
    return _engine[0]


def begin(assume=None):
    """a new problem: what is known about its names; nothing is remembered from the last one"""
    from . import old
    _assume[0] = dict(assume or {})
    old.reset()


def faults():
    """errors inside the new integrator during this problem (they count as "nothing found")"""
    from . import old
    return list(old.faults)


def solve(problem, seconds=30.0, info=None):
    """problem: SPEC section 2, {"type": "integral" | "definite", "integrand", "variable", "lower", "upper", "assume", "functions"}
    -> {"F": text} | {"value": text} | None. No exception leaves it.
    A value with letters carries "valid_when" ("n > -1", "a < 0 or a > 3") when it does not hold for all their values; different formulas for different
    values come as piecewise(..). info (a dict of the caller) gets "by"; "diverges_when", "unknown_when": conditions for the other values of the letters;
    and without an answer "why": "diverges" (for every value; with "where"), "not found", "not confirmed", "time", "error" (with "error")."""
    info = {} if info is None else info
    try:
        return _solve(problem, seconds, info)
    except Exception as e:
        info['why'], info['error'] = 'error', type(e).__name__ + ': ' + str(e)[:200]
        return None


def _solve(problem, seconds, info):
    import sympy as sp
    from .. import clock as ck, lang
    from . import front, definite, smooth
    c, x, assume = ck.Clock(seconds), sp.Symbol(problem['variable']), problem.get('assume') or {}
    fs = tuple(problem.get('functions') or ())
    f = lang.parse(problem['integrand'], (), fs, heads='sympy')
    begin(assume)
    try:
        with ck.limit(seconds, ck.Timeout):
            if problem['type'] == 'definite':
                a, b = (lang.parse(str(problem[k]), (), fs, heads='sympy') for k in ('lower', 'upper'))
                r = definite.solve(f, x, a, b, c, assume, info)
                if r is None:
                    return None
                info['by'] = r.by
                return {'value': lang.show(r.value), **({'valid_when': r.when} if r.when else {})}
            whole, steps = None, f.has(sp.Abs, sp.sign, sp.Piecewise, sp.floor, sp.ceiling, sp.Max, sp.Min)
            for a in front.antiderivative(f, x, c, assume, want=1):
                if a.expr.has(sp.Integral):
                    info['why'] = 'not found'
                    continue
                F = a.expr
                if steps:
                    F = smooth.joined(F, f, x, assume, c) if smooth.fine(F, f, x, assume) and smooth.holds(F, f, x, assume) else None
                    if F is None:
                        whole = a.expr if smooth.fine(a.expr, f, x, assume) else None
                        continue
                F = smooth.best(F, f, x, assume, c)
                info['by'] = a.by
                return {'F': lang.show(F)}
            if steps:
                def anti(g):
                    r = front.antiderivative(g, x, c, assume, want=1)
                    return smooth.best(r[0].expr, g, x, assume, c) if r and not r[0].expr.has(sp.Integral) else None
                F = smooth.corners(f, x, assume, c, anti)
                if F is not None and smooth.fine(F, f, x, assume):
                    info['by'] = 'corners'
                    return {'F': lang.show(F)}
                if whole is not None:
                    info['by'] = 'signs'
                    return {'F': lang.show(whole)}
            info['why'] = 'not found' if c.left() > 0 else 'time'
    except ck.Timeout:
        info['why'] = 'time'
    return None


def antiderivative(f, x, clock=None, assume=None, want=1, who=None, **hints):
    from . import old
    out = []
    assume = _assume[0] if assume is None else assume
    for e in _engine[0].split('+'):
        if e == 'new':
            out += old.new(f, x, clock, assume, want, who, hints)
        else:
            out += old.old(f, x, clock, assume, want, who, hints)
            if not out and e == 'shared':
                out += old.shared(f, x, clock, assume, want, who, hints)
        if out:
            break
    return out
