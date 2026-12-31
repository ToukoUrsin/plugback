"""The integrators of the four parts behind integ.antiderivative, and the way of a new answer into a part.

Each part keeps its own rules and its own numeric test until the new integrator has passed; nothing outside this file calls them."""
import time
import sympy as sp
from ._order import srt
from sympy.core.function import AppliedUndef
from .. import clock as ck
from .. import fricas, lang
from . import Anti, EVERYWHERE, LOCAL, UNTESTED

BAD = (sp.nan, sp.zoo, sp.oo, sp.Integral, sp.Piecewise)


# ---------------------------------------------------------------- one old integrator for each part
def _linear(f, x, sec, hints):
    """FriCAS' list and the few rules of linear/rules.py; the caller tests"""
    from ..linear import fric, rules
    g = None
    try:
        g = rules.gamma_rule(f, x)
    except Exception:
        pass
    r = fric.integrate(f, x, sec if g is None else 3)
    if g is not None:
        r = [g] + r
    elif not r:
        r = list(rules.extra(f, x))
    return [Anti(sp.sympify(a), 'linear', UNTESTED) for a in r]


def _order2(f, x, sec, hints):
    from ..order2 import tools
    real = hints.get('real', True)
    r = tools._int(f, x, sec, real)
    return [] if r is None else [Anti(r, 'order2', EVERYWHERE if real else UNTESTED)]


def _symmetry(f, x, sec, hints):
    from ..ode1.symmetry import integ
    r = integ._integrate(f, x, sec)
    return [] if r is None else [Anti(r, 'symmetry', UNTESTED)]


def _classes(f, x, sec, hints):
    from ..ode1.classes import integ
    r = integ._integrate(f, x, sec)
    return [] if r is None else [Anti(r, 'classes', EVERYWHERE)]


OLD = {'linear': _linear, 'order2': _order2, 'symmetry': _symmetry, 'classes': _classes}


def old(f, x, clock, assume, want, who, hints):
    if who is None:
        return shared(f, x, clock, assume, want, who, hints)
    return OLD[who](f, x, ck.seconds(clock), hints)


# ---------------------------------------------------------------- an answer from elsewhere enters a part: its heads, its test
def _to_linear(F, f, x, where, hints):
    return F


def _to_order2(F, f, x, where, hints):
    from ..order2 import tools
    good, bad, fails = tools.tryit(4, tools.real_ok, F, f, x, default=(0, 1, []))
    if good and not bad:
        return F
    if fails and all(abs(abs(k) - 1) < 1e-5 and abs(complex(k).imag) < 1e-5 for _, k in fails):
        tools.SIGNED.setdefault((f, x), []).append(F)       # right up to a constant sign: order2/second.py uses that
    return F if good and not hints.get('real', True) else None


def _to_symmetry(F, f, x, where, hints):
    from ..ode1.symmetry import core, integ
    if core.attempt(lambda: integ.good_antiderivative(F, f, x), 4, 0) >= .99:
        return F
    q = f / sp.diff(F, x)
    return core.LC(q) * F if core.attempt(lambda: integ.const_ratio(q, x), 3, False) else None


def _to_classes(F, f, x, where, hints):
    from ..ode1.classes import integ
    if integ._good(F, f, x):
        return F
    G = integ.quiet(lambda: F * f / sp.diff(F, x), 1)
    return G if where == LOCAL and integ._good(G, f, x) else None


ENTER = {'linear': _to_linear, 'order2': _to_order2, 'symmetry': _to_symmetry, 'classes': _to_classes}


def enter(a, f, x, who, hints):
    """Anti from elsewhere -> Anti for this part, or None"""
    try:
        F = lang.translate(a.expr, who or 'sympy')
        if F.has(*BAD):
            return None
        F = ENTER[who](F, f, x, a.where, hints) if who else F
    except (lang.Untranslatable, ValueError, TypeError, ZeroDivisionError, AttributeError, KeyError, RecursionError):
        return None
    return None if F is None else Anti(F, a.by, a.where)


# ---------------------------------------------------------------- the integrators of the other parts
class Over(Exception):
    pass


faults = []             # errors inside the new integrator
_none = set()           # integrals that nobody could do, and
_new = {}               # what the new integrator said, both for one problem


def reset():
    _none.clear()
    _new.clear()
    faults.clear()


def _split(f, x):
    c, g = sp.sympify(f).as_independent(x, as_Add=False)
    return (c, g) if g.has(x) else (sp.S.One, sp.sympify(f))


def _ask(p, f, x, sec):
    """old integrator p on a problem of another part; a real symbol where p wants one"""
    g, names = lang.translate(f, p), {}
    if p == 'symmetry':
        names = {s: sp.Dummy(s.name, real=True) for s in srt(g.free_symbols)}
    else:
        names = {s: sp.Dummy(s.name) for s in srt(g.free_symbols) if s.is_real}
    g, v, back = g.xreplace(names), names.get(x, x), {b: a for a, b in names.items()}
    if p == 'symmetry':
        from ..ode1.symmetry import core
        keep = core._dead[0]
        core.set_deadline(sec)
    try:
        with ck.limit(sec, Over):
            return [Anti(a.expr.xreplace(back), a.by, a.where) for a in OLD[p](g, v, sec, {})]
    finally:
        if p == 'symmetry':
            core._dead[0] = keep


def shared(f, x, clock, assume, want, who, hints):
    """what the others know; FriCAS was asked already"""
    f = sp.sympify(f)
    if f.atoms(AppliedUndef) and any(not a.func.__name__.startswith('sf_') for a in f.atoms(AppliedUndef)) or f.has(sp.Integral):
        return []
    k = (_split(f, x)[1], x, who)
    if k in _none:
        return []
    c, out = ck.Clock(min(ck.seconds(clock), 9)), []
    from . import engine, use
    before = engine()
    use('old')          # inside, every part asks only itself
    try:
        out = _others(f, x, c, want, who, hints)
    finally:
        use(before)
    if not out:
        _none.add(k)
    return out


def _others(f, x, c, want, who, hints):
    out = []
    with fricas.pause(who is not None):
        for p in ('symmetry', 'classes', 'order2', 'linear'):
            if p == who or c.left() < .3:
                continue
            try:
                r = _ask(p, f, x, c.left())
            except ck.Timeout:
                raise
            except Over:
                continue
            except Exception:
                continue
            for a in r:
                b = enter(a, f, x, who, hints)
                if b is not None:
                    out.append(b)
            if out:
                break
    return out


# ---------------------------------------------------------------- the new integrator
def new(f, x, clock, assume, want, who, hints):
    """integ/front.py; it speaks SymPy's heads"""
    from . import front
    f = sp.sympify(f)
    try:
        g = lang.translate(f, 'sympy')
    except lang.Untranslatable:
        return []
    k, g = _split(g, x)
    if (g, x, want) not in _new:
        _new[g, x, want] = []
        _new[g, x, want] = _front(front, g, x, ck.Clock(ck.seconds(clock)), assume, want)
    out = []
    for a in _new[g, x, want]:
        b = enter(Anti(k * a.expr, a.by, a.where), f, x, who, hints)
        if b is not None:
            out.append(b)
    return out


def _front(front, g, x, c, assume, want):
    try:
        with ck.limit(c.left(), Over):
            return list(front.antiderivative(g, x, c, assume, want))
    except Over:
        return []
    except ck.Timeout:              # a limit of the caller
        raise
    except Exception as e:          # a fault in there must not end the part that asks
        faults.append('%s: %s' % (type(e).__name__, str(e)[:120]))
        return []
