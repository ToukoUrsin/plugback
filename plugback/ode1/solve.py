"""First-order equations: one sequence of methods, chosen by the kind of the equation, cheapest first.

run(problem, seconds, log) -> {"solutions": [...], "method": which step found it} or None. Kinds:
    start values                         start.py: a first integral through the point, y isolated where that is possible
    y' = f(x, y)                         the steps of EXPLICIT below
    several slopes, higher degree in y'  symmetry/implicit.py; its branches y' = f_i use the same steps
The methods themselves (sources there): symmetry/explicit.py coordinates, linear symmetries; symmetry/darboux.py first integrals;
classes/ Lie-Scheffers, Riccati, Chini, Abel; riccati.py Riccati through plugback/linear.
Every step has its own limit of time; the log says for each what it took and gave (+ answer, - none, ! out of time)."""
import re
import time

import sympy as sp

from . import riccati, start
from .classes import solve as C
from .symmetry import affine, core, darboux, explicit, implicit, integ
from .symmetry import solve as S

LONGEST = 50.0


class Steps:
    """what was tried, for the trace"""
    def __init__(self):
        self.done, self.whole = [], set()           # whole: steps that came to an end by themselves

    def __call__(self, name, sec, fn):
        """fn() with a limit; anything that goes wrong in one step is a "none" """
        if core.left() < .3:
            return None
        t, box = time.time(), []
        try:
            with core.limit(min(sec, core.left())):
                box.append(fn())
        except core.Timeout:
            if core.left() <= .05:
                self.done.append('%s %.1f!' % (name, time.time() - t))
                raise
        except (Exception, RecursionError, MemoryError) as e:
            self.done.append('%s %.1f?%s' % (name, time.time() - t, type(e).__name__))
            return None
        r = box[0] if box else None
        if box and time.time() - t < .9*sec:
            self.whole.add(name)
        self.done.append('%s %.1f%s' % (name, time.time() - t, '!' if not box else '-' if r is None else '+'))
        return r

    def __str__(self):
        return ' '.join(self.done)


def one_slope(problem, P, G, f, native, back, steps, log):
    """y' = f(x, y): text of the general solution. G: the factor of the equation that gives f; names of symmetry/ (real symbols); native: the same right side in the names of classes/"""
    x, y, p = P.x, P.y, P.p
    ass = problem.get('assume') or {}

    def sym(method):
        def go():
            I = explicit.solve_branch(f, x, y, log, [method])
            if I is None:
                return None
            s = [implicit.Sol('I', I)]
            if implicit.has_undone(s[0]) or not implicit.test_implicit(G, x, y, p, s, log=log):
                return None
            return S.text(s, P)
        return go

    def cls(which):
        def go():
            B = C.Branch(native, ass, min(core.left(), 25))
            Phi = which(B)
            return None if Phi is None else C.finish(problem, native, Phi, back, ass)
        return go
    quick = lambda g, a, b, l: explicit.solve_quadrant(g, a, b, l, quick=True)
    short = lambda g, a, b, l: darboux.solve_darboux(g, a, b, l, 6)
    long_ = lambda g, a, b, l: darboux.solve_darboux(g, a, b, l, 16)
    rough = native is None or native.has(sp.Abs, sp.sign)
    kind = shape(native) if native is not None else ''
    ok = native is not None and not rough
    roots = ok and any(not q.exp.is_Integer and q.has(C.X, C.Y) for q in native.atoms(sp.Pow))
    M = {'coords': sym(quick), 'classes': cls(lambda B: B.view(native, C.X, C.Y, False)), 'linear2': lambda: riccati.through_linear(problem, native, back, log),
         'darboux': sym(short), 'swapped': cls(lambda B: B.swapped()), 'root': sym(explicit.solve_rationalized), 'pairs': sym(explicit.solve_quadrant), 'affine': sym(affine.solve_affine),
         'unknown': cls(lambda B: B.unknowns()), 'quadrants': cls(lambda B: B.quadrants()), 'darboux2': sym(long_)}
    # first everything with little time, then what did not come to an end, with more
    if kind == 'linear':
        L = 'coords 3, classes 6, root 3, coords 8'
    elif kind == 'riccati':
        L = 'coords 3, classes 6, linear2 6, darboux 5, swapped 3, classes 14, linear2 10, darboux2 8'
    elif kind == 'polynomial':
        L = 'coords 3, classes 8, darboux 5, swapped 5, unknown 4, classes 16, darboux2 8'
    else:
        L = 'coords 3, affine 4, classes 6, darboux 5, swapped 5, root 8, unknown 6, coords 9, classes 10, swapped 14, pairs 9, darboux2 12' + (', quadrants 12' if roots else '')
        if ok and shape(turned(native)):            # x(y) is the simpler unknown
            L = L.replace('classes 6, darboux 5, swapped 5', 'swapped 7, classes 6, darboux 5')
    if native is None or rough:
        L = ', '.join(q for q in L.replace('classes 6', 'quadrants 20').split(', ') if q.split()[0] not in ('classes', 'swapped', 'unknown', 'linear2') and (native is not None or 'quadrants' not in q))
    for q in L.split(', '):
        name, sec = q.split()[0], int(q.split()[1])
        if name not in steps.whole:
            r = steps(name, sec, M[name])
            if r and kind == 'riccati' and name != 'linear2' and re.search(r'\b(bessel[jyik]|hankel[12]|whittaker[mw]|hyperu|hyp1f1)\(', str(r)):
                q = steps('linear2', 8, M['linear2'])          # functions that go through the points where these end
                if q and not re.search(r'\b(bessel[jyik]|hankel[12]|whittaker[mw]|hyperu)\(', str(q)):
                    return q
            if r:
                return r
            if riccati.wordless and kind == 'riccati':
                log.append(('solved, but not in words of the language', riccati.wordless[0]))
                return None
    return None


def turned(f):
    """the equation for x(y)"""
    return (1/f).subs({C.X: C.Y, C.Y: C.X}, simultaneous=True)


def shape(f):
    """by the degree in y: linear, riccati, polynomial, or nothing"""
    y = C.Y
    n, d = sp.fraction(sp.together(f))
    if d.has(y) or not n.is_polynomial(y):
        return ''
    k = sp.degree(sp.expand(n), y)
    return 'linear' if k < 2 else 'riccati' if k == 2 else 'polynomial'


def ode(problem, P, steps, log):
    p = P.p
    fs, poly = implicit.factors_in_p(P.F, p)
    if poly and len(fs) == 1 and sp.degree(fs[0], p) == 1:
        f = implicit.explicit_branches(fs[0], p, True)[0]
        b = steps('read', 5, lambda: C.branches(problem))
        native, back = (b[0][0], b[1]) if b and len(b[0]) == 1 else (None, None)
        return one_slope(problem, P, fs[0], f, native, back, steps, log)
    r = steps('implicit', 48, lambda: implicit.solve_all(P, log))
    if r and not any(implicit.has_undone(s) for s in r):
        try:
            return S.text(r, P)
        except core.Unprintable as e:
            log.append(('no text', str(e)))
    b = steps('read', 5, lambda: C.branches(problem))
    if not b or len(b[0]) < 1:
        return None
    a = steps('branches', 12, lambda: C.all_branches(problem, *b, core.left() - .5))
    return a['solutions'] if a else None


def run(problem, seconds, log=None):
    if problem.get('type') not in (None, 'ode', 'ivp') or problem.get('order') not in (1, None):
        return None
    log = [] if log is None else log
    sec, steps = min(LONGEST, seconds - .7), Steps()
    core.set_deadline(sec)
    implicit.stages.clear()
    riccati.wordless.clear()
    out = None
    try:
        with core.limit(sec):
            P = S.read_problem(problem)
            out = start.solve(problem, P, steps, log) if problem.get('type') == 'ivp' else ode(problem, P, steps, log)
    except core.Timeout:
        steps.done.append('time')
    except core.Unparsable:
        return None
    finally:
        integ.FR.stop()
        if implicit.stages:
            steps.done.append('[%s]' % ', '.join(implicit.stages))
        log.append(str(steps))
    if not out or any(len(str(o)) > 60000 for o in out):
        return None
    return {'solutions': out, 'method': str(steps)}


def reset():
    S.clear()
    C.clear()
