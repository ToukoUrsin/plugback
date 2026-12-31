"""Order of attack for one problem."""
import os, time
import sympy as sp
from ..lang import rename
from .tools import *
DBG = bool(os.environ.get('ODE2_DEBUG'))
T0 = time.time()
def say(*a):
    if DBG: print(round(time.time()-T0, 1), *a, flush=True)

class Done(Exception): pass

def run(pr, end):
    if pr.get('type') == 'system':
        from . import systems; return systems.run(pr, end)
    fn, vn = pr['function'], pr['variable']
    fs = tuple(pr.get('functions') or ())
    e = parse(pr['equation'], (fn,)+fs)
    X, F = sp.Symbol(vn), sp.Function(fn); n = max([d.derivative_count for d in e.atoms(sp.Derivative) if d.expr == F(X)] or [0])
    if n < 2: return None
    ren = {s: sp.Symbol('par_'+s.name) for s in e.free_symbols if s != X and s.name in ('x', 'y', 'C1', 'C2', 'C3', 'C4', 'r_', 's_', 'q_')}
    e = e.subs(ren)
    for k in range(n, 0, -1): e = e.subs(sp.Derivative(F(X), (X, k)) if k > 1 else sp.Derivative(F(X), X), Y[k])
    e = e.subs(F(X), y).subs(X, x)
    params = sorted(e.free_symbols-{x}-set(Y), key=str)
    if zero(sp.diff(sp.diff(e, y), y)) is True and all(zero(sp.diff(e, a, b)) is True for a in Y[:n+1] for b in Y[:n+1]): return None      # linear
    back_ = {v: k for k, v in ren.items()}
    def give(sols):
        S = []
        for s in sols:
            d = {'kind': s['kind']}
            for k in ('y', 'x', 'relation'):
                if k in s:
                    d[k] = show(rename(s[k], {**back_, x: X, y: F(X)} if s['kind'] != 'parametric' else back_), bool(fs))
            S.append(d)
        return {'solutions': S}
    A = Attack(e, n, params, pr.get('assume') or {}, end, bool(fs))
    if pr.get('conditions'):
        from . import ivp
        c = ivp.read(pr['conditions'], fn, ren, n)
        if not c: return None
        A.params = sorted(set(params) | (set().union(*[sp.sympify(t).free_symbols for t in [c[0]]+c[1]])), key=str)
        if n == 2 and not fs:                                    # y'' = g(y): written down from the start values
            from . import orbit
            from .. import follow
            co = sp.diff(e, Y[2]); g = tryit(3, lambda: sp.simplify(-e.subs(Y[2], 0)/co))
            if co != 0 and not co.has(Y[2]) and g is not None and not g.has(x, Y[1]) and g.has(y):
                for t in tryit(12, orbit.solve, g, y, x, c[0], *c[1]) or []:
                    if isinstance(t, tuple): r = give([{'kind': 'parametric', 'x': t[1], 'y': t[2]}])
                    elif t.has(sp.nan, sp.zoo, sp.oo): continue
                    else: r = give([{'kind': 'explicit', 'y': t}])
                    if follow.along(pr, r['solutions'][0], 8).state == 'true': return {**r, 'method': 'orbit'}
        A.keep = True; A.found = None; A.go = A.go
        def want(g): A.found = A.found or tryit(15, ivp.impose, A, g, *c); return bool(A.found)
        A.want = want; g = A.go()
        if g and not A.found: want(g)
        return give(A.found) if A.found else None
    sols = A.go()
    return give(sols) if sols else None

class Attack:
    def __init__(s, e, n, params, assume, end, arb=False):
        s.e, s.n, s.params, s.assume, s.end, s.arb = e, n, params, assume, end, arb
    def go(s):
        from . import order2, higher
        if s.n == 2: return order2.attack(s)
        return higher.attack(s)
