"""linear equations of order >= 2, their initial value problems and linear systems"""
import time


def run(problem, seconds, log=None):
    limit = min(float(seconds), 50.0)
    return work(problem, time.time() + limit * 0.86) if mine(problem) else None


def reset():
    _cache.clear()


def mine(p):
    """cheap test: is there a chance that this is linear of order >= 2 or a system?"""
    try:
        if 'equations' in p:
            return len(p['equations']) <= 6
        if 'equation' not in p:
            return False
        return get_linear(p) is not None
    except Exception:
        return False


_cache = {}


def get_linear(p):
    import sympy as sp
    from ..lang import parse
    key = p['equation']
    if key in _cache:
        return _cache[key]
    y, xn = p['function'], p['variable']
    x = sp.Symbol(xn)
    e = parse(p['equation'], [y], p.get('functions') or [])
    Y = sp.Function(y)
    ders = [d for d in e.atoms(sp.Derivative) if d.expr == Y(x)]
    if any(f.args != (x,) for f in e.atoms(sp.Function) if f.func == Y):
        return None
    n = max([d.variable_count[0][1] for d in ders] or [0])
    n = int(n)
    out = None
    if n >= 1:
        ds = [sp.Symbol('Y%d_' % i) for i in range(n + 1)]
        e = e.subs({sp.Derivative(Y(x), (x, i)): ds[i] for i in range(1, n + 1)}).subs(Y(x), ds[0])
        cs = [sp.diff(e, d) for d in ds]
        # linear up to a common factor
        if any(c.has(*ds) for c in cs):
            q = sp.together(e)
            num, den = sp.fraction(q)
            cs = [sp.diff(sp.expand(num), d) for d in ds]
            e = num
        if not any(c.has(*ds) for c in cs):
            rhs = -e.subs({d: 0 for d in ds})
            out = (cs, rhs, x, n)
    _cache[key] = out
    return out


def work(p, deadline):
    clock = lambda: time.time() > deadline
    if 'equations' in p:
        from . import systems
        return systems.solve_system(p, clock)
    cs, rhs, x, n = get_linear(p)
    import sympy as sp
    from .linear import solve_linear
    from ..lang import show
    if n < 2 and not p.get('conditions'):
        pass
    r = solve_linear(cs, rhs, x, p.get('functions') or [], clock, p.get('assume'))
    if r is None:
        return None
    basis, part, P = r
    if p.get('conditions'):
        from . import ivp
        return ivp.fit(p, basis, part, x, clock, cs, rhs)
    used = set()
    C = []
    k = 1
    names = {str(s) for c in cs + [rhs] for s in c.free_symbols}
    while len(C) < n:
        if 'C%d' % k in names:
            return None
        C.append(sp.Symbol('C%d' % k))
        k += 1
    txt = ' + '.join('C%d*(%s)' % (i + 1, show(b)) for i, b in enumerate(basis))
    if part != 0:
        txt += ' + ' + '(' + show(part) + ')'
    return {'solutions': [{'kind': 'explicit', 'y': txt}]}
