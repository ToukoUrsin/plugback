"""Point changes of variable and linear equations of order two (via FriCAS, SymPy)."""
import sympy as sp
from .tools import *
from .. import clock
import time
u_ = sp.Symbol('u_', positive=True)                     # a branch is chosen here; the final test covers every sign

def change_y(w, U):
    """u = U(x,y), x kept: returns w1(x,u,p) with u named y again, and U"""
    ys = solve_for(U-u_, y, 3)
    if not ys: return None
    Yy = min(ys, key=size); Ux, Uy = sp.diff(U, x), sp.diff(U, y)
    P0 = (p-Ux)/Uy
    D = sp.diff(U, x, 2)+2*sp.diff(U, x, y)*P0+sp.diff(U, y, 2)*P0**2+Uy*w.subs(p, P0)
    D = sp.expand_log(D.subs(y, Yy), force=True)
    for f_, g_ in ((sp.atan, sp.tan), (sp.asin, sp.sin), (sp.acos, sp.cos), (sp.log, sp.exp), (sp.asinh, sp.sinh), (sp.atanh, sp.tanh)):
        D = D.replace(lambda e: isinstance(e, f_) and isinstance(e.args[0], g_), lambda e: e.args[0].args[0])
    w1 = nf(sp.powdenest(sp.powsimp(sp.expand(D)), force=True), 3)
    if w1.has(sp.tan, sp.cot, sp.sec, sp.sin): w1 = min([w1, tryit(3, lambda: sp.trigsimp(sp.expand(w1)), default=w1)], key=size)
    w1 = w1.subs(u_, y)
    if w1.has(sp.nan, sp.zoo, sp.oo): return None
    # check at a random point
    return w1
def change_x(w, T):
    """t = T(x), y kept"""
    xs = solve_for(T-u_, x, 3)
    if not xs: return None
    Xx = min(xs, key=size); T1, T2 = sp.diff(T, x), sp.diff(T, x, 2)      # y' = T1 v', y'' = T1^2 v''+T2 v'
    w1 = ((w.subs(p, p*T1)-T2*p)/T1**2).subs(x, Xx)
    w1 = nf(sp.powdenest(sp.powsimp(sp.expand(sp.expand_log(w1, force=True))), force=True), 3).subs(u_, x)
    return None if w1.has(sp.nan, sp.zoo, sp.oo) else w1
def swap(w):
    """x as function of y"""
    a = sp.Dummy('a'); w1 = (-p**3*w.subs(p, 1/p)).subs({x: a, y: x}, simultaneous=True).subs(a, y)
    return nf(w1, 2)
def carry(sols, T, U):
    """solutions in (t,u) back to (x,y)"""
    dT = sp.diff(T, x)+p*sp.diff(T, y); dU = sp.diff(U, x)+p*sp.diff(U, y); o = []
    for s in sols:
        f = lambda e: e.subs({x: T, y: U, p: dU/dT}, simultaneous=True)
        r = {'kind': s['kind'], 'hint': [f(h) for h in s.get('hint', [])]}
        if s['kind'] == 'explicit': r['kind'] = 'implicit'; r['relation'] = f(y-s['y'])
        elif s['kind'] == 'implicit': r['relation'] = f(s['relation'])
        else:
            z = tryit(4, sp.solve, [T-sp.Symbol('t_'), U-u_], [x, y], dict=True)
            if not z: return None
            z = [d for d in z if x in d and y in d]
            if not z: return None
            g = lambda e: e.subs({sp.Symbol('t_'): s['x'], u_: s['y']}, simultaneous=True)
            r['x'], r['y'] = g(z[0][x]), g(z[0][y])
        if any(v.has(sp.nan, sp.zoo) for k, v in r.items() if k in ('relation', 'x', 'y')): return None
        o.append(r)
    return o

def linear2(a, b, c, sec=12):
    """u''=a(x)u'+b(x)u+c(x): [u1,u2,up]"""
    f = fri(); r = None
    if f.p:
        f.raw('YY := operator(%s)' % "'YY", 3)
        E = 'D(YY(x),x,2)=(%s)*D(YY(x),x)+(%s)*YY(x)+(%s)' % (out(a), out(b), out(c))
        t = f.ask('(ss := solve(%s,YY,x); if ss case "failed" then [0::Expression Integer] else cons(ss.particular, ss.basis))' % E, sec)
        v = back(t, a.free_symbols | b.free_symbols | c.free_symbols | {x})
        if isinstance(v, list) and len(v) == 3 and all(isinstance(t, sp.Expr) or t in (0, 1) for t in v): r = [sp.sympify(v[1]), sp.sympify(v[2]), sp.sympify(v[0])]
        elif isinstance(v, list) and len(v) == 2 and v[1] != 0:           # one solution: d'Alembert's reduction of order
            u1 = sp.sympify(v[1])
            try: r = [u1, u1*INT(nf(sp.exp(INT(a, x))/u1**2, 1), x), sp.sympify(v[0])]
            except NoInt: pass
    if r is None: r = linear_n([-b, -a, sp.S.One], c, sec)
    if r is None:
        Fu = sp.Function('F_')
        s = tryit(sec, sp.dsolve, Fu(x).diff(x, 2)-a*Fu(x).diff(x)-b*Fu(x)-c, Fu(x))
        if isinstance(s, sp.Eq) and s.lhs == Fu(x) and not s.rhs.has(sp.Integral, sp.O, sp.Sum):
            k1, k2 = sp.Symbol('C1'), sp.Symbol('C2'); e = s.rhs; up = e.subs({k1: 0, k2: 0}); r = [e.subs({k1: 1, k2: 0})-up, e.subs({k1: 0, k2: 1})-up, up]
    if r is None or any(t.has(sp.Integral, sp.nan, sp.zoo, sp.O) for t in r): return None
    return r
class LinearOver(clock.Stop):
    pass


def linear_n(cs, rhs, sec):
    """plugback/linear on sum cs[k] y^(k) = rhs in x: [u1, .., un, particular] or None"""
    from .. import lang
    from ..linear.linear import solve_linear
    end = time.time()+min(sec, clock.top()-time.time() if clock.top() else sec, 50)-1
    try:
        cs = [lang.translate(e, 'linear') for e in cs]
        with clock.limit(end-time.time(), LinearOver, shield=True), clock.depth(1000), mp.workdps(15): r = solve_linear(cs, lang.translate(rhs, 'linear'), x, (), lambda: time.time() > end-.14*sec)
        return [lang.translate(e, 'order2') for e in (*r[0], r[1])] if r else None
    except LinearOver: return None
    except Exception: return None


def as_linear(w):
    """w = a(x) p + b(x) y + c(x)?"""
    if any(zero(sp.diff(w, s, t)) is not True for s, t in ((p, p), (p, y), (y, y))): return None
    from .first import pick
    a = pick(nf(sp.diff(w, p), 1), p); b = pick(nf(sp.diff(w, y), 1), y)
    if a is None or b is None: return None
    a = pick(a, y); b = pick(b, p)
    if a is None or b is None: return None
    c = pick(nf(sp.expand(w-a*p-b*y), 1), p); c = pick(c, y) if c is not None else None
    return None if c is None else (a, b, c)
