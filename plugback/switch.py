"""Where a right side jumps or has a corner: |g|, sign(g), piecewise, floor, ceiling, roots of squares, atan(tan(g)) and their relatives.

    normal(e)            one language for them: sqrt(g^2) = |g|, atan(tan(u)) = u - pi floor(u/pi + 1/2) (DLMF 4.23(iv)), asin(sin(u)), acos(cos(u)) by |..|
    switches(e)          [(kind, g)]: a jump or corner can only be where g = 0 or infinite ("zero") or where g is a whole number ("int")
    marks(e, x, args)    -> fn(values, lo, hi) -> the places as doubles, found by looking at every g on a fine grid, whatever the solution does
    places(e, x, at)     the same places as exact numbers, in order
    cell(e, at)          e without jumps, as it is around the point at"""
import math

import mpmath as mp
import sympy as sp

from .nums import ERR, flam

TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
STEP = (sp.Abs, sp.sign, sp.Piecewise, sp.floor, sp.ceiling)
H = sp.S.Half


def _sq(f, g):
    """f(u)^2 -> g(u)"""
    return lambda t: t.is_Pow and t.exp == 2 and isinstance(t.base, f), lambda t: g(t.base.args[0])


SQUARES = [_sq(sp.cos, lambda u: 1 - sp.sin(u) ** 2), _sq(sp.sin, lambda u: 1 - sp.cos(u) ** 2), _sq(sp.tan, lambda u: sp.cos(u) ** -2 - 1), _sq(sp.cot, lambda u: sp.sin(u) ** -2 - 1),
           _sq(sp.sec, lambda u: sp.tan(u) ** 2 + 1), _sq(sp.csc, lambda u: sp.cot(u) ** 2 + 1), _sq(sp.cosh, lambda u: 1 + sp.sinh(u) ** 2), _sq(sp.sinh, lambda u: sp.cosh(u) ** 2 - 1),
           (sp.cos, lambda u: 1 - 2 * sp.sin(u / 2) ** 2), (sp.cos, lambda u: 2 * sp.cos(u / 2) ** 2 - 1), (sp.sin, lambda u: 2 * sp.cos(u / 2 - sp.pi / 4) ** 2 - 1), (sp.sin, lambda u: 1 - 2 * sp.sin(u / 2 - sp.pi / 4) ** 2)]


class Unclear(Exception):
    """no exact place, or a value that lies on a jump"""


def flatten(e):
    """roots of squares are absolute values"""
    from .steady import attempt

    def f(t):
        b, q = t.as_base_exp()
        if not (q.is_Rational and q.q == 2):
            return t

        def split(b):
            c, fs = 1, 1
            for z in sp.Mul.make_args(sp.factor(b)):
                u, k = z.as_base_exp()
                if k.is_Integer and k % 2 == 0 and u.free_symbols:
                    fs *= sp.Abs(u) ** (k // 2)
                else:
                    c *= z
            return fs ** (2 * q) * c ** q if fs != 1 else None
        r = split(b)
        if r is None and b.has(*TRIG, sp.sinh, sp.cosh, sp.tanh):
            for g in (lambda: attempt(lambda: sp.trigsimp(b), 1, b), *(lambda h=h: b.replace(*h) for h in SQUARES)):
                z = g()
                if z != b:
                    r = split(z)
                if r is not None:
                    break
        return t if r is None else r
    return e.replace(lambda t: t.is_Pow and not isinstance(t, sp.exp), f)


def saws(e):
    """atan(tan(u)) and the like as formulas in u"""
    def f(t):
        a = t.args[0]
        u = a.args[0] if a.args else None
        if isinstance(t, sp.atan) and isinstance(a, sp.tan):
            return u - sp.pi * sp.floor(u / sp.pi + H)
        if isinstance(t, sp.acos) and isinstance(a, sp.cos):
            return sp.Abs(u - 2 * sp.pi * sp.floor(u / (2 * sp.pi) + H))
        if isinstance(t, sp.asin) and isinstance(a, sp.sin):
            u = u - sp.pi / 2
            return sp.pi / 2 - sp.Abs(u - 2 * sp.pi * sp.floor(u / (2 * sp.pi) + H))
        return t
    return e.replace(lambda t: isinstance(t, (sp.atan, sp.asin, sp.acos)), f)


def signs(e):
    """(-1)^floor(u) = 1 - 2 (floor(u) mod 2)"""
    def g(u):
        return 1 - 2 * sp.floor(u) + 4 * sp.floor(u / 2)
    e = e.replace(lambda t: t.is_Pow and t.base == -1 and isinstance(t.exp, sp.floor), lambda t: g(t.exp.args[0]))
    return e.replace(lambda t: isinstance(t, sp.cos) and isinstance(sp.expand(t.args[0] / sp.pi), sp.floor), lambda t: g(sp.expand(t.args[0] / sp.pi).args[0]))


def quotients(e):
    """|u|/u = u/|u| = sign(u)"""
    def f(t):
        d = t.as_powers_dict()
        for a in [b for b in d if isinstance(b, sp.Abs)]:
            u = a.args[0]
            for b in list(d):
                r = sp.cancel(b / u) if b != a and b.is_commutative else sp.S.Zero
                if r.is_number and r.is_real and r != 0 and d[b] == -d[a] and abs(d[a]) == 1:
                    return t / (a ** d[a] * b ** d[b]) * r ** d[b] * sp.sign(u)
        return t
    return e.replace(lambda t: t.is_Mul and t.has(sp.Abs), f)


def normal(e):
    e = e.replace(sp.ITE, lambda c, a, b: sp.Or(sp.And(c, a), sp.And(sp.Not(c), b)))
    return quotients(signs(saws(flatten(e))))


def stepped(e):
    return bool(e.atoms(*STEP))


def switches(e, soft=False):
    """soft: also places where tan and its relatives have no value although the equation may go on harmlessly"""
    out = []
    for t in sp.preorder_traversal(e):
        if isinstance(t, (sp.Abs, sp.sign)):
            out.append(('zero', t.args[0]))
        elif isinstance(t, (sp.floor, sp.ceiling)):
            out.append(('int', t.args[0]))
        elif isinstance(t, sp.Piecewise):
            for _, c in t.args:
                out += [('zero', r.lhs - r.rhs) for r in c.atoms(sp.core.relational.Relational)]
        elif soft and isinstance(t, (sp.tan, sp.sec)):
            out.append(('zero', sp.cos(t.args[0])))
        elif soft and isinstance(t, (sp.cot, sp.csc)):
            out.append(('zero', sp.sin(t.args[0])))
    return [q for q in dict.fromkeys(out) if q[1].free_symbols]


# ---------------------------------------------------------------- by numbers
def frequency(e, x):
    """the largest factor of x inside a trigonometric function or a floor, letters taken as 3"""
    w = 1.0
    for t in e.atoms(*TRIG, sp.floor, sp.ceiling):
        try:
            d = sp.diff(t.args[0], x)
            w = max(w, abs(float(d.subs({s: 3 for s in d.free_symbols}))))
        except (TypeError, ValueError):
            pass
    return min(w, 40.0)


def marks(e, x, args):
    """fn(values of args, lo, hi) -> places; only those g that hold x and nothing else that moves"""
    S = [(k, g) for k, g in switches(flatten(e), True) if g.has(x) and not g.free_symbols - {x} - set(args)]
    S += [('zero', sp.cos(t.args[0].args[0]) if not isinstance(t, sp.acos) else sp.sin(t.args[0].args[0])) for t in e.atoms(sp.atan, sp.asin, sp.acos)
          if isinstance(t.args[0], (sp.tan, sp.sin, sp.cos)) and t.has(x) and not t.free_symbols - {x} - set(args)]
    S = list(dict.fromkeys(S))
    if not S:
        return None
    fs = [(k, flam([x] + list(args), g)) for k, g in S]
    w = frequency(e, x)

    def val(f, X, pv):
        try:
            v = f(X, *pv)
        except ERR:
            return None
        if isinstance(v, complex):
            if abs(v.imag) > 1e-9 * (1 + abs(v)):
                return None
            v = v.real
        v = float(v)
        return v if v - v == 0 else None

    def fn(pv, lo, hi):
        out, pv = [], [float(v) for v in pv]
        n = int(min(12000, max(400, (hi - lo) * 12 * w)))
        for kind, f in fs:
            key = (lambda v: v > 0) if kind == 'zero' else math.floor
            last, X0 = None, None
            for i in range(n + 1):
                X = lo + (hi - lo) * i / n + 1.234e-7
                v = val(f, X, pv)
                if v is not None and last is not None and key(v) != key(last):
                    todo = [(X0, last, X, v)]
                    while todo and len(out) < 4000:
                        a, va, b, vb = todo.pop()
                        for _ in range(70):
                            m = (a + b) / 2
                            if m in (a, b):
                                break
                            vm = val(f, m, pv)
                            if vm is None:
                                break
                            if key(vm) == key(va):
                                a, va = m, vm
                            elif key(vm) == key(vb):
                                b, vb = m, vm
                            else:
                                todo.append((m, vm, b, vb))
                                b, vb = m, vm
                        out.append((a + b) / 2)
                last, X0 = v, X
        out.sort()
        return [t for i, t in enumerate(out) if not i or t - out[i - 1] > 1e-9 * (1 + abs(t))]
    return fn


# ---------------------------------------------------------------- one side of a jump
def number(e, at):
    v = sp.N(e.subs(at), 30)
    if not v.is_number or not v.is_real or v.has(sp.nan, sp.zoo, sp.oo):
        v = sp.N(sp.re(v), 30) if v.is_number and abs(sp.im(v)) < 1e-20 else None
        if v is None:
            raise Unclear('no value')
    return v


def holds(c, at):
    if c in (True, sp.S.true):
        return True
    if c in (False, sp.S.false):
        return False
    if isinstance(c, sp.And):
        return all(holds(a, at) for a in c.args)
    if isinstance(c, sp.Or):
        return any(holds(a, at) for a in c.args)
    if isinstance(c, sp.Not):
        return not holds(c.args[0], at)
    d = number(cell(c.lhs - c.rhs, at), at)
    if isinstance(c, sp.Eq):
        return False
    if isinstance(c, sp.Ne):
        return True
    if abs(d) < 1e-18:
        raise Unclear('on a jump')
    return (d > 0) == (c.rel_op in ('>', '>='))


def cell(e, at):
    if not e.args or not e.atoms(*STEP):
        return e
    if isinstance(e, sp.Piecewise):
        for v, c in e.args:
            if holds(c, at):
                return cell(v, at)
        raise Unclear('no piece')
    a = [cell(t, at) for t in e.args]
    if isinstance(e, (sp.Abs, sp.sign, sp.floor, sp.ceiling)):
        g = a[0]
        if not g.free_symbols:
            return e.func(g)
        v = number(g, at)
        if isinstance(e, (sp.Abs, sp.sign)):
            if abs(v) < 1e-18:
                raise Unclear('on a jump')
            s = 1 if v > 0 else -1
            return s * g if isinstance(e, sp.Abs) else sp.Integer(s)
        k = sp.floor(v)
        if min(v - k, k + 1 - v) < 1e-18:
            raise Unclear('on a jump')
        return k + (1 if isinstance(e, sp.ceiling) else 0)
    return e.func(*a)


# ---------------------------------------------------------------- exact places
def linear(u, x):
    a = sp.diff(u, x)
    return None if a.has(x) or a == 0 else (a, sp.expand(u - a * x))


def family(u, vals, period, x, at, lo, hi):
    """x with u(x) = v + k period, u linear in x"""
    q = linear(u, x)
    if q is None:
        raise Unclear('angle')
    if lo is None:
        raise Unclear('endless')
    a, b = q
    out = []
    n = float(number(a, at))
    for v in vals:
        s, t = sorted(float(number((a * z + b - v) / period, at)) for z in (sp.Float(lo), sp.Float(hi)))
        if t - s > 400:
            raise Unclear('too many')
        out += [sp.simplify((v + k * period - b) / a) for k in range(math.floor(s) - 1, math.ceil(t) + 2)]
    return out


def zeros(g, x, at, lo=None, hi=None):
    """real zeros and poles of g in (lo, hi) as exact numbers; Unclear when that is not possible"""
    out = []
    n, d = sp.fraction(sp.together(g))
    for q in (n, d):
        for f in sp.Mul.make_args(sp.factor(q)):
            f = f.as_base_exp()[0] if f.is_Pow and not isinstance(f, sp.exp) else f
            if f.has(x) and not isinstance(f, sp.exp):
                out += _zeros(f, x, at, lo, hi)
    good = []
    for r in out:
        v = sp.N(r.subs(at), 30)
        if not v.is_number or abs(sp.im(v)) > 1e-18:
            continue
        v = float(sp.re(v))
        if (lo is None or lo - 1e-12 < v < hi + 1e-12) and not any(abs(v - w) < 1e-11 * (1 + abs(v)) for w, _ in good):
            good.append((v, r))
    return [r for _, r in sorted(good, key=lambda t: t[0])]


def _zeros(f, x, at, lo, hi):
    from .steady import attempt
    if f.is_polynomial(x):
        p = sp.Poly(f, x)
        r = sp.roots(p)
        if sum(r.values()) != p.degree():
            if p.free_symbols_in_domain:
                raise Unclear('roots')
            return [t for t in p.real_roots()]
        return list(r)
    T = [t for t in f.atoms(*TRIG) if t.has(x)]
    if T and not f.xreplace({t: sp.Dummy() for t in T}).has(x):
        w = sp.Dummy('w')
        if len(T) == 1:
            t = T[0]
            g = sp.numer(sp.together(f.xreplace({t: w})))
            out = []
            u = t.args[0]
            if isinstance(t, (sp.sec, sp.csc, sp.cot)):
                k = {sp.sec: sp.cos, sp.csc: sp.sin, sp.cot: sp.tan}[t.func]
                g, t = sp.numer(sp.together(g.subs(w, 1 / w))), k(u)
                g0 = {sp.cos: sp.pi / 2, sp.sin: 0, sp.tan: 0}[t.func]
                out += family(u, [sp.sympify(g0)], sp.pi, x, at, lo, hi)
            if isinstance(t, sp.tan):
                out += family(u, [sp.pi / 2], sp.pi, x, at, lo, hi)
            if g.has(w):
                for s in sp.roots(sp.Poly(g, w)):
                    v = sp.N(s.subs(at), 30)
                    if abs(sp.im(v)) > 1e-18:
                        continue
                    v = sp.re(v)
                    if isinstance(t, sp.tan):
                        out += family(u, [sp.atan(s)], sp.pi, x, at, lo, hi)
                    elif abs(v) <= 1 + sp.Float('1e-20'):
                        out += family(u, [sp.asin(s), sp.pi - sp.asin(s)] if isinstance(t, sp.sin) else [sp.acos(s), -sp.acos(s)], 2 * sp.pi, x, at, lo, hi)
            return out
        if len(T) == 2 and {t.func for t in T} == {sp.sin, sp.cos} and sp.expand(T[0].args[0] - T[1].args[0]) == 0:
            s, c = (T[0], T[1]) if isinstance(T[0], sp.sin) else (T[1], T[0])
            g = sp.expand(f)
            a, b = g.coeff(s, 1), g.coeff(c, 1)
            r = sp.expand(g - a * s - b * c)
            if not (a.has(*TRIG) or b.has(*TRIG) or r.has(*TRIG)):
                if r == 0:
                    return family(s.args[0], [sp.atan(-b / a)], sp.pi, x, at, lo, hi)
                R, p = sp.sqrt(a ** 2 + b ** 2), sp.atan2(b, a)         # a sin u + b cos u = R sin(u + p)
                if abs(float(number(r / R, at))) > 1:
                    return []
                return family(s.args[0], [sp.asin(-r / R) - p, sp.pi - sp.asin(-r / R) - p], 2 * sp.pi, x, at, lo, hi)
        raise Unclear('angles')
    if T:
        raise Unclear('mixed')
    r = attempt(lambda: sp.solve(f, x), 2)
    if r is None:
        raise Unclear('solve')
    return [t for t in r if not t.has(x)]


def endless(e, x):
    """can there be infinitely many places?"""
    return any(k == 'int' or g.has(*TRIG) for k, g in switches(e) if g.has(x))


def places(e, x, at, lo=None, hi=None):
    """exact places in order; at: numbers for the letters; lo, hi: doubles, needed when there may be infinitely many"""
    S = sorted([q for q in switches(e) if q[1].has(x)], key=lambda q: len(q[1].atoms(*STEP)))
    P = []

    def num(r):
        return float(sp.N(r.subs(at), 25))

    def add(rs):
        for r in rs:
            v = num(r)
            if not any(abs(v - w) < 1e-10 * (1 + abs(v)) for w, _ in P):
                P.append((v, r))
        P.sort(key=lambda t: t[0])
    for kind, g in S:
        if g.atoms(*STEP):
            v = [t for t, _ in P]
            ends = [v[0] - 1 if lo is None and v else lo] + v + [v[-1] + 1 if hi is None and v else hi]
            for i in range(len(ends) - 1):
                a, b = ends[i], ends[i + 1]
                if a is None or b is None or b - a < 1e-10:
                    continue
                q = cell(g, {**at, x: sp.Float((a + b) / 2, 20)})
                l, h = (None if lo is None and i == 0 else a), (None if hi is None and i == len(ends) - 2 else b)
                got = _all(kind, q, x, at, l if l is not None else (None if h is None else -1e9), h if h is not None else (None if l is None else 1e9))
                add([r for r in got if (l is None or num(r) > l) and (h is None or num(r) < h)])
        else:
            add(_all(kind, g, x, at, lo, hi))
    # only where something changes
    out, v = [], [t for t, _ in P]
    for i, (t, r) in enumerate(P):
        a = min(.0123, (t - v[i - 1]) / 2 if i else 1)          # just beside: behind the last one there may be more
        b = min(.0123, (v[i + 1] - t) / 2 if i + 1 < len(v) else 1)
        l, h = [cell(e, {**at, x: sp.Float(q, 20)}) for q in (t - a, t + b)]
        if l != h:
            out.append(r)
    return out


def _all(kind, g, x, at, lo, hi):
    if not g.has(x):
        return []
    if kind == 'zero':
        return zeros(g, x, at, lo, hi)
    if lo is None:
        raise Unclear('endless')
    vs = []
    for i in range(201):
        try:
            vs.append(float(number(g, {**at, x: sp.Float(lo + (hi - lo) * i / 200, 20)})))
        except Unclear:
            pass
    if not vs or max(vs) - min(vs) > 300:
        raise Unclear('too many')
    out = []
    for n in range(math.floor(min(vs)), math.ceil(max(vs)) + 1):
        out += zeros(g - n, x, at, lo, hi)
    return out
