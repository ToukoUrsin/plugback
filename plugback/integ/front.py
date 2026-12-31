"""The one door of the integrator: antiderivative(f, x, clock, assume, want) -> list of Anti.
Order: splitting (constants, arbitrary functions, signs), own rules (rational, trig, roots, exppoly, logs), hard rules
(waves, holonomic, products, algebraic, special) when they are there, term by term, then the optional backends. Everything passes one numeric test."""
import importlib
import time
from collections import namedtuple
from math import gcd
import sympy as sp
from ._order import srt
from sympy import S
from sympy.core.function import AppliedUndef
from . import _num as N, _field, rational, roots, trig, exppoly, logs
from ._field import NoField, Slow, simple
from .rational import NotDone, Res

Anti = namedtuple('Anti', 'expr by where')
EVERY, LOCAL, UNTESTED = 'everywhere', 'locally constant factor', 'untested'
HARD = ('waves', 'holonomic', 'products', 'algebraic', 'special')
BACKENDS = ['sympy_', 'fricas']
trace = None                                    # set to a list to see what was tried


class Till:
    """a clock with an earlier end"""

    def __init__(self, clock=None, seconds=10.0):
        self.up, self.end = clock, time.monotonic() + seconds

    def left(self):
        s = self.end - time.monotonic()
        return s if self.up is None else min(s, self.up.left())

    def over(self):
        return self.left() <= 0

    def check(self):
        if self.left() <= 0:
            raise Slow


# ---------------------------------------------------------------- inside one field
def solve(F, f, depth=0):
    """Res for an element: choice of the rule by the generators that are left after conversion"""
    F.tick()
    us = F.used(f)
    us = sorted(set(us) | {i for w in roots.used_roots(F, f) for i in F.pused(F.rel[w][1])} | {i for j in roots.above(F, f) for i in F.used(F.info[j][1]) if F.kind[i] == 'e'})
    kinds = {F.kind[i] for i in us}
    if not kinds:
        return Res(F, f * F.gen(F.b)) if F.dgen(F.b) == F.one else _none()
    if kinds <= {'b', 'w'}:
        return roots.integrate(F, f)
    if depth > 8:
        raise NotDone
    below = {F.kind[j] for i in roots.above(F, f) for j in F.used(F.info[i][1])}
    if kinds <= {'s', 'c', 'w', 'b', 'e'} and (kinds | below) & {'s', 'c'}:
        try:
            G, g = trig.new_variable(F, f, poly_ok=False)
        except NotDone:
            pass
        else:
            return roots.lift(F, f, solve(G, g, depth + 1))
    if kinds <= {'b', 'e', 'w'} and depth:               # a coefficient: its field part is wanted
        try:
            return exppoly.integrate(F, f)
        except NotDone:
            pass
    if 'b' in kinds and len(kinds) > 1 and not kinds & {'w', 'l'}:
        p = separate(F, f, us)                          # a function of the base variable plus one of the rest
        if p is not None:
            return roots.integrate(F, p[0]).add(roots.as_res(solve(F, p[1], depth + 1)))
        if not f.d.degrees()[F.b] > 0 and not any(F.b in F.used(F.info[i][1]) for i in roots.above(F, f) if not F.D(F.info[i][1]).is_const()):
            try:                                        # polynomial in the base variable, by parts from the top
                l = [rational.El(F, c, f.d) for c in F.coef_list(f.n, F.b)]
                return logs.polynomial(F, l, F.b, lambda F, a: solve(F, a, depth + 1))
            except NotDone:
                pass
    # one kernel as new variable
    for i in us:
        if F.kind[i] in 'el':
            try:
                g = f / F.dgen(i)
            except ZeroDivisionError:
                continue
            if roots.only(F, g, (i,)):
                try:
                    G, h = roots.change(F, g, F.expr[i], {i: lambda G, t: t}, lambda G, t, v: G.one, F.gen(i))
                    return roots.lift(F, f, solve(G, h, depth + 1))
                except NotDone:
                    pass
    if kinds == {'e'} and len(us) > 1:
        return ratio_of_exponentials(F, f, us)
    if kinds == {'e', 'b'} and all(F.info[i][0] == 'pow' and F.info[i][2] == {str(F.g[F.b]): 1} for i in us if i != F.b):
        try:                                            # x^p R(x, x^p): x is an exponential too, of log(x)
            return ratio_of_exponentials(F, f, us)
        except NotDone:
            pass
    if 'l' in kinds:
        try:
            return logs.integrate(F, f, lambda F, a: solve(F, a, depth + 1))
        except NotDone:
            pass
    if 'e' in kinds and not kinds & {'s', 'c'}:
        try:
            return exppoly.integrate(F, f)
        except NotDone:
            pass
    raise NotDone


def separate(F, f, us):
    """f = A(b) + B(rest), or None: found by putting numbers for one side"""
    import fractions
    q = fractions.Fraction
    for t in range(3):
        try:
            g = f
            for i in us:
                if i == F.b or F.kind[i] == 'c':
                    continue
                v = (q(3, 5), q(5, 13), q(8, 17))[t] if F.kind[i] == 's' else q(7 + 2 * t, 3)
                g = F.subs(g, i, F.el(v))
                if F.kind[i] == 's':
                    g = F.subs(g, F.info[i][3], F.el((q(4, 5), q(12, 13), q(15, 17))[t]))
            break
        except ZeroDivisionError:
            continue
    else:
        return None
    rest = f - g
    if any(i == F.b for i in F.used(rest)) or not F.used(g) or not F.used(rest):
        return None
    return g, rest


def ratio_of_exponentials(F, f, us):
    """a function of one product t of powers of the exponentials: t is the variable. The base variable may be one of them:
    then d/d(log x) is the derivation"""
    f0, scale = f, F.one
    if F.b in us:
        scale = F.gen(F.b)
        f = f * scale
    ms = [[int(m[i]) for i in us] for m in f.n.monoms()], [[int(m[i]) for i in us] for m in f.d.monoms()]
    n0, d0 = ms[0][0], ms[1][0]
    dif = [[a - b for a, b in zip(m, z)] for l, z in zip(ms, (n0, d0)) for m in l] + [[a - b for a, b in zip(n0, d0)]]
    dif = [v for v in dif if any(v)]
    v = dif[0]
    j = next(i for i, a in enumerate(v) if a)
    if any(a * v[j] != b * w[j] for w in dif for a, b in zip(w, v)):
        raise NotDone
    u = [a // gcd(*v) for a in v]
    # generator of the group of all differences along u
    k = 0
    for w in dif:
        k = gcd(k, w[j] // u[j])
    u = [a * k for a in u]
    eta = F.zero
    for i, a in zip(us, u):
        eta = eta + F.dgen(i) / F.gen(i) * a * scale
    if not eta.is_const() or not eta:
        raise NotDone
    G = F.clone()
    tree = sp.exp(sp.expand(sp.Add(*[a * F.expr[i].exp if isinstance(F.expr[i], sp.exp) else 0 for i, a in zip(us, u)]))) * sp.Mul(*[F.expr[i] ** a for i, a in zip(us, u) if not isinstance(F.expr[i], sp.exp)])
    t = G.new('b', tree)
    for i in range(t):
        if G.kind[i] in 'bwelsc':
            G.kind[i] = 'k'
    G.b, G.der, G.info, G.root = t, {t: G.one}, {}, (F, t, None)

    def low(p, z):
        r = G.zero
        for m, c in p.to_dict().items():
            e = (int(m[us[j]]) - z[j]) // u[j]
            mm = list(m)
            for i in us:
                mm[i] = 0
            r = r + rational.El(G, G.ctx.from_dict({tuple(mm): c})) * G.gen(t) ** e
        return r
    h = low(f.n, n0) / low(f.d, d0) * G.gen(t) ** ((n0[j] - d0[j]) // u[j] - 1) / G.imp(eta)
    return roots.lift(F, f0, roots.integrate(G, h))


def _none():
    raise NotDone


# ---------------------------------------------------------------- ways: trees in, trees out
def by_field(f, x, clock, assume):
    g = flat_powers(simple(f), x, assume)
    two = any(len(_field.plain_first(sp.expand(a.exp))) > 1 for a in g.atoms(sp.exp))
    for split in (False, True) if two else (False,):
        try:
            for branch in (None, 1, -1):
                try:
                    F = _field.Field(x, assume, len(g.free_symbols), False, clock)
                    F.branch, F.real, F.split = branch, N.Real(f, x, assume), split
                    F.prepare([g])
                    R = solve(F, F.conv(g))
                    break
                except NoField as z:
                    if str(z) != 'zero divisor' or branch == -1:
                        raise
        except NotDone:
            if two and not split:
                continue
            raise
        yield R.tree()
        yield R.tree(1)


def flat_powers(f, x, assume):
    """(u^a)^b -> u^(a b) where that is the same at real points"""
    def one(e):
        b, k = e.base, e.exp
        if isinstance(b, sp.exp):
            g = sp.exp(sp.expand(b.exp * k))
        else:
            g = b.base ** sp.cancel(b.exp * k)
        return g if N.constant_value(e / g, x, assume) == 1 else e
    return f.replace(lambda e: e.is_Pow and not e.exp.is_Integer and e.base.has(x) and (e.base.is_Pow or isinstance(e.base, sp.exp)) and not e.exp.has(x), one)


def by_exponentials(f, x, clock, assume):
    if f.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
        yield exppoly.by_exponentials(simple(f), x, assume, clock, solve)


def leftovers(f, x, clock, assume):
    """exponentials whose integral is not elementary: the elementary part is split off, special.py gets the rest"""
    def ask(t):
        r = module('special').antiderivative(t, x, clock, assume)
        return r[0].expr if r else None
    g = simple(f)
    for cplx in (False, True):
        if not cplx or g.has(sp.sin, sp.cos):
            try:
                r = exppoly.with_rest(g, x, assume, clock, cplx, solve, ask)
            except (NotDone, NoField, KeyError, ZeroDivisionError):
                continue
            yield r


def linear_root(f, x):
    """(expression in t, x in t, t in x): the root of a linear expression as variable, on the tree"""
    o = {}
    for a in srt(f.atoms(sp.Pow)):
        if a.exp.is_Rational and not a.exp.is_Integer and a.base.has(x) and a.base.is_polynomial(x):
            p = sp.Poly(a.base, x)
            if p.degree() == 1:
                o[a.base] = sp.ilcm(o.get(a.base, 1), a.exp.q)
    for b, q in o.items():
        t = sp.Dummy('u')
        c1, c0 = sp.Poly(b, x).all_coeffs()
        g = f.xreplace({a: t ** (a.exp * q) for a in srt(f.atoms(sp.Pow)) if a.base == b and a.exp.is_Rational})
        X = (t ** q - c0) / c1
        yield g.xreplace({x: X}) * q * t ** (q - 1) / c1, t, b ** sp.Rational(1, q)


def linear_power(f, x):
    """(a x + b)^n with a large n: a x + b as variable"""
    for a in srt(f.atoms(sp.Pow)):
        if a.exp.is_Integer and abs(a.exp) > 24 and a.base.has(x) and a.base.is_Add and a.base.is_polynomial(x) and sp.degree(a.base, x) == 1:
            c1, c0 = sp.Poly(a.base, x).all_coeffs()
            t = sp.Dummy('u')
            g = f.xreplace({b: t ** b.exp for b in srt(f.atoms(sp.Pow)) if b.base == a.base}).xreplace({x: (t - c0) / c1})
            yield g / c1, t, a.base
            return


def tangent(f, x):
    """tan(u) as variable when tan, cot and even powers of sec, csc of one linear u are all there is: roots stay simple"""
    ts = f.atoms(sp.tan, sp.cot, sp.sec, sp.csc)
    if not ts or f.has(sp.sin, sp.cos):
        return
    us = {a.args[0] for a in ts}
    if len(us) != 1:
        return
    u = us.pop()
    k = sp.diff(u, x)
    if k.has(x):
        return
    t = sp.Dummy('u')
    new = {sp.sec: 1 + t ** 2, sp.csc: (1 + t ** 2) / t ** 2}
    g = f.replace(lambda a: a.is_Pow and isinstance(a.base, (sp.sec, sp.csc)) and a.exp.is_Integer and a.exp % 2 == 0, lambda a: new[a.base.func] ** (a.exp / 2))
    g = g.xreplace({sp.tan(u): t, sp.cot(u): 1 / t})
    if not g.has(x):
        yield g / (k * (1 + t ** 2)), t, sp.tan(u)


def power(f, x):
    """x^k as variable when f = x^(k-1) g(x^k)"""
    ps = [int(a.exp) for a in srt(f.atoms(sp.Pow)) if a.base == x and a.exp.is_Integer]
    if not ps:
        return
    for k in sorted({abs(p) for p in ps if abs(p) > 1} | ({-1} if -1 in ps else set())):
        t = sp.Dummy('u')
        g = f / x ** (k - 1)
        g = g if not g.is_Add else sp.expand(g)
        h = g.replace(lambda a: a.is_Pow and a.base == x and a.exp.is_Integer and a.exp % k == 0, lambda a: t ** (a.exp / k))
        if not h.has(x):
            yield h / k, t, x ** k


def kernel(f, x):
    """a function of x as variable, on the tree: exp(a x) and log(x) when everything else follows"""
    for a in sorted(f.atoms(sp.log), key=sp.default_sort_key):
        if a.args[0] == x:
            t = sp.Dummy('u')
            g = f.xreplace({a: t}) * x
            g = sp.powsimp(g.replace(lambda b: b.is_Pow and b.base == x, lambda b: sp.exp(b.exp * t)).xreplace({x: sp.exp(t)}))
            yield g, t, a


def exponential(f, x):
    """exp(a x) as variable when x stands in exponents only: exp(k x + r(exp(a x)))"""
    if any(not (isinstance(a, sp.exp) or a.is_Pow and not a.base.has(x)) for a in f.atoms(sp.Pow, sp.exp) if a.has(x) and a.exp.has(x)):
        return
    lin = {}
    for a in srt(f.atoms(sp.exp)):
        e = sp.expand(a.exp)
        k = e.coeff(x, 1)
        if k != 0 and not k.has(x):
            lin[k] = 1
    if not lin:
        return
    ks = list(lin)
    q = [sp.nsimplify(k / ks[0]) if (k / ks[0]).is_Rational else None for k in ks]
    if None in q:
        return
    a = ks[0] * sp.Rational(gcd(*[int(r * sp.ilcm(1, *[s.q for s in q])) for r in q]), sp.ilcm(1, *[s.q for s in q]))
    t = sp.Dummy('u')

    def go(e):
        if not e.has(x):
            return e
        if isinstance(e, sp.exp):
            g = sp.expand(e.exp)
            k = g.coeff(x, 1)
            r = sp.expand(g - k * x)
            return t ** (k / a) * sp.exp(go(r)) if r != 0 else t ** (k / a)
        return e.func(*[go(b) for b in e.args]) if e.args else e
    g = go(f)
    if g.has(x) and len(q) < 4:                             # x that is left stands as a logarithm
        g = g.xreplace({x: sp.log(t) / a}) if not g.has(sp.sin, sp.cos, sp.tan, sp.log) else g
    if not g.has(x):
        yield g / (a * t), t, sp.exp(a * x)


def by_substitution(f, x, clock, assume, depth, own=True):
    if depth > (2 if own else 0):
        return
    for way in (linear_root, linear_power, power, kernel, exponential, tangent):
        for g, t, back in way(f, x):
            for a in _all(g, t, clock, assume, 1, depth + 1, own=own):
                F = a.expr
                if isinstance(back, sp.exp):
                    F = F.xreplace({sp.log(t): back.exp})
                yield F.xreplace({t: back})


def big_powers(f, x):
    """would writing out the products take for ever?"""
    return any(a.exp.is_Integer and abs(a.exp) > 24 and a.base.is_Add for a in f.atoms(sp.Pow) if a.base.has(x))


def by_parts_of_sum(f, x, clock, assume, depth, own):
    """term by term"""
    if depth > 1 or f.count_ops() > 400 or big_powers(f, x):
        return
    g = f if f.is_Add else sp.expand(f)
    if not g.is_Add:
        g = sp.expand(simple(f), power_exp=False) if not f.is_Add else g
    if not g.is_Add or len(g.args) > 24:
        return
    o = []
    for t in g.args:
        r = _all(t, x, clock, assume, 1, depth + 1, own)
        if not r:
            return
        o.append(r[0].expr)
    yield sp.Add(*o)


_mods = {}


def module(n):
    if n not in _mods:
        try:
            _mods[n] = importlib.import_module('.' + n, __package__)
        except ImportError:
            _mods[n] = None
    return _mods[n]


def hard(n):
    def way(f, x, clock, assume):
        for a in module(n).antiderivative(f, x, clock, assume):
            yield a[0] if isinstance(a, tuple) else a
    way.__name__ = n
    return way


def by_functions(f, x, clock, assume, depth):
    """special functions in f by parts; what is left over comes back here"""
    def solve(g):
        r = _all(g, x, clock, assume, 1, depth + 1, False)
        return r[0].expr if r and not r[0].expr.has(sp.Integral) else None
    yield from module('holonomic').antiderivative(f, x, clock, assume, 1, solve, depth)


def order(f, x):
    """the hard rules that can apply, the likely ones first"""
    fs = {a.func for a in srt(f.atoms(sp.Function, sp.exp)) if a.has(x)}
    trig = bool(fs & set(module('waves').TRIG + module('waves').HYP)) if module('waves') else False
    special = any(module('holonomic').name(a) in module('holonomic').PRIM for a in f.atoms(sp.Function) if a.has(x)) if module('holonomic') else False
    root = any(a.base.has(x) and not a.exp.is_Integer for a in f.atoms(sp.Pow) if not isinstance(a, sp.exp))
    o = ['holonomic'] if special else []
    if fs and not root:
        o.append('waves')
    if trig and root:
        o += ['products', 'algebraic', 'special']
    elif root:
        o += ['algebraic', 'products', 'special'] if all(a.exp.is_Rational for a in f.atoms(sp.Pow) if a.base.has(x)) else ['special', 'products', 'algebraic']
    else:
        o += ['algebraic', 'special']
    return o


# ---------------------------------------------------------------- the test
def test(F, f, x, pts, assume, clock=None, signs=False):
    """'everywhere', 'locally constant factor', 'untested' or None (wrong)"""
    if F is None or F.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
        return None
    ok, bad, ratios, no = N.compare(F, f, x, pts, clock=clock)
    if not bad:
        return EVERY if ok >= 4 else None if no > 2 * ok + 2 else UNTESTED
    if signs and ok >= 6 and not any(real for _, real in ratios):
        return LOCAL                                        # abs or sign of something complex is the only place where it fails
    return None


# ---------------------------------------------------------------- the door
_cache = {}


def antiderivative(f, x, clock=None, assume=None, want=1, own=False):
    """antiderivatives of f with respect to x, best first; an empty list when nothing was found"""
    f = sp.sympify(f)
    clock = Till(clock, 20)
    key = (f, x, tuple(sorted((str(k), str(v)) for k, v in (assume or {}).items())), own)
    got = _cache.get(key)
    if got is not None and (len(got[0]) >= want or got[1] >= want):
        return got[0][:want]
    r = _all(f, x, clock, assume, want, 0, own)
    if r or clock.left() > 0:
        if len(_cache) > 4000:
            _cache.clear()
        _cache[key] = (r, want)
    return r


def _all(f, x, clock, assume, want, depth, own):
    if not f.has(x):
        return [Anti(f * x, 'constant', EVERY)]
    c, g = f.as_independent(x, as_Add=False)
    if c != 1:
        return [Anti(c * a.expr, a.by, a.where) for a in _all(g, x, clock, assume, want, depth, own)]
    arb = [a for a in srt(f.atoms(AppliedUndef, sp.Integral, sp.Derivative, sp.Subs)) if a.has(x) and not a.func.__name__.startswith('sf_')]
    if arb:
        return with_functions(f, x, clock, assume, want, depth, own)
    if f.has(sp.Abs, sp.sign):
        r = with_signs(f, x, clock, assume, want, depth, own)
        if r:
            return r
    pts = N.Points(f, x, assume)
    o = []
    for by, gen in ways(f, x, clock, assume, depth, own):
        if clock.left() <= 0.01:
            break
        t0 = time.monotonic()
        try:
            for F in gen:
                w = test(F, f, x, pts, assume, clock)
                if trace is not None:
                    trace.append((depth, by, w, round(time.monotonic() - t0, 4), F))
                if w is None or any(a.expr == F for a in o):
                    continue
                o.append(Anti(F, by, w))
                if len(o) >= want:
                    break
        except Exception as z:                          # rules may fail in any way; a ring of the caller's clock ends the search below
            if trace is not None:
                trace.append((depth, by, type(z).__name__ + ' ' + str(z), round(time.monotonic() - t0, 4), None))
        o.sort(key=lambda a: a.where == UNTESTED)
        if len(o) >= want:
            break
    return o


def ways(f, x, clock, assume, depth, own):
    def lim(s):
        return Till(clock, s)
    yield 'field', by_field(f, x, lim(4), assume)
    yield 'exponentials', by_exponentials(f, x, lim(3), assume)
    yield 'substitution', by_substitution(f, x, lim(5), assume, depth)
    yield 'terms', by_parts_of_sum(f, x, lim(5), assume, depth, True)
    if not own:
        for n in order(f, x):
            if n == 'holonomic':
                yield n, by_functions(f, x, lim(8), assume, depth)
            elif module(n) is not None:
                yield n, hard(n)(f, x, lim(5), assume)
        if module('special') is not None:
            yield 'rules and special functions', leftovers(f, x, lim(5), assume)
        yield 'substitution, hard rules too', by_substitution(f, x, lim(5), assume, depth, False)
        yield 'terms, hard rules too', by_parts_of_sum(f, x, lim(8), assume, depth, False)
    if not own and depth == 0:
        for n in BACKENDS:
            if module(n) is not None:
                yield n, hard(n)(f, x, lim(8), assume)


def with_functions(f, x, clock, assume, want, depth, own):
    """arbitrary functions of x: u'(x) g(u) is done, the rest keeps its integral, everything else is split off"""
    fs = [a for a in srt(f.atoms(AppliedUndef, sp.Integral)) if a.has(x)]
    if f.count_ops() > 300 or big_powers(f, x):
        return [Anti(sp.Integral(f, x), 'kept', EVERY)]
    # g(u) u'
    for a in fs:
        d = sp.diff(a, x)
        if d == 0:
            continue
        for h in (f, sp.expand(f)):
            q = h / d if h.has(d) or isinstance(a, sp.Integral) else None
            if q is None:
                continue
            u = sp.Dummy('u')
            q = sp.cancel(q).subs(a, u) if q.is_Add else q.subs(a, u)
            if not q.has(x):
                r = _all(q, u, clock, assume, want, depth + 1, own)
                if r:
                    return [Anti(b.expr.subs(u, a), b.by, b.where) for b in r]
    e = sp.expand(f)
    if e.is_Add:
        free = [t for t in e.args if not any(t.has(a) for a in fs)]
        rest = [t for t in e.args if any(t.has(a) for a in fs)]
        if free or len(rest) > 1:
            o, by, wh = [], 'split', EVERY
            if free:
                r = _all(sp.Add(*free), x, clock, assume, 1, depth, own)
                if r:
                    o.append(r[0].expr)
                    by = r[0].by
                else:
                    o.append(sp.Integral(sp.Add(*free), x))
            for t in rest:
                a = _all(t, x, clock, assume, 1, depth, own)
                o.append(a[0].expr)
            return [Anti(sp.Add(*o), by, wh)]
    return [Anti(sp.Integral(f, x), 'kept', EVERY)]


def with_signs(f, x, clock, assume, want, depth, own):
    """abs(u) = sign(u) u with a locally constant sign (it is right between the zeros of u)"""
    f1 = f.replace(lambda a: isinstance(a, sp.Abs), lambda a: a.args[0] / sp.sign(a.args[0], evaluate=False))
    sg = sorted({a for a in f1.atoms(sp.sign) if a.has(x)}, key=sp.default_sort_key)
    if not sg or len(sg) > 3:
        return []
    ks = [sp.Dummy('k%d' % i) for i in range(len(sg))]
    g = f1.xreplace(dict(zip(sg, ks)))
    if any(a.has(x) for a in g.atoms(sp.Abs, sp.sign)):
        return []
    r = _all(g, x, clock, assume, want, depth + 1, own)
    pts = N.Points(f, x, assume)
    o = []
    for a in r:
        F = a.expr.xreplace(dict(zip(ks, sg)))
        w = test(F, f, x, pts, assume, clock, signs=True)
        if w:
            o.append(Anti(F, a.by, w))
    return o
