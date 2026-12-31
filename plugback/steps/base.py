"""Steps that are tested before anybody sees them.

A step is a sentence and some lines. Every line is written from the same trees as its claim, so what is shown is what was tested. Kinds of claims:
    along   left = right for every solution of the equation (x, y, y', .. drawn at random so that the equation holds)
    const   an expression keeps its value along every solution: its total derivative is 0
    anti    the derivative of F is f
    ident   left = right for all values of the letters
    indep   functions that are linearly independent
    curve   x and y as functions of the slope p
    solves  put into an equation, for random constants, gives 0; a fourth entry must be positive (where the formula holds)
Names introduced on the way (u = y/x) stand in Work.defs and are put in before the test. Numbers: mpmath, 30 digits, at least 5 points, no failure allowed."""
import random

import mpmath as mp
import sympy as sp
from sympy import S
from sympy.core.function import AppliedUndef

from .. import clock as ck
from .. import lang
from ..nums import ERR, lam
from .tex import tex


class NoSteps(Exception):
    """this way of explaining does not fit, or a step failed its test"""


def real(e, keep=()):
    """all letters real (the same names)"""
    m = {s: sp.Symbol(s.name, real=True) for s in e.free_symbols if not s.is_real}
    return e.xreplace(m) if m else e


class Step:
    def __init__(self, say, lines=(), sub=None):
        self.say, self.lines, self.sub = say, list(lines), sub or []          # lines: (tex, [claims])

    def data(self):
        d = {'say': self.say, 'lines': [t for t, _ in self.lines]}
        if self.sub:
            d['sub'] = [s.data() for s in self.sub]
        return d

    def claims(self):
        return [c for _, cs in self.lines for c in cs] + [c for s in self.sub for c in s.claims()]


GOOD, DIGITS = 5, 1e-14


def number(rng, k):
    v = [rng.uniform(.2, 1), rng.uniform(.5, 2), rng.uniform(1.2, 3.2)][k % 3]
    return mp.mpf(round(v, 7)) * (1 if k % 4 else -1)


class Work:
    """one equation of order n in y(x), in letters that are real"""

    def __init__(self, problem, clock=None):
        self.p, self.clock = problem, clock
        fn, self.x = problem['function'], sp.Symbol(problem['variable'], real=True)
        self.name, self.y = fn, sp.Function(fn, real=True)(self.x)
        e = lang.parse(problem['equation'], (fn,), tuple(problem.get('functions') or ()), heads='sympy')
        self.eq = self.tree(e)
        self.n = max([int(d.derivative_count) for d in self.eq.atoms(sp.Derivative) if d.expr == self.y] or [0])
        if not self.n:
            raise NoSteps('order')
        self.Y = [sp.Symbol('_y%d' % i, real=True) for i in range(self.n + 2)]
        self.defs = []                      # (function of x or of y, tree in x and y): put in from the last to the first
        self.steps = []
        self.hidden = {fn: self.x.name}
        self.assume = problem.get('assume') or {}
        self.pts = None
        self.used = {s.name for s in self.eq.free_symbols} | {fn} | {f.func.__name__ for f in self.eq.atoms(AppliedUndef)}

    def tree(self, e):
        """a tree of lang.parse with my real letters"""
        x0, f0 = sp.Symbol(self.x.name), sp.Function(self.name)
        e = e.replace(lambda t: isinstance(t, AppliedUndef) and t.func.__name__ == self.name, lambda t: self.y if t.args[0] in (x0, self.x) else t)
        e = e.xreplace({x0: self.x})
        return real(e)

    def text(self, t):
        return self.tree(lang.parse(t, (self.name,), tuple(self.p.get('functions') or ()), heads='sympy'))

    def fresh(self, *names):
        """a letter that is not taken"""
        for n in names + tuple(n + '_1' for n in names):
            if n not in self.used:
                self.used.add(n)
                return n
        raise NoSteps('no letter left')

    def constant(self, name='C'):
        n = name if name not in self.used else self.fresh('K', 'A', 'B', 'c')
        return sp.Symbol(n, real=True)

    # -- TeX
    def T(self, e):
        return tex(e, self.hidden)

    # -- from new names back to x and y
    def d(self, y, k=1):
        return sp.Derivative(self.y, (self.x, k)) if k > 1 else sp.Derivative(self.y, self.x)

    def total(self, e):
        """d/dx of a tree in x, _y0, _y1, ..; along the solutions"""
        r = sp.diff(e, self.x)
        for i in range(self.n + 1):
            if e.has(self.Y[i]):
                r += sp.diff(e, self.Y[i]) * self.Y[i + 1]
        return r

    def low(self, e):
        """tree with y(x), its derivatives and all names of defs -> tree in x, _y0, _y1, .."""
        for f, (v, ex) in reversed(self.defs):
            low = self.low_plain(ex)
            m, D = {}, {}
            ds = [d for d in e.atoms(sp.Derivative) if d.expr == f]
            for d in ds:
                k, r = int(d.derivative_count), low
                for _ in range(k):
                    r = self.total(r) if v == self.x else self.total(r) / self.Y[1]
                D[d] = r
            e = e.xreplace(D).xreplace({f: low})
        return self.low_plain(e)

    def low_plain(self, e):
        for f, (v, ex) in reversed(self.defs):
            s = sp.Symbol(f.func.__name__, real=True)
            if e.has(f, s) and s != self.x:
                e = e.xreplace({f: self.low_plain(ex), s: self.low_plain(ex)})
        e = e.xreplace({sp.Symbol(self.name, real=True): self.Y[0]})
        ds = sorted([d for d in e.atoms(sp.Derivative) if d.expr == self.y], key=lambda d: -d.derivative_count)
        m = {d: self.Y[int(d.derivative_count)] for d in ds if int(d.derivative_count) <= self.n + 1}
        e = e.xreplace(m).xreplace({self.y: self.Y[0]})
        return e.doit() if e.has(sp.Derivative, sp.Subs) else e

    # -- numbers
    def points(self):
        """random (x, y, y', .. , letters) on which the equation holds"""
        if self.pts is not None:
            return self.pts
        E = self.low_plain(self.eq)
        ps = sorted(E.free_symbols - {self.x} - set(self.Y), key=str)
        top, low = self.Y[self.n], self.Y[:self.n]
        fs = E.atoms(AppliedUndef)
        if fs:
            E = concrete(E)
        F = lam([self.x] + low + [top] + ps, E)
        rng, out = random.Random(11), []
        lin = sp.degree(E, top) == 1 if E.is_polynomial(top) else False
        for k in range(60):
            env = [number(rng, rng.randrange(9)) for _ in range(1 + self.n)]
            pv = [abs(number(rng, rng.randrange(9))) if self.assume.get(s.name) == 'positive' else number(rng, rng.randrange(9)) for s in ps]
            try:
                with mp.workdps(30):
                    if lin:
                        a, b = F(*env, mp.mpf(0), *pv), F(*env, mp.mpf(1), *pv)
                        r = [a / (a - b)]
                    else:
                        g = lambda t: F(*env, t, *pv)
                        r = []
                        for s in (0.3, 1.1, -0.7, 2.5, -2.1):
                            try:
                                z = mp.findroot(g, mp.mpf(s), tol=1e-22, maxsteps=30)
                                if all(abs(z - w) > 1e-10 for w in r):
                                    r.append(z)
                            except ERR:
                                pass
                for z in r:
                    z = mp.mpmathify(z)
                    if mp.isfinite(z) and abs(mp.im(z)) < 1e-22 and abs(z) < 1e8:
                        out.append(dict(zip([self.x] + low + [top] + ps, env + [mp.re(z)] + pv)))
            except ERR:
                continue
            if len(out) >= 16:
                break
        self.pts = out
        return out

    def zero_on(self, e, envs, where=None):
        """True / False: e = 0 at the points; relative to the size of its terms"""
        e = concrete(e)
        if e.has(sp.DiracDelta):
            e = e.replace(sp.DiracDelta, lambda *a: S.Zero)
        if e == 0:
            return True
        free = sorted(e.free_symbols, key=str)
        if where is not None:
            free = sorted(e.free_symbols | where.free_symbols, key=str)
        terms = list(sp.Add.make_args(e)) + ([where] if where is not None else [])
        try:
            f = lam(free, terms)
        except Exception:
            return False
        rng, good, bad = random.Random(5), 0, 0
        for env in envs:
            if self.clock and self.clock.left() < 0:
                raise NoSteps('time')
            vals = [env[s] if s in env else number(rng, rng.randrange(9)) if self.assume.get(s.name) != 'positive' else abs(number(rng, 1)) for s in free]
            try:
                with mp.workdps(30):
                    v = [mp.mpmathify(t) for t in f(*vals)]
                    if where is not None:
                        c = v.pop()
                        if abs(mp.im(c)) > 1e-20 or mp.re(c) <= 1e-9:
                            continue
                    if any(not mp.isfinite(t) for t in v):
                        continue
                    if any(abs(mp.im(t)) > 1e-20 * (1 + abs(t)) for t in v):        # not real here: no point of the picture
                        continue
                    size = sum(abs(t) for t in v)
                    ok = abs(sum(v)) <= DIGITS * (size + mp.mpf(10) ** -12)
            except ERR:
                continue
            good, bad = good + ok, bad + (not ok)
            if bad:
                return False
        return good >= GOOD

    def around(self, x0):
        """points close to a starting point, on both sides"""
        return [{self.x: mp.mpf(sp.N(x0, 30)) + s * mp.mpf(k) / 337} for k in range(1, 13) for s in (1, -1)]

    def holds(self, c):
        k = c[0]
        if k == 'along':
            return self.zero_on(self.low(c[1] - c[2]), self.points())
        if k == 'const':
            return self.zero_on(self.total(self.low(c[1])), self.points())
        if k == 'anti':
            return self.zero_on(sp.diff(c[2], c[3]).doit() - c[1], [{}] * 24)
        if k == 'ident':
            return self.zero_on(c[1] - c[2], [{}] * 24)
        if k == 'curve':                                        # x(p), y(p) with slope p, put into the equation
            e = self.low_plain(c[1]).subs({self.Y[1]: c[4], self.Y[0]: c[3]}).subs(self.x, c[2])
            return self.zero_on(e, [{}] * 40)
        if k == 'indep':                                        # n functions, n random places: the determinant is not 0
            free = sorted(set().union(*[b.free_symbols for b in c[1]]) - {self.x}, key=str)
            f = lam([self.x] + free, list(c[1]))
            rng, n = random.Random(8), len(c[1])
            for _ in range(8):
                pv = [abs(number(rng, rng.randrange(9))) for _ in free]
                try:
                    with mp.workdps(50):
                        M = mp.matrix([[mp.mpmathify(t) for t in f(abs(number(rng, i)) + mp.mpf(i) / 7, *pv)] for i in range(n)])
                        size = mp.mpf(1)
                        for i in range(n):
                            size *= max(abs(M[i, j]) for j in range(n))
                        if mp.isfinite(size) and abs(mp.det(M)) > mp.mpf(10) ** -25 * size:
                            return True
                except ERR:
                    continue
            return False
        if k == 'slope':                                        # y' = f is one root of the equation
            return self.zero_on(self.low_plain(self.eq).subs(self.Y[1], self.low_plain(c[1])), [{}] * 30)
        if k == 'unbounded':                                    # F grows without bound towards a place: ('unbounded', F, v, place, side, sign)
            return unbounded(*c[1:])
        if k == 'on':                                           # left = right between two numbers: ('on', left, right, v, a, b)
            a, b = (mp.mpf(sp.N(t, 30)) for t in c[4:6])
            return self.zero_on(c[1] - c[2], [{c[3]: a + (b - a) * mp.mpf(2 * i + 1) / 47} for i in range(23)])
        if k == 'swings':                                       # F keeps changing by a fixed amount for large v: ('swings', F, v, direction)
            return swings(*c[1:])
        if k == 'quad':
            return quadrature(c[1], c[2], c[3], c[4], c[5]) is True
        if k == 'solves':
            e = c[1]
            for f, s in c[2]:
                e = e.xreplace({f: s}) if not e.has(sp.Derivative) else e.subs(f, s)
            e = e.doit()
            if len(c) > 4:                                      # only near a starting point
                return self.zero_on(e, self.around(c[4]))
            return self.zero_on(e, [{}] * (24 if len(c) < 4 else 48), c[3] if len(c) > 3 else None)
        raise ValueError(k)

    # -- steps
    def step(self, say, *lines, sub=None):
        """lines: (tex, claim, claim, ..); every claim is tested here"""
        L = []
        for ln in lines:
            for c in ln[1:]:
                if not self.holds(c):
                    raise NoSteps('test failed: %s' % str(c)[:200])
            L.append((ln[0], [(self, c) for c in ln[1:]]))
        s = Step(say, L, sub)
        self.steps.append(s)
        return s

    def line(self, a, b, kind='along'):
        return ('%s = %s' % (self.T(a), self.T(b)), (kind, a, b))


def unbounded(F, v, place, side, sign):
    """values of F at distances 10^-10, 10^-100, 10^-1000 (or 10^10, .. for infinity) grow with the given sign"""
    ps = sorted((F.free_symbols | place.free_symbols) - {v}, key=str)
    rng, f = random.Random(6), lam([v] + ps, F)
    pv = [abs(number(rng, 1)) for _ in ps]
    try:
        with mp.workdps(1100):
            at = mp.mpmathify(lam(ps, place)(*pv)) if place.is_finite is not False else None
            r = [mp.mpmathify(f(at + side * mp.mpf(10) ** -k if at is not None else side * mp.mpf(10) ** k, *pv)) for k in ((10, 100, 1000) if at is not None or not F.has(sp.exp, sp.sinh, sp.cosh) else (1, 2, 3))]
            return all(abs(mp.im(t)) < 1e-9 * abs(t) for t in r) and mp.re(r[0]) * sign > 1 and mp.re(r[1]) * sign > 1.01 * mp.re(r[0]) * sign and mp.re(r[2]) * sign > 1.01 * mp.re(r[1]) * sign
    except ERR:
        return False


def swings(F, v, side):
    f = lam([v], F)
    try:
        with mp.workdps(30):
            w = []
            for X in (10 ** 3, 10 ** 5, 10 ** 7):
                t = [mp.re(mp.mpmathify(f(side * (X + mp.mpf(i) / 7)))) for i in range(60)]
                w.append(max(t) - min(t))
            return min(w) > 1e-3 and w[2] > .7 * w[0]
    except (*ERR, NameError):
        return False


def quadrature(f, v, a, b, value, digits=12, draws=None, used=None):
    """the integral of f over v from a to b by numbers (tanh-sinh and Gauss-Legendre) against a value: True, False (another number) or None (it did not settle)"""
    ps = sorted((f.free_symbols | a.free_symbols | b.free_symbols | value.free_symbols) - {v}, key=str)
    rng, g, h, good = random.Random(3), lam([v] + ps, f), lam(ps, [a, b, value]), 0
    for k in range(len(draws) if draws else 3 if ps else 1):       # draws: [{name: Fraction}]
        pv = [mp.mpf(draws[k][s.name].numerator) / draws[k][s.name].denominator for s in ps] if draws else [abs(number(rng, rng.randrange(3))) for _ in ps]
        try:
            with mp.workdps(25):
                lo, hi, val = [mp.mpmathify(t) for t in h(*pv)]
                mid = [lo, hi] if mp.isinf(lo) or mp.isinf(hi) else [lo, lo + (hi - lo) * mp.mpf('0.37'), hi]
                if mp.isinf(lo) and mp.isinf(hi):
                    mid = [lo, mp.mpf(0), hi]
                elif mp.isinf(hi):
                    mid = [lo, lo + 1, lo + 8, hi]
                elif mp.isinf(lo):
                    mid = [lo, hi - 8, hi - 1, hi]
                mid = corners(f, v, dict(zip(ps, pv)), mid)
                q, err = mp.quad(lambda t: g(t, *pv), mid, error=True, maxdegree=8)
                if not mp.isfinite(q) or not mp.isfinite(val) or err > 1e-8 * (1 + abs(q)):
                    continue
                if abs(q - val) > mp.mpf(10) ** -digits * (1 + abs(val)) and abs(q - val) > 20 * err or abs(q - val) > 1e-6 * (1 + abs(val)):
                    # another value: believed only when quite other cuts give it again (waves up to infinity fool the error estimate)
                    if mp.isinf(lo) and mp.isinf(hi):
                        cut = [lo, mp.mpf('-3.1'), mp.mpf('0.7'), mp.mpf('5.3'), hi]
                    elif mp.isinf(hi):
                        cut = [lo, lo + mp.mpf('0.6'), lo + mp.mpf('3.3'), lo + mp.mpf('21.7'), hi]
                    elif mp.isinf(lo):
                        cut = [lo, hi - mp.mpf('21.7'), hi - mp.mpf('3.3'), hi - mp.mpf('0.6'), hi]
                    else:
                        cut = [lo] + [lo + (hi - lo) * mp.mpf(t) for t in ('0.11', '0.29', '0.53', '0.83')] + [hi]
                    cut = corners(f, v, dict(zip(ps, pv)), cut)
                    q2 = mp.quad(lambda t: g(t, *pv), cut, maxdegree=8)
                    if abs(q2 - q) < 1e-8 * (1 + abs(q)):
                        return False
                    continue
                good += 1
                if used is not None and draws:
                    used.append(draws[k])
        except ERR:
            continue
    return True if good >= (min(3, len(draws)) if draws else 2 if ps else 1) else None


def corners(f, v, env, cut):
    """the points of cut and between them every place where an |..|, a sign, a floor or a condition inside f changes over"""
    import sympy.core.relational as rel
    if not f.has(sp.Abs, sp.sign, sp.floor, sp.ceiling, sp.Piecewise, sp.Heaviside, sp.Max, sp.Min):
        return cut
    G = [t.args[0] for t in f.atoms(sp.Abs, sp.sign, sp.Heaviside)] + [t.lhs - t.rhs for t in f.atoms(rel.Relational)] + [sp.sin(sp.pi * t.args[0]) for t in f.atoms(sp.floor, sp.ceiling)]
    G += [t.args[0] - q for t in f.atoms(sp.Max, sp.Min) for q in t.args[1:]]
    lo, hi = cut[0], cut[-1]
    l, h = (lo if not mp.isinf(lo) else (hi if not mp.isinf(hi) else 0) - 40), (hi if not mp.isinf(hi) else (lo if not mp.isinf(lo) else 0) + 40)
    out = set()
    for g in G:
        if not g.has(v):
            continue
        k = lam([v] + list(env), g)
        w = lambda t: mp.re(mp.mpmathify(k(t, *env.values())))
        P = [l + (h - l) * (i + mp.mpf('.13')) / 400 for i in range(-1, 401)]
        W = [w(t) for t in P]
        for i in range(len(P) - 1):
            if W[i] * W[i + 1] < 0:
                a, b = P[i], P[i + 1]
                for _ in range(90):
                    m = (a + b) / 2
                    if w(m) * W[i] > 0:
                        a = m
                    else:
                        b = m
                if l < b < h:
                    out.add(b)
    return sorted(set(cut) | out) if len(out) < 60 else cut


def concrete(e):
    """arbitrary functions of the problem -> definite ones, for the test only"""
    fs = {f.func for f in e.atoms(AppliedUndef) if not f.func.__name__.startswith(('jacobi', 'weier', 'sf_', 'whitt', 'heun', 'mathieu', 'pcf', 'hyp', 'legen', 'assoc', 'struve'))}
    if not fs:
        return e
    t = sp.Dummy('t', real=True)
    bodies = [sp.sin(t / 2 + 1) + t / 3 + 2, sp.exp(t / 5) + t ** 2 / 7, 1 + t ** 2 / 4, sp.cos(t) + 3]
    for i, f in enumerate(sorted(fs, key=str)):
        e = e.replace(f, sp.Lambda(t, bodies[i % 4])) if True else e
    return e.doit()


def antiderivative(f, v, clock, assume=None):
    """one antiderivative from the engine that has no integral left; real logarithms with bars"""
    from ..integ import front
    g = arc(sp.sympify(f), v)
    if g is not None:
        return g
    v0 = sp.Symbol(v.name if hasattr(v, 'name') else 'v')
    back = {v0: v}
    g = sp.sympify(f)
    for s in f.free_symbols:
        n = sp.Symbol(s.name)
        back[n] = s
        g = g.xreplace({s: n})
    try:
        r = front.antiderivative(g, v0, ck.Clock(min(4, clock.left()) if clock else 4), assume or {})
    except Exception:
        r = []
    r = [a.expr for a in r if not a.expr.has(sp.Integral)]
    if not r:
        raise NoSteps('no antiderivative')
    plain = {t.args[0] for t in sp.sympify(f).atoms(sp.log) if t.args[0].func is not sp.Abs}
    return tidy(r[0].xreplace(back), plain)


def arc(f, v):
    """c/sqrt(q), q quadratic and bounded above: arcsin, where the engine writes an arctan of the root that has no value at q = max"""
    c, g = f.as_independent(v, as_Add=False)
    if not (g.is_Pow and g.exp == -S.Half and g.base.is_polynomial(v) and sp.degree(g.base, v) == 2):
        return None
    a, b, d = sp.Poly(g.base, v).all_coeffs()
    D = sp.factor(b ** 2 - 4 * a * d)
    if not (a.is_negative and D.is_positive):
        return None
    return c * sp.asin(sp.simplify((-2 * a * v - b) / sp.sqrt(D))) / sp.sqrt(-a)


def tidy(e, plain=()):
    """ln with bars for real arguments, but not where the integrand itself has a logarithm without"""
    e = e.replace(lambda t: t.func is sp.log and not t.args[0].is_positive and not t.args[0].has(sp.I) and t.args[0] not in plain, lambda t: sp.log(sp.Abs(t.args[0])))
    e = e.replace(lambda t: t.func is sp.log and t.args[0].func is sp.Abs and t.args[0].args[0].is_positive, lambda t: sp.log(t.args[0].args[0]))
    return e
