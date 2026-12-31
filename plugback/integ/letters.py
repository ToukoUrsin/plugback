"""Integrals with limits that hold letters: for which values of the letters does the integral converge, and which formula holds where?

The space of the letters is cut into cells by special places: a letter that changes sign, a zero of a denominator, a corner or a branch point that passes
an end of the interval or appears inside (value of the expression at the ends and at its critical points; discriminant), a power x^s that stops converging
(s = -1; exponents read off as linear forms from numbers), the sign of exponents at infinity. In every cell three draws are taken that lie apart, and
definite.py works with them alone; the draws of one cell must agree with each other (sample points in the cells of a decomposition: the idea of
cylindrical algebraic decomposition, Collins 1975, here only with random points). Then more draws, close to the borders and far away, test what will be
claimed. A cell that fails is not claimed. Cells with one formula are put together and the condition is written with the special places.

What is said comes from the special places, never from a drawn number."""
import random
import time
import mpmath as mp
import sympy as sp
from sympy import S, oo, pi
from flint import fmpq
from .. import clock as ck
from . import _quad as Q
from ._ends import Names, Zeros, Unknown, Many, INF, BAD
from ._num import _name

SOFT = (Unknown, Many, ck.Timeout, NotImplementedError, ValueError, TypeError, AttributeError, KeyError, IndexError, ArithmeticError, RecursionError, sp.PolynomialError)
VALUE, DIV, UNKNOWN = 'value', 'diverges', 'unknown'
key = sp.default_sort_key


class Draws(Names):
    """names with given numbers"""

    def __init__(self, syms, draws):
        self.syms, self.pos, self.free, self.any = sorted(syms, key=lambda s: s.name), draws, [], []


class Cell:
    """signs: {expression: 1 or -1}; draws; what holds there"""

    def __init__(self, signs, draws, span=None):
        self.signs, self.draws, self.span = signs, draws, span
        self.state, self.value, self.where, self.job, self.by = UNKNOWN, None, None, None, None


def frac(v, d=1009):
    return fmpq(int(mp.nint(v * d)), d)


# ---------------------------------------------------------------- special places
class Places:
    def __init__(self, f, x, a, b, letters, names):
        self.f, self.x, self.a, self.b, self.L, self.N = f, x, a, b, letters, names
        self.out = []

    def add(self, e):
        """irreducible factors of an expression in the letters"""
        if e is None or not e.free_symbols & set(self.L) or e.has(*BAD, self.x) or e.count_ops() > 60:
            return
        try:
            n, d = sp.fraction(sp.cancel(sp.together(e)))
            fs = [g for q in (n, d) for g, _ in (sp.factor_list(q)[1] if q.is_polynomial(*self.L) else [(q, 1)])]
        except SOFT:
            fs = [e]
        for g in fs:
            if g.free_symbols & set(self.L) and not any(sp.expand(g - h) == 0 or sp.expand(g + h) == 0 for h in self.out):
                self.out.append(g)

    def collect(self):
        x = self.x
        for s in self.L:
            self.add(s)
        if self.a not in INF and self.b not in INF:
            self.add(self.b - self.a)
        Z = Zeros(x, self.N)
        us = []
        for t in sp.preorder_traversal(self.f):
            if not t.has(x) or t.is_Add or t.is_Mul or t.is_Symbol:
                continue
            if isinstance(t, (sp.Max, sp.Min)):
                us += [p - q for i, p in enumerate(t.args) for q in t.args[:i]]
            elif isinstance(t, (sp.floor, sp.ceiling)):
                self.steps(t.args[0])
            else:
                us += Z.critical(t)
        for u in dict.fromkeys(us):
            try:
                n, d = sp.fraction(sp.together(u))
            except SOFT:
                n, d = u, S.One
            for q in (n, d):
                if q.has(x):
                    self.zero(q)
        rs = []                                                         # two corners or poles that change places
        for u in dict.fromkeys(us):
            for g in [g for g, _ in sp.factor_list(u)[1]] if u.is_polynomial(x) else []:
                if sp.degree(g, x) == 1:
                    c1, c0 = sp.Poly(g, x).all_coeffs()
                    if -c0 / c1 not in rs:
                        rs.append(-c0 / c1)
        for i, p in enumerate(rs[:6]):
            for r in rs[:i]:
                self.add(p - r)
        self.exponents()
        self.powers()
        return self.out

    def steps(self, u):
        for p in (self.a, self.b):
            if p in INF:
                continue
            v = u.subs(self.x, p)
            if v.free_symbols & set(self.L):
                for k in range(-2, 4):
                    self.add(v - k)

    def zero(self, q):
        """where a zero of q(x) passes an end or two zeros meet"""
        x = self.x
        try:
            fs = [g for g, _ in sp.factor_list(q)[1]] if q.is_polynomial(x, *self.L) else [q]
        except SOFT:
            fs = [q]
        for g in fs:
            if not g.has(x):
                self.add(g)
                continue
            for p in (self.a, self.b):
                if p not in INF:
                    self.add(self.at(g, p))
            if g.is_polynomial(x):
                P = sp.Poly(g, x)
                self.add(P.LC())
                self.add(P.TC())
                if P.degree() > 1:
                    try:
                        self.add(sp.discriminant(P))
                    except SOFT:
                        pass
                if P.degree() == 2:
                    c2, c1, _ = P.all_coeffs()
                    for p in (self.a, self.b):
                        if p not in INF:
                            self.add(2 * c2 * p + c1)
                continue
            trig = [t for t in g.atoms(sp.sin, sp.cos) if t.has(x)]
            ws = {t.args[0] for t in trig}
            if len(ws) == 1:                                            # A + B sin w + C cos w vanishes somewhere when A^2 <= B^2 + C^2
                w = ws.pop()
                s, c = sp.Dummy('s'), sp.Dummy('c')
                h = sp.expand(g.xreplace({sp.sin(w): s, sp.cos(w): c}))
                if not h.has(x) and h.is_polynomial(s, c) and sp.Poly(h, s, c).total_degree() == 1:
                    self.add(h.coeff(s, 0).coeff(c, 0) ** 2 - h.coeff(s, 1) ** 2 - h.coeff(c, 1) ** 2)
            for p in self.turning(g):
                self.add(self.at(g, p))

    def at(self, g, p):
        try:
            v = g.subs(self.x, p)
            return None if v.has(*BAD) or any(t.base == 0 for t in v.atoms(sp.Pow)) else v
        except SOFT:
            return None

    def turning(self, g):
        """points free of letters inside the interval where dg/dx = 0"""
        d, o = sp.factor_terms(sp.diff(g, self.x)), []
        N0 = Names([], {})
        for h in sp.Mul.make_args(d):
            if not h.has(self.x) or h.free_symbols & set(self.L):
                continue
            try:
                lo, hi = (S(-10) if self.a in INF or self.a.free_symbols else self.a), (S(10) if self.b in INF or self.b.free_symbols else self.b)
                o += Zeros(self.x, N0).between(h, lo, hi)[:4]
            except SOFT:
                pass
        return o

    def exponents(self):
        """exp(u) at an infinite end: signs of the leading coefficients, of their sums and differences; the same for frequencies"""
        if self.a not in INF and self.b not in INF:
            return
        x, ks, ws = self.x, [], []
        for t in sorted(self.f.atoms(sp.sin, sp.cos), key=key):
            if t.has(x) and t.args[0].is_polynomial(x):
                k = sp.Poly(sp.expand(t.args[0]), x).LC()
                if k not in ws:
                    ws.append(k)
        for l in (ws,):
            if 1 < len(l) < 5:
                for i, k in enumerate(l):
                    for m in l[:i]:
                        self.add(k - m)
                        self.add(k + m)
        g = self.f.replace(lambda t: isinstance(t, (sp.sinh, sp.cosh, sp.tanh, sp.sech, sp.csch, sp.coth)), lambda t: t.rewrite(sp.exp))
        for t in sorted(g.atoms(sp.Pow, sp.exp), key=key):
            if not t.exp.has(x):
                continue
            u = sp.expand(t.exp if isinstance(t, sp.exp) else t.exp * sp.log(t.base))
            if u.is_polynomial(x):
                k = sp.Poly(u, x).LC()
                if k not in ks:
                    ks.append(k)
                if t.base is not S.Exp1 and t.base.free_symbols:
                    self.add(t.base - 1)
        for k in ks:
            self.add(k)
        if 1 < len(ks) < 5:
            for i, k in enumerate(ks):
                for l in ks[:i]:
                    self.add(k - l)
                    self.add(k + l)

    def powers(self):
        """|f| ~ d^s at an end: s as a linear form in the letters, border s = -1"""
        x, L = self.x, set(self.L)
        for t in sorted(self.f.atoms(sp.Pow), key=key):                 # 1/(x log(x)^a): the power of the logarithm decides at its border 1
            if t.base.has(sp.log) and t.exp.free_symbols & L:
                self.add(t.exp + 1)
        ls = sorted({s for t in self.f.atoms(sp.Pow) if t.base.has(x) for s in t.exp.free_symbols & L}, key=key)
        if not ls:
            return
        ends = [(self.a, 1), (self.b, -1)]
        for g in list(self.out):                                        # a pole x = p(letters) from a linear factor
            pass
        rnd = random.Random(17)
        h = fmpq(1, 97)
        waves = [t for t in self.f.atoms(sp.sin, sp.cos) if t.has(x)]
        calm = self.f.xreplace({t: S.One for t in waves})
        if waves:                                                       # waves far out: they must die out, border s = 0
            ends = ends + [(p, d, calm) for p, d in ends if p in INF]
        for p, side, *g in ends:
            for i in range(14):
                env = {s: fmpq(rnd.randrange(150, 5000), 1009) * (1 if i % 3 or s not in ls or self.N.is_pos(s) else -1) for s in self.L}
                s0 = self.slope(p, side, env, *g)
                if s0 is None:
                    continue
                cs = []
                for s in ls:
                    s1 = self.slope(p, side, {**env, s: env[s] + h}, *g)
                    if s1 is None:
                        break
                    cs.append(near((s1 - s0) * 97))
                if len(cs) < len(ls) or None in cs:
                    continue
                c0 = near(s0 - sum(mp.mpf(c.p) / c.q * mp.mpf(int(env[s].p)) / int(env[s].q) for c, s in zip(cs, ls)))
                if c0 is not None:
                    self.add(c0 + (0 if g else 1) + sum((c * s for c, s in zip(cs, ls)), S.Zero))

    def slope(self, p, side, env, f=None):
        """log|f| against log(distance); far out against log x"""
        old = Q.flint.ctx.prec
        Q.flint.ctx.prec = 700
        try:
            e = {s: Q.acb(Q.arb(q)) for s, q in env.items()}
            F = Q.Tape(self.f if f is None else f, self.x, e)
            c = None if p in INF else Q.Ev(e, None).val(p)
            v = []
            for k in (40, 60):
                z = Q.acb(Q.arb(10) ** k) * (1 if p == oo else -1) if c is None else c + side * Q.arb(10) ** -k
                w = F(z)
                if not w.is_finite() or w.contains(0):
                    return None
                v.append(w)
            with mp.workdps(40):
                r = abs(v[1] / v[0])
                s = mp.log(Q._mpf(r.mid()), 10) / 20
                s = s if c is None else -s
                return s if abs(s) < 60 else None
        except Q.ERR:
            return None
        finally:
            Q.flint.ctx.prec = old


def near(v):
    """the fraction meant by a number: exact when the power is clean, coarse beside logarithms"""
    from fractions import Fraction
    r = Fraction(str(mp.nstr(v, 25))).limit_denominator(400)
    if abs(v - mp.mpf(r.numerator) / r.denominator) < 1e-9:
        return sp.Rational(r.numerator, r.denominator)
    r = Fraction(str(mp.nstr(v, 25))).limit_denominator(6)
    return sp.Rational(r.numerator, r.denominator) if abs(v - mp.mpf(r.numerator) / r.denominator) < 0.03 else None


# ---------------------------------------------------------------- cells
class Cases:
    def __init__(self, f, x, a, b, clock, assume):
        self.f, self.x, self.a, self.b, self.clock, self.assume = f, x, a, b, clock, dict(assume or {})
        self.L = sorted((f.free_symbols | a.free_symbols | b.free_symbols) - {x}, key=lambda s: s.name)
        self.N = Names(self.L, self.assume)
        self.N.is_pos = lambda s: bool(s.is_positive) or 'positive' in str(self.assume.get(s.name))
        self.whole = [s for s in self.L if s.is_integer or 'integer' in str(self.assume.get(s.name))]
        self.points, self.thin, self.E = None, [], []                   # points: exact borders when there is one letter

    def cells(self):
        E = Places(self.f, self.x, self.a, self.b, self.L, self.N).collect()
        return self.line(E) if len(self.L) == 1 else self.space(E)

    def line(self, E):
        s = self.L[0]
        Z, ps = Zeros(s, Names([], {})), []
        for e in E:
            try:
                ps += Z.between(e, -oo, oo)
            except SOFT:
                pass
        N0 = Names([], {})
        lo = S.Zero if self.N.is_pos(s) else -oo
        keep = []
        for p in ps:
            v = N0.real(p)
            if v is not None and (lo == -oo or v > 0) and not any(N0.same(p, q) for q in keep):
                keep.append(p)
        keep.sort(key=N0.real)
        self.points = keep
        ends = [lo] + keep + [oo]
        out = []
        for p, q in zip(ends, ends[1:]):
            u, v = N0.real(p), N0.real(q)
            if s in self.whole:
                l = int(mp.floor(u)) + 1 if not mp.isinf(u) else int(mp.ceil(v)) - 3
                h = int(mp.ceil(v)) - 1 if not mp.isinf(v) else l + 2
                vs = [mp.mpf(k) for k in range(l, h + 1)][:3]
                more = [mp.mpf(k) for k in range(l, h + 1)][3:5]
                if not vs:
                    continue
            elif mp.isinf(u) and mp.isinf(v):
                vs, more = [mp.mpf('0.71'), mp.mpf('-1.37'), mp.mpf('2.2')], [mp.mpf(7), mp.mpf(-6)]
            elif mp.isinf(u) or mp.isinf(v):
                c, d = (v, -1) if mp.isinf(u) else (u, 1)
                vs, more = [c + d * mp.mpf(t) for t in ('0.61', '1.37', '2.83')], [c + d * mp.mpf(t) for t in ('0.13', '4.7', '8.9')]
            else:
                vs, more = [u + (v - u) * mp.mpf(t) for t in ('0.47', '0.21', '0.83')], [u + (v - u) * mp.mpf(t) for t in ('0.07', '0.94')]
            conv = lambda t: {s: fmpq(int(t)) if s in self.whole else frac(t, 100003)}
            c = Cell({}, [conv(t) for t in vs], (p, q))
            c.more = [conv(t) for t in more]
            out.append(c)
        return out

    def space(self, E):
        rnd = random.Random(29)
        S_ = {}
        for i in range(12):                                             # only places that have a real value for every choice of the letters
            env = {s: frac(rnd.uniform(.2, 4), 100003) * (1 if self.N.is_pos(s) or rnd.random() < .5 else -1) for s in self.L}
            if not self.whole:
                E = [e for e in E if self.N.real(e, env) is not None]
        self.E = E
        for i in range(500):
            env = {}
            for s in self.L:
                m = mp.mpf(10) ** mp.mpf(rnd.uniform(-0.7, 0.8))
                env[s] = fmpq(rnd.randrange(1, 7)) if s in self.whole else frac(m, 100003)
                if not self.N.is_pos(s) and rnd.random() < .5:
                    env[s] = -env[s]
            sg, far = [], mp.inf
            for e in E:
                v = self.N.real(e, env)
                if v is None:
                    raise Unknown
                if v == 0:
                    sg.append(0)
                    continue
                far = min(far, abs(v))
                sg.append(1 if v > 0 else -1)
            if 0 not in sg:
                S_.setdefault(tuple(sg), []).append((far, i, env))
            if i > 150 and self.clock.left() < 4:
                break
        out = []
        for sg, l in sorted(S_.items(), key=lambda t: (-len(t[1]), t[0])):
            l.sort(key=lambda t: (-t[0], t[1]))
            c = Cell({e: q for e, q in zip(E, sg)}, [t[2] for t in l[:3]])
            c.more = [t[2] for t in [u for u in l if u[0] > 0.04][-3:] if t[2] not in c.draws]
            c.many = len(l)
            out.append(c)
        return out

    # ------------------------------------------------------------ one cell
    def job(self, env):
        """numbers only: every draw by itself, so that corners lie in the order they have there"""
        from .definite import Job
        k = tuple((s.name, str(env[s])) for s in self.L)
        self.jobs = getattr(self, 'jobs', {})
        if k not in self.jobs:
            self.jobs[k] = Job(self.x, Draws(self.L, [env]), self.clock, self.assume)
        return self.jobs[k]

    def number(self, c, env):
        """('value', number) | ('diverges', where) | ('unknown', None)"""
        J = self.job(env)
        lo, hi = J.N.real(self.a, env), J.N.real(self.b, env)
        if lo is None or hi is None:
            return UNKNOWN, None
        a, b = (self.a, self.b) if lo <= hi else (self.b, self.a)
        try:
            t, e = J.target(self.f, a, b, env)
            return VALUE, t if lo <= hi else -t
        except Q.Diverges as z:
            return DIV, self.place(str(z), c, env)
        except (Q.NoNumber, *SOFT):
            return UNKNOWN, None

    def place(self, text, c, env):
        """'at infinity ..', or the bad point in letters; never its number"""
        if 'infinity' in text:
            return text
        try:
            v = mp.mpf(text.replace('at ', ''))
        except ValueError:
            return None
        from .. import lang
        J = self.job(env)
        try:
            ps = J.points(self.f, *sorted((self.a, self.b), key=lambda p: J.N.real(p, env)))
        except SOFT:
            ps = []
        for p in [self.a, self.b] + (ps if ps is not Many else []):
            w = J.N.real(p, env)
            if w is not None and not mp.isinf(w) and abs(w - v) < 1e-6 * (1 + abs(v)):
                try:
                    return 'at ' + lang.show(p)
                except lang.Unprintable:
                    return None
        return None

    def look(self, c):
        """does it converge? all draws must say the same"""
        r = [self.number(c, d) for d in c.draws]
        ks = {k for k, _ in r}
        if ks == {DIV}:
            c.state, c.where = DIV, r[0][1] if len({w for _, w in r}) == 1 else None
        elif DIV in ks:
            c.state = UNKNOWN                                           # a border was not seen
            c.mixed = True
        elif ks == {UNKNOWN}:
            c.state = UNKNOWN
        else:
            c.state = VALUE

    def holds(self, v, c, draws=None):
        """v against the numbers of a cell: False as soon as one draw says no; True needs two yes (one for a cell with one draw)"""
        n, ds = 0, c.draws if draws is None else draws
        for d in ds:
            J = self.job(d)
            lo, hi = J.N.real(self.a, d), J.N.real(self.b, d)
            if lo is None or hi is None:
                return False
            a, b, w = (self.a, self.b, v) if lo <= hi else (self.b, self.a, -v)
            r = J.agrees(w, self.f, a, b, d)
            if r is False:
                return False
            n += r is True
        return n >= min(2, len(ds)) if draws is None else True

    def solve(self, c, seconds):
        """a formula for the cell; when there is none, once more with a letter that starts at the border: a = p + t, t > 0, so that the
        integrator sees the right side of a^2 - p^2 and the like"""
        try:
            v, by = self.formula(self.f, self.a, self.b, self.L, c.draws, seconds)
            if v is not None and self.holds(v, c):
                return v, by
        except Exception:                                               # rules may fail in any way
            pass
        t = sp.Dummy('t', positive=True)
        ways = []
        if c.span:
            (p, q), s = c.span, self.L[0]
            ways = [(s, p + t, s - p)] if p not in INF else []
            ways += [(s, q - t, q - s)] if q not in INF else []
        else:
            for e, sg in c.signs.items():
                s = next((s for s in self.L if e.has(s) and e != s and sp.expand(sp.diff(e, s)).is_number), None)
                if s is not None:
                    r = sp.expand(s - e / sp.diff(e, s))
                    up = 1 if (sg > 0) == (sp.diff(e, s) > 0) else -1
                    ways.append((s, r + up * t, up * (s - r)))
        for s, new, back in ways[:3]:
            f, a, b = (e.subs(s, new) for e in (self.f, self.a, self.b))
            N = Names([], {})
            ds = []
            for d in c.draws:
                w = self.job(d).N.real(back, d)
                ds.append({**{k: v for k, v in d.items() if k != s}, t: frac(w, 10 ** 12)} if w and w > 0 else None)
            if None in ds:
                continue
            try:
                v, by = self.formula(f, a, b, [k for k in self.L if k != s] + [t], ds, seconds / 2)
            except Exception:
                continue
            if v is not None:
                v = v.subs(t, back)
                v = min([v] + [w for w in [self.short(v)] if w is not None], key=D_size())
                if self.holds(v, c):
                    return v, by
        return None, None

    def short(self, v):
        try:
            with ck.limit(1.0, ck.Timeout):
                return sp.simplify(v)
        except SOFT:
            return None

    def formula(self, F, A, B, L, draws, seconds):
        """with its own draws only; negative letters are written as -c with positive c"""
        from . import definite as D
        neg = {s: -s for s in L if all(d[s] < 0 for d in draws)}
        put = lambda e: e.subs(neg, simultaneous=True)
        f, a, b = put(F), put(A), put(B)
        ds = [{s: -q if s in neg else q for s, q in d.items()} for d in draws]
        N = Draws(L, ds)
        ass = {s.name: 'positive' for s in L if all(d[s] > 0 for d in ds)}
        for s in self.whole:
            ass[s.name] = self.assume.get(s.name) or 'integer'
        ck_ = ck.Clock(min(seconds, max(0.1, self.clock.left())))
        turn = 1
        if N.less(b, a):
            a, b, turn = b, a, -1
        J = D.Job(self.x, N, ck_, ass)
        v, by = J.value(f, a, b)
        v = D.clean(v, J)
        if v is None:
            return None, None
        return put(turn * v), by


def whole_numbers(C, cells, known):
    """a letter that is a whole number: sin(pi n) = 0, (-1)^n; and every whole number from -6 to 6 is tried by itself: {n: value or None} where
    the formula does not hold"""
    s = C.L[0]
    n = sp.Symbol(s.name, integer=True)
    for c in known:
        try:
            w = c.value.xreplace({s: n}).doit()
            w = sp.simplify(w).xreplace({n: s})
            ds = [d for d in c.draws + c.more if C.job(d).N.num(c.value, d) is not None]
            if D_size()(w) < D_size()(c.value) and len(ds) > 1 and C.holds(w, c, ds):
                c.value = w
        except SOFT:
            pass
    o = {}
    from .definite import solve as plain
    N0 = Names([], {})
    for k in range(-6, 7):
        if C.N.is_pos(s) and k <= 0 or C.clock.left() < 1:
            continue
        c = next((c for c in known if N0.real(c.span[0]) <= k <= N0.real(c.span[1])), None)
        if c is None or C.number(None, {s: fmpq(k)})[0] == DIV or C.holds(c.value, c, [{s: fmpq(k)}]) and C.job({s: fmpq(k)}).N.num(c.value, {s: fmpq(k)}) is not None:
            continue
        r = None
        try:
            r = plain(*[t.subs(s, k) if t != C.x else t for t in (C.f, C.x, C.a, C.b)], ck.Clock(min(3.0, C.clock.left())), {}, {})
        except SOFT:
            pass
        o[sp.Integer(k)] = None if r is None else r.value
    return o


def D_size():
    from .definite import size
    return size


# ---------------------------------------------------------------- the condition as text
def relation(e, sg, letters):
    """e > 0 (sg 1) or e < 0, with one letter alone on the left when it stands there linearly"""
    for s in letters:
        if e.has(s) and sp.expand(sp.diff(e, s)).is_number:
            k = sp.expand(sp.diff(e, s))
            r = sp.expand(-(e - k * s) / k)
            up = (k > 0) == (sg > 0)
            return sp.Gt(s, r, evaluate=False) if up else sp.Lt(s, r, evaluate=False)
    return sp.Gt(e, 0, evaluate=False) if sg > 0 else sp.Lt(e, 0, evaluate=False)


def word(c):
    """text of a condition: relations joined by and, or"""
    from .. import lang
    if isinstance(c, list):                                             # or of ands
        return ' or '.join(' and '.join(word(r) for r in l) for l in c)
    n = {'StrictGreaterThan': '>', 'StrictLessThan': '<', 'GreaterThan': '>=', 'LessThan': '<=', 'Unequality': '!=', 'Equality': '='}[c.func.__name__]
    return '%s %s %s' % (lang.show(c.lhs), n, lang.show(c.rhs))


def tree(c):
    if not c or c == [[]]:
        return S.true
    return sp.Or(*[sp.And(*l) for l in c]) if len(c) > 1 else sp.And(*c[0])


def intervals(s, spans, shut, positive):
    """spans: [(p, q)] in order, touching ones already joined; shut: points that belong to the set. List of lists of relations"""
    o = []
    for p, q in spans:
        l = []
        if p != -oo and not (positive and p == 0):
            l.append(sp.Ge(s, p, evaluate=False) if p in shut else sp.Gt(s, p, evaluate=False))
        if q != oo:
            l.append(sp.Le(s, q, evaluate=False) if q in shut else sp.Lt(s, q, evaluate=False))
        o.append(l)
    return o


def cover(good, bad, letters):
    """conditions (or of ands of signs) that hold in all good cells and in no bad one: from each cell as few signs as needed (greedy)"""
    out, left = [], list(good)
    while left:
        c = left[0]
        sg = {e: q for e, q in c.signs.items() if q}
        for e in sorted(sg, key=lambda e: (-sp.count_ops(e), key(e))):  # the long ones go first
            t = {k: q for k, q in sg.items() if k != e}
            if not any(all(d.signs.get(k) == q for k, q in t.items()) for d in bad):
                sg = t
        out.append(sg)
        left = [d for d in left if not all(d.signs.get(k) == q for k, q in sg.items())]
    into = lambda sg, d: all(d.signs.get(k) == q for k, q in sg.items())
    for sg in list(out):                                                # what the others hold already
        if len(out) > 1 and all(any(into(t, d) for t in out if t is not sg) for d in good if into(sg, d)):
            out.remove(sg)
    return [[relation(e, q, letters) for e, q in sorted(sg.items(), key=lambda t: (sp.count_ops(t[0]), key(t[0])))] for sg in out]


# ---------------------------------------------------------------- the door
def solve(f, x, a, b, clock, assume, info):
    """Found or None; info: "why", "where", "diverges_when", "unknown_when" (texts)"""
    from .definite import Found, note
    C = Cases(f, x, a, b, clock, assume)
    start = clock.left()
    cells = C.cells()
    if len(C.L) > 1:                                                    # rare signs last; what is not looked at is not claimed
        many = cells[:14]
        for c in cells[14:]:
            c.state = UNKNOWN
    else:
        many = cells[:16]
    for c in many:
        if clock.left() < 0.45 * start:
            break
        C.look(c)
        note(0, 'cell', c.state, c.span or {str(e): q for e, q in c.signs.items()}, time.time())
    forms = []                                                          # [(value, by)]
    todo = [c for c in many if c.state == VALUE]
    todo.sort(key=lambda c: sum(d[s] < 0 for d in c.draws for s in C.L))        # positive letters first
    for i, c in enumerate(todo):
        c.state = UNKNOWN
        v = next(((v, by) for v, by in forms if C.holds(v, c)), None)
        if v is None and clock.left() > 0.3:
            try:
                w, by = C.solve(c, max(1.0, clock.left() / (len(todo) - i) * 1.3))
            except Exception as z:                                      # rules may fail in any way
                note(0, 'cell without a formula', type(z).__name__ + ' ' + str(z)[:80], None, time.time())
                w = None
            if w is not None and C.holds(w, c):
                v = (w, by)
                forms.append(v)
        if v is not None:
            c.state, c.value, c.by = VALUE, v[0], v[1]
    # more draws, near the borders and far away: a cell that fails is not claimed
    for c in many:
        for d in c.more:
            if clock.left() < 0.05 * start or c.state == UNKNOWN:
                break
            k, w = C.number(c, d)
            if c.state == DIV and k == VALUE or c.state == VALUE and (k == DIV or not C.holds(c.value, c, [d])):
                note(0, 'more draws', 'cell given up', c.span or c.signs, time.time())
                c.state = UNKNOWN
    known = [c for c in cells if c.state == VALUE]
    known_div = [c for c in cells if c.state == DIV]
    if known:
        together(C, known)
    odd, w = {}, w if known_div or known else None
    if len(C.L) == 1 and C.whole:
        odd = whole_numbers(C, cells, known)
    vals = list(dict.fromkeys(c.value for c in known))
    say = line_text if len(C.L) == 1 else space_text
    w = None
    if known_div and len(known_div) < len(cells) or known:
        w = (say(C, cells, known_div, None) if known_div else []) + holes(C, cells, known_div)
        if w:
            info['diverges_when'] = word(w)
    un = [c for c in cells if c.state == UNKNOWN]
    if un and len(un) < len(cells):
        info['unknown_when'] = word(say(C, cells, un, None))
    if not known:
        if known_div and len(known_div) == len(cells):
            w = {c.where for c in cells}
            info.update(why='diverges', where=w.pop() if len(w) == 1 and None not in w else 'at places that depend on the letters')
        else:
            info.update(why='not found')
        return None
    if len(vals) == 1:
        v = vals[0]
    else:
        ps = [(u, say(C, cells, [c for c in known if c.value == u], u)) for u in vals]
        ps.sort(key=lambda t: len(word(t[1])))
        full = len(known) == len(cells)
        v = sp.Piecewise(*[(u, tree(t)) for u, t in ps[:-1]], (ps[-1][0], True), evaluate=False)
    c = say(C, cells, known, v if len(vals) == 1 else None)
    if len(C.L) > 1 and len(c) == 1:
        c = [c[0] + [sp.Ne(*r, evaluate=False) for r in C.thin if not shut_out(C, r, c[0], known)]]
    if odd:                                                             # whole numbers where the formula breaks: their own value, or left out
        s = C.L[0]
        own = {}
        for k, u in odd.items():
            if u is not None:
                own.setdefault(u, []).append(k)
        if own:
            v = sp.Piecewise(*[(u, sp.Or(*[sp.Eq(s, k, evaluate=False) for k in ks]) if len(ks) > 1 else sp.Eq(s, ks[0], evaluate=False)) for u, ks in own.items()], (v, True), evaluate=False)
        no = [sp.Ne(s, k, evaluate=False) for k, u in odd.items() if u is None]
        c = [[r for r in l if not (isinstance(r, sp.Ne) and odd.get(r.rhs) is not None)] + no for l in c or [[]]]
    when = None if all(not l for l in c) or not c else word(c)
    bad = audit(C, v, c, w)
    if 'div' in bad:
        info.pop('diverges_when', None)
    if 'value' in bad:
        note(0, 'last draws', 'the answer does not hold', v, time.time())
        info.update(why='not confirmed')
        return None
    return Found(v, '; '.join(dict.fromkeys(c.by for c in known)), when)


def true_at(C, c, d):
    """a condition (or of ands) at a draw"""
    if not c:
        return True
    for l in c:
        ok = True
        for r in l:
            v = C.N.real(r.lhs - r.rhs, d)
            if v is None:
                return None
            n = r.func.__name__
            ok = ok and (v > 0 if n == 'StrictGreaterThan' else v < 0 if n == 'StrictLessThan' else v >= 0 if n == 'GreaterThan' else v <= 0 if n == 'LessThan' else v != 0 if n == 'Unequality' else v == 0)
        if ok:
            return True
    return False


def audit(C, v, c, div, n=14):
    """the finished sentence once more at new random letters: {'value', 'div'} of what is false. A cell that no draw had met would show here"""
    rnd, bad = random.Random(101), set()
    until = C.clock.left() * 0.6
    for i in range(n):
        if C.clock.left() < until or C.clock.left() < 0.3:
            break
        d = {s: fmpq(rnd.randrange(1, 9)) if s in C.whole else frac(mp.mpf(10) ** mp.mpf(rnd.uniform(-0.6, 0.85)), 100003) for s in C.L}
        d = {s: q if C.N.is_pos(s) or rnd.random() < .5 else -q for s, q in d.items()}
        k, w = C.number(None, d)
        if k == UNKNOWN:
            continue
        if div and k == VALUE and true_at(C, div, d):
            bad.add('div')
        if true_at(C, c, d):
            J = C.job(d)
            z = J.N.num(v, d)
            if k == DIV or z is not None and not C.holds(v, None, [d]):
                bad.add('value')
                note(0, 'last draws', 'false at', {str(s): str(q) for s, q in d.items()}, time.time())
    return bad


def shut_out(C, place, rels, known):
    """is letter = r impossible under the relations anyway?"""
    s, r = place
    for d in [d for c in known for d in c.draws]:
        w = C.N.real(r, d)
        if w is None:
            return False
        e = {**d, s: frac(w, 10 ** 15)}
        v = [C.N.real(q.lhs - q.rhs, e) for q in rels]
        if all(u is not None and (u > 1e-9 if isinstance(q, sp.StrictGreaterThan) else u < -1e-9) for u, q in zip(v, rels)):
            return False
    return True


def together(C, known):
    """one formula for as many cells as possible: also with |s| or sign(s) in place of a letter"""
    forms = list(dict.fromkeys(c.value for c in known))
    if len(forms) < 2:
        return
    cand = list(forms)
    for v in forms:
        o = [v]
        for s in C.L:
            if C.N.is_pos(s) or not any(d[s] < 0 for c in known for d in c.draws):
                continue
            o += [w for u in list(o) for w in (u.xreplace({s: sp.Abs(s)}), sp.sign(s) * u.xreplace({s: sp.Abs(s)}))]
        cand += [u for u in o[:9] if u not in cand]
    best = None
    for v in cand:
        try:
            got = [c for c in known if c.value == v or C.holds(v, c)]
        except SOFT:
            continue
        if best is None or len(got) > len(best[1]):
            best = (v, got)
        if len(got) == len(known):
            break
    v, got = best
    v = v.replace(lambda t: t.is_Pow and isinstance(t.base, sp.Abs) and t.base.args[0].is_Symbol and t.exp.is_Integer and t.exp % 2 == 0, lambda t: t.base.args[0] ** t.exp)
    if len(got) > sum(c.value == got[0].value for c in known):
        for c in got:
            c.value = v


def line_text(C, cells, some, v):
    """intervals of the one letter; a border point between two of them is looked at by itself. v: the formula that must hold there"""
    s, on = C.L[0], [c for c in cells if c in some]
    state = some[0].state
    shut, spans = [], []
    for c in on:
        p, q = c.span
        for e in (p, q):
            if e not in INF and e not in shut and not (C.N.is_pos(s) and e == 0) and point(C, e, state, c.value) and (state != VALUE or e == q or v is not None or True):
                shut.append(e)
        if spans and spans[-1][1] == p and p in shut:
            spans[-1] = (spans[-1][0], q)
        else:
            spans.append((p, q))
    o = intervals(s, spans, shut, C.N.is_pos(s))
    if len(o) > 1 and all(u[1] == w[0] for u, w in zip(spans, spans[1:])):          # everything but single points
        holes = [sp.Ne(s, w[0], evaluate=False) for w in spans[1:]]
        return [intervals(s, [(spans[0][0], spans[-1][1])], shut, C.N.is_pos(s))[0] + holes]
    return o


def point(C, e, state, v):
    """does the claim (value v, or divergence) hold at the letter = e exactly?"""
    from .definite import Job
    s = C.L[0]
    if state == UNKNOWN or s in C.whole and not e.is_Integer:
        return False
    k = (e, state, v)
    C.memo = getattr(C, 'memo', {})
    if k not in C.memo:
        f, a, b = (t.subs(s, e) for t in (C.f, C.a, C.b))
        r = False
        try:
            if not f.has(S.NaN, S.ComplexInfinity):
                J = Job(C.x, Names([], {}), C.clock, {})
                lo, hi = J.N.real(a), J.N.real(b)
                a, b, t = (a, b, 1) if lo <= hi else (b, a, -1)
                w = None if v is None else v.subs(s, e)
                if f == 0 or lo == hi:
                    r = state == VALUE and w is not None and J.N.num(w) == 0
                else:
                    try:
                        J.target(f, a, b, {})
                        r = state == VALUE and w is not None and not w.has(*BAD) and J.agrees(t * w, f, a, b, {}) is True
                    except Q.Diverges:
                        r = state == DIV
        except (Q.NoNumber, *SOFT):
            r = False
        C.memo[k] = r
    return C.memo[k]


def holes(C, cells, div):
    """single places of the letters where the integral diverges although it converges on both sides: [[a = 0], ..]"""
    o = []
    if len(C.L) == 1:
        s = C.L[0]
        seen = [c.span for c in div]
        for e in C.points or []:
            if any(e in p for p in seen) or s in C.whole and not e.is_Integer:
                continue
            if point(C, e, DIV, None):
                o.append([sp.Eq(s, e, evaluate=False)])
        return o
    C.thin = []
    known = [c for c in cells if c.state == VALUE]
    for e in C.E[:8]:
        s = next((s for s in C.L if e.has(s) and sp.expand(sp.diff(e, s)).is_number), None)
        if s is None or C.N.is_pos(s) and e == s or C.clock.left() < 1 or len({c.signs.get(e) for c in known}) < 2:
            continue
        r = sp.expand(-(e - sp.diff(e, s) * s) / sp.diff(e, s))
        g = [t.subs(s, r) for t in (C.f, C.a, C.b)]
        if g[0].has(S.NaN, S.ComplexInfinity):
            continue
        env = {q: v for q, v in known[0].draws[0].items() if q != s}
        D = Cases(g[0], C.x, g[1], g[2], C.clock, C.assume)
        if D.L and D.number(None, {q: env[q] for q in D.L})[0] == DIV:
            C.thin.append((s, r))
            o.append([sp.Eq(s, r, evaluate=False)])
    return o


def space_text(C, cells, some, v):
    ids = {id(c) for c in some}
    rest = [c for c in cells if id(c) not in ids]
    o = cover(some, rest, C.L)
    if len(o) < 2 and all(len(l) < 3 for l in o):
        return o
    free = [s for s in C.L if any(d[s] < 0 for c in cells for d in c.draws)]        # the same with |s|, when the signs of the letters do not matter
    plus = lambda l: [c for c in l if all(d[s] > 0 for d in c.draws for s in C.L)]
    if not plus(some):
        return o
    t = cover(plus(some), plus(rest), C.L)
    t = [[r for r in l if not (r.rhs == 0 and r.lhs in free)] for l in t]
    t = [[r.func(*[z.xreplace({s: sp.Abs(s) for s in free}) for z in (r.lhs, r.rhs)], evaluate=False) for r in l] for l in t]
    if len(t) >= len(o) and len(str(t)) >= len(str(o)):
        return o

    def on(d):
        for l in t:
            v = [C.N.real(r.lhs - r.rhs, d) for r in l]
            if all(u is not None and (u > 0) == isinstance(r, sp.StrictGreaterThan) for u, r in zip(v, l)):
                return True
        return False
    ok = all(on(d) for c in some for d in c.draws + c.more) and not any(on(d) for c in rest for d in c.draws + c.more)
    return t if ok else o
