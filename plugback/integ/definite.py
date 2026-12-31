"""Integrals with limits: solve(f, x, a, b, clock, assume, info) -> Found(value, by, when) or None.

Ways, in this order (each is only a proposal):
    steps          floor and ceiling: cut where they jump, infinitely many steps as a series
    corners        abs, sign, piecewise: cut at the zeros of their arguments
    symmetry       odd, even, periodic, f(x) + f(a+b-x) constant, and the maps c/x and (1-x)/(1+x) (Boros and Moll, Irresistible Integrals,
                   2004, ch. 1; Nahin, Inside Interesting Integrals, 2015, ch. 2)
    antiderivative F(b-) - F(a+), summed over the pieces between the places where F jumps (Jeffrey 1994)
    table          _table.py: Mellin transforms, Beta integrals, Gauss, residues; also after t = exp(x), tan(x), sin(x)^2, x^p
    Frullani       (g(ax) - g(bx))/x (Boros and Moll, ch. 5)
A value is returned only when _quad.py, which knows none of these rules, finds the same number. Integrals with letters: letters.py cuts the space
of the letters into cells and asks this file for each.
info (a dict) gets "why": "diverges" with "where", when the integral has no finite value, or "not confirmed"."""
import time
from collections import namedtuple
from math import gcd
import mpmath as mp
import sympy as sp
from ._order import srt
from sympy import S, oo, pi, I
from .. import clock as ck
from . import _quad as Q, _table as table
from ._ends import Names, Zeros, Limits, Unknown, Many, INF, BAD, lcm, grid

Found = namedtuple('Found', 'value by when')
trace = None
SOFT = (Unknown, Many, ck.Timeout, NotImplementedError, ValueError, TypeError, AttributeError, KeyError, IndexError, ZeroDivisionError, RecursionError, OverflowError, sp.PolynomialError, ArithmeticError)


class No(Exception):
    pass


class Job:
    def __init__(self, x, names, clock, assume):
        self.x, self.N, self.clock, self.assume = x, names, clock, assume or {}
        self.Z, self.L = Zeros(x, names), Limits(x, names)
        self.memo, self.nums, self.anti, self.turns = {}, {}, {}, {}

    # ------------------------------------------------------------ numbers
    def target(self, f, a, b, env, points=None, digits=16):
        """(value, error) by quadrature"""
        key = (f, a, b, tuple(sorted((str(k), str(v)) for k, v in env.items())))
        if key not in self.nums:
            try:
                if points is None:
                    points = self.points(f, a, b)
                if (f, a, b) in self.turns and points is not Many:      # many periods (tested at points): one of them and the rest
                    n, T, r = self.turns[(f, a, b)]
                    p, q = self.target(f, S.Zero, T, env)
                    u, v = self.target(f, a, a + r, env) if r != 0 else (0, 0)
                    self.nums[key] = n * p + u, n * q + v
                else:
                    self.nums[key] = self.stairs(f, a, b, env) if points is Many else Q.number(f, self.x, a, b, env, points, digits, seconds=min(6.0, max(0.5, self.clock.left())))
            except (Q.NoNumber, Q.Diverges, *SOFT) as z:
                self.nums[key] = z
                note(0, 'quadrature', type(z).__name__ + ' ' + str(z), f, time.time())
        r = self.nums[key]
        if isinstance(r, Exception):
            raise r
        return r

    def points(self, f, a, b):
        """corners and singular points; Many: infinitely many steps"""
        fl = [t for t in srt(f.atoms(sp.floor, sp.ceiling)) if t.has(self.x)]
        o = []
        for t in fl:
            if not t.args[0].has(sp.floor, sp.ceiling):
                l = self.levels(t.args[0], a, b)
                if l is None:
                    return Many
                o += l
        f = f.xreplace({t: sp.Dummy('n') for t in fl})
        try:
            o += self.Z.breaks(f, a, b)
        except ck.Timeout:
            raise
        except Exception:
            pass
        return o

    def stairs(self, f, a, b, env, count=44):
        """the pieces between infinitely many steps, added up as numbers (Levin 1973)"""
        t = [t for t in srt(f.atoms(sp.floor, sp.ceiling)) if t.has(self.x)]
        if len(t) != 1:
            raise Q.NoNumber('steps')
        u = t[0].args[0]
        with mp.workdps(40):
            lo, hi = self.N.real(a, env), self.N.real(b, env)
            e = {q: Q.acb(Q.arb(v)) for q, v in env.items()}
            U, F = Q.Tape(u, self.x, e), Q.Tape(f, self.x, e)
            old = Q.flint.ctx.prec
            Q.flint.ctx.prec = 330
            try:
                at = lambda z: Q._mpf(U(Q.acb(Q.arb(mp.nstr(z, 60)))).real.mid())
                far = self.L.probe(u, a, 1, 40, env)
                left = far is not None and abs(far) > 60                 # the steps crowd at a (or at oo when b is)
                p, q = (lo, hi) if left else (hi, lo)
                if mp.isinf(q):
                    q = p + mp.mpf(10) ** 60 * (1 if q > 0 else -1)
                if mp.isinf(p):
                    p = q + mp.mpf(10) ** 60 * (1 if p > 0 else -1)
                step = lambda d: p + (q - p) * d                        # d from 1 to 0
                mp.mp.dps = 70
                d1 = mp.mpf(1)
                v1 = at(step(d1 - mp.mpf(10) ** -45))
                n, vals = int(mp.floor(v1)) + 1, []
                for k in range(count):
                    l, r = d1 * mp.mpf(10) ** -30, d1
                    if at(step(l)) < n + k:
                        raise Q.NoNumber('steps')
                    for _ in range(170):
                        m = mp.sqrt(l * r) if r > 4 * l else (l + r) / 2
                        l, r = (m, r) if at(step(m)) > n + k else (l, m)
                    A, B = sorted((step(r), step(d1)))
                    w, _ = Q.finite(F, Q.arb(mp.nstr(A, 80)), Q.arb(mp.nstr(B, 80)), 16, lambda: 1)
                    vals.append(w.real)
                    d1 = r
                a1 = [mp.levin(variant='u').update(vals[:j])[0] for j in (count - 6, count)]
                return a1[1], abs(a1[1] - a1[0]) * 10 + mp.mpf(10) ** -16
            finally:
                Q.flint.ctx.prec = old
                mp.mp.dps = 40

    def agrees(self, v, f, a, b, env):
        """True, False or None (no number)"""
        try:
            t, e = self.target(f, a, b, env)
        except (Q.NoNumber, Q.Diverges, *SOFT):
            return None
        w = self.N.num(v, env)
        if w is None:
            return None
        scale = max(abs(t), mp.mpf(10) ** -3 if t == 0 or abs(t) < 1e-3 else abs(t))
        if e > 1e-7 * scale:
            return None
        return bool(abs(w - t) <= max(1e-13 * scale, 20 * e))

    def value(self, f, a, b, depth=0):
        """a tree that numbers confirm, or raises No"""
        key = (f, a, b)
        if key in self.memo:
            r = self.memo[key]
            if r is None:
                raise No
            return r
        self.memo[key] = None
        r = self._value(f, a, b, depth)
        self.memo[key] = r
        return r

    def _value(self, f, a, b, depth):
        if self.N.same(a, b) if a not in INF and b not in INF else a == b:
            return S.Zero, 'empty interval'
        if not f.has(self.x) and a not in INF and b not in INF:
            return sp.expand(f * (b - a)), 'constant'
        if self.clock.left() < 0.05 or depth > 7:
            raise No
        for by, way, sec in self.ways(f, a, b, depth):
            t0 = time.time()
            if self.clock.left() < 0.05:
                break
            try:
                with ck.limit(min(sec, max(0.05, self.clock.left())), ck.Timeout):
                    for v in way(f, a, b, depth):
                        if v is None or v.has(*BAD, self.x):
                            continue
                        q = [self.agrees(v, f, a, b, env) for env in self.N.pos]
                        note(depth, by, q, v, t0)
                        if all(r is not False for r in q) and sum(r is True for r in q) >= min(2, len(q)):
                            return v, by
            except No:
                note(depth, by, 'no', None, t0)
            except Exception as z:                                      # rules may fail in any way
                note(depth, by, type(z).__name__ + ' ' + str(z)[:80], None, t0)
        raise No

    def ways(self, f, a, b, depth):
        if f.has(sp.floor, sp.ceiling):
            yield 'steps', self.steps, 12
            return
        if f.has(sp.Abs, sp.sign, sp.Piecewise, sp.Max, sp.Min):
            yield 'symmetry', self.symmetry, 6
            yield 'corners', self.corners, 12
            return
        yield 'symmetry', self.symmetry, 8
        if a in INF or b in INF or self.singular(f, a, b):
            yield 'table', self.table, 6
        elif any(t.is_Pow and t.base.func in (sp.sin, sp.cos, sp.tan) and not (t.exp.is_Integer and abs(t.exp) < 9) for t in f.atoms(sp.Pow)):
            yield 'table', self.table, 6
        yield 'antiderivative', self.newton, 12
        yield 'table', self.table, 6
        yield 'Frullani', self.frullani, 3
        yield 'new variable', self.change, 10
        yield 'term by term', self.terms, 10

    def singular(self, f, a, b):
        return any(not t.exp.is_Integer and not t.exp.has(self.x) for t in f.atoms(sp.Pow) if t.base.has(self.x)) and f.count_ops() < 40

    # ------------------------------------------------------------ cutting
    def pieces(self, f, a, b, cuts, depth, put=None):
        tot, by = S.Zero, None
        ends = [a] + list(cuts) + [b]
        if len(ends) > 6 and put is not None:
            return self.many(ends, put)
        for p, q in zip(ends, ends[1:]):
            g = put(p, q) if put else f
            v, _ = self.value(g, p, q, depth + 1)
            tot += v
        return tot

    def many(self, ends, put):
        """many pieces: one antiderivative for each form of the integrand"""
        tot, F = S.Zero, {}
        for p, q in zip(ends, ends[1:]):
            g = put(p, q)
            if not g.has(self.x):
                tot += g * (q - p)
                continue
            e = sp.expand(g)
            c = {}
            for t in sp.Add.make_args(e):
                k, r = t.as_independent(self.x, as_Add=False)
                if r not in F:
                    l = self.antis(r)
                    if not l:
                        raise No
                    F[r] = l[0]
                tot += k * (self.L.limit(F[r], q, -1) - self.L.limit(F[r], p, 1))
        return sp.expand(tot)

    def inside(self, p, q):
        """an exact point between two others (only for deciding, never shown)"""
        if p in INF and q in INF:
            return S(sp.Rational(37, 101))
        if q == oo:
            return p + sp.Rational(37, 101)
        if p == -oo:
            return q - sp.Rational(37, 101)
        return p + (q - p) * sp.Rational(37, 101)

    def steps(self, f, a, b, depth):
        inner = [t for t in srt(f.atoms(sp.floor, sp.ceiling)) if t.has(self.x) and not t.args[0].has(sp.floor, sp.ceiling)]
        if not inner:
            raise No
        t = sorted(inner, key=sp.default_sort_key)[0]
        u = t.args[0]
        cuts = self.levels(u, a, b)
        if cuts is None:
            yield self.series(f, t, a, b)
            return
        up = isinstance(t, sp.ceiling)

        def put(p, q):
            v = self.N.real(u.subs(self.x, self.inside(p, q)))
            if v is None:
                raise No
            n = sp.Integer(int(mp.ceil(v) if up else mp.floor(v)))
            return f.xreplace({t: n}).doit()
        yield self.pieces(f, a, b, cuts, depth, put)

    def levels(self, u, a, b):
        """all points where u is a whole number; None when there are infinitely many"""
        lo, hi = self.span(u, a, b)
        if lo is None or hi - lo > 3000:
            return None
        o = []
        v = self.x
        if u.is_polynomial(v) and sp.degree(u, v) == 1:
            c1, c0 = sp.Poly(u, v).all_coeffs()
            o = [((k - c0) / c1) for k in range(int(mp.floor(lo)) - 1, int(mp.ceil(hi)) + 2)]
        else:
            for k in range(int(mp.floor(lo)), int(mp.ceil(hi)) + 1):
                o += [p for p, T in self.Z.solve(sp.expand(u - k) if u.is_polynomial(v) else u - k) if T is None] if not u.has(sp.sin, sp.cos, sp.tan) else self.Z.between(u - k, a, b)
        return self.Z.inside([(p, None) for p in srt(set(o))], a, b)

    def span(self, u, a, b):
        lo, hi = mp.inf, -mp.inf
        for env in self.N.pos:
            for z in [mp.mpf(0)] + grid(self.N.real(a, env), self.N.real(b, env), 400):
                if not self.N.real(a, env) < z < self.N.real(b, env):
                    continue
                v = self.N.real(u.subs(self.x, sp.Rational(str(mp.nstr(z, 18)))), env)
                if v is not None:
                    lo, hi = min(lo, v), max(hi, v)
            for p, s in ((a, 1), (b, -1)):
                w = []
                for k in (3, 9, 20, 40):
                    v = self.L.probe(u, p, s, k, env)
                    if v is not None and abs(v.imag) < 1e-20:
                        lo, hi = min(lo, v.real), max(hi, v.real)
                        w.append(v.real)
                if len(w) == 4 and abs(w[3] - w[2]) > 1 and abs(w[2] - w[1]) > 1:
                    return None, None                                   # it runs to infinity
        if mp.isinf(lo) or mp.isinf(hi):
            return None, None
        return lo, hi

    def series(self, f, t, a, b):
        """infinitely many steps: u runs to oo at one end; the pieces are summed"""
        x, u, n = self.x, t.args[0], sp.Symbol('n', integer=True, positive=True)
        if isinstance(t, sp.ceiling) or f.xreplace({t: n}).has(sp.floor, sp.ceiling):
            raise No
        va, vb = self.L.limit(u, a, 1) if True else None, None
        try:
            vb = self.L.limit(u, b, -1)
        except Unknown:
            vb = None
        try:
            va = self.L.limit(u, a, 1)
        except Unknown:
            va = None
        va, vb = self.inf_or(u, a, 1, va), self.inf_or(u, b, -1, vb)
        if vb == oo and va is not None and va != oo:
            first, up = va, True
        elif va == oo and vb is not None and vb != oo:
            first, up = vb, False
        else:
            raise No
        if not first.is_number:
            raise No
        sols = [p for p, T in self.Z.solve(u - n) if T is None] if False else sp.solve(u - n, x)
        sols = [p for p in sols if self.monotone(p, n, a, b, first)]
        if len(sols) != 1:
            raise No
        X = sols[0]
        n0 = sp.floor(first)
        g = f.xreplace({t: n})
        F = self.antis(g, names_too=True)
        tot = S.Zero
        if not F:
            raise No
        F = F[0]
        if first != n0:                                                 # the first, shorter piece
            p, q = (a, X.subs(n, n0 + 1)) if up else (X.subs(n, n0 + 1), b)
            G = F.subs(n, n0)
            tot += G.subs(x, q) - self.L.limit(G, p, 1) if up else self.L.limit(G, q, -1) - G.subs(x, p)
            n0 += 1
        T = F.subs(x, X.subs(n, n + 1)) - F.subs(x, X)
        T = sp.simplify(T if up else -T)
        s = sp.summation(T, (n, n0, oo))
        if s.has(sp.Sum):
            raise No
        return sp.simplify(tot + s)

    def inf_or(self, u, p, side, v):
        if v is not None:
            return v
        w = [self.L.probe(u, p, side, k) for k in (10, 20, 40)]
        return oo if None not in w and w[2].real > w[1].real > w[0].real else None

    def monotone(self, p, n, a, b, first):
        k = sp.ceiling(first) + 1
        v = [p.subs(n, k + j) for j in (0, 1, 2)]
        return all(self.N.less(a, q) and self.N.less(q, b) for q in v)

    def corners(self, f, a, b, depth):
        x = self.x
        at = [t for t in srt(f.atoms(sp.Abs, sp.sign, sp.Piecewise, sp.Max, sp.Min)) if t.has(x)]
        inner = [t for t in at if not any(u != t and t.has(u) for u in at)]
        us = []
        for t in inner:
            us += [t.args[0]] if isinstance(t, (sp.Abs, sp.sign)) else [c.lhs - c.rhs for _, c in t.args if c not in (True, S.true)] if isinstance(t, sp.Piecewise) else [p - q for i, p in enumerate(t.args) for q in t.args[:i]]
        cuts = []
        for u in us:
            cuts += [p for p in self.Z.between(u, a, b) if not any(self.N.same(p, q) for q in cuts)]
        cuts.sort(key=lambda p: self.N.real(p))

        def put(p, q):
            m = self.inside(p, q)
            new = {}
            for t in inner:
                if isinstance(t, (sp.Abs, sp.sign)):
                    v = self.N.real(t.args[0].subs(x, m))
                    if v is None or v == 0:
                        raise No
                    k = S.One if v > 0 else -S.One
                    new[t] = k if isinstance(t, sp.sign) else k * t.args[0]
                elif isinstance(t, sp.Piecewise):
                    for e, c in t.args:
                        if c in (True, S.true):
                            new[t] = e
                            break
                        v = self.N.real((c.lhs - c.rhs).subs(x, m))
                        if v is None:
                            raise No
                        if (v > 0) == isinstance(c, (sp.StrictGreaterThan, sp.GreaterThan)):
                            new[t] = e
                            break
                    else:
                        raise No
                else:
                    v = sorted(t.args, key=lambda e: self.N.real(e.subs(x, m)))
                    new[t] = v[-1] if isinstance(t, sp.Max) else v[0]
            return f.xreplace(new)
        yield self.pieces(f, a, b, cuts, depth, put)

    # ------------------------------------------------------------ symmetry
    def compare(self, f, phi, a, b, jac=None):
        """(ratio, sum): what f(phi(x))|phi'(x)| / f(x) and f + f(phi)|phi'| are if they are constant at all sample points, else None"""
        x = self.x
        r, s, k = None, None, 0
        ok_r, ok_s = True, True
        for env in self.N.pos:
            old = Q.flint.ctx.prec
            Q.flint.ctx.prec = 160
            try:
                e = {q: Q.acb(Q.arb(v)) for q, v in env.items()}
                F, P = Q.Tape(f, x, e), Q.Tape(phi, x, e)
                J = Q.Tape(jac, x, e) if jac is not None else None
                lo, hi = self.N.real(a, env), self.N.real(b, env)
                rs = ss = None
                for j in (0.0713, 0.193, 0.338, 0.4487, 0.617, 0.794, 0.953):
                    z = mp.tan(mp.pi * (j - 0.5)) if mp.isinf(lo) and mp.isinf(hi) else lo + mp.mpf(j) / (1 - j) if mp.isinf(hi) else hi - mp.mpf(j) / (1 - j) if mp.isinf(lo) else lo + (hi - lo) * j
                    z = Q.acb(Q.arb(mp.nstr(z, 20)))
                    u = Q.value(F, z)
                    w = P(z)
                    v = Q.value(F, w)
                    if u is None or v is None:
                        continue
                    if J is not None:
                        v = v * J(z)
                    u, v = Q._mpc(u), Q._mpc(v)
                    k += 1
                    if u == 0:
                        if v != 0:
                            ok_r = False
                    else:
                        c = v / u
                        rs = c if rs is None else rs
                        ok_r = ok_r and abs(c - rs) < 1e-13 * abs(rs)
                    ss = u + v if ss is None else ss
                    ok_s = ok_s and abs(u + v - ss) < 1e-13 * (abs(u) + abs(v))
                if rs is not None:
                    q = 1 if abs(rs - 1) < 1e-13 else -1 if abs(rs + 1) < 1e-13 else 0
                    r = q if r is None or r == q else 0
            finally:
                Q.flint.ctx.prec = old
        if k < 4 * len(self.N.pos):
            return None, False
        return (r if ok_r and r else None), ok_s

    def symmetry(self, f, a, b, depth):
        x = self.x
        whole = a == -oo and b == oo
        if a not in INF and b not in INF:
            yield from self.periodic(f, a, b, depth)
        if whole or a not in INF and b not in INF:
            phi = a + b - x if not whole else -x
            m = (a + b) / 2 if not whole else S.Zero
            r, s = self.compare(f, phi, a, b)
            if r == -1:
                yield S.Zero
            if r == 1:
                v, _ = self.value(f, a, m, depth + 1) if depth < 6 else (_ for _ in ()).throw(No())
                yield 2 * v
            if s and not whole:
                v = self.at(f, m)
                if v is None:
                    v = sp.simplify(f + f.subs(x, phi)) / 2
                if not v.has(x):
                    yield v * (b - a)
            if r is None and not s:
                g = sp.expand(f)                                        # odd terms drop out
                if g.is_Add and len(g.args) < 20:
                    keep, some = [], False
                    for t in g.args:
                        q, _ = self.compare(t, phi, a, b)
                        some |= q == -1
                        if q != -1:
                            keep.append(t)
                    if some:
                        v, _ = self.value(sp.Add(*keep), a, b, depth + 1) if keep else (S.Zero, '')
                        yield v
        maps = [(a + b - x, S.One, (a + b) / 2)] if a not in INF and b not in INF else [(-x, S.One, S.Zero)] if whole else []
        if a == 0 and b == oo:
            for c in self.scales(f):
                maps.append((c / x, c / x ** 2, sp.sqrt(c)))
        if a == 0 and b not in INF:
            maps.append((b * (b - x) / (b + x), 2 * b ** 2 / (b + x) ** 2, b * (sp.sqrt(2) - 1)))
        fs = list(sp.Mul.make_args(f))
        for phi, jac, fix in maps:
            if (phi, jac) != (maps[0][0], S.One) or a == 0 and b == oo:
                r, s = self.compare(f, phi, a, b, jac)
                if r == -1:
                    yield S.Zero
            if not 1 < len(fs) < 7:
                continue
            for i, l in enumerate(fs):
                if not l.has(x):
                    continue
                R = f / l
                r, _ = self.compare(R, phi, a, b, jac)
                if r != 1:
                    continue
                q, s = self.compare(l, phi, a, b)
                if s:
                    c = self.at(l, fix)
                    if c is None:
                        continue
                    v, _ = self.value(R, a, b, depth + 1)
                    yield sp.simplify(c) * v

    def at(self, f, p):
        try:
            v = f.subs(self.x, p)
            return None if v.has(*BAD) or self.N.num(v) is None else v
        except SOFT:
            return None

    def scales(self, f):
        """c for x -> c/x: from the denominators"""
        o = [S.One]
        for t in srt(f.atoms(sp.Pow, sp.log)):
            u = t.base if t.is_Pow else t.args[0]
            if u.has(self.x) and u.is_polynomial(self.x):
                p = sp.Poly(u, self.x)
                c = p.TC() / p.LC()
                if p.degree() > 0 and c != 0 and c.could_extract_minus_sign() is False:
                    c = sp.powdenest(c ** sp.Rational(2, p.degree()), force=True)
                    if c not in o:
                        o.append(c)
        return o[:4]

    def periodic(self, f, a, b, depth):
        x = self.x
        ks = set()
        for t in srt(f.atoms(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)):
            if t.has(x):
                k = sp.expand(t.args[0]).coeff(x, 1)
                if k == 0 or k.has(x) or sp.expand(t.args[0] - k * x).has(x):
                    return
                ks.add(k)
        if not ks:
            return
        k0 = sorted(ks, key=sp.default_sort_key)[0]
        q = [sp.cancel(k / k0) for k in ks]
        if not all(r.is_Rational for r in q):
            return
        n = lcm(r.q for r in q)
        g = sp.Rational(gcd(*[int(r * n) for r in q]), n)
        T = 2 * pi / (g * k0)
        if (self.N.real(T) or 0) < 0:
            T = -T
        r, _ = self.compare(f, x + T, a, b)
        if r != 1:
            return
        for d in (3, 2):
            r, _ = self.compare(f, x + T / d, a, b)
            if r == 1:
                T = T / d
        n = self.N.real((b - a) / T)
        if n is None:
            return
        n = int(mp.floor(n + mp.mpf(10) ** -15))
        rest = sp.simplify(b - a - n * T)
        if n < 1 or n == 1 and rest == 0 and (a == 0 or a == -T / 2):
            return
        z = lambda p, q: self.value(f, p, q, depth + 1)[0] if p != q else S.Zero
        if n > 30:
            self.turns[(f, a, b)] = (n, T, rest)
            self.nums = {k: v for k, v in self.nums.items() if k[:3] != (f, a, b)}
        if rest == 0:
            yield n * z(S.Zero, T)
        elif n >= 2:
            yield n * z(S.Zero, T) + z(a, a + rest)

    # ------------------------------------------------------------ antiderivative
    def antis(self, f, names_too=False):
        """antiderivatives, those without jumps first"""
        if f not in self.anti:
            from . import front, smooth
            sec = min(9.0, max(0.1, self.clock.left()))
            r = front.antiderivative(f, self.x, ck.Clock(sec), self.assume, want=1)
            o = []
            for t in r:
                if t.expr.has(sp.Integral):
                    continue
                try:
                    with ck.limit(1.5, ck.Timeout):
                        g = smooth.real_form(t.expr, f, self.x, self.assume)
                        h = smooth.no_jumps(g, f, self.x, self.assume)
                        o += [e for e in (h, g) if e not in o]
                except SOFT:
                    pass
                if t.expr not in o:
                    o.append(t.expr)
            self.anti[f] = o
        return self.anti[f]

    def newton(self, f, a, b, depth):
        err = None
        for F in self.antis(f):
            try:
                v = self.between(F, f, a, b)
            except SOFT as z:
                note(depth, 'limits', type(z).__name__ + ' ' + str(z)[:60], F, time.time())
                err = z
                continue
            yield v
        if err is not None:
            raise No

    def between(self, F, f, a, b):
        try:
            cuts = self.Z.breaks(F, a, b)
        except Unknown:
            cuts = []                                                   # maybe there are none: the numbers decide
        tot = S.Zero
        for p, q in zip([a] + cuts, cuts + [b]):
            tot += self.L.limit(F, q, -1) - self.L.limit(F, p, 1)
        return tot

    # ------------------------------------------------------------ tables
    def table(self, f, a, b, depth):
        x = self.x
        if b == oo and a not in INF and a != 0:
            return
        if a == -oo and b not in INF:
            f, a, b = f.subs(x, -x), -b, oo
        g = [f]
        try:
            e = sp.expand(sp.powsimp(sp.expand(f)))
            if e != f:
                g.append(e)
            if f.has(sp.sin, sp.cos):
                t = sp.expand(reduced(f))
                if t not in g:
                    g.append(t)
        except SOFT:
            pass
        if a == -oo and b == oo:
            for h in g[:1]:
                yield self.realize(table.gauss(h, x))
                yield self.realize(table.line(h, x, self.N))
            return
        if a == 0 and b == oo:
            if f.is_rational_function(x) and self.compare(f, -x, -oo, oo)[0] == 1:
                v = self.realize(table.line(f, x, self.N))
                yield None if v is None else v / 2
            for h in g:
                v = table.mellin(h, x, sp.Add.make_args(h))
                yield v
                if v is not None and any(t.exp.free_symbols - {x} for t in f.atoms(sp.Pow) if t.base == x):
                    yield -v                                            # x^p with p < 0: 1/|p|
            yield self.realize(table.rational_power(f, x, self.N))
            r, _ = self.compare(f, -x, -oo, oo) if not f.has(sp.log) else (None, None)
            if r == 1:
                v = self.realize(table.gauss(f, x))
                yield None if v is None else v / 2
                v = self.realize(table.line(f, x, self.N))
                yield None if v is None else v / 2
            yield from self.exponential(f)
            return
        if a not in INF and b not in INF:
            if a == 0 and b == pi / 2:
                yield table.wallis(f, x)
            for h in g:
                yield table.beta(h, x, a, b)
            if (a, b) == (0, 1) and f.has(sp.log):                       # x = exp(-t)
                t = sp.Dummy('t', positive=True)
                h = sp.expand(sp.powsimp(f.subs(x, sp.exp(-t)) * sp.exp(-t)))
                h = sp.expand_log(h, force=True)
                for h in (h, sp.powsimp(sp.expand(h))):
                    v = table.mellin(h.xreplace({t: x}), x, sp.Add.make_args(h.xreplace({t: x})))
                    yield v

    def exponential(self, f):
        """R(exp(c x)) x^k written so that single exponentials stand in the denominators"""
        x = self.x
        if not f.has(sp.exp) and not f.has(sp.sinh, sp.cosh, sp.tanh):
            return
        t = sp.Dummy('t')
        g = f.rewrite(sp.exp)
        ks = [sp.expand(a.exp).coeff(x, 1) for a in srt(g.atoms(sp.exp)) if a.has(x)]
        if not ks or any(k == 0 or k.has(x) for k in ks):
            return
        q = [sp.cancel(k / ks[0]) for k in ks]
        if not all(r.is_Rational for r in q):
            return
        n = lcm(r.q for r in q)
        c = ks[0] / n * gcd(*[int(r * n) for r in q])
        if (self.N.real(c) or 0) < 0:
            c = -c
        h = g.replace(lambda a: isinstance(a, sp.exp) and a.has(x), lambda a: t ** sp.cancel(sp.expand(a.exp).coeff(x, 1) / c) * sp.exp(sp.expand(a.exp - sp.expand(a.exp).coeff(x, 1) * x)))
        o = S.Zero
        for u in sp.Add.make_args(sp.expand(h)):
            k, r = u.as_independent(t, as_Add=False)
            if not r.is_rational_function(t):
                return
            r = r.subs(t, 1 / t)
            r = sp.apart(sp.factor(r), t).subs(t, 1 / t) if False else sp.apart(sp.together(h), t) if not h.has(x) else sp.apart(r, t).subs(t, 1 / t)
            o += (k * r) if h.has(x) else r
            if not h.has(x):
                break
        o = o.subs(t, sp.exp(c * x))
        yield table.mellin(o, x, sp.Add.make_args(sp.expand(o, power_exp=False)))

    def realize(self, v):
        if v is None or not v.has(I):
            return v
        w = self.N.num(v)
        if w is None or abs(w.imag) > 1e-20 * (1 + abs(w)):
            return v
        return plain(v, self)

    def frullani(self, f, a, b, depth):
        x = self.x
        if a != 0 or b != oo:
            raise No
        g = sp.expand(f * x)
        ts = sp.Add.make_args(g)
        if len(ts) != 2:
            raise No
        c, u = ts[0].as_independent(x, as_Add=False)
        d, v = ts[1].as_independent(x, as_Add=False)
        if sp.simplify(c + d) != 0:
            c, d, u, v = S.One, -S.One, ts[0], -ts[1]
        if self.N.real(u.subs(x, 1)) is None:
            raise No
        for k in self.ratios(u, v):
            t = sp.Dummy('t')
            if sp.simplify(u.subs(x, k * t) - v.subs(x, t)) == 0:       # v(x) = u(k x)
                lo, hi = self.L.limit(u, S.Zero, 1), self.L.limit(u, oo, -1)
                yield c * (lo - hi) * sp.log(k)

    def ratios(self, u, v):
        x, o = self.x, []
        cs = lambda e: [t.coeff(x, 1) for t in srt(e.atoms(sp.Mul)) if t.has(x) and not sp.expand(t - t.coeff(x, 1) * x).has(x)] + ([S.One] if e.has(x) else [])
        for p in cs(u):
            for q in cs(v):
                if p != 0 and q != 0 and q / p not in o:
                    o.append(q / p)
        return o[:9]

    def change(self, f, a, b, depth):
        """a new variable that leads into the tables"""
        x = self.x
        if depth > 4:
            raise No
        t = sp.Dummy('t', positive=True)
        todo = []
        E = [k for k in srt({sp.expand(u.exp).coeff(x, 1) for u in f.rewrite(sp.exp).atoms(sp.exp) if u.has(x)}) if k != 0] if f.has(sp.exp, sp.sinh, sp.cosh, sp.tanh, sp.sech, sp.csch, sp.coth) else []
        if E and a in (-oo, 0) and b == oo and all(self.N.real(k) is not None for k in E):
            for k in sorted(E, key=lambda k: (bool(k.free_symbols), abs(self.N.real(k))))[:3 if any(k.free_symbols for k in E) else 1]:       # numbers before letters
                k = k if self.N.real(k) > 0 else -k
                g = sp.powsimp(sp.powdenest(f.rewrite(sp.exp).subs(x, sp.log(t) / k), force=True)) / (k * t)
                todo.append((g, S.Zero if a == -oo else S.One, oo))
        if f.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc) and a == 0 and b == pi / 2:
            g = f.subs(x, sp.atan(t)) / (1 + t ** 2)
            todo.append((sp.powsimp(sp.simplify(g)), S.Zero, oo))
            h = sp.powdenest(sp.expand_log(f.replace(sp.tan, lambda u: sp.sin(u) / sp.cos(u)).replace(sp.cot, lambda u: sp.cos(u) / sp.sin(u)).subs({sp.sin(x): sp.sqrt(t), sp.cos(x): sp.sqrt(1 - t)}), force=True), force=True)
            if not h.has(x):
                todo.append((h / (2 * sp.sqrt(t) * sp.sqrt(1 - t)), S.Zero, S.One))
        if f.has(sp.log) and a == 1 and b == oo:
            todo.append((sp.powsimp(sp.expand_log(f.subs(x, 1 / t), force=True)) / t ** 2, S.Zero, S.One))
        ps = {abs(u.exp) for u in srt(f.atoms(sp.Pow)) if u.base == x and u.exp.is_Rational and u.exp.q > 1}
        if ps and a == 0:
            n = lcm(p.q for p in ps)
            todo.append((sp.powdenest(f.subs(x, t ** n), force=True) * n * t ** (n - 1), S.Zero, b if b == oo else b ** sp.Rational(1, n)))
        for g, p, q in todo:
            g = g.xreplace({t: x})
            if g.has(sp.zoo, sp.nan):
                continue
            try:
                yield self.value(g, p, q, depth + 3)[0]
            except No:
                continue

    def terms(self, f, a, b, depth):
        """term by term, when every term converges"""
        if depth > 5:
            raise No
        for g in dict.fromkeys((f, sp.expand(f), sp.expand(reduced(f)) if f.has(sp.sin, sp.cos) else f)):
            if g.is_Add and len(g.args) < 13:
                yield sp.Add(*[self.value(t, a, b, depth + 1)[0] for t in g.args])


def reduced(f):
    """products of sines and cosines as sums (product formulas, DLMF 4.21)"""
    from sympy.simplify.fu import TR8, TR7
    return TR8(sp.expand(f))


def note(*a):
    if trace is not None:
        d, by, what, v, t0 = a
        trace.append('  ' * d + '%s: %s %s (%.2f s)' % (by, what, str(v)[:200] if v is not None else '', time.time() - t0))


# ---------------------------------------------------------------- the form of the value
def size(e):
    """length, with a price for what is hard to read: complex numbers, powers and long numbers under a logarithm, angles of angles"""
    n = len(str(e)) + 40 * e.has(I) + 6 * e.count_ops()
    for t in srt(e.atoms(sp.log)):
        n += 60 * any(not p.exp.is_Rational for p in t.args[0].atoms(sp.Pow)) + 3 * max([0] + [len(str(q)) - 6 for q in t.args[0].atoms(sp.Rational)])
    for t in srt(e.atoms(sp.sin, sp.cos, sp.tan)):
        n += 80 * t.args[0].has(sp.acos, sp.asin, sp.atan)
    return n


def plain(v, job, sec=1.0):
    """the shortest of a few equal forms"""
    N = job.N
    o = [v]

    def add(fn):
        try:
            with ck.limit(sec, ck.Timeout):
                w = fn(o[0])
                if w is not None and w not in o and not w.has(*BAD) and all(same(N, v, w, e) for e in N.pos):
                    o.append(w)
        except SOFT:
            pass
    if v.is_Rational:
        return v
    add(lambda e: sp.nsimplify(e) if e.is_Rational else sp.powdenest(sp.expand(e)))
    if v.count_ops() < 250:
        if v.has(I):
            w = N.num(v)
            if w is not None and abs(w.imag) < 1e-20 * (1 + abs(w)):
                real = {q: sp.Symbol(q.name, positive=True) for q in N.syms}
                back = {r: q for q, r in real.items()}
                add(lambda e: sp.simplify(sp.re(sp.expand(e.xreplace(real), complex=True))).xreplace(back))
                add(lambda e: sp.simplify(e.xreplace(real).rewrite(sp.cos)).xreplace(back))
        if N.syms:                                                      # the letters are positive here; numbers test it
            put = {q: sp.Symbol(q.name, positive=True) for q in N.syms}
            back_ = {r: q for q, r in put.items()}
            add(lambda e: sp.simplify(e.xreplace(put)).xreplace(back_))
        add(sp.simplify)
        add(lambda e: sp.logcombine(sp.simplify(e), force=False))
        add(sp.radsimp)
        add(lambda e: sp.simplify(sp.gammasimp(e)) if e.has(sp.gamma) else None)
        add(lambda e: sp.expand_log(sp.expand(e), force=True))
        add(lambda e: sp.simplify(sp.expand_log(e, force=True)))
        add(lambda e: sp.expand(sp.simplify(sp.expand_func(e))) if e.has(sp.gamma, sp.zeta, sp.polylog, sp.polygamma) else None)
        add(lambda e: sp.factor_terms(sp.expand(e)))
    return min(o, key=size)


def same(N, v, w, env):
    a, b = N.num(v, env), N.num(w, env)
    return a is not None and b is not None and abs(a - b) <= 1e-22 * (1 + abs(a))


def clean(v, job):
    from .. import lang
    for w in (plain(v, job), v):
        try:
            lang.show(w)
            return w
        except (lang.Unprintable, ValueError):
            continue
    return None


# ---------------------------------------------------------------- the door
def solve(f, x, a, b, clock=None, assume=None, info=None):
    info = {} if info is None else info
    clock = clock if clock is not None and hasattr(clock, 'left') else ck.Clock(20 if clock is None else clock)
    if (f.free_symbols | a.free_symbols | b.free_symbols) - {x}:
        if not f.has(x) and a not in INF and b not in INF:
            return Found(sp.expand(f * (b - a)), 'constant', None)
        from . import letters
        return letters.solve(f, x, a, b, clock, assume, info)
    names = Names([], assume)
    if a not in INF and b not in INF and names.less(b, a):
        r = solve(f, x, b, a, clock, assume, info)
        return None if r is None else Found(sp.expand(-r.value) if not r.value.is_Mul else -r.value, r.by, r.when)
    if a == oo or b == -oo:
        r = solve(f, x, b, a, clock, assume, info) if a != b else None
        return None if r is None else Found(-r.value, r.by, r.when)
    J = Job(x, names, clock, assume)
    if not f.has(x) and a not in INF and b not in INF:
        return Found(sp.expand(f * (b - a)), 'constant', None)
    # does it converge?
    bad = []
    for env in names.pos:
        try:
            J.target(f, a, b, env)
        except Q.Diverges as z:
            bad.append(str(z))
        except (Q.NoNumber, *SOFT):
            pass
    if bad:
        info.update(why='diverges', where=bad[0])
        return None
    try:
        v, by = J.value(f, a, b)
    except No:
        info.update(why='not found')
        return None
    v = clean(v, J)
    if v is None or not all(J.agrees(v, f, a, b, e) is not False for e in names.pos):
        info.update(why='not confirmed')
        return None
    return Found(v, by, None)
