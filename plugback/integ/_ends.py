"""Where a function of one real variable has corners and singular points between two bounds, and its one-sided limits there.
Zeros of a tree: polynomials by radicals, one function of x at a time by its inverse, sines and cosines together by t = tan(u/2)
(the textbook way, e.g. Stewart, Calculus, 7.4). Limits: by the limits of the parts (Rudin, Principles, ch. 4); only what is
undecided (0*oo, oo-oo) goes to SymPy's limit (Gruntz 1996; BSD licence). Every zero and every limit is looked at in numbers."""
from collections import namedtuple
import mpmath as mp
import sympy as sp
from ._order import srt
from sympy import S, oo, pi
import flint
from flint import acb, arb, fmpq
from .. import clock as ck
from ..signs import sign
from ._num import Ev, NoValue, _name
from . import _quad as Q

INF = (S.Infinity, S.NegativeInfinity)
BAD = (S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity)


def lcm(ns):
    """least common multiple of any number of whole numbers"""
    r = 1
    for n in ns:
        r = sp.ilcm(r, int(n))
    return r


class Unknown(Exception):
    """zeros or limits that could not be found"""


class Many(Exception):
    """infinitely many zeros in the interval"""


class Names:
    """numbers for the parameters: draws, the first ones all positive; comparisons that hold for all of them"""

    def __init__(self, syms, assume=None, n=3):
        import random
        rnd = random.Random(5)
        self.syms = sorted(syms, key=lambda s: s.name)
        assume = assume or {}
        pos = lambda s: bool(s.is_positive) or assume.get(s.name) == 'positive'
        whole = lambda s: bool(s.is_integer) or 'integer' in str(assume.get(s.name))
        one = lambda s: fmpq(rnd.randrange(1, 6)) if whole(s) else fmpq(rnd.randrange(450, 2900), 1009)
        self.pos = [{s: one(s) for s in self.syms} for _ in range(n if self.syms else 1)]
        self.free = [s for s in self.syms if not pos(s)]
        self.any = [{s: one(s) * (1 if pos(s) else sign(i + 1, j)) for j, s in enumerate(self.syms)} for i in range(4)] if self.free else []

    def num(self, e, env=None, prec=200):
        """number of a tree without x (mpmath), None when there is none"""
        env = self.pos[0] if env is None else env
        old = flint.ctx.prec
        flint.ctx.prec = prec
        try:
            v = Ev({s: acb(arb(q)) for s, q in env.items()}, None).val(e)
            if not v.is_finite() or v.rad() > arb(10) ** -20 * (1 + abs(v)):
                return None
            with mp.workdps(40):
                return Q._mpc(v)
        except Q.ERR:
            return None
        finally:
            flint.ctx.prec = old

    def real(self, e, env=None):
        if e in INF:
            return mp.inf if e == oo else -mp.inf
        v = self.num(e, env)
        if v is None or abs(v.imag) > 1e-20 * (1 + abs(v)):
            return None
        return v.real

    def less(self, a, b):
        """a < b for every draw? None: not the same answer for all"""
        o = set()
        for env in self.pos:
            u, v = self.real(a, env), self.real(b, env)
            if u is None or v is None:
                return None
            o.add(-1 if u < v and not mp.almosteq(u, v, 1e-18, 1e-18) else 0 if u == v or mp.almosteq(u, v, 1e-18, 1e-18) else 1)
        return None if len(o) > 1 else o.pop() < 0

    def same(self, a, b, tol=1e-20):
        for env in self.pos:
            u, v = self.num(a, env), self.num(b, env)
            if u is None or v is None or abs(u - v) > tol * (1 + abs(u) + abs(v)):
                return False
        return True


# ---------------------------------------------------------------- zeros
class Zeros:
    def __init__(self, x, names):
        self.x, self.N, self.memo = x, names, {}

    def between(self, u, a, b):
        """all zeros and poles of u with a < x < b, in order; Unknown when there may be others"""
        key = (u, a, b)
        if key not in self.memo:
            try:
                self.memo[key] = self._between(u, a, b)
            except (Unknown, Many) as z:
                self.memo[key] = z
        r = self.memo[key]
        if isinstance(r, Exception):
            raise r
        return r

    def _between(self, u, a, b):
        if not u.has(self.x):
            return []
        try:
            n, d = sp.fraction(sp.together(u))
            fam = self.solve(n) + (self.solve(d) if d.has(self.x) else [])
        except Unknown:
            if self.quiet(u, a, b):
                return []
            raise
        return self.inside(fam, a, b)

    def inside(self, fam, a, b):
        o = []
        for p, T in fam:
            if T is None:
                o.append(p)
                continue
            lo, hi, t, q = (self.N.real(e) for e in (a, b, T, p))
            if t is None or q is None or t == 0:
                raise Unknown
            if mp.isinf(lo) or mp.isinf(hi):
                raise Many
            t0 = abs(t)
            k0, k1 = int(mp.floor((lo - q) / t0)) - 1, int(mp.ceil((hi - q) / t0)) + 1
            if k1 - k0 > 5000:
                raise Many
            T = T if t > 0 else -T
            o += [sp.expand(p + k * T) for k in range(k0, k1 + 1)]
        keep = []
        for p in o:
            if p in BAD:
                continue
            v = self.N.num(p)
            if v is None:
                raise Unknown
            if any(abs(w.imag) > 1e-20 * (1 + abs(w)) for w in [self.N.num(p, e) or mp.mpc(0) for e in self.N.pos]):
                if len({abs((self.N.num(p, e) or mp.mpc(0)).imag) > 1e-20 for e in self.N.pos}) > 1:
                    raise Unknown
                continue
            l, r = self.N.less(a, p), self.N.less(p, b)
            if l is None or r is None:
                raise Unknown
            if l and r and not any(self.N.same(p, q) for q in keep):
                keep.append(p)
        v = {p: self.N.real(p) for p in keep}
        keep.sort(key=v.get)
        if len(keep) < 60 and any(self.N.less(p, q) is not True for p, q in zip(keep, keep[1:])):
            raise Unknown
        return keep

    def quiet(self, u, a, b, n=300):
        """no sign change and nothing close to zero at many points, for all draws"""
        for env in self.N.pos:
            e = {s: acb(arb(q)) for s, q in env.items()}
            f = Q.Tape(u, self.x, e)
            last = None
            size = []
            for z in grid(self.N.real(a, env), self.N.real(b, env), n):
                v = Q.value(f, acb(arb(mp.nstr(z, 25))))
                if v is None or not v.imag.contains(0):
                    return False
                if last is not None and (v.real > 0) != last or v.real.contains(0):
                    return False
                last = bool(v.real > 0)
                size.append(abs(Q._mpf(v.real.mid())))
            size.sort()
            if size[0] < 1e-4 * size[len(size) // 2]:
                return False
        return True

    # -- symbolic
    def solve(self, e, deep=0):
        """[(zero, period or None), ..] of the numerator tree e"""
        x = self.x
        if deep > 6:
            raise Unknown
        if not e.has(x):
            return []
        if e == x:
            return [(S.Zero, None)]
        if e.is_Mul:
            return [r for a in e.args for r in self.solve(a, deep + 1)]
        if isinstance(e, sp.exp):
            return self.solve(sp.fraction(sp.together(e.exp))[1], deep + 1)          # exp(1/x): the pole of the exponent matters
        if e.is_Pow:
            if e.base.has(x) and not e.exp.has(x):
                n, d = sp.fraction(sp.together(e.base))
                return self.solve(n, deep + 1) + self.solve(d, deep + 1)
            raise Unknown
        if not e.is_Add:
            return self.inverse(e, S.Zero, deep)
        if e.is_polynomial(x):
            return self.poly(e, x)
        n, d = sp.fraction(sp.together(e))
        if d.has(x):
            return self.solve(n, deep + 1) + self.solve(d, deep + 1)
        f = sp.factor_terms(n)
        if f.is_Mul:
            return self.solve(f, deep + 1)
        return self.kernels(n, deep)

    def poly(self, e, t):
        o = []
        try:
            fs = sp.factor_list(e, t)[1]
        except sp.PolynomialError:
            raise Unknown
        for f, _ in fs:
            p = sp.Poly(f, t)
            if p.degree() == 1:
                a, b = p.all_coeffs()
                o.append((-b / a, None))
            elif p.degree() == 2:
                a, b, c = p.all_coeffs()
                D = b * b - 4 * a * c
                v = [self.N.real(D, env) for env in self.N.pos]
                if any(w is None for w in v) or len({w > 0 for w in v}) > 1:
                    raise Unknown
                if v[0] < 0:
                    continue
                r = sp.sqrt(sp.factor(D))
                o += [((-b - r) / (2 * a), None), ((-b + r) / (2 * a), None)]
            else:
                rs = sp.roots(p)
                if sum(rs.values()) == p.degree():
                    o += [(r, None) for r in rs]
                elif p.domain.is_ZZ or p.domain.is_QQ:
                    if p.count_roots():
                        raise Unknown
                else:
                    raise Unknown
        return o

    def kernels(self, e, deep):
        """e in one function of x (and its powers): zeros in that function, then its inverse"""
        x = self.x
        fs = [a for a in srt(e.atoms(sp.Function, sp.Pow)) if a.has(x)]
        for k in sorted([a for a in fs if not a.is_Pow or isinstance(a, sp.exp)], key=sp.count_ops, reverse=True):       # powers of one function
            if not isinstance(k, sp.exp):
                qs = [a.exp for a in fs if a.is_Pow and a.base == k]
                if all(q.is_Rational for q in qs):
                    n = lcm([q.q for q in qs] + [1])
                    t = sp.Dummy('t', real=True)
                    p = e.xreplace({a: t ** (a.exp * n) for a in fs if a.is_Pow and a.base == k}).xreplace({k: t ** n})
                    if not p.has(x) and (p.is_polynomial(t) or p.is_rational_function(t)):
                        rs = [r for r, _ in self.poly(sp.fraction(sp.together(p))[0], t)]
                        return [z for r in rs if n == 1 or (self.N.real(r) or 0) >= 0 for z in self.inverse(k, r ** n, deep)]
        trig = [a for a in fs if isinstance(a, (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc))]
        t = sp.Dummy('t', real=True)
        if trig:
            us = list(dict.fromkeys(a.args[0] for a in trig))
            u0 = sorted(us, key=sp.count_ops)[0]
            ks = [sp.cancel(u / u0) for u in us]
            if not all(k.is_Rational for k in ks):
                raise Unknown
            g = sp.Rational(1, lcm(k.q for k in ks))
            w = u0 * g
            v = sp.Dummy('v')
            h = e.xreplace({a: a.func(sp.cancel(a.args[0] / w) * v) for a in trig})
            if h.has(x):
                raise Unknown
            h = sp.expand_trig(h.rewrite(sp.cos) if h.has(sp.sec) else h)
            h = sp.fraction(sp.together(h.rewrite([sp.tan, sp.cot, sp.csc], sp.sin) if False else h.replace(sp.tan, lambda q: sp.sin(q) / sp.cos(q)).replace(sp.cot, lambda q: sp.cos(q) / sp.sin(q)).replace(sp.sec, lambda q: 1 / sp.cos(q)).replace(sp.csc, lambda q: 1 / sp.sin(q))))[0]
            s, c = sp.symbols('s_ c_')
            p = sp.expand(h.xreplace({sp.sin(v): s, sp.cos(v): c}))
            if p.has(v):
                raise Unknown
            for k, z in ((s, 1 - c ** 2), (c, 1 - s ** 2)):
                q = sp.expand(p).replace(lambda a: a.is_Pow and a.base == k and a.exp.is_Integer and a.exp > 1, lambda a: z ** (a.exp // 2) * k ** (a.exp % 2))
                q = sp.expand(q)
                if not q.has(k):
                    other = c if k == s else s
                    o = []
                    for r, _ in self.poly(q, other):
                        o += self.inverse((sp.cos if other == c else sp.sin)(w), r, deep)
                    return o
            if sp.Poly(p, s, c).total_degree() == 1 and p.subs({s: 0, c: 0}) == 0:
                A, B = p.coeff(s, 1), p.coeff(c, 1)
                return self.inverse(sp.tan(w), -B / A, deep)
            h = sp.fraction(sp.together(p.subs({s: 2 * t / (1 + t ** 2), c: (1 - t ** 2) / (1 + t ** 2)})))[0]
            o = []
            for r, _ in self.poly(h, t):
                o += self.inverse(sp.tan(w / 2), r, deep)
            if sp.simplify(p.subs({s: 0, c: -1})) == 0:
                o += self.inverse(sp.cos(w), -S.One, deep)
            return o
        top = [a for a in fs if not any(b != a and b.has(a) for b in fs)]
        exps = [a for a in top if a.is_Pow or isinstance(a, sp.exp)]
        if exps and len(exps) == len(top) and all(not a.base.has(x) for a in exps):
            es = [sp.expand(a.exp * sp.log(a.base)) for a in exps]
            q = [sp.cancel(u / es[0]) for u in es]
            if all(r.is_Rational for r in q):
                g = es[0] / lcm(r.q for r in q)
                p = e.xreplace({a: t ** sp.cancel(u / g) for a, u in zip(exps, es)})
                if not p.has(x):
                    return [z for r, _ in self.poly(sp.fraction(sp.together(p))[0], t) for z in self.inverse(sp.exp(g), r, deep)]
            raise Unknown
        roots = [a for a in top if a.is_Pow and a.exp.is_Rational]
        if len(top) == 1:
            p = e.xreplace({top[0]: t})
            if not p.has(x) and p.is_polynomial(t):
                return [z for r, _ in self.poly(p, t) for z in self.inverse(top[0], r, deep)]
        if roots and len({a.base for a in roots}) == 1 and roots[0].base == x:       # powers of x
            n = lcm(a.exp.q for a in roots)
            p = e.xreplace({**{a: t ** (a.exp * n) for a in roots}}).xreplace({x: t ** n})
            if p.is_polynomial(t):
                return [(r ** n, None) for r, _ in self.poly(p, t) if self.N.real(r) is not None and self.N.real(r) >= 0]
        if len(roots) == 1 and len(top) == 1 and roots[0].exp.q == 2 and roots[0].base.is_polynomial(x):   # A + B sqrt(C) = 0
            p = sp.expand(e.xreplace({top[0]: t}))
            if p.is_polynomial(t) and sp.degree(p, t) == 1 and roots[0].exp == S.Half:
                A, B = p.coeff(t, 0), p.coeff(t, 1)
                o = self.poly(sp.expand(A ** 2 - B ** 2 * roots[0].base), x)
                return [z for z in o if abs(self.N.num(e.subs(x, z[0])) or 0) < 1e-15]
        raise Unknown

    def inverse(self, f, r, deep=0):
        """all x with f(x) = r"""
        x = self.x
        if f == x:
            return [(r, None)]
        if f.is_Add or f.is_Mul or f.is_polynomial(x):
            return self.solve(sp.expand(f - r), deep + 1)
        v = self.N.real(r)
        if v is None:
            raise Unknown
        if isinstance(f, sp.exp):
            return self.inverse(f.exp, sp.log(r), deep + 1) if v > 0 else []
        if f.is_Pow:
            if f.base.has(x) and f.exp.is_Rational:
                q = f.exp
                if v == 0:
                    return self.solve(f.base, deep + 1)
                if q.q % 2 == 0 and v < 0:
                    return []
                if q.q > 1:                                  # principal root: base > 0
                    return self.inverse(f.base, r ** (1 / q), deep + 1) if v > 0 else []
                if v > 0:
                    z = r ** (1 / q)
                    return self.inverse(f.base, z, deep + 1) + (self.inverse(f.base, -z, deep + 1) if q.p % 2 == 0 else [])
                return self.inverse(f.base, -(-r) ** (1 / q), deep + 1) if q.p % 2 else []
            if not f.base.has(x):
                return self.inverse(f.exp, sp.log(r) / sp.log(f.base), deep + 1) if v > 0 else []
            raise Unknown
        u = f.args[0]
        one = {'log': lambda: sp.exp(r), 'atan': lambda: sp.tan(r) if abs(v) < mp.pi / 2 else None, 'asin': lambda: sp.sin(r) if abs(v) <= mp.pi / 2 else None,
               'sinh': lambda: sp.asinh(r), 'tanh': lambda: sp.atanh(r) if abs(v) < 1 else None, 'asinh': lambda: sp.sinh(r), 'atanh': lambda: sp.tanh(r)}
        n = f.func.__name__
        if n in one:
            z = one[n]()
            return [] if z is None else self.inverse(u, z, deep + 1)
        if n in ('erf', 'erfi', 'Si', 'Shi') and v == 0:
            return self.solve(u, deep + 1)
        if n == 'cosh':
            return [] if v < 1 else self.inverse(u, sp.acosh(r), deep + 1) + self.inverse(u, -sp.acosh(r), deep + 1)
        if n in ('coth', 'csch', 'sech'):
            if v == 0:
                return []
            return self.inverse({'coth': sp.tanh, 'csch': sp.sinh, 'sech': sp.cosh}[n](u), 1 / r, deep + 1)
        if n == 'Abs':
            return [] if v < 0 else self.solve(u, deep + 1) if v == 0 else self.inverse(u, r, deep + 1) + self.inverse(u, -r, deep + 1)
        if n in ('sec', 'csc', 'cot'):
            if v == 0:
                return self.inverse(sp.cos(u), S.Zero, deep) if n == 'cot' else []
            return self.inverse({'sec': sp.cos, 'csc': sp.sin, 'cot': sp.tan}[n](u), 1 / r, deep)
        if n in ('sin', 'cos', 'tan'):
            if n != 'tan' and abs(v) > 1 + mp.mpf(10) ** -25:
                return []
            zs = {'sin': [(sp.asin(r), 2 * pi), (pi - sp.asin(r), 2 * pi)], 'cos': [(sp.acos(r), 2 * pi), (-sp.acos(r), 2 * pi)], 'tan': [(sp.atan(r), pi)]}[n]
            if n != 'tan' and r == 0:
                zs = [(S.Zero if n == 'sin' else pi / 2, pi)]
            if u.is_polynomial(x) and sp.degree(u, x) == 1:
                k, c = sp.Poly(u, x).all_coeffs()
                return [((z - c) / k, T / k) for z, T in zs]
            raise Unknown
        raise Unknown

    # -- places
    def breaks(self, e, a, b):
        """points between a and b where the tree e may be singular, jump or have a corner"""
        x, o = self.x, []
        for t in sp.preorder_traversal(e):
            if not t.has(x) or t.is_Add or t.is_Mul or t.is_Symbol:
                continue
            for u in self.critical(t):
                o += [p for p in self.between(u, a, b)]
        keep = []
        for p in sorted(set(o), key=lambda p: self.N.real(p)):
            if not keep or not self.N.same(keep[-1], p):
                keep.append(p)
        return keep

    def critical(self, t):
        x = self.x
        if isinstance(t, sp.exp):
            return []
        if t.is_Pow:
            return [t.base] if t.base.has(x) and not (t.exp.is_Integer and t.exp > 0) else []
        if isinstance(t, sp.Piecewise):
            return [c.lhs - c.rhs for _, c in t.args if c not in (True, S.true) and c.is_Relational]
        if not isinstance(t, sp.Function):
            return []
        n, u = _name(t), t.args[-1]
        if not u.has(x) and not (n in ('elliptic_f', 'elliptic_e', 'ellipf', 'ellipeinc')):
            return []
        if n in ('log', 'Abs', 'sign', 'coth', 'csch', 'Ei', 'Ci', 'Chi', 'uppergamma', 'bessely', 'besselk', 'expint'):
            return [u]
        if n in ('tan', 'sec'):
            return [sp.cos(u)]
        if n in ('cot', 'csc'):
            return [sp.sin(u)]
        if n in ('floor', 'ceiling'):
            return [sp.sin(pi * u)]
        if n in ('atanh', 'asin', 'acos', 'acosh', 'acoth', 'asec', 'acsc'):
            return [u - 1, u + 1]
        if n in ('polylog', 'asech', 'li'):
            return [u - 1, u]
        if n in ('acot', 'acsch'):
            return [u]
        if n == 'hyper':
            return [u - 1]
        return []


def grid(a, b, n):
    """many numbers between a and b, more of them near the ends"""
    o = []
    for i in range(1, n):
        s = mp.mpf(i) / n + mp.mpf(1) / (7 * n)
        if mp.isinf(a) and mp.isinf(b):
            o.append(mp.tan(mp.pi * (s - 0.5)))
        elif mp.isinf(b):
            o.append(a + s / (1 - s) if s < 1 else a + 9 * n)
        elif mp.isinf(a):
            o.append(b - s / (1 - s) if s < 1 else b - 9 * n)
        else:
            o.append(a + (b - a) * min(s, mp.mpf(1) - mp.mpf(1) / (9 * n)))
    return o


# ---------------------------------------------------------------- limits
class Limits:
    """limit(F, p, side): F at p from the right (side 1) or the left (-1); p may be oo or -oo"""

    def __init__(self, x, names):
        self.x, self.N = x, names

    def probe(self, e, p, side, k, env=None):
        """number of e close to p: distance 10^-k, or 10^k far out"""
        env = self.N.pos[0] if env is None else env
        old = flint.ctx.prec
        flint.ctx.prec = 200 + 7 * abs(k)
        try:
            q = {s: acb(arb(v)) for s, v in env.items()}
            z = acb(arb(10) ** k * side) if p in INF else Ev(q, None).val(p) + side * arb(10) ** -k
            v = Q.Tape(e, self.x, q)(z)
            return Q._mpc(v) if v.is_finite() and (Q.ok(v, 30)) else None
        except Q.ERR:
            return None
        finally:
            flint.ctx.prec = old

    def limit(self, F, p, side):
        if p in INF:
            side = 1 if p == oo else -1
        self.p, self.side, self.memo = p, side, {}
        r = self.go(F)
        if r is None or r in BAD:
            G = sp.powsimp(F)                                           # log(x)/log(x)^a
            r = self.go(G) if G != F else None
        if r is None or r in BAD:
            r = self.joint(F)
        if r is None or r in BAD or r.has(*BAD):
            raise Unknown
        return r

    def joint(self, F):
        """terms that are infinite one by one: only these together"""
        g = sp.expand(F) if not F.is_Add and F.count_ops() < 200 else F
        if g.is_Add:
            fin, rest = [], []
            for t in g.args:
                r = self.go(t)
                (rest if r is None or r in BAD or r.has(*BAD) else fin).append(t if r is None or r in BAD or r.has(*BAD) else r)
            r = sp.Add(*rest)
            if fin and not rest:
                return sp.Add(*fin)
            h = self.logs(r)
            if h is None:
                h = self.sympy(r)
            return None if h is None or h in BAD else sp.Add(*fin) + h
        return self.logs(F) or self.sympy(F)

    def logs(self, r):
        """sum of c*log(u) with constants c: the logarithm of a product"""
        cs, rest = {}, []
        for t in sp.Add.make_args(r):
            c, l = t.as_independent(self.x, as_Add=False)
            if isinstance(l, sp.log):
                cs[l.args[0]] = cs.get(l.args[0], 0) + c
            else:
                return None
        if len(cs) < 2:
            return None
        l = list(cs.items())
        c0 = l[0][1]
        q = [sp.nsimplify(sp.simplify(c / c0)) for _, c in l]
        if not all(k.is_Rational for k in q):
            # c1 log u1 + c2 log u2 with u_i ~ k_i t^(m_i): sum c_i m_i = 0
            o, m = S.Zero, S.Zero
            for u, c in l:
                n, k = self.order(u)
                if n is None:
                    return None
                o, m = o + c * sp.log(k), m + c * n
            return o if sp.simplify(m) == 0 else None
        o, m = S.Zero, S.Zero
        for (u, c) in l:
            n, k = self.order(u)
            if n is None:
                return None
            o, m = o + c * sp.log(k), m + c * n
        return o if sp.simplify(m) == 0 else None

    def order(self, u):
        """u ~ k t^n with t = distance (or 1/x far out)"""
        try:
            t = sp.Dummy('t', positive=True)
            h = u.subs(self.x, self.side / t if self.p in INF else self.p + self.side * t)
            vs = [self.probe(u, self.p, self.side, k) for k in (30, 40)]
            if None in vs or 0 in vs:
                return None, None
            n = sp.nsimplify(sp.Float(str(mp.nstr(-mp.log(abs(vs[1] / vs[0]), 10) / 10, 8))), rational=True, tolerance=1e-6)
            if n.q > 12:
                return None, None
            k = self.other(h / t ** n, t)
            return n, k
        except (Unknown, ck.Timeout, ValueError, TypeError, NotImplementedError):
            return None, None

    def other(self, h, t):
        k = Limits(t, self.N)
        h = sp.powsimp(sp.expand_mul(sp.cancel(sp.together(h)) if h.is_rational_function(t) else sp.together(h)))
        r = None
        if h.is_rational_function(t):
            r = h.subs(t, 0)
        if r is None or r in BAD:
            with ck.limit(1.0, ck.Timeout):
                r = sp.limit(h, t, 0, '+')
        if r in BAD or r == 0:
            raise Unknown
        return r

    def sympy(self, r):
        t = sp.Dummy('t', positive=True)
        pos = {s: sp.Dummy(s.name, positive=True) for s in self.N.syms}
        h = r.xreplace(pos).subs(self.x, self.side / t if self.p in INF else self.p.xreplace(pos) + self.side * t)
        try:
            with ck.limit(2.0, ck.Timeout):
                v = sp.limit(h, t, 0, '+')
        except (ck.Timeout, NotImplementedError, ValueError, TypeError, AttributeError, RecursionError, ZeroDivisionError, IndexError, KeyError, sp.PolynomialError):
            return None
        if v.has(sp.Limit, sp.AccumBounds, t):
            return None
        return v.xreplace({d: s for s, d in pos.items()})

    def small(self, e):
        """does e die out? looked up in numbers"""
        for ks in ((12, 24, 36), (2, 3, 4)):
            v = [self.probe(e, self.p, self.side, k) for k in ks]
            if None in v:
                continue
            a = [abs(z) for z in v]
            if a[2] == 0 or a[2] < 1e-6 and a[1] < a[0] * 0.5 + 1e-300 and a[2] < a[1] * 0.5 + 1e-300:
                return True
            return False
        return False

    def go(self, e):
        r = self.memo.get(e, 0)
        if r == 0:
            r = self._go(e)
            if r is not None and r.has(S.NaN, S.ComplexInfinity):
                r = None
            self.memo[e] = r
        return r if r != 'zero' else S.Zero

    def sgn(self, e):
        """sign of a real expression close to p"""
        for k in (30, 20, 12, 3, 2):
            v = self.probe(e, self.p, self.side, k)
            if v is not None and v != 0:
                if abs(v.imag) > 1e-15 * abs(v):
                    return None
                return 1 if v.real > 0 else -1
        return None

    def _go(self, e):
        x = self.x
        if not e.has(x):
            return e
        if e == x:
            return self.p
        if e.is_Add:
            fin, inf = [], set()
            for a in e.args:
                r = self.go(a)
                if r is None:
                    return S.Zero if self.small(e) else None
                (inf.add(r) if r in INF else fin.append(r))
            if len(inf) > 1:
                return S.Zero if self.small(e) else None
            return inf.pop() if inf else sp.Add(*fin)
        if e.is_Mul:
            rs = [self.go(a) for a in e.args]
            if any(r is None for r in rs) or any(r == 0 for r in rs) and any(r in INF for r in rs):
                return S.Zero if self.small(e) else None
            if any(r in INF for r in rs):
                s = self.sgn(e)
                return None if s is None else oo * s
            return sp.Mul(*rs)
        if isinstance(e, sp.exp):
            r = self.go(e.exp)
            return None if r is None else S.Zero if r == -oo else oo if r == oo else sp.exp(r)
        if e.is_Pow:
            b, k = self.go(e.base), self.go(e.exp)
            if b is None or k is None or k in INF:
                return S.Zero if self.small(e) else None
            if b in INF or b == 0:
                kv = self.N.real(k)
                if kv is None or kv == 0:
                    return None
                if (kv > 0) != (b in INF):
                    return S.Zero
                s = self.sgn(e)
                return None if s is None else oo * s
            return b ** k
        if isinstance(e, sp.Piecewise):
            for b, c in e.args:
                if c in (True, S.true):
                    return self.go(b)
                v = self.sgn(c.lhs - c.rhs)
                if v is None:
                    return None
                if (v > 0) == isinstance(c, (sp.StrictGreaterThan, sp.GreaterThan)):
                    return self.go(b)
            return None
        n = _name(e)
        if n in ('Abs', 'abs', 'sign'):
            s = self.sgn(e.args[0])
            if s is None:
                return None
            if n == 'sign':
                return sp.Integer(s)
            r = self.go(e.args[0])
            return None if r is None else oo if r in INF else s * r
        if n in ('floor', 'ceiling'):
            v = self.probe(e, self.p, self.side, 25)
            return None if v is None else sp.Integer(int(mp.nint(v.real)))
        a = [self.go(t) for t in e.args] if n != 'hyper' else [self.go(t) if not isinstance(t, sp.Tuple) else t for t in e.args]
        if any(r is None for r in a):
            return S.Zero if self.small(e) else None
        u = a[-1]
        if u in INF:
            s = 1 if u == oo else -1
            far = {'log': oo if s > 0 else None, 'atan': s * pi / 2, 'erf': S(s), 'erfc': S(1 - s), 'erfi': oo * s, 'tanh': S(s), 'coth': S(s), 'sinh': oo * s, 'cosh': oo, 'sech': S.Zero, 'csch': S.Zero, 'Ei': oo if s > 0 else S.Zero,
                   'Si': s * pi / 2, 'Ci': S.Zero if s > 0 else None, 'asinh': oo * s, 'acosh': oo if s > 0 else None, 'acot': S.Zero, 'acoth': S.Zero, 'fresnels': S(s) / 2, 'fresnelc': S(s) / 2,
                   'uppergamma': S.Zero if s > 0 else None, 'besselj': S.Zero, 'bessely': S.Zero, 'besselk': S.Zero if s > 0 else None, 'expint': S.Zero if s > 0 else None, 'airyai': S.Zero, 'acsch': S.Zero, 'asec': pi / 2, 'acsc': S.Zero,
                   'lowergamma': sp.gamma(a[0]) if s > 0 else None}.get(n)
            return far if far is not None else S.Zero if self.small(e) else None
        if n == 'uppergamma' and u == 0:
            v = self.N.real(a[0])
            return sp.gamma(a[0]) if v is not None and v > 0 else None
        if n == 'log' and u == 0:
            return -oo if self.sgn(e.args[0]) == 1 else None
        if n in ('Ei', 'Ci', 'Chi') and u == 0:
            return -oo
        if n in ('acot',) and u == 0:
            s = self.sgn(e.args[0])
            return None if s is None else s * pi / 2
        if n in ('atanh', 'acoth') and u in (1, -1):
            v = self.probe(e, self.p, self.side, 30)
            return None if v is None or abs(v.imag) > 1e-15 else oo * (1 if v.real > 0 else -1)
        if n in ('tan', 'cot', 'sec', 'csc', 'coth', 'csch'):
            v = [self.probe(e, self.p, self.side, k) for k in (20, 30)]
            if None in v:
                return None
            if abs(v[1]) > 1e6 * abs(v[0]) and abs(v[1]) > 1e9:
                return oo * (1 if v[1].real > 0 else -1)
        r = e.func(*a)
        if r.has(*BAD):
            return None
        # on a cut the side counts: compare with a number close by
        v, w = self.N.num(r), self.probe(e, self.p, self.side, 30)
        if v is not None and w is not None and abs(v - w) > 1e-4 * (1 + abs(v)):
            if abs(v + w) < 1e-4 * (1 + abs(v)):
                return -r
            if abs(mp.conj(v) - w) < 1e-4 * (1 + abs(v)) and n == 'log':
                return r - 2 * pi * S.ImaginaryUnit * (1 if v.imag > 0 else -1)
            return None
        return r
