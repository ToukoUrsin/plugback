"""The field of an integrand: constants (parameters, algebraic numbers) and x-dependent generators (roots, exponentials, logarithms,
sine/cosine pairs) with their derivatives; elements are fractions of FLINT polynomials (python-flint).
Structure after Bronstein, Symbolic Integration I (2005), ch. 3 and 9.
Every generator has a meaning, an exact SymPy tree. A relation that only holds up to a jump (sqrt(x^2) = +-x) gets a locally constant
generator, so what is read back is right on every branch."""
from fractions import Fraction
from math import gcd
import sympy as sp
from sympy import S, Rational
from flint import fmpz_mpoly_ctx, fmpz, fmpz_mat, fmpq
from . import _num as N

SPARE = 24
XK = 'bwelsc'          # kinds that depend on x: base variable, root, exponential or symbolic power, primitive, sine, cosine


def ispow(e):
    return e.is_Pow or isinstance(e, sp.exp)


class NoField(Exception):
    pass


class Slow(Exception):
    pass


def degs(p):
    return [0 if t < 0 else int(t) for t in p.degrees()]


def lcm(a, b):
    return a * b // gcd(a, b)


class El:
    __slots__ = ('n', 'd', 'F')

    def __init__(self, F, n, d=None, raw=False):
        self.F = F
        if raw:
            self.n, self.d = n, d
            return
        n = F.red(n)
        d = F.red(d) if d is not None else F.one_p
        if d.is_zero():
            raise ZeroDivisionError
        if n.is_zero():
            self.n, self.d = n, F.one_p
            return
        if F.rel:
            n, d = F.rationalize(n, d)
        if not d.is_one():
            g = n.gcd(d)
            if not g.is_one():
                n, d = n / g, d / g
            if d.leading_coefficient() < 0:
                n, d = -n, -d
        self.n, self.d = n, d

    def __add__(a, b):
        b = a.F.el(b)
        if a.d == b.d:
            return El(a.F, a.n + b.n, a.d)
        return El(a.F, a.n * b.d + b.n * a.d, a.d * b.d)
    __radd__ = __add__

    def __neg__(a):
        return El(a.F, -a.n, a.d, True)

    def __sub__(a, b):
        return a + (-a.F.el(b))

    def __rsub__(a, b):
        return a.F.el(b) + (-a)

    def __mul__(a, b):
        b = a.F.el(b)
        return El(a.F, a.n * b.n, a.d * b.d)
    __rmul__ = __mul__

    def inv(a):
        if a.n.is_zero():
            raise ZeroDivisionError
        return El(a.F, a.d, a.n)

    def __truediv__(a, b):
        b = a.F.el(b)
        return El(a.F, a.n * b.d, a.d * b.n)

    def __rtruediv__(a, b):
        return a.F.el(b) / a

    def __pow__(a, k):
        if k < 0:
            return a.inv() ** (-k)
        return El(a.F, a.n ** k, a.d ** k)

    def __bool__(a):
        return not a.n.is_zero()

    def __eq__(a, b):
        return not bool(a - b)

    def __hash__(a):
        return hash((str(a.n), str(a.d)))

    def is_const(a):
        return not a.F.used(a)

    def rat(a):
        """as Fraction, or None"""
        if a.n.is_constant() and a.d.is_constant():
            return Fraction(int(a.n.leading_coefficient()) if a.n else 0, int(a.d.leading_coefficient()))
        return None

    def size(a):
        return len(a.n) + len(a.d)

    def __repr__(a):
        return '(%s)/(%s)' % (a.n, a.d)


class Field:
    def __init__(self, x, assume=None, npar=0, cplx=False, clock=None, slots=0):
        self.x, self.assume, self.cplx, self.clock = x, assume or {}, cplx, clock
        self.nv = 1 + npar + SPARE + slots
        self.ctx = fmpz_mpoly_ctx.get(['v%d' % i for i in range(self.nv)], 'degrevlex')
        self.g = self.ctx.gens()
        self.one_p, self.zero_p = self.ctx.constant(1), self.ctx.constant(0)
        self.one = El(self, self.one_p, self.one_p, True)
        self.zero = El(self, self.zero_p, self.one_p, True)
        self.kind, self.expr, self.rel, self.der = [], [], {}, {}
        self.info = {}                      # further facts of a generator: vectors of logs, arguments of exponentials
        self.sq = []                        # square roots that are constants: (index, set of prime factors)
        self.xsq = []                       # square roots that depend on x
        self.memo, self.sym, self.imag_ = {}, {}, None
        self.deep, self.branch = 0, None    # branch: 1 or -1 when jumps are set to one value (see front.by_field)
        self.split = False                  # exp(x + exp(x)) as exp(x)*exp(exp(x))?
        self.partial = False                # may a rule leave a rest for the tables of special functions?
        self.real = None                    # N.Real of the integrand, when the caller gives it
        self.b = self.new('b', x)
        self.der[self.b] = self.one

    # ---- generators
    def new(self, kind, expr):
        i = len(self.kind)
        if i >= self.nv:
            raise NoField('too many generators')
        self.kind.append(kind)
        self.expr.append(expr)
        return i

    def clone(self):
        F = object.__new__(Field)
        F.__dict__.update(self.__dict__)
        for a in ('kind', 'expr', 'rel', 'der', 'info', 'sq', 'xsq', 'memo', 'sym'):
            setattr(F, a, getattr(self, a).copy())
        F.one, F.zero = El(F, self.one_p, self.one_p, True), El(F, self.zero_p, self.one_p, True)
        F.der = {i: F.imp(a) for i, a in self.der.items()}
        F.memo = {}
        if self.imag_ is not None:
            F.imag_ = F.imp(self.imag_)
        return F

    def imp(self, a):
        return El(self, a.n, a.d, True)

    def gen(self, i):
        return El(self, self.g[i], self.one_p, True)

    def el(self, a):
        if isinstance(a, El):
            return a
        if isinstance(a, (int, fmpz)):
            return El(self, self.ctx.constant(int(a)), self.one_p, True)
        if isinstance(a, Fraction):
            return El(self, self.ctx.constant(a.numerator), self.ctx.constant(a.denominator), True)
        if isinstance(a, (fmpq, sp.Rational)):
            return El(self, self.ctx.constant(int(a.p)), self.ctx.constant(int(a.q)), True)
        return El(self, a, self.one_p)

    def tick(self):
        if self.clock is not None and self.clock.left() <= 0:
            raise Slow

    # ---- normal form
    def red(self, p):
        if not self.rel:
            return p
        for _ in range(80):
            deg = p.degrees()
            hit = next(((i, k, rhs) for i, (k, rhs) in self.rel.items() if deg[i] >= k), None)
            if hit is None:
                return p
            i, k, rhs = hit
            parts = {}
            for m, c in p.to_dict().items():
                q, r = divmod(m[i], k)
                parts.setdefault(q, {})[m[:i] + (r,) + m[i + 1:]] = c
            out = self.zero_p
            for q, dd in parts.items():
                out = out + self.ctx.from_dict(dd) * rhs ** q
            p = out
        raise NoField('relations')

    def rationalize(self, n, d):
        """no square roots in the denominator"""
        for _ in range(16):
            if d.is_constant():
                return n, d
            deg = d.degrees()
            hit = [i for i in self.rel if deg[i] > 0 and self.rel[i][0] == 2]
            if not hit:
                return n, d
            i = max(hit)
            A = self.coef_list(d, i)
            conj = A[0] - A[1] * self.g[i]
            self.tick()
            if (len(n) + len(d)) * len(conj) > 60000:
                raise Slow
            nd = self.red(d * conj)
            if nd.is_zero():
                raise NoField('zero divisor')
            n, d = self.red(n * conj), nd
            g = n.gcd(d)
            if not g.is_one():
                n, d = n / g, d / g
            if len(n) + len(d) > 6000:
                raise Slow
        return n, d

    def clear(self, a, i):
        """an equal element without generator i (a root of order over 2) in the denominator"""
        if not degs(a.d)[i]:
            return a
        k, rhs = self.rel[i]
        A = [El(self, c) for c in self.coef_list(a.d, i)]
        B = [El(self, -rhs)] + [self.zero] * (k - 1) + [self.one]
        inv = up_inv(self, A, B)
        return El(self, a.n) * up_el(self, inv, i)

    # ---- structure
    def used(self, a):
        """x-dependent generators in a"""
        dn, dd = a.n.degrees(), a.d.degrees()
        return [i for i, k in enumerate(self.kind) if k in XK and (dn[i] > 0 or dd[i] > 0)]

    def pused(self, p):
        d = p.degrees()
        return [i for i, k in enumerate(self.kind) if k in XK and d[i] > 0]

    def deg(self, a, i):
        return max(int(a.n.degrees()[i]), int(a.d.degrees()[i]), 0)

    def coef_list(self, p, i):
        """coefficients in generator i, low to high"""
        parts = {}
        for m, c in p.to_dict().items():
            parts.setdefault(m[i], {})[m[:i] + (0,) + m[i + 1:]] = c
        if not parts:
            return [self.zero_p]
        return [self.ctx.from_dict(parts[k]) if k in parts else self.zero_p for k in range(max(parts) + 1)]

    def factor(self, p):
        c, fs = p.factor()
        o = []
        for q, m in fs:
            if q.leading_coefficient() < 0:
                q, c = -q, (-c if int(m) % 2 else c)
            o.append((q, int(m)))
        return int(c), o

    # ---- derivation
    def D(self, a):
        dn = self._dp(a.n)
        if a.d.is_constant():
            return dn / El(self, a.d, self.one_p, True)
        dd = self._dp(a.d)
        d = El(self, a.d, self.one_p, True)
        if not dd:
            return dn / d
        return (dn * d - dd * El(self, a.n, self.one_p, True)) / El(self, a.d * a.d, self.one_p, True)

    def _dp(self, p):
        r = self.zero
        for i in self.pused(p):
            r = r + El(self, p.derivative(i)) * self.dgen(i)
        return r

    def dgen(self, i):
        d = self.der.get(i)
        if d is None:
            if self.kind[i] != 'w':
                raise NoField('derivative')
            k, rhs = self.rel[i]
            d = self.gen(i) * self._dp(rhs) / (El(self, rhs) * k)
            self.der[i] = d
        return d

    def subs(self, a, i, b):
        """generator i replaced by the element b"""
        def one(p):
            r = self.zero
            for c in reversed(self.coef_list(p, i)):
                r = r * b + El(self, c)
            return r
        return one(a.n) / one(a.d)

    # ---- constants
    def imag(self):
        if self.imag_ is None:
            i = self.new('k', S.ImaginaryUnit)
            self.rel[i] = (2, self.ctx.constant(-1))
            self.imag_ = self.gen(i)
        return self.imag_

    def iidx(self):
        return None if self.imag_ is None else degs(self.imag_.n).index(1)

    def _prime_set(self, p):
        """p = c * s^2 * product of the set"""
        c, fs = self.factor(p)
        root, keys, prod = self.one, set(), self.one_p
        for f, m in fs:
            if m // 2:
                root = root * El(self, f ** (m // 2))
            if m % 2:
                keys.add(str(f))
                prod = prod * f
        neg = c < 0
        for q, m in sp.factorint(abs(c)).items():
            root = root * int(q) ** (m // 2)
            if m % 2:
                keys.add(str(q))
                prod = prod * int(q)
        return neg, root, keys, prod

    def sqrt(self, a, new=True):
        """a square root of a constant (either sign); with new=False only when the field has one already"""
        a = self.el(a)
        if not a:
            return a
        if not a.is_const():
            raise NoField('sqrt')
        k = ('q', str(a.n), str(a.d))
        r = self.memo.get(k)
        if r is None:
            r = self._sqrt(a, new)
            if r is not None:
                self.memo[k] = r
        return r

    def _sqrt(self, a, new):
        p, den = self.red(a.n * a.d), self.one / El(self, a.d)
        if any(degs(p)[i] for i in self.rel):
            r = self._denest(a)
            if r is not None or not new:
                return r
            i = self.new('k', None)
            self.rel[i] = (2, p)
            self.expr[i] = sp.sqrt(self.pexpr(p))
            return self.gen(i) * den
        neg, root, keys, prod = self._prime_set(p)
        root = root * den
        if neg:
            if keys and not prod.is_constant():
                # sign belongs to a polynomial: sqrt(-(p)) as it stands, unless i is there and the root of p too
                r = self._class(keys, prod)
                if r is not None and (new or self.imag_ is not None):
                    return root * r * self.imag()
                r = self._class(keys | {'-1'}, -prod)
                if r is not None:
                    return root * r
                if not new:
                    return None
                i = self.new('k', sp.sqrt(self.pexpr(-prod)))
                self.rel[i] = (2, -prod)
                self.sq.append((i, keys | {'-1'}))
                return root * self.gen(i)
            if self.imag_ is None and not new:
                return None
            root = root * self.imag()
        if not keys:
            return root
        r = self._class(keys, prod)
        if r is not None:
            return root * r
        if not new:
            return None
        i = self.new('k', sp.sqrt(self.pexpr(prod)))
        self.rel[i] = (2, prod)
        self.sq.append((i, keys))
        return root * self.gen(i)

    def _class(self, keys, prod):
        """sqrt(prod) as a product of known roots, or None"""
        rows = []
        for i, s in self.sq:
            rows.append((set(s), {i}))
        got = dependent(rows, set(keys))
        if got is None:
            return None
        r = self.one
        R = El(self, prod)
        for i in got:
            r = r * self.gen(i)
            R = R * El(self, self.rel[i][1])
        neg, root, k2, _ = self._prime_set(R.n)
        if k2 or neg or not R.d.is_one():
            return None
        return root / r

    def _denest(self, a):
        """sqrt(A+B r), r^2 = R, as u+v r (Borodin, Fagin, Hopcroft, Tompa 1985)"""
        dg = [max(u, v) for u, v in zip(degs(a.n), degs(a.d))]
        idx = [i for i in self.rel if dg[i]]
        if self.deep > 3 or len(a.n) > 60:
            return None
        self.deep += 1
        try:
            return self._denest_by(a, idx)
        finally:
            self.deep -= 1

    def _denest_by(self, a, idx):
        for i in sorted(idx, reverse=True):
            if self.rel[i][0] != 2:
                return None
            l = self.coef_list(a.n, i)
            if len(l) < 2:
                continue
            A, B, R = El(self, l[0]) / El(self, a.d), El(self, l[1]) / El(self, a.d), El(self, self.rel[i][1])
            q = self.sqrt(A * A - B * B * R, False)
            if q is None:
                continue
            for s in (q, -q):
                u2 = (A + s) / 2
                if not u2:
                    continue
                u = self.sqrt(u2, False)
                if u is not None and u:
                    return u + B / (2 * u) * self.gen(i)
        return None

    def rootn(self, c, n):
        """principal n-th root of a rational number"""
        c = Fraction(c)
        if n > 60:
            raise NoField('order of a root')
        if n == 2:
            return self.sqrt(self.el(c))
        r = self.one
        if c < 0:
            i = self.imag() if n in (2, 3, 4, 6) else None
            r = {3: lambda: (1 + i * self.sqrt(3)) / 2, 4: lambda: (1 + i) / self.sqrt(2), 6: lambda: (self.sqrt(3) + i) / 2}[n]() if n in (3, 4, 6) else self.gen(self.const(sp.Pow(-1, Rational(1, n))))
            c = -c
        for q, m in list(sp.factorint(c.numerator).items()) + [(q, -m) for q, m in sp.factorint(c.denominator).items()]:
            N_ = self.orders.get(q, n) if hasattr(self, 'orders') else n
            N_ = lcm(N_, n)
            k = ('p', q, N_)
            if k not in self.memo:
                if N_ == 2:
                    self.memo[k] = self.sqrt(self.el(int(q)))
                else:
                    j = self.new('k', sp.Pow(int(q), Rational(1, N_)))
                    self.rel[j] = (N_, self.ctx.constant(int(q)))
                    self.memo[k] = self.gen(j)
            r = r * self.memo[k] ** (m * (N_ // n))
        return r

    def const(self, e):
        """an opaque constant"""
        if e not in self.sym:
            self.sym[e] = self.new('k', e)
        return self.sym[e]

    def jump(self, e, order=None):
        """a locally constant function with tree e; order: e^order = 1"""
        v = N.constant_value(e, self.x, self.assume)
        if self.branch and order == 2:
            v = self.branch
        if v in (1, -1) or v == 0 and order is None:
            return self.el(v)
        i = self.const(e)
        if order == 2:
            self.rel[i] = (2, self.one_p)
        return self.gen(i)

    # ---- roots
    def radical(self, b, n, ex):
        """b^(1/n) for an element b, principal value; ex is its tree"""
        if not b:
            return b
        if n > 60:
            raise NoField('order of a root')
        r = b.rat()
        if r is not None:
            return self.rootn(r, n)
        if b.is_const() and n == 2:
            q = self.sqrt(b)
            return q * self.jump(ex / self.to_expr(q), 2)
        cn, fn = self.factor(b.n)
        cd, fd = self.factor(b.d)
        P, rest = self.one, []
        for q, e in fn + [(q, -e) for q, e in fd]:
            if e // n:
                P = P * El(self, q) ** (e // n)
            if e % n:
                rest.append((q, e % n))
        if len(rest) > 1:                                      # (s - 1)(s + 1) = -c^2
            for i, k in enumerate(self.kind):
                if k == 's' and any(q.degrees()[i] > 0 for q, _ in rest):
                    a, z = self.g[i] - 1, self.g[i] + 1
                    ea, ez = [next((e for q, e in rest if q == t), 0) for t in (a, z)]
                    if ea and ea == ez:
                        rest = [(q, e) for q, e in rest if q != a and q != z]
                        cn *= (-1) ** ea
                        c = self.g[self.info[i][3]]
                        P = P * El(self, c) ** (2 * ea // n)
                        if 2 * ea % n:
                            rest.append((c, 2 * ea % n))
        if not rest:
            c = self.rootn(Fraction(cn, cd), n)
            return P * c * self.jump(ex / self.to_expr(P * c), n)
        c = cn * cd ** (n - 1)
        m = 1
        for q, e in sp.factorint(abs(c)).items():
            m *= int(q) ** (e // n)
        c = c // m ** n
        g = n
        for q, e in rest:
            g = gcd(g, e)
        rhs = self.one_p
        for q, e in rest:
            rhs = rhs * q ** (e // g)
        k = n // g
        fac = P * self.el(Fraction(m, cd))             # root = fac * w
        wex = ex / self.to_expr(fac)
        if n == 2 and rest and not fac.d.is_constant():
            t = El(self, sp_prod([q for q, _ in rest], self.one_p)) * c * fac       # w = w^2/w
            if len(t.d) < len(fac.d):
                wex = self.to_expr(t) / ex
        cst = not any(self.pused(q) for q, e in rest)
        if g > 1:
            j = self.const(wex ** k / self.pexpr(rhs))
            if c == 1:
                v = N.constant_value(self.expr[j], self.x, self.assume)
                rhs = rhs * v if v in (1, -1) else rhs * self.g[j]
                if v not in (1, -1) and g == 2:
                    self.rel[j] = (2, self.one_p)
            else:
                self.rel[j] = (g, self.ctx.constant(c))
                rhs = rhs * self.g[j]
        else:
            rhs = rhs * c
        if k == 1:
            return fac * El(self, rhs)
        if cst:
            i = self.new('k', wex)
            self.rel[i] = (k, rhs)
            return fac * self.gen(i)
        # dependent on earlier roots?
        if k == 2 and g == 1:
            keys = {str(q) for q, e in rest if self.pused(q)}
            got = dependent([(s, {i}) for i, s in self.xsq], keys)
            if got:
                R, r = El(self, rhs), self.one
                for i in got:
                    R, r = R * El(self, self.rel[i][1]), r * self.gen(i)
                R0 = self.one
                cc, fs = self.factor(R.n)
                C = self.el(cc)
                ok = True
                for q, e in fs:
                    if self.pused(q):
                        ok = ok and e % 2 == 0
                        R0 = R0 * El(self, q ** (e // 2))
                    else:
                        C = C * El(self, q ** e)
                if ok:
                    val = R0 * self.sqrt(C) / r
                    return fac * val * self.jump(wex / self.to_expr(val), 2)
        if k > 2:
            for i in [i for i in self.rel if self.kind[i] == 'w' and self.rel[i][0] == k]:
                for j in range(1, k):
                    q = El(self, rhs) / El(self, self.rel[i][1]) ** j
                    c1, f1 = self.factor(q.n)
                    c2, f2 = self.factor(q.d)
                    if all(e % k == 0 for _, e in f1 + f2):
                        R0 = self.one
                        for f, e in f1:
                            R0 = R0 * El(self, f ** (e // k))
                        for f, e in f2:
                            R0 = R0 / El(self, f ** (e // k))
                        val = R0 * self.gen(i) ** j * self.rootn(Fraction(c1, c2), k)
                        return fac * val * self.jump(wex / self.to_expr(val), k)
        i = self.new('w', wex)
        self.rel[i] = (k, rhs)
        if k == 2 and g == 1:
            self.xsq.append((i, keys))
        return fac * self.gen(i)

    # ---- from SymPy
    def prepare(self, es):
        """first pass: orders of roots, lattices of the arguments of exponentials and of sine and cosine"""
        self.orders, self.pords, ea, ta = {}, {}, [], []
        seen, pows = set(), {}

        def walk(e):
            if e is S.Exp1 and S.One not in ea:
                ea.append(S.One)
            if e in seen or not e.args:
                return
            seen.add(e)
            if ispow(e):
                b, k = e.base, e.exp
                if b is S.Exp1:
                    pw, rest = self.split_exp(k)
                    for f in pw:
                        walk(f)
                    for r in (plain_first(rest) if self.split else [rest] if rest != 0 else []):
                        walk(r)
                        if r not in ea:
                            ea.append(r)
                    return
                if k.has(self.x):
                    return walk(sp.exp(sp.expand(k * sp.log(b)), evaluate=False))
                walk(b)
                if k.is_Rational:
                    if not k.is_Integer:
                        if b.is_Rational:
                            for q in sp.factorint(abs(b.p * b.q)):
                                self.orders[int(q)] = lcm(self.orders.get(int(q), 1), int(k.q))
                        else:
                            self.orders[b] = lcm(self.orders.get(b, 1), int(k.q))
                    return
                walk(k)
                l = pows.setdefault(b, [])
                if k not in l:
                    l.append(k)
                return
            if isinstance(e, (sp.sin, sp.cos)):
                walk(e.args[0])
                if self.cplx:
                    a = e.args[0]
                    if a not in ta:
                        ta.append(a)
                elif e.args[0] not in ta:
                    ta.append(e.args[0])
                return
            if e.func in INVERSE:
                walk(sp.diff(e, self.x))
            for a in e.args:
                walk(a)
        for e in es:
            walk(e)
        self.earg, self.targ, self.parg = {}, {}, {}
        for b, ks in pows.items():
            self.exponents(b, ks)

        def nested(a):
            """how many exponentials or sines stand above each other"""
            below = max([nested(b) for b in a.args] or [0])
            return below + (1 if isinstance(a, (sp.exp, sp.sin, sp.cos)) or a.is_Pow and a.exp.has(self.x) else 0)
        lev = {a: nested(a) for a in ea + ta} if len(ea) + len(ta) > 1 else {a: 0 for a in ea + ta}
        for k in sorted(set(lev.values())):
            es_, ts = [a for a in ea if lev[a] == k], [a for a in ta if lev[a] == k]
            if self.cplx:
                self.lattice([(a, self.conv(a)) for a in es_] + [(('i', a), self.imag() * self.conv(a)) for a in ts], self.earg, 'e')
            else:
                if es_:
                    self.lattice([(a, self.conv(a)) for a in es_], self.earg, 'e')
                if ts:
                    self.lattice([(a, self.conv(a)) for a in ts], self.targ, 't')

    def split_exp(self, k):
        """exp(k) = product of powers * exp(rest)"""
        pw, rest = [], []
        for t in sp.Add.make_args(sp.expand(k)):
            l = [f for f in sp.Mul.make_args(t) if isinstance(f, sp.log)]
            if len(l) == 1:
                c = t / l[0]
                if not c.has(self.x) and l[0].args[0].has(self.x):
                    pw.append(sp.Pow(l[0].args[0], c))
                    continue
            rest.append(t)
        return pw, sp.Add(*rest)

    def const_part(self, a):
        """a = c + r with c constant, r without constant term where that has a meaning"""
        if a.is_const():
            return a, self.zero
        us = self.used(a)
        if not self.pused(a.d):
            c = {}
            for m, v in a.n.to_dict().items():
                if not any(m[i] for i in us):
                    c[m] = v
            c = El(self, self.ctx.from_dict(c), a.d) if c else self.zero
            return c, a - c
        if len(us) == 1:
            i = us[0]
            q, r = up_divmod(self, up(self, a.n, i), up(self, a.d, i))
            c = q[0] if q else self.zero
            return c, a - c
        return self.zero, a

    def exponents(self, b, ks):
        """b^k for the symbolic exponents k of one base: k = rational + integer combination of a basis"""
        todo = []
        for k in ks:
            K = self.conv(k)
            r = K.rat()
            if r is not None:
                self.parg[b, k] = (r, None)
            else:
                todo.append((k, K))
        if not todo:
            return
        den = self.one_p
        for _, K in todo:
            den = den * (K.d / den.gcd(K.d))
        dd = den.to_dict()
        top = max(dd)
        cs = [Fraction(int((K.n * (den / K.d)).to_dict().get(top, 0)), int(dd[top])) for _, K in todo]
        if any(c.denominator > 1 for c in cs):
            cs = [Fraction(c.numerator // c.denominator) for c in cs]
        for c in cs:
            if c.denominator > 1:
                self.orders[b] = lcm(self.orders.get(b, 1), c.denominator)
        out = {}
        self.lattice([(k, K - c) for (k, K), c in zip(todo, cs) if K - c], out, 'p')
        for (k, K), c in zip(todo, cs):
            self.parg[b, k] = (c, out[k][0] if k in out else None)

    def lattice(self, items, out, kind):
        """basis of the Z-module of the arguments (Hermite normal form); out: key -> (constant argument, {generator: exponent})"""
        parts = [(k, a, *((a, self.zero) if kind == 'p' else self.const_part(a))) for k, a in items]
        xs = [p for p in parts if p[3]]
        if kind == 't' and xs:
            # one phase for all: keep it inside the argument
            r0 = xs[0]
            if all((p[1] / r0[1]).rat() is not None for p in xs):
                parts = [(k, a, self.zero, a) if r else (k, a, c, r) for k, a, c, r in parts]
        vec = {}
        for w, sel in ((3, 'x'), (2, 'k')):
            els = [p[w] for p in parts if p[w]]
            if not els:
                continue
            den = self.one_p
            for a in els:
                den = den * (a.d / den.gcd(a.d))
            nums = [(a.n * (den / a.d)).to_dict() for a in els]
            mons = sorted({m for d in nums for m in d}, reverse=True)
            M = fmpz_mat([[d.get(m, 0) for m in mons] for d in nums])
            H = M.hnf() if len(els) > 1 else M
            rows = [[int(H[i, j]) for j in range(len(mons))] for i in range(min(H.nrows(), len(mons)) if len(els) > 1 else 1)]
            rows = [r for r in rows if any(r)]
            basis = []
            for r in rows:
                s = -1 if next(v for v in r if v) < 0 else 1
                r = [s * v for v in r]
                a = El(self, self.ctx.from_dict({m: v for m, v in zip(mons, r) if v}), den)
                basis.append((r, a))
            for a, d in zip(els, nums):
                v, co = [int(d.get(m, 0)) for m in mons], []
                for r, _ in basis:
                    j = next(i for i, t in enumerate(r) if t)
                    c = v[j] // r[j]
                    co.append(c)
                    v = [s - c * t for s, t in zip(v, r)]
                if any(v):
                    raise NoField('lattice')
                vec[(w, a)] = (co, basis, sel)
        for k, a, c, r in parts:
            out[k] = (vec.get((2, c)) if c else None, vec.get((3, r)) if r else None)

    def expgen(self, a, sel):
        """generator for exp(a)"""
        k = ('E', a)
        if k not in self.memo:
            u = sp.expand(self.to_expr(a, False))
            ex = sp.exp(u)
            if sel == 'k':
                if isinstance(ex, sp.exp) or ex is S.Exp1:
                    i = self.const(ex)
                    self.info[i] = ('cexp', a)
                    self.memo[k] = self.gen(i)
                else:
                    self.memo[k] = self.conv(ex)
            else:
                i = self.new('e', ex)
                g = self.gen(i)
                self.der[i] = g * self.D(a)
                self.info[i] = ('exp', a)
                self.memo[k] = g
        return self.memo[k]

    def conv_exp(self, key):
        if key not in self.earg:
            self.lattice([(key, self.imag() * self.conv(key[1]) if isinstance(key, tuple) else self.conv(key))], self.earg, 'e')
        c, r = self.earg[key]
        o = self.one
        for v in (c, r):
            if v is not None:
                for n, (_, a) in zip(v[0], v[1]):
                    if n:
                        o = o * self.expgen(a, v[2]) ** n
        return o

    def triggen(self, a, sel):
        k = ('T', a)
        if k not in self.memo:
            u = sp.expand(self.to_expr(a, False))
            if sel == 'k':
                i, j = self.new('k', sp.sin(u)), self.new('k', sp.cos(u))
            else:
                i, j = self.new('s', sp.sin(u)), self.new('c', sp.cos(u))
                da = self.D(a)
                self.der[i], self.der[j] = self.gen(j) * da, -self.gen(i) * da
                self.info[i] = self.info[j] = ('trig', a, i, j)
            self.rel[j] = (2, 1 - self.g[i] ** 2)
            self.memo[k] = (self.gen(i), self.gen(j))
        return self.memo[k]

    def conv_trig(self, e):
        a = e.args[0]
        if self.cplx:
            z = self.conv_exp(('i', a))
            return (z - 1 / z) / (2 * self.imag()) if isinstance(e, sp.sin) else (z + 1 / z) / 2
        if a not in self.targ:
            self.lattice([(a, self.conv(a))], self.targ, 't')
        c, r = self.targ[a]
        s, co = self.zero, self.one
        for v in (c, r):
            if v is not None:
                for n, (_, b) in zip(v[0], v[1]):
                    if n:
                        s1, c1 = self.triggen(b, v[2])
                        if n < 0:
                            n, s1 = -n, -s1
                        for _ in range(n):
                            s, co = s * c1 + co * s1, co * c1 - s * s1
        return s if isinstance(e, sp.sin) else co

    def conv(self, e):
        r = self.memo.get(e)
        if r is None:
            r = self.memo[e] = self._conv(e)
            self.tick()
            if r.size() > 4000:
                raise Slow
        return r

    def _conv(self, e):
        if e.is_Rational:
            return self.el(e)
        if e == self.x:
            return self.gen(0)
        if e is S.ImaginaryUnit:
            return self.imag()
        if e is S.Exp1 and S.One in getattr(self, 'earg', {}):
            return self.conv_exp(S.One)
        if e.is_Symbol or e.is_NumberSymbol:
            return self.gen(self.const(e))
        if e.is_Add:
            r = self.zero
            for a in e.args:
                r = r + self.conv(a)
            return r
        if e.is_Mul:
            r = self.one
            for a in e.args:
                r = r * self.conv(a)
            return r
        if ispow(e):
            b, k = e.base, e.exp
            if b is S.Exp1:
                pw, rest = self.split_exp(k)
                r = self.one
                for f in pw:
                    r = r * self.conv(f)
                for t in (plain_first(rest) if self.split else [rest] if rest != 0 else []):
                    r = r * self.conv_exp(t)
                return r
            if k.is_Integer:
                B = self.conv(b)
                if abs(k) * (len(B.n) + len(B.d) - 2) > 300:
                    raise Slow
                return B ** int(k)
            if k.is_Rational:
                if b.is_Rational:
                    return self.rootn(Fraction(b.p, b.q), int(k.q)) ** int(k.p)
                n = self.orders.get(b, int(k.q))
                n = lcm(n, int(k.q))
                key = ('R', b, n)
                if key not in self.memo:
                    self.memo[key] = self.radical(self.conv(b), n, sp.Pow(b, Rational(1, n)))
                return self.memo[key] ** int(k * n)
            if k.has(self.x):
                return self.conv(sp.exp(sp.expand(k * sp.log(b)), evaluate=False))
            if (b, k) not in self.parg:
                self.exponents(b, [k])
            c, v = self.parg[b, k]
            r = self.conv(sp.Pow(b, Rational(c.numerator, c.denominator))) if c else self.one
            if v is not None:
                for n, (_, a) in zip(v[0], v[1]):
                    if n:
                        r = r * self.powgen(b, sp.factor_terms(self.to_expr(a))) ** n
            return r
        if isinstance(e, (sp.sin, sp.cos)):
            return self.conv_trig(e)
        if not e.has(self.x):
            return self.conv_const(e)
        if isinstance(e, sp.log):
            return self.conv_log(e)
        if isinstance(e, (sp.Integral, sp.Derivative)) or isinstance(e, sp.core.function.AppliedUndef) and not e.func.__name__.startswith('sf_'):
            raise NoField('function')
        if e.func in INVERSE or e.func in SPECIAL or e.func.__name__.startswith('sf_'):
            return self.primitive(e, self.conv(sp.diff(e, self.x)))
        raise NoField('function ' + e.func.__name__)

    def conv_const(self, e):
        if isinstance(e, sp.log) and e.args[0].is_Rational:
            q = e.args[0]
            r = self.zero
            if q < 0:
                r = self.imag() * self.gen(self.const(S.Pi))
                q = -q
            for p, m in list(sp.factorint(q.p).items()) + [(p, -m) for p, m in sp.factorint(q.q).items()]:
                r = r + self.gen(self.const(sp.log(p))) * m
            return r
        return self.gen(self.const(e))

    def powgen(self, b, m):
        """b^m, m a symbolic constant"""
        k = ('P', b, m)
        if k in self.memo:
            return self.memo[k]
        ex = sp.Pow(b, m)
        B = self.conv(b)
        if B.is_const():
            r = self.gen(self.const(ex))
        else:
            M = self.conv(m)
            v = self.logvec(B)[0]
            r = None
            for i, t in self.info.items():
                if t[0] == 'pow' and t[1] == M:
                    c = ratio(v, t[2])
                    if c is not None and c.denominator == 1:
                        r = self.gen(i) ** int(c)
                        r = r * self.jump(ex / self.expr[i] ** int(c))
                        break
            if r is None:
                i = self.new('e', ex)
                r = self.gen(i)
                self.der[i] = r * M * self.D(B) / B
                self.info[i] = ('pow', M, v)
        self.memo[k] = r
        return r

    def logvec(self, u):
        """u = constant * product of the irreducible factors to rational powers * exponentials: (factors, exponentials)"""
        v, ex = {}, {}

        def put(p, s):
            for q, e in self.factor(p)[1]:
                us = self.pused(q)
                if not us:
                    continue
                if len(us) == 1 and q == self.g[us[0]]:
                    i = us[0]
                    if self.kind[i] == 'w':
                        k, rhs = self.rel[i]
                        put(rhs, s * Fraction(e, k))
                        continue
                    if self.kind[i] == 'e' and self.info[i][0] == 'exp':
                        ex[i] = ex.get(i, 0) + s * e
                        continue
                v[str(q)] = v.get(str(q), 0) + s * e
        put(u.n, Fraction(1))
        put(u.d, Fraction(-1))
        return {k: c for k, c in v.items() if c}, {k: c for k, c in ex.items() if c}

    def conv_log(self, e):
        u = self.conv(e.args[0])
        if u.is_const():
            return self.gen(self.const(e))
        v, ex = self.logvec(u)
        lin, tree = self.zero, e
        for i, c in ex.items():
            a = self.info[i][1] * c
            lin = lin + a
        if ex:
            tree = e - self.to_expr(lin, False)
        logs = [(i, t[1]) for i, t in self.info.items() if t[0] == 'log']
        co = span([t for _, t in logs], v)
        if co is not None:
            r, back = self.zero, S.Zero
            for (i, _), c in zip(logs, co):
                if c:
                    r = r + self.gen(i) * c
                    back += Rational(c.numerator, c.denominator) * self.expr[i]
            return lin + r + self.jump(tree - back)
        i = self.new('l', tree)
        self.der[i] = self.D(u) / u - self.D(lin)
        self.info[i] = ('log', v, u)
        return lin + self.gen(i)

    def primitive(self, e, d):
        """a function with derivative d that is not a logarithm"""
        if not d:
            return self.gen(self.const(e))
        for i, k in enumerate(self.kind):
            if k == 'l':
                c = (d / self.der[i])
                q = c.rat() if c.is_const() else None
                if q is not None:
                    return self.gen(i) * q + self.jump(e - Rational(q.numerator, q.denominator) * self.expr[i])
        i = self.new('l', e)
        self.der[i] = d
        self.info[i] = ('fun', e)
        return self.gen(i)

    # ---- back to SymPy
    def pexpr(self, p):
        o = []
        for m, c in p.to_dict().items():
            o.append(sp.Mul(sp.Integer(int(c)), *[self.expr[i] ** int(k) for i, k in enumerate(m) if k]))
        return sp.Add(*o)

    def fexpr(self, p):
        """a tree for p: factored unless the sum is shorter"""
        if p.is_constant():
            return sp.Integer(int(p.leading_coefficient())) if p else S.Zero
        if len(p) == 1:
            return self.pexpr(p)
        c, fs = self.factor(p)
        o = []
        have = {str(f): m for f, m in fs}
        for i, k in enumerate(self.kind):                       # (sin - 1)(sin + 1) = -cos^2
            if k == 's' and p.degrees()[i] > 0:
                a, b = str(self.g[i] - 1), str(self.g[i] + 1)
                m = min(have.get(a, 0), have.get(b, 0))
                if m:
                    have[a], have[b] = have[a] - m, have[b] - m
                    o.append((-1) ** m * self.expr[self.info[i][3]] ** (2 * m))
        o += [self.pexpr(f) ** have[str(f)] for f, m in fs if have[str(f)]]
        return sp.Mul(sp.Integer(c), *o)

    def to_expr(self, a, fac=True):
        if not a:
            return S.Zero
        f = self.fexpr if fac else self.pexpr
        if fac and not a.d.is_constant():
            for i, (k, rhs) in self.rel.items():                # w/w^2 = 1/w
                if k == 2 and self.kind[i] == 'w' and a.n.degrees()[i] > 0:
                    try:
                        n, d = a.n / self.g[i], a.d / rhs.primitive()[1]
                    except Exception:
                        continue
                    c = int(rhs.primitive()[0])
                    e = El(self, n, d) * c
                    return f(e.n) / (f(e.d) * self.expr[i])
        return f(a.n) / f(a.d)


def plain_first(e):
    """the exponent as a list: terms without functions together, terms with exponentials or sines together"""
    if e == 0:
        return []
    ts = sp.Add.make_args(e)
    a = [t for t in ts if not t.has(sp.exp, sp.sin, sp.cos)]
    return [e] if not a or len(a) == len(ts) else [sp.Add(*a), sp.Add(*[t for t in ts if t not in a])]


def simple(e):
    """tan, cot, sec, csc by sine and cosine, hyperbolic functions by exponentials"""
    if not e.has(*OTHERS):
        return e
    e = e.replace(lambda a: isinstance(a, (sp.tan, sp.cot, sp.sec, sp.csc)), lambda a: {
        sp.tan: lambda u: sp.sin(u) / sp.cos(u), sp.cot: lambda u: sp.cos(u) / sp.sin(u), sp.sec: lambda u: 1 / sp.cos(u), sp.csc: lambda u: 1 / sp.sin(u)}[a.func](a.args[0]))
    return e.replace(lambda a: isinstance(a, OTHERS[4:]), lambda a: a.rewrite(sp.exp))


OTHERS = (sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)
INVERSE = (sp.asin, sp.acos, sp.atan, sp.acot, sp.asec, sp.acsc, sp.asinh, sp.acosh, sp.atanh, sp.acoth, sp.asech, sp.acsch)
SPECIAL = (sp.erf, sp.erfi, sp.erfc, sp.Ei, sp.li, sp.Si, sp.Ci, sp.Shi, sp.Chi, sp.fresnels, sp.fresnelc)


def sp_prod(l, one):
    for a in l:
        one = one * a
    return one


def dependent(rows, s):
    """indices whose sets add up (symmetric difference) to s, or None"""
    red = []
    for v, w in rows:
        v, w = set(v), set(w)
        for p, u, t in red:
            if p in v:
                v, w = v ^ u, w ^ t
        if v:
            red.append((next(iter(sorted(v))), v, w))
    got = set()
    for _ in range(len(red) + 1):
        hit = next(((u, t) for p, u, t in red if p in s), None)
        if hit is None:
            break
        s, got = s ^ hit[0], got ^ hit[1]
        red = [r for r in red if r[1] is not hit[0]]
    return got if not s else None


def ratio(a, b):
    """a = c b for dictionaries of fractions"""
    if set(a) != set(b) or not a:
        return None
    k = next(iter(a))
    c = Fraction(a[k]) / b[k]
    return c if all(a[j] == c * b[j] for j in a) else None


def span(rows, v):
    """rational coefficients with v = sum c_i rows_i (dictionaries), or None"""
    if not v:
        return [Fraction(0)] * len(rows)
    red = []
    n = len(rows)
    for j, r in enumerate(rows):
        r, w = dict(r), [Fraction(int(i == j)) for i in range(n)]
        for p, u, t in red:
            c = r.get(p, 0)
            if c:
                for k, a in u.items():
                    r[k] = r.get(k, 0) - c * a
                w = [x - c * y for x, y in zip(w, t)]
        r = {k: a for k, a in r.items() if a}
        if r:
            p = next(iter(r))
            c = Fraction(r[p])
            red.append((p, {k: a / c for k, a in r.items()}, [x / c for x in w]))
    v, w = dict(v), [Fraction(0)] * n
    for p, u, t in red:
        c = v.get(p, 0)
        if c:
            for k, a in u.items():
                v[k] = v.get(k, 0) - c * a
            w = [x + c * y for x, y in zip(w, t)]
    return w if not any(v.values()) else None


# ---------------------------------------------------------------- polynomials in one generator: lists of elements, low to high
def up(F, p, i):
    return [El(F, c, F.one_p, True) if c else F.zero for c in F.coef_list(p, i)] if p else []


def up_trim(a):
    while a and not a[-1]:
        a.pop()
    return a


def up_add(a, b):
    n = max(len(a), len(b))
    return up_trim([(a[i] + b[i]) if i < len(a) and i < len(b) else a[i] if i < len(a) else b[i] for i in range(n)])


def up_neg(a):
    return [-c for c in a]


def up_scale(a, c):
    return up_trim([t * c for t in a])


def up_mul(F, a, b):
    if not a or not b:
        return []
    o = [F.zero] * (len(a) + len(b) - 1)
    for i, s in enumerate(a):
        if s:
            for j, t in enumerate(b):
                if t:
                    o[i + j] = o[i + j] + s * t
    return up_trim(o)


def up_divmod(F, a, b):
    b = up_trim(list(b))
    a = up_trim(list(a))
    if not b:
        raise ZeroDivisionError
    if len(a) < len(b):
        return [], a
    F.tick()
    li = F.one / b[-1]
    q = [F.zero] * (len(a) - len(b) + 1)
    while len(a) >= len(b):
        c = a[-1] * li
        k = len(a) - len(b)
        q[k] = c
        for j in range(len(b) - 1):
            if b[j]:
                a[k + j] = a[k + j] - c * b[j]
        a.pop()
        up_trim(a)
    return q, a


def up_gcd(F, a, b):
    while b:
        a, b = b, up_divmod(F, a, b)[1]
    return up_scale(a, F.one / a[-1]) if a else a


def up_inv(F, a, m):
    """inverse of a modulo m"""
    r0, r1 = list(m), up_divmod(F, a, m)[1]
    t0, t1 = [], [F.one]
    while r1:
        q, r = up_divmod(F, r0, r1)
        r0, r1 = r1, r
        t0, t1 = t1, up_add(t0, up_neg(up_mul(F, q, t1)))
    if len(r0) != 1:
        raise NoField('not invertible')
    return up_scale(t0, F.one / r0[0])


def up_diff(a):
    return up_trim([c * i for i, c in enumerate(a)][1:])


def up_el(F, a, i):
    """the element behind the list"""
    r, g = F.zero, F.gen(i)
    for c in reversed(a):
        r = r * g + c
    return r


def up_at(F, a, v):
    r = F.zero
    for c in reversed(a):
        r = r * v + c
    return r


def build(e, x, assume=None, cplx=False, clock=None):
    """field and element for a tree"""
    F = Field(x, assume, len(e.free_symbols), cplx, clock)
    F.prepare([e])
    return F, F.conv(e)
