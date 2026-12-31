"""The differential field of an equation: K(x, t1, ..., tm), its elements, and limits for the flint calls below it.

    Builder(x, exprs)            finds the functions of x in SymPy trees and builds the Field: exp, log, sin/cos pairs, roots, symbolic powers,
                                 arbitrary functions, integrals; constants K = Q(parameters, algebraic numbers). conv(e) gives an element, out the given ones
    Field                        named generators, relations g^k = rhs, derivations D(a), D(a, der); sqrt of constants; to_expr
    El                           an element n/d
Source: Bronstein, Symbolic Integration I (2005), ch. 3. Linear algebra over K: linalg.py.

Limits. A flint call cannot be interrupted, so nothing long may be started. Each function estimates the cost first and raises TooBig (an OverflowError)
when the call would take more than LIMIT seconds, more than the time left in the open clock frames, or too much memory:
    mul(a, b)  power(a, k)  gcd(a, b)  quo(a, b)  factor(a)      for a * b, a ** k, a.gcd(b), a // b (exact), a.factor() of fmpz_mpoly
    add_frac(n1, d1, n2, d2)  mul_frac(n1, d1, n2, d2)           sum and product of two fractions in lowest terms, again in lowest terms
    cancel(n, d)                                                 lowest terms, positive leading coefficient below
Sum and product take out common factors before they multiply: Henrici, J. ACM 3 (1956) 6-9; Knuth, The Art of Computer Programming 2, 4.5.1.
The constants were fitted to 3,000 calls of plugback/ode1/classes and plugback/linear that took 0.02 s or more. Within a factor of 4 of the estimate: nine of ten
products, three of four gcds (most others were quicker than estimated)."""
import random
import sys
import time

import flint
import sympy as sp
from flint import fmpq, fmpz, fmpz_mpoly_ctx
from sympy import Rational, S, Symbol

from . import clock
from .lang import RULES, SF

PRIMES = (2 ** 61, 2 ** 62) if sys.maxsize > 2 ** 32 else (2 ** 31, 2 ** 32)      # flint's word has 32 bits in WebAssembly
NSPARE = 14
PRIMITIVES = 'erf erfi erfc Ei li Si Ci Shi Chi fresnels fresnelc uppergamma lowergamma'.split()        # derivative in simpler functions

LIMIT = 3.0             # seconds for one call
TERMS = 3000000         # terms of one result
SLOW = 1.0 if sys.maxsize > 2 ** 32 else 4.0        # WebAssembly


class NoField(Exception):
    """the expression does not fit into such a field"""


class TooBig(NoField, OverflowError):
    """a polynomial operation would take too long or too much memory"""


def allow(sec, what):
    """raises TooBig when a call of about sec seconds must not start now"""
    sec *= SLOW
    end = clock.top()
    if sec > LIMIT or sec > .1 and end is not None and sec > end - time.time():
        raise TooBig('%s of about %.1f s' % (what, sec))


def bits(p):
    """size of the coefficients, from five of them"""
    n = len(p)
    return max([abs(int(p.coefficient(i))).bit_length() for i in {0, n // 4, n // 2, 3 * n // 4, n - 1}]) if n else 1


def mul(a, b):
    m, n = len(a), len(b)
    if m * n > 1000000:
        cells = 1
        for u, v in zip(a.degrees(), b.degrees()):
            cells *= max(0, int(u)) + max(0, int(v)) + 1
        size = min(m * n, cells)
        if size > TERMS and m * n > 40 * TERMS:
            raise TooBig('product of %d and %d terms' % (m, n))
        allow(min(m * n * 3e-8, cells * 4e-9 * (bits(a) + bits(b) + 20)), 'product')        # sparse or dense, flint takes the better one
    return a * b


def power(a, k):
    if len(a) > 1 and k > 1 and len(a) * k > 60:
        r = a
        for c in bin(k)[3:]:
            r = mul(r, r)
            if c == '1':
                r = mul(r, a)
        return r
    return a ** k


def gcd(a, b):
    n = len(a) + len(b)
    if n > 5000:
        allow(n * 1e-7 * (max(bits(a), bits(b)) + 20), 'gcd')
    return a.gcd(b)


def quo(a, b):
    """a / b, known to be exact"""
    n = len(a) + len(b)
    if n > 20000 and len(b) > 1:
        allow(n * 4e-6, 'quotient')
    return a // b


def factor(a):
    n = len(a)
    if n > 1000:
        allow(n * 4e-5 * (1 + sum(1 for d in a.degrees() if d > 0) / 4), 'factorisation')
    return a.factor()


def common(a, b):
    """least common multiple"""
    return mul(a, quo(b, gcd(a, b)))


# ---------------------------------------------------------------- fractions of polynomials
def cancel(n, d):
    if d.is_one():
        return n, d
    if n.is_zero():
        return n, d ** 0
    if not n.is_one():
        g = gcd(n, d)
        if not g.is_one():
            n, d = quo(n, g), quo(d, g)
    return (-n, -d) if d.leading_coefficient() < 0 else (n, d)


def add_frac(n1, d1, n2, d2):
    if d1.is_one() and d2.is_one():
        return n1 + n2, d1
    if d1 == d2:
        return cancel(n1 + n2, d1)
    g = gcd(d1, d2)
    if g.is_one():
        n = mul(n1, d2) + mul(n2, d1)
        return (n, mul(d1, d2)) if not n.is_zero() else (n, g)
    a, b = quo(d1, g), quo(d2, g)
    n = mul(n1, b) + mul(n2, a)
    if n.is_zero():
        return n, d1 ** 0
    h = gcd(n, g)
    return (n, mul(a, d2)) if h.is_one() else (quo(n, h), mul(a, quo(d2, h)))


def mul_frac(n1, d1, n2, d2):
    if n1.is_zero() or n2.is_zero():
        return n1 * n2, d1 ** 0
    if not d2.is_one():
        n1, d2 = cancel(n1, d2)
    if not d1.is_one():
        n2, d1 = cancel(n2, d1)
    return mul(n1, n2), mul(d1, d2)


# ---------------------------------------------------------------- elements and the field
def degs(p):
    return [0 if t < 0 else int(t) for t in p.degrees()]


class El:
    __slots__ = ('n', 'd', 'F')

    def __init__(self, F, n, d=None, raw=False):
        self.F = F
        if raw:
            self.n, self.d = n, d
            return
        n, d = F.red(n), F.red(d) if d is not None else F.one_p
        if d.is_zero():
            raise ZeroDivisionError
        self.n, self.d = cancel(*F.rationalize(n, d)) if not n.is_zero() else (n, F.one_p)

    def low(F, n, d):
        """n/d in lowest terms; only the relations of the algebraic generators are left to do"""
        return El(F, n, d, not F.rel or F.plain(n) and F.plain(d))
    low = staticmethod(low)

    def __add__(a, b):
        b = a.F.el(b)
        return El.low(a.F, *add_frac(a.n, a.d, b.n, b.d))
    __radd__ = __add__

    def __neg__(a):
        return El(a.F, -a.n, a.d, True)

    def __sub__(a, b):
        return a + (-a.F.el(b))

    def __rsub__(a, b):
        return a.F.el(b) + (-a)

    def __mul__(a, b):
        b = a.F.el(b)
        return El.low(a.F, *mul_frac(a.n, a.d, b.n, b.d))
    __rmul__ = __mul__

    def inv(a):
        if a.n.is_zero():
            raise ZeroDivisionError
        return El.low(a.F, *((-a.d, -a.n) if a.n.leading_coefficient() < 0 else (a.d, a.n)))

    def __truediv__(a, b):
        return a * a.F.el(b).inv()

    def __rtruediv__(a, b):
        return a.F.el(b) / a

    def __pow__(a, k):
        if k < 0:
            return a.inv() ** (-k)
        return El.low(a.F, power(a.n, k), power(a.d, k))

    def __bool__(a):
        return not a.n.is_zero()

    def __eq__(a, b):
        return not bool(a - b)

    def __hash__(a):
        return hash((str(a.n), str(a.d)))

    def is_const(a):
        return a.F.constp(a.n) and a.F.constp(a.d)

    def rat(a):
        """as fmpq or None"""
        if a.n.is_constant() and a.d.is_constant():
            n = a.n.leading_coefficient() if not a.n.is_zero() else fmpz(0)
            return fmpq(int(n), int(a.d.leading_coefficient()))
        return None

    def expr(a, fac=True):
        return a.F.to_expr(a, fac)

    def __repr__(a):
        return '(%s)/(%s)' % (a.n, a.d)


class Field:
    """gens: x-dependent generators with derivative rules; consts: parameters; alg: algebraic generators with g^k = rhs."""

    def __init__(self, x):
        self.x = x
        self.names = []       # order: index -> name
        self.exprs = []       # sympy meaning
        self.kind = []        # 'x','t','c','a','s' (spare algebraic), 'z' (free variable for new equations)
        self.rel = {}         # index -> (k, poly rhs num) for monic relations g^k = num/den with den const integer
        self.der = {}         # index -> El
        self.ctx = None

    def add(self, name, expr, kind):
        self.names.append(name)
        self.exprs.append(expr)
        self.kind.append(kind)
        return len(self.names) - 1

    def freeze(self):
        for i in range(NSPARE):
            self.add('r%d_' % i, None, 's')
        self.zsym = [Symbol('_z%d' % i) for i in range(3)]
        self.zidx = [self.add('z%d_' % i, self.zsym[i], 'z') for i in range(3)]
        self.ctx = fmpz_mpoly_ctx.get(self.names, 'degrevlex')
        self.g = self.ctx.gens()
        self.one_p = self.ctx.constant(1)
        self.zero_p = self.ctx.constant(0)
        self.one = El(self, self.one_p, self.one_p, True)
        self.zero = El(self, self.zero_p, self.one_p, True)
        self.nv = len(self.names)
        self.cidx = [i for i, k in enumerate(self.kind) if k in 'cas']
        self.vidx = [i for i, k in enumerate(self.kind) if k in 'xt']
        self.spare = [i for i, k in enumerate(self.kind) if k == 's']
        self.roots = {}

    # ---- basic
    def plain(self, p):
        """no algebraic generator in p"""
        deg = p.degrees()
        return not any(deg[i] > 0 for i in self.rel)

    def el(self, a):
        if isinstance(a, El):
            return a
        if isinstance(a, int):
            return El(self, self.ctx.constant(a), self.one_p, True)
        if isinstance(a, fmpq):
            return El(self, self.ctx.constant(int(a.p)), self.ctx.constant(int(a.q)), True)
        if isinstance(a, sp.Rational):
            return El(self, self.ctx.constant(int(a.p)), self.ctx.constant(int(a.q)), True)
        if isinstance(a, flint.fmpz):
            return El(self, self.ctx.constant(int(a)), self.one_p, True)
        return El(self, a, self.one_p)

    def gen(self, i):
        return El(self, self.g[i], self.one_p, True)

    def red(self, p):
        if not self.rel:
            return p
        for _ in range(60):
            deg = degs(p)
            hit = None
            for i, (k, rhs) in self.rel.items():
                if deg[i] >= k:
                    hit = (i, k, rhs)
                    break
            if hit is None:
                return p
            i, k, rhs = hit
            parts = {}
            for m, c in p.to_dict().items():
                q, r = divmod(m[i], k)
                m2 = m[:i] + (r,) + m[i + 1:]
                parts.setdefault(q, {})[m2] = c
            out = self.zero_p
            for q, dd in parts.items():
                out = out + mul(self.ctx.from_dict(dd), power(rhs, q))
            p = out
        return p

    def rationalize(self, n, d):
        """clear square-root type generators from the denominator"""
        if not self.rel:
            return n, d
        for _ in range(12):
            deg = degs(d)
            hit = [i for i in self.rel if deg[i] > 0 and self.rel[i][0] == 2]
            if not hit:
                return n, d
            i = max(hit)
            A = self.coef_list(d, i)
            conj = A[0] - (A[1] if len(A) > 1 else self.zero_p) * self.g[i]
            nd = self.red(mul(d, conj))
            if nd.is_zero():
                return n, d
            n, d = cancel(self.red(mul(n, conj)), nd)
        return n, d

    def constp(self, p):
        deg = degs(p)
        return not any(deg[i] for i in self.vidx) and not any(deg[i] for i in self.zidx)

    def has(self, p, i):
        return degs(p)[i] > 0

    def coef_list(self, p, i):
        """coefficients with respect to generator i, low to high"""
        parts = {}
        for m, c in p.to_dict().items():
            parts.setdefault(m[i], {})[m[:i] + (0,) + m[i + 1:]] = c
        if not parts:
            return [self.zero_p]
        return [self.ctx.from_dict(parts[k]) if k in parts else self.zero_p for k in range(max(parts) + 1)]

    # ---- derivation
    def D(self, a, der=None):
        """derivative; der: images of the generators under another derivation (index -> El), the others count as constants"""
        a = self.el(a)
        n, d = El(self, a.n, self.one_p, True), El(self, a.d, self.one_p, True)
        dd = self._dp(a.d, der)
        return ((self._dp(a.n, der) - n * (dd / d)) if dd else self._dp(a.n, der)) / d       # d'/d keeps only simple factors of d

    def _dp(self, p, der=None):
        r = self.zero
        deg = degs(p)
        for i in self.vidx if der is None else der:
            if deg[i]:
                r = r + El(self, p.derivative(i)) * (self.deriv(i) if der is None else der[i])
        return r

    def deriv(self, i):
        d = self.der.get(i)
        if d is None:
            raise NoField('derivative of ' + self.names[i])
        return d

    # ---- constants: square roots
    def sqrt(self, a):
        """square root of a constant; makes a new algebraic number when needed. None when out of spares."""
        a = self.el(a)
        if not a:
            return self.zero
        if not a.is_const():
            return None
        p = a.n * a.d
        out = self.one / El(self, a.d)
        if any(degs(p)[i] for i in self.rel):
            r = self._sqrt_quad(a)
            if r is not None:
                return r
            return self._root_gen(a)
        c, fs = factor(p)
        c = int(c)
        if c < 0:
            out = out * self.imag()
            c = -c
        for q, m in sp.factorint(c).items():
            out = out * self.el(q ** (m // 2))
            if m % 2:
                out = out * self.prime_root(self.ctx.constant(q))
        for f, m in fs:
            out = out * El(self, f ** (int(m) // 2))
            if int(m) % 2:
                out = out * self.prime_root(f)
        return out

    def _sqrt_quad(self, a):
        """sqrt(A+B r) with r^2=R as u+v r (denesting)"""
        deg = [max(x, y) for x, y in zip(degs(a.n), degs(a.d))]
        idx = [i for i in self.rel if deg[i]]
        if len(idx) != 1 or self.rel[idx[0]][0] != 2:
            return None
        i = idx[0]
        l = self.coef_list(a.n, i)
        A, B = El(self, l[0]) / El(self, a.d), El(self, l[1] if len(l) > 1 else self.zero_p) / El(self, a.d)
        R = El(self, self.rel[i][1])
        N = A * A - B * B * R
        sq = self.perfect(N)
        if sq is None:
            return None
        for s in (sq, -sq):
            u2 = (A + s) / 2
            u = self.perfect(u2)
            if u is None:
                w = self.perfect(u2 * R)     # u = w/r
                if w is not None and w:
                    r = self.gen(i)
                    return w * r / R + B * R / (2 * w)
                continue
            if u:
                return u + B / (2 * u) * self.gen(i)
        return None

    def perfect(self, a):
        """root inside the present field without new numbers, else None"""
        a = self.el(a)
        if not a:
            return a
        p = a.n * a.d
        if any(degs(p)[i] for i in self.rel):
            return self._sqrt_quad(a)
        try:
            c, fs = factor(p)
        except (TooBig, RuntimeError):
            return None
        c = int(c)
        out = self.one / El(self, a.d)
        if c < 0:
            if ('i',) not in self.roots:
                return None
            out = out * self.imag()
            c = -c
        for q, m in sp.factorint(c).items():
            out = out * self.el(q ** (m // 2))
            if m % 2:
                if str(q) not in self.roots:
                    return None
                out = out * self.roots[str(q)]
        for f, m in fs:
            out = out * El(self, f ** (int(m) // 2))
            if int(m) % 2:
                if str(f) not in self.roots:
                    return None
                out = out * self.roots[str(f)]
        return out

    def imag(self):
        if ('i',) not in self.roots:
            i = self._spare()
            self.rel[i] = (2, self.ctx.constant(-1))
            self.exprs[i] = S.ImaginaryUnit
            self.roots[('i',)] = El(self, self.g[i], self.one_p, True)
        return self.roots[('i',)]

    def _spare(self):
        if not self.spare:
            raise NoField('too many roots')
        return self.spare.pop(0)

    def prime_root(self, f):
        k = str(f)
        if k not in self.roots:
            i = self._spare()
            self.rel[i] = (2, f)
            self.exprs[i] = sp.sqrt(self.poly_expr(f))
            self.roots[k] = El(self, self.g[i], self.one_p, True)
        return self.roots[k]

    def _root_gen(self, a):
        k = 'R' + str(a.n) + '/' + str(a.d)
        if k not in self.roots:
            p = self.red(a.n * a.d)
            for j, (e, rhs) in list(self.rel.items()):
                if e == 2 and self.kind[j] == 's' and any(degs(rhs)[m] for m in self.rel):
                    q = self.perfect(El(self, p * rhs))
                    if q is not None:
                        self.roots[k] = q / El(self, rhs) * self.gen(j) / El(self, a.d)
                        return self.roots[k]
            i = self._spare()
            self.rel[i] = (2, p)
            self.exprs[i] = sp.sqrt(self.poly_expr(p))
            self.roots[k] = El(self, self.g[i], a.d)
        return self.roots[k]

    # ---- back to SymPy
    def poly_expr(self, p):
        out = []
        for m, c in p.to_dict().items():
            t = [sp.Integer(int(c))]
            for i, k in enumerate(m):
                if k:
                    t.append(self.exprs[i] ** int(k))
            out.append(sp.Mul(*t))
        return sp.Add(*out)

    def fac_expr(self, p):
        if p.is_constant():
            return sp.Integer(int(p.leading_coefficient())) if not p.is_zero() else S.Zero
        try:
            c, fs = factor(p)
        except (TooBig, RuntimeError):
            return self.poly_expr(p)
        return sp.Mul(sp.Integer(int(c)), *[self.poly_expr(f) ** int(m) for f, m in fs])

    def to_expr(self, a, fac=True):
        a = self.el(a)
        if fac:
            return self.fac_expr(a.n) / self.fac_expr(a.d)
        return self.poly_expr(a.n) / self.poly_expr(a.d)

    # ---- substitution and maps
    def subs(self, a, i, b):
        """generator i -> b (El)"""
        a, b = self.el(a), self.el(b)

        def one(p):
            r = self.zero
            for c in reversed(self.coef_list(p, i)):
                r = r * b + El(self, c)
            return r
        return one(a.n) / one(a.d)

    # ---- modular image for linear algebra
    def modmap(self, seed=1, unit=1):
        """prime p and values for constants with all relations true; None entries for x-type gens (random values)"""
        rnd = random.Random(seed)
        for _ in range(4000):
            p = sp.randprime(*PRIMES)
            if unit > 1 and p % unit != 1:
                continue
            vals = {}
            ok = True
            rel_ids = set(self.rel)
            for i in range(self.nv):
                if i not in rel_ids:
                    vals[i] = rnd.randrange(2, p)
            for i in sorted(rel_ids, key=lambda j: self._depth(j)):
                k, rhs = self.rel[i]
                v = self.evalp(rhs, vals, p)
                if k == 2:
                    if pow(v, (p - 1) // 2, p) != 1:
                        ok = False
                        break
                    vals[i] = sp.sqrt_mod(v, p)
                else:
                    if (p - 1) % k == 0:
                        if pow(v, (p - 1) // k, p) != 1:
                            ok = False
                            break
                        r = sp.nthroot_mod(v, k, p)
                        if r is None:
                            ok = False
                            break
                        vals[i] = r
                    else:
                        try:
                            vals[i] = pow(v, pow(k, -1, p - 1), p)
                        except ValueError:
                            ok = False
                            break
            if ok:
                return p, vals
        raise NoField('no prime')

    def _depth(self, i):
        k, rhs = self.rel[i]
        deg = degs(rhs)
        return 1 + max([self._depth(j) for j in self.rel if deg[j]] or [0])

    def evalp(self, poly, vals, p):
        s = 0
        for m, c in poly.to_dict().items():
            t = int(c) % p
            for i, k in enumerate(m):
                if k:
                    t = t * pow(vals.get(i, 0), int(k), p) % p
            s += t
        return s % p


# ---------------------------------------------------------------- from SymPy trees
def lcm(a, b):
    return a * b // sp.igcd(a, b)


class Builder:
    """Collects the functions of x in the given SymPy expressions and builds the field."""

    def __init__(self, x, exprs, funcs=(), maxder=6, refine=1):
        self.x = x
        self.funcs = set(funcs)
        self.maxder = maxder
        # one single sum as argument of all sines and cosines stays whole
        ar = set()
        for e in exprs:
            for t in sp.sympify(e).atoms(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
                u = sp.expand(sp.expand(t.args[0]).as_independent(x, as_Add=True)[1])
                if u != 0:
                    ar.add(self.split_coeff(u, x)[1])
        ar = {t if sp.Add.make_args(t)[0].as_coeff_Mul()[0] > 0 else sp.expand(-t) for t in ar if t.as_coeff_Mul()[0].is_Rational}
        self.whole = len(ar) == 1
        exprs = [self.pre(e) for e in exprs]
        self.F = F = Field(x)
        self.xi = F.add('x_', x, 'x')
        self.expb = {}     # monic exponent term -> common denominator
        self.trig = {}     # monic argument -> denominator
        self.powb = {}     # (base, monic symbolic exponent) -> denominator
        self.root = {}     # base -> denominator (rational exponents, base depends on x)
        self.croot = {}    # algebraic constants: base -> denominator
        self.logs = []
        self.arb = {}      # (function, argument)
        self.other = []    # functions with known derivative
        self.par = []
        self.cfun = []     # constant functions like exp(a), cos(a)
        for e in exprs:
            self.scan(e)
        if refine > 1:
            for dct in (self.trig, self.expb, self.powb):
                for k in dct:
                    dct[k] *= refine
        self.make()
        self.out = [self.conv(e) for e in exprs]

    # ---- normal form of the input
    def pre(self, e):
        x = self.x
        e = sp.sympify(e)
        rep = {}
        whole = getattr(self, 'whole', False)

        def f(e):
            if e in rep:
                return rep[e]
            if e.is_Atom:
                return e
            if isinstance(e, (sp.Derivative, sp.Integral)):
                return e
            a = [f(t) for t in e.args]
            fn = e.func
            if fn in (sp.tan, sp.cot, sp.sec, sp.csc):
                s, c = f(sp.sin(a[0])), f(sp.cos(a[0]))
                r = {sp.tan: s / c, sp.cot: c / s, sp.sec: 1 / c, sp.csc: 1 / s}[fn]
            elif fn in (sp.sin, sp.cos) and a[0].has(x):
                u = sp.expand(a[0])
                c0, r0 = u.as_independent(x, as_Add=True)
                r = fn(u)
                if c0 != 0:
                    if fn is sp.sin:
                        r = sp.sin(c0) * f(sp.cos(r0)) + sp.cos(c0) * f(sp.sin(r0))
                    else:
                        r = sp.cos(c0) * f(sp.cos(r0)) - sp.sin(c0) * f(sp.sin(r0))
                elif r0.is_Add and not whole:
                    p, q = r0.args[0], sp.Add(*r0.args[1:])
                    if fn is sp.sin:
                        r = f(sp.sin(p)) * f(sp.cos(q)) + f(sp.cos(p)) * f(sp.sin(q))
                    else:
                        r = f(sp.cos(p)) * f(sp.cos(q)) - f(sp.sin(p)) * f(sp.sin(q))
            elif fn in (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch):
                p, q = f(sp.exp(a[0])), f(sp.exp(-a[0]))
                r = {sp.sinh: (p - q) / 2, sp.cosh: (p + q) / 2, sp.tanh: (p - q) / (p + q),
                     sp.coth: (p + q) / (p - q), sp.sech: 2 / (p + q), sp.csch: 2 / (p - q)}[fn]
            else:
                r = fn(*a)
            rep[e] = r
            return r
        return f(e)

    @staticmethod
    def split_coeff(t, x):
        """t = c * m, c rational, m monic"""
        if t.is_Add:
            t = sp.expand(t)
            cs = [u.as_coeff_Mul()[0] for u in t.args]
            if all(c.is_Rational for c in cs):
                c = Rational(sp.igcd(*[c.p for c in cs]), sp.ilcm(*[c.q for c in cs]))
                if cs[0] < 0:
                    c = -c
                return c, sp.expand(t / c)
        c, m = t.as_coeff_Mul()
        if not c.is_Rational:
            return S.One, t
        return c, m

    def expterms(self, g):
        """exponent -> (constant terms, [(coef, base) powers], [(rational, monic term)])"""
        g = sp.expand(g)
        cst, pw, ex = [], [], []
        for t in sp.Add.make_args(g):
            if not t.has(self.x):
                cst.append(t)
                continue
            ls = [a for a in sp.Mul.make_args(t) if isinstance(a, sp.log)]
            if len(ls) == 1 and not (t / ls[0]).has(self.x):
                pw.append((t / ls[0], ls[0].args[0]))
                continue
            ex.append(self.split_coeff(t, self.x))
        return cst, pw, ex

    def scan(self, e):
        x = self.x
        if e.is_Rational or e == x:
            return
        if e.is_Symbol:
            if e not in self.par:
                self.par.append(e)
            return
        if e.is_Add or e.is_Mul:
            for a in e.args:
                self.scan(a)
            return
        if e is S.ImaginaryUnit:
            self.croot.setdefault(S.NegativeOne, 2)
            return
        if e.is_NumberSymbol:
            if e not in self.par:
                self.par.append(e)
            return
        if isinstance(e, sp.exp) or (e.is_Pow and e.base is S.Exp1):
            g = e.args[0] if isinstance(e, sp.exp) and len(e.args) == 1 else e.exp
            cst, pw, ex = self.expterms(g)
            if cst:
                self.scan_const(sp.exp(sp.Add(*cst)))
            for c, b in pw:
                self.scan(sp.Pow(b, c))
            for c, m in ex:
                self.scan(m)
                self.expb[m] = lcm(self.expb.get(m, 1), c.q)
            return
        if e.is_Pow:
            b, k = e.args
            if k.is_Integer:
                return self.scan(b)
            if not e.has(x):
                return self.scan_const(e)
            if not k.has(x):
                if not b.has(x):
                    raise NoField('pow')
                for bb, m in self.split_base(b):
                    if not bb.has(x):
                        self.scan_const(sp.Pow(bb, m * k))
                        continue
                    self.scan(bb)
                    kk = sp.expand(m * k)
                    for t in sp.Add.make_args(kk):
                        c, mm = self.split_coeff(t, x)
                        if t.is_Rational:
                            if not t.is_Integer:
                                self.root[bb] = lcm(self.root.get(bb, 1), t.q)
                        else:
                            self.scan(mm)
                            self.powb[(bb, mm)] = lcm(self.powb.get((bb, mm), 1), c.q)
                return
            if b.has(x):
                return self.scan(sp.exp(sp.expand(k * sp.log(b))))
            # constant base
            if b.is_Rational or b.is_Symbol:
                return self.scan(sp.exp(k * sp.log(b)))
            raise NoField('pow')
        if not e.has(x):
            return self.scan_const(e)
        if isinstance(e, (sp.sin, sp.cos)):
            c, m = self.split_coeff(e.args[0], x)
            self.scan(m)
            self.trig[m] = lcm(self.trig.get(m, 1), c.q)
            return
        if isinstance(e, sp.log):
            a = e.args[0]
            u = a.args[0] if isinstance(a, sp.Abs) else a
            self.scan(u)
            if e not in self.logs:
                self.logs.append(e)
            return
        if isinstance(e, sp.Derivative) or (e.is_Function and e.func.__name__ in self.funcs):
            f = e.expr if isinstance(e, sp.Derivative) else e
            if len(f.args) != 1 or f.args[0] != x:
                raise NoField('argument of arbitrary function')
            n = sum(k for v, k in e.variable_count) if isinstance(e, sp.Derivative) else 0
            self.arb[f] = max(self.arb.get(f, 0), n)
            return
        if e.func in (sp.atan, sp.asin, sp.acos, sp.atanh, sp.asinh, sp.acosh, sp.acot, sp.acoth):
            self.scan(e.args[0])
            d = sp.diff(e.func(self.x), self.x).subs(self.x, e.args[0])
            self.scan(d)
            if e not in self.other:
                self.other.append(e)
            return
        if isinstance(e, sp.Integral) and len(e.limits) == 1 and len(e.limits[0]) == 1:
            self.scan(e.function)
            if e not in self.other:
                self.other.append(e)
            return
        n = e.func.__name__
        if n[3:] in PRIMITIVES and n.startswith('sf_') and not any(a.has(x) for a in e.args[:-1]):
            for a in e.args[:-1]:
                self.scan_const(a)
            self.scan(e.args[-1])
            self.scan(self.fder(e))
            if e not in self.other:
                self.other.append(e)
            return
        raise NoField('function ' + str(e.func))

    def fder(self, e):
        """derivative of a named primitive with respect to its last argument"""
        a = e.args
        return self.pre(RULES[e.func.__name__[3:]](lambda n: SF[n], a)[len(a) - 1])

    def split_base(self, b):
        """factor a base; only used where the principal branch does not matter for the equation test at the end"""
        f = sp.factor_terms(b)
        out = []
        for t in sp.Mul.make_args(f):
            bb, k = t.as_base_exp()
            if bb is S.Exp1 or not k.is_Rational:
                bb, k = t, S.One
            if bb.has(self.x) and bb != self.x and bb.is_Add:
                try:
                    fl = sp.factor_list(bb)
                    if fl[0] != 1:
                        out.append((fl[0], k))
                    for q, m in fl[1]:
                        out.append((q, k * m))
                    continue
                except Exception:
                    pass
            out.append((bb, k))
        return out

    def scan_const(self, e):
        if e.is_Rational:
            return
        if e.is_Pow and e.exp.is_Rational:
            b, k = e.args
            if k.is_Integer:
                return self.scan(b)
            self.scan(b) if not b.is_Rational else None
            if b.is_Rational:
                for q in sp.factorint(b.p * b.q):
                    q = sp.Integer(q)
                    self.croot[q] = lcm(self.croot.get(q, 1), k.q)
            else:
                self.croot[b] = lcm(self.croot.get(b, 1), k.q)
            return
        if e.is_Add or e.is_Mul or (e.is_Pow and e.exp.is_Integer):
            for a in e.args:
                if not a.is_Rational:
                    self.scan_const(a)
            return
        if e.is_Symbol or e is S.ImaginaryUnit:
            return self.scan(e)
        if e not in self.cfun:
            self.cfun.append(e)

    # ---- generators
    def make(self):
        F = self.F
        self.idx = {}
        n = 0
        for m, d in self.trig.items():
            self.idx[('s', m)] = F.add('s%d' % n, sp.sin(m / d), 't')
            self.idx[('c', m)] = F.add('c%d' % n, sp.cos(m / d), 't')
            n += 1
        for m, d in self.expb.items():
            self.idx[('e', m)] = F.add('e%d' % n, sp.exp(m / d), 't')
            n += 1
        for (b, m), d in self.powb.items():
            self.idx[('p', b, m)] = F.add('p%d' % n, b ** (m / d), 't')
            n += 1
        for b, d in self.root.items():
            self.idx[('w', b)] = F.add('w%d' % n, sp.Pow(b, Rational(1, d)), 't')
            n += 1
        for l in self.logs:
            self.idx[('l', l)] = F.add('l%d' % n, l, 't')
            n += 1
        for o in self.other:
            self.idx[('o', o)] = F.add('o%d' % n, o, 't')
            n += 1
        for f, k in self.arb.items():
            e = f
            for j in range(max(k, 0) + self.maxder + 1):
                self.idx[('f', f, j)] = F.add('f%d' % n, e, 't')
                e = sp.Derivative(f, (self.x, j + 1))
                n += 1
        for p in self.par:
            self.idx[('k', p)] = F.add('k%d' % n, p, 'c')
            n += 1
        for p in self.cfun:
            self.idx[('k', p)] = F.add('k%d' % n, p, 'c')
            n += 1
        for b, d in self.croot.items():
            if b == -1:
                continue
            self.idx[('a', b)] = F.add('a%d' % n, sp.Pow(b, Rational(1, d)), 'a')
            n += 1
        F.freeze()
        F.der[self.xi] = F.one
        if S.NegativeOne in self.croot:
            F.imag()
        for b, d in self.croot.items():
            if b == -1:
                continue
            i = self.idx[('a', b)]
            v = self.conv(b)
            if not v.d.is_one():
                raise NoField('root of fraction')
            F.rel[i] = (d, v.n)
            if d == 2 and len(factor(v.n)[1]) <= 1:
                F.roots[str(v.n)] = F.gen(i)
        for m, d in self.trig.items():
            F.rel[self.idx[('c', m)]] = (2, 1 - F.g[self.idx[('s', m)]] ** 2)
        for b, d in self.root.items():
            v = self.conv(b)
            if not v.d.is_one():
                raise NoField('root of fraction')
            F.rel[self.idx[('w', b)]] = (d, v.n)
        for o in self.other:
            if isinstance(o, sp.Integral):
                F.der[self.idx[('o', o)]] = self.conv(o.function)
        for m, d in self.trig.items():
            dm = self.dconv(m) / d
            s, c = self.idx[('s', m)], self.idx[('c', m)]
            F.der[s] = F.gen(c) * dm
            F.der[c] = -F.gen(s) * dm
        for m, d in self.expb.items():
            i = self.idx[('e', m)]
            F.der[i] = F.gen(i) * self.dconv(m) / d
        for (b, m), d in self.powb.items():
            i = self.idx[('p', b, m)]
            F.der[i] = F.gen(i) * self.conv(m) * self.dconv(b) / self.conv(b) / d
        for b, d in self.root.items():
            i = self.idx[('w', b)]
            F.der[i] = F.gen(i) * self.dconv(b) / self.conv(b) / d
        for l in self.logs:
            a = l.args[0]
            u = a.args[0] if isinstance(a, sp.Abs) else a
            F.der[self.idx[('l', l)]] = self.dconv(u) / self.conv(u)
        for o in self.other:
            if isinstance(o, sp.Integral):
                continue
            if o.func.__name__.startswith('sf_'):
                d = self.fder(o)
            else:
                d = sp.diff(o.func(self.x), self.x).subs(self.x, o.args[0])
            F.der[self.idx[('o', o)]] = self.conv(d) * self.dconv(o.args[-1])
        for f, k in self.arb.items():
            for j in range(k + self.maxder):
                F.der[self.idx[('f', f, j)]] = F.gen(self.idx[('f', f, j + 1)])

    def dconv(self, e):
        """derivative through the field when possible"""
        return self.F.D(self.conv(e)) if self.known(e) else self.conv(self.pre(sp.diff(e, self.x)))

    def known(self, e):
        try:
            a = self.conv(e)
            self.F.D(a)
            return True
        except (NoField, KeyError):
            return False

    def conv(self, e):
        F = self.F
        x = self.x
        if e.is_Rational:
            return F.el(e)
        if e == x:
            return F.gen(self.xi)
        if e.is_Symbol or e.is_NumberSymbol:
            return F.gen(self.idx[('k', e)])
        if e.is_Add:
            r = F.zero
            for a in e.args:
                r = r + self.conv(a)
            return r
        if e.is_Mul:
            r = F.one
            for a in e.args:
                r = r * self.conv(a)
            return r
        if e is S.ImaginaryUnit:
            return F.imag()
        if isinstance(e, sp.exp) or (e.is_Pow and e.base is S.Exp1):
            g = e.args[0] if isinstance(e, sp.exp) and len(e.args) == 1 else e.exp
            cst, pw, ex = self.expterms(g)
            r = F.one
            if cst:
                r = self.conv_const(sp.exp(sp.Add(*cst)))
            for c, b in pw:
                r = r * self.conv(sp.Pow(b, c))
            for c, m in ex:
                r = r * F.gen(self.idx[('e', m)]) ** int(c * self.expb[m])
            return r
        if e.is_Pow:
            b, k = e.args
            if k.is_Integer:
                return self.conv(b) ** int(k)
            if not e.has(x):
                return self.conv_const(e)
            if not k.has(x):
                r = F.one
                for bb, m in self.split_base(b):
                    if not bb.has(x):
                        r = r * self.conv_const(sp.Pow(bb, m * k))
                        continue
                    for t in sp.Add.make_args(sp.expand(m * k)):
                        c, mm = self.split_coeff(t, x)
                        if t.is_Rational:
                            if t.is_Integer:
                                r = r * self.conv(bb) ** int(t)
                            else:
                                r = r * F.gen(self.idx[('w', bb)]) ** int(t * self.root[bb])
                        else:
                            r = r * F.gen(self.idx[('p', bb, mm)]) ** int(c * self.powb[(bb, mm)])
                return r
            return self.conv(sp.exp(sp.expand(k * sp.log(b))))
        if not e.has(x):
            return self.conv_const(e)
        if isinstance(e, (sp.sin, sp.cos)):
            c, m = self.split_coeff(e.args[0], x)
            k = int(c * self.trig[m])
            s, c = F.gen(self.idx[('s', m)]), F.gen(self.idx[('c', m)])
            sg = 1
            if k < 0:
                k, sg = -k, -1
            a, b = F.zero, F.one     # sin, cos of j*arg
            for _ in range(k):
                a, b = a * c + b * s, b * c - a * s
            return a * sg if isinstance(e, sp.sin) else b
        if isinstance(e, sp.log):
            return F.gen(self.idx[('l', e)])
        if isinstance(e, sp.Derivative) or (e.is_Function and e.func.__name__ in self.funcs):
            f = e.expr if isinstance(e, sp.Derivative) else e
            n = sum(k for v, k in e.variable_count) if isinstance(e, sp.Derivative) else 0
            return F.gen(self.idx[('f', f, n)])
        return F.gen(self.idx[('o', e)])

    def conv_const(self, e):
        F = self.F
        if e.is_Rational:
            return F.el(e)
        if e.is_Pow and e.exp.is_Rational:
            b, k = e.args
            if k.is_Integer:
                return self.conv_const(b) ** int(k)
            if b.is_Rational:
                r = F.one
                if b < 0:
                    r = F.imag() ** int(2 * k) if (2 * k).is_Integer else None
                    if r is None:
                        raise NoField('root of -1')
                    b = -b
                for q, m in list(sp.factorint(b.p).items()) + [(q, -m) for q, m in sp.factorint(b.q).items()]:
                    q = sp.Integer(q)
                    r = r * F.gen(self.idx[('a', q)]) ** int(m * k * self.croot[q])
                return r
            return F.gen(self.idx[('a', b)]) ** int(k * self.croot[b])
        if e.is_Add:
            r = F.zero
            for a in e.args:
                r = r + self.conv_const(a)
            return r
        if e.is_Mul:
            r = F.one
            for a in e.args:
                r = r * self.conv_const(a)
            return r
        if e.is_Symbol or e is S.ImaginaryUnit:
            return self.conv(e)
        return F.gen(self.idx[('k', e)])
