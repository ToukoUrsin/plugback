"""Is an expression zero?

    zero(e)        True, False, or None when nothing could be said
    decide(e)      the same with the reason: (answer, "form" | "residues" | "numbers" | "")
    free(e, v)     does e not depend on v, after hidden cancellation?
    Point(rng, roots, values)(e)    value of e at one random point modulo P; NoVal when it has none

First way: elementary functions at random points modulo the prime P. Kernels (exp, log, roots) become random residues that respect their algebraic
relations (Schwartz 1980, Zippel 1979; structure of the kernels: Risch 1979). Second way, only when the first has no value: 40 digits at random
points of the upper half plane, where the principal branches of small trees have no jumps."""
import random
import sys

import mpmath as mp
import sympy as sp

P = 2305843009213693493 if sys.maxsize > 2 ** 32 else 4294967291        # near 2^61; flint's word has 32 bits in WebAssembly
while not (P % 8 == 5 and sp.isprime(P)):
    P -= 2
J = pow(2, (P - 1) // 4, P)                     # square root of -1
UNIT = 60                                       # exponents of kernels are fractions with a denominator that divides this
CIRCULAR = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
HYPERBOLIC = (sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch)


class NoVal(Exception):
    pass


def inv(a):
    if a % P == 0:
        raise NoVal('1/0')
    return pow(a, -1, P)


def sqrtp(a):
    """square root modulo P = 5 mod 8 (Atkin)"""
    a %= P
    if a == 0:
        return 0
    r = pow(a, (P + 3) // 8, P)
    if r * r % P != a:
        r = r * J % P
    if r * r % P != a:
        raise NoVal('no root')
    return r


def steps(c):
    if not (c * UNIT).is_Integer:
        raise NoVal('exponent')
    return int(c * UNIT)


class Point:
    """one random point; roots: {symbol: n} where the n-th root of the symbol occurs; values: {symbol: residue}"""

    def __init__(self, rng, roots=None, vals=None):
        self.rng, self.roots = rng, roots or {}
        self.kernels, self.v, self.memo = {}, dict(vals or {}), {}

    def kernel(self, key):
        if key not in self.kernels:
            self.kernels[key] = self.rng.randrange(2, P - 2)
        return self.kernels[key]

    def symbol(self, e):
        if e not in self.v:
            self.v[e] = pow(self.rng.randrange(2, P - 2), self.roots.get(e, 1), P)
        return self.v[e]

    def exp(self, a):
        """one kernel for each term"""
        out = 1
        for t in sp.Add.make_args(sp.expand(a)):
            c, m = t.as_coeff_Mul()
            if m.func is sp.log:
                out = out * self.pow(m.args[0], c) % P
            elif c.is_Rational:
                out = out * pow(self.kernel(('exp', m)), steps(c), P) % P
            else:
                raise NoVal('exp')
        return out

    def pow(self, b, e):
        def raised(v, n):
            return pow(v, n, P) if n >= 0 else pow(inv(v), -n, P)
        if e.is_Integer:
            return raised(self(b), int(e))
        if b is sp.E:
            return self.exp(e)
        if e.is_Rational:
            n, d = e.p, e.q
            v = self(b)
            if d in (2, 4, 8):
                while d > 1:
                    if ('rt', v) not in self.kernels:
                        self.kernels['rt', v] = sqrtp(v)
                    v = self.kernels['rt', v]
                    d //= 2
                return raised(v, n)
            if (P - 1) % d == 0:
                raise NoVal('root')
            return raised(pow(v, pow(d, -1, P - 1), P), n)         # the d-th root is unique
        out = 1
        if b.is_Mul and b.args[0].is_positive is not False:
            for f in b.args:
                out = out * self.pow(f, e) % P
            return out
        if b.is_Pow:
            return self.pow(b.base, b.exp * e)
        for t in sp.Add.make_args(sp.expand(e)):
            c, m = t.as_coeff_Mul()
            out = out * (self.pow(b, c) if m == 1 else pow(self.kernel(('pw', b, m)), steps(c), P)) % P
        return out

    def log(self, a):
        if a is sp.E:
            return 1
        if a.is_Mul:
            return sum(self(sp.log(t)) if not t.is_Integer or t > 0 else self.kernel(('log', t)) for t in a.args)
        if a.is_Pow and a.exp.is_number:
            return self(a.exp) * self(sp.log(a.base))
        if isinstance(a, sp.exp):
            return self(a.args[0])
        return self.kernel(('log', self(a)))

    def __call__(self, e):
        if e not in self.memo:
            self.memo[e] = self.value(e) % P
        return self.memo[e]

    def value(self, e):
        if e.is_Integer:
            return int(e)
        if e.is_Rational:
            return e.p * inv(e.q)
        if e is sp.I:
            return J
        if e.is_Symbol:
            return self.symbol(e)
        if e.is_Add:
            return sum(self(a) for a in e.args)
        if e.is_Mul:
            t = 1
            for a in e.args:
                t = t * self(a) % P
            return t
        if isinstance(e, sp.exp):
            return self.exp(e.args[0])
        if e.is_Pow:
            return self.pow(e.base, e.exp)
        if isinstance(e, (sp.Derivative, sp.Subs, sp.Integral)):
            return self.kernel(str(e))
        f = e.func
        if f in CIRCULAR or f in HYPERBOLIC:
            j = 1 if f in HYPERBOLIC else J
            E = self.exp(e.args[0] if j == 1 else sp.I * e.args[0])
            F = inv(E)
            s, c = (E - F) * inv(2 * j) % P, (E + F) * inv(2) % P
            k = (HYPERBOLIC if j == 1 else CIRCULAR).index(f)
            return s if k == 0 else c if k == 1 else s * inv(c) if k == 2 else c * inv(s) if k == 3 else inv(c) if k == 4 else inv(s)
        if f is sp.log:
            return self.log(e.args[0])
        if not e.args:
            return self.kernel(str(e))
        if any(isinstance(a, sp.Tuple) for a in e.args):
            raise NoVal('tuple')
        return self.kernel((f.__name__,) + tuple(self(a) if isinstance(a, sp.Expr) else str(a) for a in e.args))     # any other function: independent


def root_orders(*es):
    """{symbol: n} for the roots of symbols in the expressions"""
    o = {}
    for e in es:
        for t in sp.preorder_traversal(e):
            if t.is_Pow and t.base.is_Symbol and t.exp.is_Rational and t.exp.q > 1:
                o[t.base] = sp.ilcm(o.get(t.base, 1), t.exp.q)
    return o


def _residues(e, n, seed):
    rng, ok = random.Random(seed), 0
    for _ in range(60):
        try:
            if Point(rng)(e) != 0:
                return False
            ok += 1
            if ok == n:
                return True
        except NoVal:
            continue
    return None


def zero(e, n=4, seed=7):
    e = sp.sympify(e)
    return True if e == 0 else _residues(e, n, seed)


def _numbers(e, seed):
    if e.has(sp.Integral, sp.Derivative, sp.Subs, sp.nan, sp.zoo, sp.oo):
        return None
    s, rng, ok = sorted(e.free_symbols, key=str), random.Random(seed), 0
    terms = sp.Add.make_args(e)
    try:
        f = sp.lambdify(s, list(terms), modules='mpmath', cse=True)
    except Exception:
        return None
    with mp.workdps(40):
        for _ in range(12):
            try:
                v = [mp.mpmathify(t) for t in f(*[mp.mpc(rng.uniform(.2, 2), rng.uniform(.1, .6)) for _ in s])]
            except (ValueError, ZeroDivisionError, OverflowError, TypeError, NameError, AttributeError, ArithmeticError):
                continue
            size = max(abs(t) for t in v)
            if not mp.isfinite(size):
                continue
            if abs(mp.fsum(v)) > size * mp.mpf(10) ** -25:
                return False
            ok += 1
            if ok == 4:
                return True
    return None


def decide(e, n=4, seed=7):
    e = sp.sympify(e)
    if e == 0:
        return True, 'form'
    r = _residues(e, n, seed)
    if r is not None:
        return r, 'residues'
    r = _numbers(e, seed)
    return r, 'numbers' if r is not None else ''


def exactly(e):
    """is e zero for every value of its letters? Never a yes because numbers are small: products by their factors, sums by the size of what is left of
    their terms in 1,000 digits (a number like 1 - tanh(100)^2 has 87 zeros behind the point and is none)"""
    e = sp.sympify(e)
    if e == 0:
        return True
    if e.is_Mul:
        return any(exactly(t) for t in e.args)
    if e.is_Pow and not isinstance(e, sp.exp):
        return bool(e.exp.is_positive) and exactly(e.base)
    if not e.is_Add and not (e.args and not e.is_number and not isinstance(e, sp.exp)) and not e.is_number or isinstance(e, sp.exp):
        return False
    if e.has(sp.Integral, sp.Derivative, sp.Subs, sp.nan, sp.zoo, sp.oo):
        return False
    from .nums import lam
    s, rng, ok = sorted(e.free_symbols, key=str), random.Random(9), 0
    terms = list(sp.Add.make_args(e))
    try:
        f = lam(s, terms)
    except Exception:
        return False
    for i in range(12):
        with mp.workdps(1000 if ok == 0 else 120):
            try:
                v = [mp.mpmathify(t) for t in f(*[mp.mpf(rng.randint(20, 200)) / 97 * rng.choice((1, -1)) for _ in s])]
                size = max(abs(t) for t in v)
                if not mp.isfinite(size):
                    continue
                if len(v) == 1 and size != 0 or len(v) > 1 and abs(mp.fsum(v)) > size * mp.mpf(10) ** (-mp.mp.dps + 40):
                    return False
            except (ValueError, ZeroDivisionError, OverflowError, TypeError, NameError, AttributeError, ArithmeticError):
                continue
        ok += 1
        if ok == 4 or not s:
            return True
    return False


def free(e, v):
    return not e.has(v) or zero(sp.diff(e, v)) is True
