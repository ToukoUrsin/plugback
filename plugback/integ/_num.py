"""Numbers for the integrator: value and x-derivative of a tree together (forward differentiation, Griewank and Walther 2008,
ch. 3) in ball arithmetic (Arb through python-flint; Johansson 2017), and the one numeric test F' = f.
Principal branches as in DLMF. Integrals over arbitrary functions have a derivative but no value."""
import random
import sympy as sp
from sympy import S
from sympy.core.function import AppliedUndef
import flint
from flint import acb, arb, fmpq
from ..signs import sign

I_ = acb(0, 1)


class NoValue(Exception):
    """no number here: pole, branch point, unknown function, lost precision"""


def _name(e):
    n = e.func.__name__
    return n[3:] if n.startswith('sf_') else n


def _q(a, b):
    return acb(arb(fmpq(int(a), int(b))))


BIG = arb(2) ** 20
TAME = {'log', 'asin', 'acos', 'atan', 'acot', 'asec', 'acsc', 'asinh', 'acosh', 'atanh', 'acoth', 'asech', 'acsch', 'lambertw', 'LambertW', 'Abs', 'abs', 'sign'}


def _exp(w):
    """no numbers beyond exp(2^20): Arb would take memory without end"""
    if not abs(w) < BIG:
        raise NoValue
    return w.exp()


def _ipow(b, n):
    if n < 0:
        if b.contains(0):
            raise NoValue
        return 1 / _ipow(b, -n)
    return b ** n


def _log(z):
    if z.contains(0):
        raise NoValue
    return z.log()


def _pow(b, k):
    """b^k = exp(k log b)"""
    if k.imag.is_zero() and k.real.is_exact() and k.real.is_integer():
        return _ipow(b, int(k.real.unique_fmpz()))
    if b.is_zero():
        if k.real > 0:
            return acb(0)
        raise NoValue
    if (2 * k).is_exact() and k.imag.is_zero() and (2 * k.real).is_integer():
        r = b.sqrt()
        return _ipow(r, int((2 * k.real).unique_fmpz()))
    return _exp(k * _log(b))


def _inv(a):
    if a.contains(0):
        raise NoValue
    return 1 / a


_sqrtpi = lambda: acb.pi().sqrt()

# name -> (value, derivative with respect to the last argument)
ONE = {
    'log': (_log, lambda z: _inv(z)),
    'sin': (acb.sin, acb.cos), 'cos': (acb.cos, lambda z: -z.sin()),
    'tan': (lambda z: z.sin() * _inv(z.cos()), lambda z: _inv(z.cos()) ** 2),
    'cot': (lambda z: z.cos() * _inv(z.sin()), lambda z: -_inv(z.sin()) ** 2),
    'sec': (lambda z: _inv(z.cos()), lambda z: z.sin() * _inv(z.cos()) ** 2),
    'csc': (lambda z: _inv(z.sin()), lambda z: -z.cos() * _inv(z.sin()) ** 2),
    'sinh': (acb.sinh, acb.cosh), 'cosh': (acb.cosh, acb.sinh),
    'tanh': (lambda z: z.sinh() * _inv(z.cosh()), lambda z: _inv(z.cosh()) ** 2),
    'coth': (lambda z: z.cosh() * _inv(z.sinh()), lambda z: -_inv(z.sinh()) ** 2),
    'sech': (lambda z: _inv(z.cosh()), lambda z: -z.sinh() * _inv(z.cosh()) ** 2),
    'csch': (lambda z: _inv(z.sinh()), lambda z: -z.cosh() * _inv(z.sinh()) ** 2),
    'asin': (acb.asin, lambda z: _inv((1 - z * z).sqrt())), 'acos': (acb.acos, lambda z: -_inv((1 - z * z).sqrt())),
    'atan': (acb.atan, lambda z: _inv(1 + z * z)), 'acot': (lambda z: _inv(z).atan(), lambda z: -_inv(1 + z * z)),
    'asec': (lambda z: _inv(z).acos(), lambda z: _inv(z * z * (1 - _inv(z * z)).sqrt())),
    'acsc': (lambda z: _inv(z).asin(), lambda z: -_inv(z * z * (1 - _inv(z * z)).sqrt())),
    'asinh': (acb.asinh, lambda z: _inv((1 + z * z).sqrt())), 'acosh': (acb.acosh, lambda z: _inv((z - 1).sqrt() * (z + 1).sqrt())),
    'atanh': (acb.atanh, lambda z: _inv(1 - z * z)), 'acoth': (lambda z: _inv(z).atanh(), lambda z: _inv(1 - z * z)),
    'asech': (lambda z: _inv(z).acosh(), lambda z: -_inv(z * z * (_inv(z) - 1).sqrt() * (_inv(z) + 1).sqrt())),
    'acsch': (lambda z: _inv(z).asinh(), lambda z: -_inv(z * z * (1 + _inv(z * z)).sqrt())),
    'erf': (acb.erf, lambda z: 2 / _sqrtpi() * (-z * z).exp()), 'erfc': (acb.erfc, lambda z: -2 / _sqrtpi() * (-z * z).exp()),
    'erfi': (acb.erfi, lambda z: 2 / _sqrtpi() * (z * z).exp()),
    'fresnels': (acb.fresnel_s, lambda z: (acb.pi() * z * z / 2).sin()), 'fresnelc': (acb.fresnel_c, lambda z: (acb.pi() * z * z / 2).cos()),
    'Ei': (acb.ei, lambda z: z.exp() * _inv(z)), 'li': (acb.li, lambda z: _inv(_log(z))),
    'Si': (acb.si, lambda z: z.sin() * _inv(z)), 'Ci': (acb.ci, lambda z: z.cos() * _inv(z)),
    'Shi': (acb.shi, lambda z: z.sinh() * _inv(z)), 'Chi': (acb.chi, lambda z: z.cosh() * _inv(z)),
    'gamma': (acb.gamma, lambda z: z.gamma() * z.digamma()), 'loggamma': (acb.lgamma, acb.digamma), 'digamma': (acb.digamma, lambda z: acb(1).polygamma(z)),
    'airyai': (lambda z: z.airy_ai(), lambda z: z.airy_ai(derivative=1)), 'airybi': (lambda z: z.airy_bi(), lambda z: z.airy_bi(derivative=1)),
    'airyaiprime': (lambda z: z.airy_ai(derivative=1), lambda z: z * z.airy_ai()), 'airybiprime': (lambda z: z.airy_bi(derivative=1), lambda z: z * z.airy_bi()),
    'lambertw': (acb.lambertw, lambda z: (lambda w: w * _inv(z * (1 + w)))(z.lambertw())),
    'ellipk': (acb.elliptic_k, lambda m: (m.elliptic_e() - (1 - m) * m.elliptic_k()) * _inv(2 * m * (1 - m))),
    'zeta': (acb.zeta, lambda z: (_ for _ in ()).throw(NoValue())),
    'ellipe': (acb.elliptic_e, lambda m: (m.elliptic_e() - m.elliptic_k()) * _inv(2 * m)),
}
ONE['LambertW'] = ONE['lambertw']
ONE['elliptic_k'] = ONE['ellipk']
ONE['elliptic_e'] = ONE['ellipe']


def _root1(z):
    return (1 - z).sqrt()


# value and derivative with respect to the last argument, parameters free of x
def _bes(f, sgn):
    return (lambda n, z: getattr(z, f)(n), lambda n, z: (getattr(z, f)(n - 1) + sgn * getattr(z, f)(n + 1)) / 2)


TWO = {
    'uppergamma': (lambda a, z: z.gamma_upper(a), lambda a, z: -_pow(z, a - 1) * (-z).exp()),
    'lowergamma': (lambda a, z: z.gamma_lower(a), lambda a, z: _pow(z, a - 1) * (-z).exp()),
    'polylog': (lambda s, z: z.polylog(s), lambda s, z: z.polylog(s - 1) * _inv(z)),
    'expint': (lambda n, z: z.expint(n), lambda n, z: -z.expint(n - 1)),
    'zeta': (lambda s, a: s.zeta(a), lambda s, a: -s * (s + 1).zeta(a)),                       # 25.11.17
    'polygamma': (lambda n, z: z.digamma() if n.is_zero() else z.polygamma(n), lambda n, z: z.polygamma(n + 1)),
    'beta': (lambda a, b: a.gamma() * b.gamma() * (a + b).rgamma(), lambda a, b: a.gamma() * b.gamma() * (a + b).rgamma() * (b.digamma() - (a + b).digamma())),
    'besselj': _bes('bessel_j', -1), 'bessely': _bes('bessel_y', -1), 'besseli': _bes('bessel_i', 1),
    'besselk': (lambda n, z: z.bessel_k(n), lambda n, z: -(z.bessel_k(n - 1) + z.bessel_k(n + 1)) / 2),
    'hyp0f1': (lambda b, z: z.hypgeom_0f1(b), lambda b, z: z.hypgeom_0f1(b + 1) / b),
    'hyp1f1': (lambda a, b, z: z.hypgeom_1f1(a, b), lambda a, b, z: a / b * z.hypgeom_1f1(a + 1, b + 1)),
    'hyperu': (lambda a, b, z: z.hypgeom_u(a, b), lambda a, b, z: -a * z.hypgeom_u(a + 1, b + 1)),
    'hyp2f1': (lambda a, b, c, z: z.hypgeom_2f1(a, b, c), lambda a, b, c, z: a * b / c * z.hypgeom_2f1(a + 1, b + 1, c + 1)),
}


def _ellf(p, m):
    return acb.elliptic_f(p, m)


def _hyp(ap, bq, z):
    if len(ap) == 2 and len(bq) == 1:
        return z.hypgeom_2f1(ap[0], ap[1], bq[0])
    if len(ap) == 1 and len(bq) == 1:
        return z.hypgeom_1f1(ap[0], bq[0])
    if len(ap) == 0 and len(bq) == 1:
        return z.hypgeom_0f1(bq[0])
    if len(ap) <= len(bq) or abs(z) < 1:
        return z.hypgeom(ap, bq)
    raise NoValue


class Ev:
    """values and derivatives of trees at one point; env: symbol -> acb, x: the variable"""

    def __init__(self, env, x):
        self.env, self.x, self.memo = env, x, {}

    def __call__(self, e):
        r = self.memo.get(e)
        if r is None:
            r = self.memo[e] = self.node(e)
        return r

    def val(self, e):
        v = self(e)[0]
        if v is None:
            raise NoValue
        return v

    def node(self, e):
        zero = acb(0)
        if e.is_Rational:
            return _q(e.p, e.q), zero
        if e.is_Symbol:
            if e == self.x:
                return self.env[e], acb(1)
            if e not in self.env:
                raise NoValue
            return self.env[e], zero
        if e.is_Add:
            v, d = zero, zero
            for a in e.args:
                w, g = self(a)
                v = None if v is None or w is None else v + w
                d += g
            return v, d
        if e.is_Mul:
            v, d = acb(1), zero
            for a in e.args:
                w, g = self(a)
                if w is None or v is None:                          # an undone integral times constants
                    rest = [self(b) for b in e.args if b is not a]
                    if v is None or any(r[0] is None for r in rest) or not all(r[1].is_zero() for r in rest):
                        raise NoValue
                    for r in rest:
                        g = g * r[0]
                    return None, g
                v, d = v * w, (v * g if d.is_zero() else d * w if g.is_zero() else d * w + v * g)
            return v, d
        if e.is_Pow or isinstance(e, sp.exp):
            if e.base is S.Exp1:
                w, g = self(e.exp)
                if w is None:
                    raise NoValue
                v = _exp(w)
                return v, v * g
            b, db = self(e.base)
            if b is None:
                raise NoValue
            if e.exp.is_Integer:
                n = int(e.exp)
                v = _ipow(b, n)
                return v, (zero if db.is_zero() else n * _ipow(b, n - 1) * db)
            k, dk = self(e.exp)
            if e.exp.is_Rational and e.exp.q == 2:
                if b.contains(0) and not b.is_zero():
                    raise NoValue
                v = _ipow(b.sqrt(), int(e.exp.p))
            else:
                v = _pow(b, k)
            d = zero
            if not db.is_zero():
                d += v * k * db * _inv(b)
            if not dk.is_zero():
                d += v * dk * _log(b)
            return v, d
        if e is S.ImaginaryUnit:
            return acb(0, 1), zero
        if e is S.Pi:
            return acb.pi(), zero
        if e is S.Exp1:
            return acb(1).exp(), zero
        if e.is_NumberSymbol:
            return acb(arb(str(sp.N(e, 60)))), zero
        if isinstance(e, sp.Integral):
            if len(e.limits) == 1 and len(e.limits[0]) == 1:
                return None, self.val(e.function) if e.limits[0][0] == self.x else (_ for _ in ()).throw(NoValue())
            if len(e.limits) == 1 and len(e.limits[0]) == 3 and e.limits[0][2] == self.x and not e.function.has(self.x) and not e.limits[0][1].has(self.x):
                return None, self.val(e.function.xreplace({e.limits[0][0]: self.x}))
            raise NoValue
        if isinstance(e, sp.Derivative):
            return self.arb(e.expr, sum(int(k) for v, k in e.variable_count)) if len(e.variable_count) == 1 and e.variable_count[0][0] == self.x else (_ for _ in ()).throw(NoValue())
        n = _name(e)
        a = e.args
        if n in ONE and len(a) == 1:
            w, g = self(a[0])
            if w is None:
                raise NoValue
            f, df = ONE[n]
            if n not in TAME and not abs(w) < BIG:
                raise NoValue
            return f(w), (zero if g.is_zero() else df(w) * g)
        if n in TWO:
            ps = [self.val(b) for b in a[:-1]]
            w, g = self(a[-1])
            if w is None or any(not self(b)[1].is_zero() for b in a[:-1]):
                raise NoValue
            f, df = TWO[n]
            if not abs(w) < BIG:
                raise NoValue
            return f(*ps, w), (zero if g.is_zero() else df(*ps, w) * g)
        if n in ('Abs', 'abs', 'sign'):
            w, g = self(a[0])
            if w is None or w.contains(0):
                raise NoValue
            if w.imag.is_zero():
                s = acb(1) if w.real > 0 else acb(-1)
                return (s, zero) if n == 'sign' else (s * w, s * g)
            r = acb(abs(w))                                         # along the real line: |w|' = Re(conj(w) w')/|w|
            dr = acb((w.conjugate() * g).real) / r
            return (w / r, g / r - w * dr / (r * r)) if n == 'sign' else (r, dr)
        if n in ('floor', 'ceiling'):
            w, _ = self(a[0])
            if w is None or not w.imag.contains(0):
                raise NoValue
            r = w.real.floor() if n == 'floor' else w.real.ceil()
            if not r.is_exact():
                raise NoValue
            return acb(r), zero
        if n == 'hyper':
            ap, bq = [self.val(b) for b in a[0]], [self.val(b) for b in a[1]]
            w, g = self(a[2])
            c = acb(1)
            for b in ap:
                c *= b
            for b in bq:
                c = c / b
            return _hyp(ap, bq, w), (zero if g.is_zero() else c * _hyp([b + 1 for b in ap], [b + 1 for b in bq], w) * g)
        if n in ('elliptic_f', 'ellipf', 'ellipeinc') or n == 'elliptic_e' and len(a) == 2:
            p, dp = self(a[0])
            m, dm = self(a[1])
            if not dm.is_zero():
                raise NoValue
            q = (1 - m * p.sin() ** 2).sqrt()
            if n in ('elliptic_f', 'ellipf'):
                return acb.elliptic_f(p, m), dp * _inv(q)
            return acb.elliptic_e_inc(p, m), dp * q
        if n in ('elliptic_pi', 'ellippiinc') and len(a) == 3:
            nn, dn = self(a[0])
            p, dp = self(a[1])
            m, dm = self(a[2])
            if not dm.is_zero() or not dn.is_zero():
                raise NoValue
            s2 = p.sin() ** 2
            return acb.elliptic_pi_inc(nn, p, m), dp * _inv((1 - nn * s2) * (1 - m * s2).sqrt())
        if n == 'appellf1':
            return self.appell(a)
        if n == 'rootsum':
            return self.rootsum(e)
        if n == 'Piecewise':
            for b, c in a:
                if c == True or self.cond(c):
                    return self(b)
            raise NoValue
        if isinstance(e, AppliedUndef):
            return self.arb(e, 0)
        raise NoValue

    def cond(self, c):
        if isinstance(c, (sp.And, sp.Or)):
            v = [self.cond(a) for a in c.args]
            return all(v) if isinstance(c, sp.And) else any(v)
        if isinstance(c, sp.Not):
            return not self.cond(c.args[0])
        if c in (sp.true, sp.false):
            return c is sp.true
        if not c.is_Relational:
            raise NoValue
        w = self.val(c.lhs - c.rhs).real
        if w.is_zero():
            return isinstance(c, (sp.Eq, sp.Ge, sp.Le))
        if w.contains(0):
            raise NoValue
        return (w > 0) if isinstance(c, (sp.StrictGreaterThan, sp.GreaterThan)) else (w < 0) if isinstance(c, (sp.StrictLessThan, sp.LessThan)) else isinstance(c, sp.Ne)

    def appell(self, a):
        """F1(a; b1, b2; c; u, v): the double series summed over the first variable (DLMF 16.13.1) near 0, else Euler's integral (16.15.1) by mpmath"""
        import mpmath as mp
        p = [self.val(t) for t in a[:4]]
        (u, du), (v, dv) = self(a[4]), self(a[5])
        prec = flint.ctx.prec

        def euler(al, b1, b2, deep=0):
            """al int_0^1 s^(al-1) (1-su)^(-b1) (1-sv)^(-b2) ds with s = r^(1/al); smaller al by parts"""
            from ._quad import finite, NoNumber
            for z in (u, v):
                if z.imag.contains(0) and z.real > 1:
                    raise NoValue
            if not al.real > 0.05:
                if deep > 8:
                    raise NoValue
                f1, f2 = euler(al + 1, b1 + 1, b2, deep + 1), euler(al + 1, b1, b2 + 1, deep + 1)
                return _pow(1 - u, -b1) * _pow(1 - v, -b2) - (b1 * u * f1 + b2 * v * f2) / (al + 1)
            k = 1 / al

            def g(r):
                s = _pow(r, k)
                return _pow(1 - s * u, -b1) * _pow(1 - s * v, -b2)
            try:
                with mp.workdps(40):
                    w, e = finite(g, arb(0), arb(1), 22, lambda: 1)
            except NoNumber:
                raise NoValue
            if e > 1e-14 * (abs(w) + 1e-10):
                raise NoValue
            return acb(arb(mp.nstr(mp.re(w), 30)), arb(mp.nstr(mp.im(w), 30))) + acb(arb(0, 1), arb(0, 1)) * (float(e) * 4 + 1e-25)

        def num(al, b1, b2, c):
            if (c - al - 1).contains(0) and not (abs(u) < 0.5 and abs(v) < 0.5):
                return euler(al, b1, b2)
            if abs(u) < 0.7 and abs(v) < 0.9:
                s, t, n = acb(0), acb(1), 0
                while n < 40 or abs(t) > arb(2) ** -(prec - 20) and n < 600:
                    s += t * v.hypgeom_2f1(al + n, b2, c + n)
                    t = t * (al + n) * (b1 + n) / (c + n) / (n + 1) * u
                    n += 1
                return acb(s.real.mid(), s.imag.mid()) + acb(arb(0, 1), arb(0, 1)) * abs(t) * 4 if n < 600 else (_ for _ in ()).throw(NoValue())
            with mp.workdps(32):
                try:
                    w = mp.appellf1(*[_mp(q) for q in (al, b1, b2, c, u, v)])
                except (mp.NoConvergence, ValueError, ZeroDivisionError, TypeError):
                    raise NoValue
                if not mp.isfinite(w):
                    raise NoValue
                return acb(arb(mp.nstr(mp.re(w), 25)), arb(mp.nstr(mp.im(w), 25))) + acb(arb(0, 1), arb(0, 1)) * float(abs(w)) * 1e-20
        w = num(*p)
        d = acb(0)
        al, b1, b2, c = p
        if (c - al - 1).contains(0) and not u.contains(0) and not v.contains(0):        # d/dt of t^a F1(a; ..; a+1; t u, t v) is elementary
            q = v / u
            if not du.is_zero() and (dv - q * du).contains(0):
                return w, du / u * al * (_pow(1 - u, -b1) * _pow(1 - v, -b2) - w)
        if not du.is_zero():
            d += al * b1 / c * num(al + 1, b1 + 1, b2, c + 1) * du
        if not dv.is_zero():
            d += al * b2 / c * num(al + 1, b1, b2 + 1, c + 1) * dv
        return w, d

    def rootsum(self, e):
        p, t, g = e.args
        P = sp.Poly(p, t)
        cs = [self.val(c) for c in P.all_coeffs()]
        v, d = acb(0), acb(0)
        for r in roots(cs):
            ev = Ev({**self.env, t: r}, self.x)
            w, h = ev(g)
            v = None if v is None or w is None else v + w
            d += h
        return v, d

    def arb(self, e, k):
        """stand-in for the k-th derivative of an arbitrary function: a fixed smooth function, other for every name"""
        if any(a.has(self.x) and a != self.x for a in e.args) and k:
            raise NoValue
        h = sum(ord(c) * (i + 3) for i, c in enumerate(e.func.__name__)) % 89
        v, d = acb(_q(17 + h, 23)) if k == 0 else acb(0), acb(0)
        for i, a in enumerate(e.args):
            w, g = self(a)
            if w is None:
                raise NoValue
            c, s = _q(3 + (h + 5 * i) % 7, 5 + (h + i) % 11), _q((h + 3 * i) % 13, 9)
            # sin(c w + s)/2 + (w/7)^2
            f = [(c * w + s).sin(), (c * w + s).cos()]
            z = [f[0], f[1], -f[0], -f[1]]
            sq = [w * w / 49, 2 * w / 49, acb(2) / 49]
            v += c ** k * z[k % 4] / 2 + (sq[k] if k < 3 else 0)
            d += (c ** (k + 1) * z[(k + 1) % 4] / 2 + (sq[k + 1] if k < 2 else 0)) * g
        return v, d


def _mp(z):
    import mpmath as mp
    return mp.mpc(mp.mpf(z.real.mid().str(40, radius=False)), mp.mpf(z.imag.mid().str(40, radius=False)))


def roots(cs):
    """all roots of a polynomial with ball coefficients (high to low), by mpmath and a Newton step in balls"""
    import mpmath as mp
    p = flint.ctx.prec
    with mp.workprec(p + 20):
        z = mp.polyroots([mp.mpc(mp.mpf(str(c.real.mid().str(p // 3, radius=False))), mp.mpf(str(c.imag.mid().str(p // 3, radius=False)))) for c in cs], maxsteps=100, extraprec=p)
    big = max([abs(r) for r in z] + [1])

    def num(v):                                                 # what is zero stays exactly zero: roots on the axes hit branch cuts
        return arb(0) if abs(v) < big * mp.mpf(10) ** (-(p // 4)) else arb(mp.nstr(v, p // 3))
    return [acb(num(mp.re(r)), num(mp.im(r))) for r in z]


def draw(rnd, positive=False, big=True, sign=None):
    a = rnd.randrange(40, 1000) if rnd.random() < .45 else rnd.randrange(700, 4000)
    if big and rnd.random() < .15:
        a = rnd.randrange(4000, 20000)
    q = fmpq(a, 997)
    if sign is None:
        sign = 1 if rnd.random() < .55 else -1
    return q if positive or sign > 0 else -q


def small(rnd):
    """a point near 0, for integrands that are out of reach elsewhere"""
    q = fmpq(rnd.randrange(100, 1000), 1009) * fmpq(1, 10 ** rnd.randrange(1, 6))
    return q


def positive(s, assume):
    return bool(s.is_positive) or (assume or {}).get(s.name) == 'positive' or (assume or {}).get(s) == 'positive'


class Points:
    """fixed random points for one integrand: x and all other names with both signs unless they are known to be positive"""

    def __init__(self, e, x, assume=None, seed=7, n=60):
        self.x = x
        rnd = random.Random(seed)
        self.syms = sorted(e.free_symbols | {x}, key=lambda s: s.name)
        self.q = [{s: small(rnd) if s == x and i >= n else draw(rnd, positive(s, assume), s == x, (1, -1, 1, -1, -1, 1)[i % 6] if s == x else sign(i, j)) for j, s in enumerate(sorted(self.syms, key=lambda s: s == x))} for i in range(n + 24)]
        self.cache, self.envs = {}, {}

    def __len__(self):
        return len(self.q)

    def env(self, i):
        """point i as balls of the present precision"""
        k = (i, flint.ctx.prec)
        if k not in self.envs:
            self.envs[k] = {s: acb(arb(q)) for s, q in self.q[i].items()}
        return self.envs[k]

    def f(self, i, e, prec):
        k = (i, prec)
        if k not in self.cache:
            try:
                self.cache[k] = Ev(self.env(i), self.x).val(e)
            except (NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
                self.cache[k] = None
        return self.cache[k]


def good(z, bits=40):
    return z is not None and z.is_finite() and (z.contains(0) and z.rad() < arb('1e-25') or z.rel_accuracy_bits() > bits)


def compare(F, f, x, pts, need=8, clock=None):
    """(right, wrong, list of (F'/f, is f real?) at the wrong points, points with f but without F'); stops after need right ones without a miss"""
    ok, bad, ratios, no = 0, 0, [], 0
    old = flint.ctx.prec
    tiny = arb('1e-9')
    try:
        for i in range(len(pts)):
            if clock is not None and clock.left() < 0.02:
                break
            for prec in (110, 300):
                flint.ctx.prec = prec
                a = pts.f(i, f, prec)
                if a is None:
                    break
                try:
                    d = Ev(pts.env(i), x)(F)[1]
                except (NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
                    d = None
                if d is None:
                    no += good(a)
                    break
                if good(a) and good(d):
                    diff = abs(d - a)
                    if diff < tiny * (abs(a) + abs(d)) or a.contains(0) and d.contains(0):
                        ok += 1
                    elif (d - a).contains(0) and (a.contains(0) or d.contains(0)):       # too small to be seen: no verdict from this point
                        if prec == 110:
                            continue
                    else:
                        bad += 1
                        if not a.contains(0):
                            ratios.append((d / a, a.imag.contains(0)))
                    break
            if bad >= 6 and not ok or bad + ok >= 24 or ok >= need and not bad or no >= 12 and not ok or i >= len(pts) - 25 and ok >= 4 and not bad:
                break
    finally:
        flint.ctx.prec = old
    return ok, bad, ratios, no


class Real:
    """the sample points where an integrand is real: there signs of constants and of arguments of logarithms are looked up"""

    def __init__(self, f, x, assume=None, want=10):
        self.pts, self.f, self.at = Points(f, x, assume, seed=23, n=70), f, None
        self.want, self.x = want, x

    def points(self):
        if self.at is None:
            self.at = []
            for i in range(70):
                v = self.pts.f(i, self.f, 80)
                if v is not None and v.is_finite() and v.imag.contains(0) and v.imag.rad() < arb('1e-9') and not v.contains(0):
                    self.at.append(i)
                    if len(self.at) >= self.want:
                        break
        return self.at

    def signs(self, e):
        """how often e is positive, negative, something else"""
        p = q = o = 0
        old = flint.ctx.prec
        flint.ctx.prec = 80
        try:
            for i in self.points():
                pt = self.pts.env(i)
                try:
                    v = Ev(pt, self.x).val(e)
                except (NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError):
                    o += 1
                    continue
                if v.imag.contains(0) and v.imag.rad() < arb('1e-9') and not v.real.contains(0):
                    if v.real > 0:
                        p += 1
                    else:
                        q += 1
                else:
                    o += 1
        finally:
            flint.ctx.prec = old
        return p, q, o


def sign_of(e, x, assume=None, n=12):
    """1 or -1 when the real tree e has that sign at every sample point, None otherwise"""
    pts = Points(e, x, assume, seed=11, n=n)
    got = set()
    for i in range(n):
        v = pts.f(i, e, flint.ctx.prec)
        if v is None or not v.is_finite():
            continue
        if not v.imag.contains(0) or v.real.contains(0):
            return None
        got.add(1 if v.real > 0 else -1)
        if len(got) > 1:
            return None
    return got.pop() if got else None


def constant_value(e, x, assume=None, n=14):
    """1, -1 or 0 when e has that value at every sample point, None otherwise"""
    pts = Points(e, x, assume, seed=13, n=n)
    got, k = None, 0
    for i in range(n):
        v = pts.f(i, e, flint.ctx.prec)
        if v is None or not v.is_finite():
            continue
        c = next((c for c in (1, -1, 0) if (v - c).contains(0) and v.rad() < arb('1e-9')), None)
        if c is None or got is not None and c != got:
            return None
        got, k = c, k + 1
    return got if k >= 3 else None
