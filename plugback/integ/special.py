"""Integrals whose natural answer is erf, Ei, Si, Ci, li, an incomplete gamma function, a polylogarithm or 2F1.
Table rules for one product at a time, each with its source; every answer passes the numeric test below.
antiderivative(f, x, clock, assume, want) -> [Anti(expr, by, where)]"""
import random
import time
from collections import namedtuple
import mpmath as mp
import sympy as sp
try:
    from ._order import srt
except ImportError:                             # asked alone, outside the package
    from _order import srt
from sympy import S, I
try:
    from ..signs import sign
except ImportError:                             # asked alone, outside the package
    from signs import sign

Anti = namedtuple('Anti', 'expr by where')
EVERY, LOCAL, UNTESTED = 'everywhere', 'locally constant factor', 'untested'


class Late(Exception):
    pass


class Watch:
    """a share of the caller's clock (left(), check()); polling only, no signals"""
    def __init__(self, clock=None, seconds=20):
        self.up = clock
        left = clock.left() if clock is not None else seconds
        self.end = time.monotonic() + min(seconds, left)

    def left(self):
        return self.end - time.monotonic()

    def check(self):
        if self.up is not None:
            self.up.check()
        if self.left() <= 0:
            raise Late()


# ---------------------------------------------------------------- numbers
class NoValue(Exception):
    pass


FN = {'exp': mp.exp, 'log': mp.log, 'sin': mp.sin, 'cos': mp.cos, 'tan': mp.tan, 'cot': mp.cot, 'sec': mp.sec, 'csc': mp.csc,
      'sinh': mp.sinh, 'cosh': mp.cosh, 'tanh': mp.tanh, 'coth': mp.coth, 'sech': mp.sech, 'csch': mp.csch,
      'asin': mp.asin, 'acos': mp.acos, 'atan': mp.atan, 'asinh': mp.asinh, 'acosh': mp.acosh, 'atanh': mp.atanh,
      'acot': lambda z: mp.atan(1 / z), 'acoth': lambda z: mp.atanh(1 / z), 'asec': lambda z: mp.acos(1 / z),
      'acsc': lambda z: mp.asin(1 / z), 'asech': lambda z: mp.acosh(1 / z), 'acsch': lambda z: mp.asinh(1 / z),
      'Abs': abs, 'sign': mp.sign, 're': mp.re, 'im': mp.im, 'erf': mp.erf, 'erfc': mp.erfc, 'erfi': mp.erfi,
      'Ei': mp.ei, 'li': mp.li, 'Si': mp.si, 'Ci': mp.ci, 'Shi': mp.shi, 'Chi': mp.chi, 'gamma': mp.gamma, 'loggamma': mp.loggamma,
      'uppergamma': lambda a, z: mp.gammainc(a, z), 'lowergamma': lambda a, z: mp.gammainc(a, 0, z), 'polylog': mp.polylog,
      'elliptic_f': mp.ellipf, 'elliptic_k': mp.ellipk, 'elliptic_e': mp.ellipe, 'elliptic_pi': mp.ellippi,
      'besselj': mp.besselj, 'bessely': mp.bessely, 'besseli': mp.besseli, 'besselk': mp.besselk, 'airyai': mp.airyai, 'airybi': mp.airybi,
      'LambertW': lambda z, k=0: mp.lambertw(z, int(mp.re(k))), 'expint': mp.expint}


def value(e, env, memo=None):
    """number of a tree, all powers and logarithms principal"""
    memo = {} if memo is None else memo

    def go(e):
        if e in memo:
            return memo[e]
        if e in env:
            r = env[e]
        elif e.is_Integer:
            r = mp.mpf(int(e))
        elif e.is_Rational:
            r = mp.mpf(e.p) / e.q
        elif e.is_Add:
            r = mp.fsum(go(a) for a in e.args)
        elif e.is_Mul:
            r = mp.mpf(1)
            for a in e.args:
                r = r * go(a)
        elif e is S.ImaginaryUnit:
            r = mp.mpc(0, 1)
        elif e is S.Exp1:
            r = +mp.e
        elif e is S.Pi:
            r = +mp.pi
        elif e.is_NumberSymbol:
            r = mp.mpmathify(sp.N(e, mp.mp.dps))
        elif e.is_Pow:
            b, k = e.args
            v = go(b)
            if k.is_Integer:
                r = v ** int(k)
            else:
                if v == 0:
                    raise NoValue('0^b')
                r = mp.exp(go(k) * mp.log(v))
        elif isinstance(e, sp.hyper):
            r = mp.hyper([go(a) for a in e.args[0]], [go(a) for a in e.args[1]], go(e.args[2]))
        elif isinstance(e, sp.Piecewise):
            for v, c in e.args:
                if c is S.true or bool(c.xreplace({k: sp.Float(mp.nstr(mp.re(w), 30), 30) for k, w in env.items()})):
                    r = go(v)
                    break
            else:
                raise NoValue('piecewise')
        elif isinstance(e, sp.RootSum):
            po = e.poly
            cs = [go(sp.sympify(c)) for c in po.all_coeffs()]
            v = e.fun.variables[0]
            r = mp.fsum(value(e.fun.expr, {**env, v: z}) for z in mp.polyroots(cs, maxsteps=200, extraprec=200))
        elif e.is_Function and e.func.__name__ in FN:
            r = FN[e.func.__name__](*[go(a) for a in e.args])
        else:
            raise NoValue(str(e.func))
        memo[e] = r
        return r
    return go(e)


def draw(syms, x, assume, rnd, i=0):
    """draw number i: signs of the parameters are balanced, not left to chance"""
    env = {}
    for j, s in enumerate(syms):
        pos = s.is_positive or assume.get(s.name) == 'positive'
        v = mp.mpf(rnd.randint(130, 2900)) / 997 + mp.mpf(rnd.randint(1, 900)) / 1000003
        if s == x and rnd.random() < .45:
            v = v * (mp.mpf(rnd.randint(1500, 12000)) / 1000)
        env[s] = v if pos or (rnd.random() < .55 if s == x else sign(i, j) > 0) else -v
    return env


def tidy_final(F):
    """smallest of a few forms equal as rational functions of the same kernels (no change of branch)"""
    n = sp.count_ops(F)
    if n > 400:
        return F
    best, bn = F, n
    for g in (sp.together, sp.factor_terms, lambda e: sp.cancel(sp.together(e))):
        try:
            e = g(F)
        except (sp.PolynomialError, NotImplementedError, RecursionError, TypeError, ValueError):
            continue
        k = sp.count_ops(e)
        if k < bn:
            best, bn = e, k
    return best


def judge(F, f, x, assume, w, limit=700):
    """(F, where) after the numeric test, the form repaired by a locally constant factor when that helps; None when rejected.
    Untested forms are rejected too: a wrong answer costs more than a missing one."""
    if sp.count_ops(F) > limit:
        return None
    F = tidy_final(F)
    t = test(F, f, x, assume, w)
    if t == LOCAL:
        G = same_sign(F, f, x)
        if G != F and sp.count_ops(G) <= 4 * sp.count_ops(F) + 60 and test(G, f, x, assume, w) == EVERY:
            F, t = G, EVERY
    judge.cplx = True
    if t == EVERY and not test(F, f, x, assume, w, need=6, tries=40, seed=5, cplx=True):
        judge.cplx = False
        G = same_sign(F, f, x)                 # also right where the integrand is not real
        if G != F and sp.count_ops(G) <= 2 * sp.count_ops(F) + 20 and test(G, f, x, assume, w) == EVERY and test(G, f, x, assume, w, need=6, tries=40, seed=5, cplx=True):
            F = G
            judge.cplx = True
    if t in (None, UNTESTED, LOCAL):      # a locally constant factor left over would be a wrong branch
        return None
    return F, t


def real_pool(f, env, x, rnd, n=64):
    """x values where the integrand is finite and real for these parameters (SPEC section 4), from a wide grid of magnitudes"""
    old = mp.mp.dps
    mp.mp.dps = 15
    pool = []
    try:
        for i in range(n):
            mag = mp.mpf(10) ** (mp.mpf(rnd.randint(-2500, 1750)) / 1000)
            z = mag * (1 if rnd.random() < .5 else -1)
            try:
                u = value(f, {**env, x: z})
            except Exception:
                continue
            if mp.isfinite(u) and 1e-12 < abs(u) < 1e12 and abs(mp.im(u)) <= 1e-12 * abs(u):
                pool.append(z)
    finally:
        mp.mp.dps = old
    return pool


def test(F, f, x, assume=None, clock=None, need=12, tries=80, dps=30, seed=11, cplx=False):
    """F' = f at random real points, both signs of x and of the parameters not known to be positive (SPEC section 4: on a cut one side is enough).
    Only x where the integrand is real count when there are such x for the parameter draw (SPEC section 4); else complex values count.
    -> EVERY, LOCAL (F'/f is another constant of modulus 1 somewhere), UNTESTED (too few points), or None (wrong); cplx=True: True/False
    at points where the integrand is not real"""
    assume = assume or {}
    rnd = random.Random(seed)
    syms = sorted((F.free_symbols | f.free_symbols) | {x}, key=lambda s: s.name)
    pars = [s for s in syms if s != x]
    need = max(need, 16) if len(pars) > 1 and not cplx else need        # two points for each draw: eight draws of the signs
    if F.has(sp.RootSum):
        num_diff = True
        dF = None
    else:
        num_diff = False
        dF = sp.diff(F, x)
        if dF.has(sp.Derivative, sp.Subs, sp.nan, sp.zoo):
            return UNTESTED
    special_ = F.has(sp.hyper, sp.polylog, sp.uppergamma, sp.Ei, sp.Ci, sp.li, sp.elliptic_f, sp.elliptic_e, sp.elliptic_pi)
    good = loc = bad = slow = 0
    old = mp.mp.dps
    mp.mp.dps = dps
    eps = mp.mpf(10) ** (-dps // 2)
    same = lambda a, b: abs(a - b) <= eps * (abs(a) + abs(b)) + mp.mpf(10) ** (-dps + 8)

    def deriv(env):
        if num_diff:
            return mp.diff(lambda z: value(F, {**env, x: z}), env[x])
        return value(dF, env)
    try:
        draws = 0
        while draws < tries // 3 and good + loc < need:
            draws += 1
            if clock is not None:
                clock.check()
            env0 = draw(pars, x, assume, rnd, draws - 1)
            pool = real_pool(f, env0, x, rnd)
            small = lambda: (mp.mpf(rnd.randint(130, 2900)) / 997) * (1 if assume.get(x.name) == 'positive' or rnd.random() < .55 else -1)
            if cplx:
                xs = [small() for _ in range(4)]
            elif pool:
                xs = [z * (1 + mp.mpf(rnd.randint(-1000, 1000)) / 10 ** 6) for z in rnd.sample(pool, min(2 if pars else 3, len(pool)))]
            else:
                xs = [small() for _ in range(2 if pars else 3)]
            for z in xs:
                env = {**env0, x: z}
                try:
                    u = value(f, env)
                    if not mp.isfinite(u) or abs(u) > 1e12:
                        continue
                    isreal = abs(mp.im(u)) <= abs(u) * mp.mpf(10) ** (-dps + 5)
                    if cplx and isreal:
                        continue
                    if not cplx and pool and not isreal:
                        continue
                    v = deriv(env)
                    if not mp.isfinite(v) or not mp.isfinite(value(F, env)):
                        bad += 1
                        continue
                    if special_ and slow < 6 and not num_diff:    # the values themselves must follow: a difference quotient beside the formula
                        slow += 1
                        h = mp.mpf(10) ** (-dps // 3)
                        w = [value(F, {**env, x: env[x] + k * h}) for k in (-1, 1)]
                        if abs((w[1] - w[0]) / (2 * h) - v) > mp.mpf(10) ** (-dps // 3 + 2) * (abs(v) + 1):
                            w2 = [value(F, {**env, x: env[x] + k * h + mp.mpc(0, 1) * h / 1000}) for k in (-1, 1)]
                            if abs((w2[1] - w2[0]) / (2 * h) - v) > mp.mpf(10) ** (-dps // 3 + 2) * (abs(v) + 1):
                                bad += 1
                                break
                except (NoValue, NotImplementedError):
                    return UNTESTED if not cplx else False
                except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError, TypeError):
                    continue
                if not same(u, v):                  # cancellation near a singular point: once more with more digits
                    with mp.workdps(dps * 3):
                        envh = {k: (mp.mpf(vv) if not isinstance(vv, mp.mpc) else mp.mpc(vv)) for k, vv in env.items()}
                        try:
                            uh, vh = value(f, envh), deriv(envh)
                            if abs(uh - vh) <= eps * (abs(uh) + abs(vh)) + mp.mpf(10) ** (-dps + 8):
                                u = v = uh
                        except Exception:
                            pass
                if same(u, v):
                    good += 1
                else:
                    hit = False
                    for d in (1, -1):
                        e2 = {**env, x: env[x] + mp.mpc(0, d) * mp.mpf(10) ** (-dps + 6)}
                        try:
                            hit = hit or same(value(f, e2), deriv(e2))
                        except Exception:
                            pass
                    if hit:
                        good += 1
                    elif u != 0 and abs(abs(v / u) - 1) < eps:
                        loc += 1
                    else:
                        bad += 1
                if bad:
                    return False if cplx else None
    finally:
        mp.mp.dps = old
    if cplx:
        return bad == 0 and loc == 0
    if good + loc < 4:
        return UNTESTED
    return LOCAL if loc else EVERY


# ---------------------------------------------------------------- pieces
def _algebraic():
    try:
        from . import algebraic
    except ImportError:
        import algebraic
    return algebraic


def nz(e):
    """constant in one normal form, so that a hidden zero is seen"""
    if e.is_Number or e.is_Symbol:
        return e
    try:
        return sp.cancel(sp.together(e))
    except (sp.PolynomialError, NotImplementedError):
        return sp.simplify(e)


def split_const(e, x):
    return e.as_independent(x, as_Add=False)


def expo(e):
    """exponent of exp(..), else None"""
    if isinstance(e, sp.exp):
        return e.args[0]
    if e.is_Pow and e.base is S.Exp1:
        return e.exp
    return None


def lin(e, x):
    """(a, b) of a*x + b, a != 0"""
    a = sp.diff(e, x)
    if a.has(x):
        a = sp.simplify(a)
    a = nz(a) if not a.has(x) else a
    if a.has(x) or a == 0:
        return None
    return a, nz(sp.expand(e - a * x))


def power_part(e, x):
    """e = c * x^a with constants c, a; principal only for x > 0 -> (c, a) or None"""
    c, a = S.One, S.Zero
    for t in sp.Mul.make_args(e):
        if not t.has(x):
            c *= t
            continue
        b, k = t.as_base_exp()
        if k.has(x):
            return None
        if b == x:
            a += k
            continue
        if b.is_Add:
            ps = [power_part(s, x) for s in b.args]
            q = None
            if None not in ps and all(nz(p[1] - ps[0][1]) == 0 for p in ps):
                q = (sp.Add(*[p[0] for p in ps]), ps[0][1])
        else:
            q = power_part(b, x) if b.is_Mul or b.is_Pow else None
        if q is None:
            return None
        c *= q[0] ** k
        a += q[1] * k
    return c, sp.expand(a) if not nz(a).is_Number else nz(a)


def tidy(e):
    e = sp.sympify(e)
    if e.count_ops() > 150:
        return e
    r = sp.simplify(e)
    return r if r.count_ops() <= e.count_ops() + 4 else e


def poles(R, x):
    """partial fractions down to linear factors: polynomial part (list of (k, c)) and [(p, k, c)] for c/(x-p)^k; roots of quadratics by the formula.
    Bronstein, Symbolic Integration I, 2005, sec. 1.3"""
    n, d = sp.fraction(sp.cancel(sp.together(R)))
    if not n.is_polynomial(x) or not d.is_polynomial(x):
        return None
    q, r = sp.div(sp.Poly(n, x), sp.Poly(d, x))
    pol = [(k, c) for (k,), c in q.terms() if c != 0]
    if r.is_zero:
        return pol, []
    lc, fs = sp.factor_list(sp.Poly(d, x))
    rts = []
    for g, m in fs:
        if g.degree() == 1:
            rts.append((sp.cancel(-g.nth(0) / g.nth(1)), m))
        elif g.degree() == 2:
            a, b, c = g.all_coeffs()
            w = sp.sqrt(sp.factor(b * b - 4 * a * c))
            rts += [((-b + w) / (2 * a), m), ((-b - w) / (2 * a), m)]
        else:
            return None
    lead = sp.Poly(d, x).LC()
    o = []
    for i, (p, m) in enumerate(rts):
        u = sp.Dummy('u')
        rest = lead * sp.Mul(*[(u + p - q2) ** k for j, (q2, k) in enumerate(rts) if j != i])
        g = r.as_expr().subs(x, u + p) / rest
        for j in range(m):
            c = tidy(sp.diff(g, u, j).subs(u, 0) / sp.factorial(j))
            if c.has(sp.nan, sp.zoo):
                return None
            if c != 0:
                o.append((p, m - j, c))
    return pol, o


def same_sign(F, f, x):
    """F' = s f with s locally constant: F/s holds everywhere"""
    if F.has(sp.RootSum) or sp.count_ops(F) > 300:
        return F
    s = sp.diff(F, x) / f
    if sp.count_ops(s) > 80 or (len(s.free_symbols) > 2 and sp.count_ops(s) > 40):
        return F
    try:
        s = sp.cancel(sp.powsimp(sp.together(s)))
    except (sp.PolynomialError, NotImplementedError, RecursionError):
        return F
    if s.count_ops() > 40 and sp.count_ops(s) < 120:
        s2 = sp.simplify(s, ratio=1)
        s = s2 if sp.count_ops(s2) < sp.count_ops(s) else s
    return F if s == 1 or s == 0 or s.has(sp.nan, sp.zoo) or s.count_ops() > 60 else F / s


# ---------------------------------------------------------------- rules: term, x, watch -> F or None
def r_power(f, x, w):
    q = power_part(f, x)
    if q is None:
        return None
    a = q[1]
    if sp.simplify(a + 1) == 0:
        return f * x * sp.log(x)
    return f * x / (a + 1)


def pow_exp(a, b, n, x):
    """int x^a exp(b x^n), DLMF 8.2.2, 7.2, 6.2: Ei, erf or the incomplete gamma function"""
    s = sp.simplify((a + 1) / n)
    z = -b * x ** n
    if s.is_Integer and s > 0:             # integration by parts to the end, DLMF 8.4.8
        k = int(s)
        t = b * x ** n
        return x ** (a + 1) / n * sp.exp(t) * sum((-1) ** (k - 1 - j) * sp.ff(k - 1, k - 1 - j) * t ** (j - k) for j in range(k))
    if s.is_Integer:                       # DLMF 8.4.15, 8.8.2
        F = sp.Ei(b * x ** n) / n
        k = 0
        while k > s:                       # int x^(nk-1) e = known ; step k -> k-1
            k -= 1
            e = n * k
            F = (x ** e * sp.exp(b * x ** n) - b * n * F) / e
        return F
    if s.is_Rational and s.q == 2:
        h = n / 2
        neg = b.could_extract_minus_sign()
        r = sp.sqrt(-b) if neg else sp.sqrt(b)
        F = sp.sqrt(sp.pi) / (n * r) * (sp.erf if neg else sp.erfi)(r * x ** h)
        k = S.Half
        while k < s:                       # x^(n(k+1)-1) from x^(nk-1)
            F = (x ** (n * k) * sp.exp(b * x ** n) / (n * b)) - k / b * F
            k += 1
        while k > s:
            k -= 1
            F = (x ** (n * k) * sp.exp(b * x ** n) - b * n * F) / (n * k)
        return F
    return -x ** (a + 1) / n * z ** (-s) * sp.uppergamma(s, z)


def r_pow_exp(f, x, w):
    g, rest = S.Zero, S.One
    for t in sp.Mul.make_args(f):
        e = expo(t)
        if e is not None and e.has(x):
            g += e
        else:
            rest *= t
    if g == 0:
        return None
    c0, m = sp.expand(g).as_independent(x, as_Add=True)
    q, h = power_part(rest, x), power_part(m, x)
    if q is None or h is None or h[1] == 0:
        return None
    F = pow_exp(q[1], h[0], h[1], x)
    return sp.exp(c0) * rest / x ** q[1] * F


def r_exp_poles(f, x, w):
    """R(x) exp(a x + b): parts for the powers, Ei for the simple poles, Ci + i Si when a is imaginary (DLMF 6.2, 6.5)"""
    g, R = S.Zero, S.One
    for t in sp.Mul.make_args(f):
        e = expo(t)
        if e is not None and e.has(x):
            g += e
        else:
            R *= t
    if g == 0 or not R.is_rational_function(x):
        return None
    ab = lin(g, x)
    if ab is None:
        return None
    a, b = ab
    pp = poles(R, x)
    if pp is None:
        return None
    E = sp.exp(g)
    F = S.Zero
    for k, c in pp[0]:
        F += c * E * sum((-1) ** j * sp.ff(k, j) * x ** (k - j) / a ** (j + 1) for j in range(k + 1))
    ei = {}
    for p, k, c in pp[1]:
        w.check()
        u = x - p
        while k > 1:                       # e/u^k = -(e/u^(k-1))'/(k-1) + a/(k-1) e/u^(k-1)
            F -= c * E / ((k - 1) * u ** (k - 1))
            c = c * a / (k - 1)
            k -= 1
        ei[p] = ei.get(p, 0) + c
    im = sp.im(a) if not a.free_symbols else S.Zero
    ai = sp.expand(a / I)
    for p, c in ei.items():
        c = tidy(c)
        if c == 0:
            continue
        cst = sp.exp(sp.expand(a * p + b))
        if a.has(I) and not ai.has(I):
            F += c * cst * (sp.Ci(sp.expand(ai * (x - p))) + I * sp.Si(sp.expand(ai * (x - p))))
        else:
            F += c * cst * sp.Ei(sp.expand(a * (x - p)))
    return F


def r_gauss(f, x, w):
    """x^k exp(a x^2 + b x + c): DLMF 7.2 and integration by parts"""
    g, R = S.Zero, S.One
    for t in sp.Mul.make_args(f):
        e = expo(t)
        if e is not None and e.has(x):
            g += e
        else:
            R *= t
    g = sp.expand(g)
    if not g.is_polynomial(x) or sp.degree(g, x) != 2 or not R.is_polynomial(x):
        return None
    c, b, a = [sp.Poly(g, x).nth(k) for k in range(3)]
    if a.has(I):
        r, fn, sg = sp.sqrt(a), sp.erfi, 1
    elif a.could_extract_minus_sign():
        r, fn, sg = sp.sqrt(-a), sp.erf, -1
    else:
        r, fn, sg = sp.sqrt(a), sp.erfi, 1
    E = sp.exp(g)
    M = [sp.sqrt(sp.pi) / (2 * r) * sp.exp(sp.expand(c - b * b / (4 * a))) * fn(r * x + sg * b / (2 * r))]
    P = sp.Poly(sp.expand(R), x)
    for n in range(1, P.degree() + 1):
        M.append((x ** (n - 1) * E - (n - 1) * (M[n - 2] if n > 1 else 0) - b * M[n - 1]) / (2 * a))
    return sum(k * M[j] for (j,), k in P.terms())


def r_log_poles(f, x, w):
    """R(x) log(a x + b)^n: parts, and polylogarithms at the simple poles (DLMF 25.12; the form
    L^n log(1-u/c) + sum (-1)^(k+1) n!/(n-k)! L^(n-k) Li_(k+1)(u/c), u = a x + b, holds on every branch)"""
    ls = [t for t in srt(f.atoms(sp.log)) if t.has(x)]
    if len(ls) != 1:
        return None
    L = ls[0]
    z = sp.Dummy('z')
    g = f.subs(L, z)
    ab = lin(L.args[0], x)
    if ab is None or not g.is_polynomial(z) or not g.is_rational_function(x):
        return None
    a, b = ab
    p0 = -b / a
    F = S.Zero
    todo = {n: c for (n,), c in sp.Poly(g, z).terms()}
    while todo:
        w.check()
        n = max(todo)
        pp = poles(todo.pop(n), x)
        if pp is None:
            return None
        if n == 0:
            for k, c in pp[0]:
                F += c * x ** (k + 1) / (k + 1)
            for p, k, c in pp[1]:
                F += c * (sp.log(x - p) if k == 1 else (x - p) ** (1 - k) / (1 - k))
            continue
        V = S.Zero                          # rational part of the outer integral, zero at p0 when it can be
        for k, c in pp[0]:
            V += c * (x ** (k + 1) - p0 ** (k + 1)) / (k + 1)
        for p, k, c in pp[1]:
            if k > 1:
                V += c * (x - p) ** (1 - k) / (1 - k)
                if sp.simplify(p - p0) != 0:
                    V -= c * (p0 - p) ** (1 - k) / (1 - k)
            elif sp.simplify(p - p0) == 0:
                F += c * L ** (n + 1) / (n + 1)
            else:
                u = L.args[0]
                q = sp.simplify(a * p + b)
                F += c * (L ** n * sp.log(1 - u / q) + sum((-1) ** (k2 + 1) * sp.ff(n, k2) * L ** (n - k2) * sp.polylog(k2 + 1, u / q) for k2 in range(1, n + 1)))
        if V != 0:
            F += V * L ** n
            todo[n - 1] = todo.get(n - 1, S.Zero) - n * V * a / L.args[0]
    return F


def bases(f, x):
    """f = c * prod b_i^k_i with constant exponents, or None"""
    c, o = S.One, {}
    for t in sp.Mul.make_args(sp.powsimp(f)):
        if not t.has(x):
            c *= t
            continue
        b, k = t.as_base_exp()
        if k.has(x) or b is S.Exp1:
            return None
        o[b] = o.get(b, 0) + k
    return c, o


def r_binomial(f, x, w):
    """x^m (A + B x^n)^q: Chebyshev's elementary cases by a finite sum, else 2F1 (DLMF 8.17.7, 15.8.1)"""
    q = bases(f, x)
    if q is None:
        return None
    c, o = q
    big = [(b, k) for b, k in o.items() if b.is_Add]
    rest = c * sp.Mul(*[b ** k for b, k in o.items() if not b.is_Add])
    r = power_part(rest, x)
    if r is None or len(big) != 1:
        return None
    b, k = big[0]
    ts = [power_part(t, x) for t in sp.Add.make_args(sp.expand(b))]
    if None in ts:
        return None
    tot = {}
    for cc, e in ts:
        tot[e] = tot.get(e, 0) + cc
    if len(tot) != 2:
        return None
    (e1, A), (e2, B) = sorted(tot.items(), key=lambda t: (t[0] != 0, sp.default_sort_key(t[0])))
    m, n = sp.expand(r[1] + e1 * k), sp.expand(e2 - e1)
    X = x ** n
    s = sp.simplify((m + 1) / n)
    base = 1 + B * X / A
    # f = (f / (x^m base^k)) * x^m base^k, the first factor locally constant
    pre = f / (x ** m * base ** k)
    if s == 0:
        # int u^-1 (1+u)^k : 2F1 at the other end, DLMF 15.8.2; rational k is left to the root rules
        if k.is_Rational:
            return None
        F = base ** (k + 1) / (n * (k + 1)) * -sp.hyper([1, k + 1], [k + 2], base)
        return pre * F
    t = sp.simplify(s + k)
    if s.is_Integer and s > 0 and s < 12:
        # u^(s-1)(1+u)^k du: expand u = (1+u) - 1
        j = int(s)
        if not any(sp.simplify(k + i + 1) == 0 for i in range(j)):
            F = sum(sp.binomial(j - 1, i) * (-1) ** (j - 1 - i) * base ** (k + i + 1) / (k + i + 1) for i in range(j))
            return pre * F * (A / B) ** j / n * x ** (m + 1) / X ** j
    if t.is_Integer and t < 0 and t > -12:
        # v = u/(1+u): v^(s-1) (1-v)^(-t-1) dv
        j = int(-t)
        if not any(sp.simplify(s + i) == 0 for i in range(j)):
            v = (B * X / A) / base
            F = sum(sp.binomial(j - 1, i) * (-1) ** i * v ** i / (s + i) for i in range(j))
            return pre * F * x ** (m + 1) * base ** (-s) / n
    return pre * x ** (m + 1) / (m + 1) * sp.hyper([-k, s], [s + 1], -B * X / A)


def r_linear_power(f, x, w):
    """(a x + b)^s R(x), R rational, s not a number: powers of u = a x + b and 2F1(k, s+1; s+2; u/p) at the poles (DLMF 8.17.7)"""
    q = bases(f, x)
    if q is None:
        return None
    c, o = q
    sy = [(b, k) for b, k in o.items() if not k.is_Rational]
    if not sy:
        return None
    R = c * sp.Mul(*[b ** k for b, k in o.items() if k.is_Rational])
    if not R.is_rational_function(x):
        return None
    l0 = lin(sy[0][0], x)
    if l0 is None:
        return None
    s, B = S.Zero, sy[0][0]
    pre = S.One
    for b, k in sy:                         # proportional bases: (r b)^k = r^k b^k up to a locally constant factor
        l = lin(b, x)
        if l is None:
            return None
        r = nz(l[0] / l0[0])
        if nz(l[1] - r * l0[1]) != 0:
            return None
        s += k
        pre *= b ** k
    s = nz(s)
    pre = pre / B ** s
    u = sp.Dummy('u')
    pp = poles(R.subs(x, (u - l0[1]) / l0[0]) / l0[0], u)
    if pp is None:
        return None
    F = S.Zero
    for p, k, co in [(S.Zero, -k, c1) for k, c1 in pp[0]] + pp[1]:
        w.check()
        if nz(p) == 0:
            e = nz(s - k + 1)
            F += co * (sp.log(B) if e == 0 else B ** e / e)
        else:
            if nz(s + 1).is_Integer and nz(s + 1) <= 0:
                return None
            F += co * (-p) ** (-k) * B ** (s + 1) / (s + 1) * sp.hyper([k, s + 1], [s + 2], B / p)
    return pre * F


def r_two_linear(f, x, w):
    """(a x + b)^p (c x + d)^q as 2F1 (DLMF 8.17.7)"""
    q = bases(f, x)
    if q is None or len(q[1]) != 2:
        return None
    (b1, p), (b2, r) = q[1].items()
    l1, l2 = lin(b1, x), lin(b2, x)
    if l1 is None or l2 is None:
        return None
    if p.is_Integer and p < 0:
        b1, p, l1, b2, r, l2 = b2, r, l2, b1, p, l1
    if (p.is_Rational and r.is_Rational) or sp.simplify(p + 1) == 0:
        return None
    a, c = l1[0], l2[0]
    D = tidy(b2 - c * b1 / a)
    if D == 0 or D.has(x):
        return None
    z = c * b1 / (a * D)
    pre = f / (b1 ** p * (1 + z) ** r)
    return pre * b1 ** (p + 1) / (a * (p + 1)) * sp.hyper([-r, p + 1], [p + 2], -z)


def r_exp_rational(f, x, w):
    """x^n exp(k x) R(exp(m x)): partial fractions in T = exp(m x); 2F1(1, s; 1+s; T/p) (DLMF 15.6, n = 0) or polylogarithms (DLMF 25.12)"""
    es = [t for t in srt(f.atoms(sp.exp, sp.Pow)) if expo(t) is not None and t.has(x)]
    if not es:
        return None
    ks = {}
    for t in es:
        l = lin(expo(t), x)
        if l is None:
            return None
        ks[t] = l
    num = []
    for t in sp.Mul.make_args(f):
        b, e = t.as_base_exp()
        if t in ks:
            num.append(t)
    inner = [t for t in es if any(u.has(t) for u in sp.Mul.make_args(f) if u not in ks)]
    if not inner:
        return None
    k0 = ks[inner[0]][0]
    rat = [sp.simplify(ks[t][0] / k0) for t in inner]
    if not all(r.is_Rational for r in rat):
        return None
    den = sp.ilcm(1, *[r.q for r in rat])
    gg = sp.igcd(0, *[int(r * den) for r in rat])
    m = k0 * sp.Rational(gg, den)
    T = sp.Dummy('T')
    g = f
    out, extra = S.One, S.Zero
    for t in num:
        r = sp.simplify(ks[t][0] / m)
        if r.is_Integer:
            continue
        g = g / t
        out *= sp.exp(ks[t][1])
        extra += ks[t][0]
    g = g.xreplace({t: T ** sp.simplify(ks[t][0] / m) * sp.exp(ks[t][1]) for t in es if g.has(t)})
    if not g.is_rational_function(T, x):
        return None
    P, Q = sp.fraction(sp.cancel(sp.together(g)))
    if Q.has(x):
        return None
    TT = sp.exp(m * x)
    F = S.Zero
    for (n,), co in sp.Poly(P, x).terms():
        w.check()
        if n and extra != 0:
            return None
        pp = poles(co / Q, T)
        if pp is None:
            return None
        ps = [(S.Zero, -k, c) for k, c in pp[0]] + pp[1]

        def power(j, n):                    # x^n T^j exp(extra x)
            a = sp.simplify(j * m + extra)
            if a == 0:
                return x ** (n + 1) / (n + 1)
            return sp.exp(a * x) * sum((-1) ** i * sp.ff(n, i) * x ** (n - i) / a ** (i + 1) for i in range(n + 1))
        for p, k, c in ps:
            if p == 0:
                F += c * power(-k, n)
                continue
            if extra != 0:
                s = sp.simplify(extra / m)
                # exp(extra x)/(T-p)^k = (-p)^(-k) sum..: 2F1(k, s; s+1; T/p)
                F += c * (-p) ** (-k) * sp.exp(extra * x) / extra * sp.hyper([k, s], [s + 1], TT / p)
                continue
            while k > 1:                    # 1/(T-p)^k = -(1/p) 1/(T-p)^(k-1) + T/(p (T-p)^k)
                if n:
                    return None
                F += c / p * -1 / ((k - 1) * m * (TT - p) ** (k - 1))
                c = -c / p
                k -= 1
            # 1/(T-p) = -1/p + (1/p) T/(T-p)
            F += -c / p * x ** (n + 1) / (n + 1)
            z = TT / p
            F += c / p / m * (x ** n * sp.log(1 - z) + sum((-1) ** (i + 1) * sp.ff(n, i) * x ** (n - i) / m ** i * sp.polylog(i + 1, z) for i in range(1, n + 1)))
    return out * F


def r_monomial(f, x, w):
    r = _monomial(f, x, w)
    if r is not None or not f.has(sp.exp):
        return r
    n, d = sp.fraction(sp.cancel(sp.together(f)))
    for t in sp.Add.make_args(sp.expand(d)):
        es = [u for u in sp.Mul.make_args(t) if isinstance(u, sp.exp)]
        if len(es) == 1:
            k = sp.exp(-es[0].args[0])
            g = sp.powsimp(sp.expand(n * k)) / sp.powsimp(sp.expand(d * k))
            g = g.replace(lambda u: isinstance(u, sp.exp), lambda u: sp.exp(sp.factor_terms(sp.expand(u.args[0]))))
            return _monomial(g, x, w)
    return None


def _monomial(f, x, w):
    """rational function of x and one monomial T = x^s (s not a number) or T = exp(a x): partial fractions in T, Rothstein-Trager residues
    for the logarithms (Rothstein 1976; Trager 1976; Bronstein, Symbolic Integration I, 2005, sec. 5.6), the Laurent terms by the table"""
    T = sp.Dummy('T')
    ks = [t for t in srt(f.atoms(sp.Pow)) if t.base == x and not nz(t.exp).is_Number] + [t for t in srt(f.atoms(sp.exp)) if t.has(x)]
    if not ks:
        return None
    k0 = ks[0]
    if isinstance(k0, sp.exp):
        l = lin(k0.args[0], x)
        if l is None:
            return None
        e0 = l[0]
        def ratio(t):
            if not isinstance(t, sp.exp):
                return None
            l2 = lin(t.args[0], x)
            return (nz(l2[0] / e0), sp.exp(l2[1])) if l2 else None
        eta = e0
        Texpr = sp.exp(e0 * x)
    else:
        e0 = k0.exp
        def ratio(t):
            if isinstance(t, sp.exp) or t.base != x:
                return None
            return nz(t.exp / e0), S.One
        eta = e0 / x
        Texpr = x ** e0
    rep = {}
    for t in ks:
        r = ratio(t)
        if r is None:
            if t.base == x and nz(t.exp).is_Number:
                continue
            return None
        if not r[0].is_Integer:
            if r[0].is_Rational:
                return None
            # x^(s + n): split integer part
            n = sp.floor(r[0]) if r[0].is_number else None
            if n is None:
                d = nz(t.exp - e0) if not isinstance(t, sp.exp) else None
                if d is not None and d.is_Integer:
                    rep[t] = T * x ** d
                    continue
                return None
        rep[t] = T ** int(r[0]) * r[1]
    g = sp.powsimp(f).xreplace(rep) if True else None
    g = g.xreplace({t: rep[t] for t in rep})
    if g.has(*ks) or not g.is_rational_function(x, T):
        # x^(s+1) and the like
        g = sp.expand_power_base(sp.powsimp(sp.expand(f), combine='exp'), force=True)
        def sw(t):
            if t.is_Pow and t.base == x:
                d = nz(t.exp - e0) if not isinstance(k0, sp.exp) else None
                if d is not None and d.is_Integer:
                    return T * x ** d
                d2 = nz(t.exp + e0) if not isinstance(k0, sp.exp) else None
                if d2 is not None and d2.is_Integer:
                    return x ** d2 / T
            return t
        g = g.replace(lambda t: t.is_Pow and t.base == x and not nz(t.exp).is_Number, sw)
        g = g.xreplace(rep)
        if g.has(*ks) or not g.is_rational_function(x, T):
            return None
    n, d = sp.fraction(sp.cancel(sp.together(g)))
    if not d.has(T):
        return None
    N, D = sp.Poly(n, T), sp.Poly(d, T)
    m = 0
    while D.eval(0) == 0:
        D = sp.Poly(sp.cancel(D.as_expr() / T), T)
        m += 1
    D0 = D
    # A/(T^m D0) = Laurent part + B/D0, deg B < deg D0
    if m:
        s_, t_, h = sp.gcdex(sp.Poly(T ** m, T, domain=D0.domain) if False else sp.Poly(T ** m, T), D0)
    q, r = sp.div(N, D0 * sp.Poly(T ** m, T))
    lau = q.as_expr()
    if m:
        # r/(T^m D0): solve r = a D0 + b T^m with deg a < m
        sa, sb, h = sp.gcdex(D0, sp.Poly(T ** m, T))
        if h.degree() > 0:
            return None
        hc = h.LC()
        a = (sa * r).rem(sp.Poly(T ** m, T)) * (1 / hc) if False else sp.Poly(sp.cancel((sa * r).rem(sp.Poly(T ** m, T)).as_expr() / hc), T)
        bb = sp.cancel((r.as_expr() - a.as_expr() * D0.as_expr()) / T ** m)
        lau += sp.cancel(a.as_expr() / T ** m)
        B = sp.Poly(sp.cancel(bb), T)
    else:
        B = r
    if sp.sqf_part(D0).degree() != D0.degree():
        return None
    w.check()
    z = sp.Dummy('z')
    dD = sp.Poly(sp.diff(D0.as_expr(), x) + eta * T * sp.diff(D0.as_expr(), T), T)
    R = sp.resultant(D0.as_expr(), sp.expand(B.as_expr() - z * dD.as_expr()), T)
    R = sp.Poly(sp.cancel(R), z)
    lc = R.LC()
    Rn = sp.Poly(sp.cancel(R.as_expr() / lc), z)
    if any(c.has(x) for c in Rn.coeffs()):
        return None
    F = S.Zero
    dlog = S.Zero
    for fac, mult in sp.factor_list(Rn.as_expr(), z)[1]:
        fp = sp.Poly(fac, z)
        if fp.degree() == 1:
            c = sp.cancel(-fp.nth(0) / fp.nth(1))
            e2 = sp.numer(sp.together(sp.expand(B.as_expr() - c * dD.as_expr())))
            v = sp.gcd(sp.numer(sp.together(D0.as_expr())), e2)
            v = sp.Poly(v, T)
            if v.degree() < 1:
                return None
            v = sp.Poly(sp.cancel(v.as_expr() / v.LC()), T)
            F += c * sp.log(v.as_expr().xreplace({T: Texpr}))
            dlog += c * sp.diff(v.as_expr(), x) / v.as_expr() + c * eta * T * sp.diff(v.as_expr(), T) / v.as_expr()
        else:
            return None
    rest = sp.cancel(sp.together(g - dlog - lau))
    rest = sp.expand(sp.cancel(rest + lau))
    if sp.fraction(sp.cancel(sp.together(rest)))[1].has(T):
        return None
    # Laurent polynomial in T with coefficients rational in x
    rational = _algebraic().rational
    for term in sp.Add.make_args(sp.expand(rest)):
        w.check()
        c0, tp = S.One, 0
        cc = sp.Poly(sp.numer(sp.together(term)), T) if False else None
        kk = sp.degree(term, T) if term.has(T) and sp.fraction(sp.together(term))[1].has(T) is False else None
        num, den = sp.fraction(sp.together(term))
        j = sp.degree(num, T) - sp.degree(den, T)
        c = sp.cancel(term / T ** j)
        if c.has(T):
            return None
        if j == 0:
            G = rational(c, x)
        else:
            G = by_terms(c * Texpr ** j, x, w, 0)
            G = G[0] if G else None
        if G is None:
            return None
        F += G
    return F


RULES = [r_power, r_pow_exp, r_exp_poles, r_gauss, r_log_poles, r_monomial, r_binomial, r_linear_power, r_two_linear, r_exp_rational]


def elementary(e):
    return not e.has(sp.hyper, sp.elliptic_f, sp.elliptic_e, sp.elliptic_pi, sp.uppergamma, sp.polylog, sp.Ei, sp.erf, sp.erfi, sp.Si, sp.Ci, sp.li)


# ---------------------------------------------------------------- substitutions that lead to the table
def kernels(f, x):
    o = []
    for t in sp.preorder_traversal(f):
        if t.has(x) and t != x and (t.is_Function or t.is_Pow and not (t.exp.is_Integer)):
            o.append(t)
            for a in (t.args if t.is_Function else (t.base,)):
                if a.has(x) and a != x and not a.is_Symbol:
                    o.append(a)
    return list(dict.fromkeys(o))[:12]


def divides(f, x, w):
    """derivative divides: f = h(k(x)) k'(x) for an inner expression k (Moses 1967, SIN stage 1)"""
    U = sp.Dummy('U')
    for k in kernels(f, x):
        w.check()
        dk = sp.diff(k, x)
        if dk == 0:
            continue
        h = sp.powsimp(sp.cancel(sp.together(f / dk)))
        g = h.xreplace({k: U})
        if g.has(x):
            g = sp.powsimp(sp.powdenest(sp.cancel(sp.together(h)), force=True)).xreplace({k: U})
        if g.has(x):
            # keep the factors apart (no expansion inside roots); a wrong branch is caught by the numeric test
            h3 = sp.powsimp(sp.expand_power_base(sp.powdenest(f, force=True), force=True) / dk, force=True)
            g = h3.xreplace({k: U})
            if g.has(x):
                g = sp.cancel(sp.together(g)) if not g.has(x) else g
        if not g.has(x) and g.has(U):
            yield 'divides', g, U, k


def changes(f, x, w):
    """(name, g(u), u, u(x)): x = X(u) with dx, for u = exp(m x), log(x), x^n"""
    yield from divides(f, x, w)
    u = sp.Dummy('u', positive=True)
    ex = [t for t in srt(f.atoms(sp.exp, sp.Pow)) if expo(t) is not None and t.has(x)]
    lg = [t for t in srt(f.atoms(sp.log)) if t.has(x)]
    c = sp.cancel(lg[0].args[0] / x) if lg else S.One
    if lg and not c.has(x) and all(t.args[0] == lg[0].args[0] for t in lg):
        g = sp.powsimp(sp.expand_log(f.xreplace({t: u for t in lg}).subs(x, sp.exp(u) / c) * sp.exp(u) / c, force=True))
        yield 'log', g, u, lg[0]
    ls = [(t, lin(expo(t), x)) for t in ex if lin(expo(t), x)]
    if ls and any(t.has(x) and expo(t) is not None and lin(expo(t), x) is None for t in ex):
        for a in srt({l[0] for t, l in ls}):
            if any(not sp.simplify(l[0] / a).is_Integer for t, l in ls):
                continue
            g = sp.powsimp(sp.expand_log(f.xreplace({t: u ** sp.simplify(l[0] / a) * sp.exp(l[1]) for t, l in ls}).subs(x, sp.log(u) / a) / (a * u), force=True))
            yield 'exp', g, u, sp.exp(a * x)
    if any(t.base == x and not t.exp.has(x) and t.exp.free_symbols for t in f.atoms(sp.Pow)) and not ex and not lg:
        g = sp.powsimp(sp.powdenest(sp.expand_power_base(f.subs(x, sp.exp(u)), force=True), force=True))
        yield 'x=exp', sp.powsimp(sp.expand(g * sp.exp(u))), u, None
        yield 'x=exp', sp.powsimp(sp.powdenest(sp.together(g), force=True)) * sp.exp(u), u, None
    lb = {t.base for t in srt(f.atoms(sp.Pow)) if t.base.has(x) and not t.exp.has(x) and not t.exp.is_Integer}
    if len(lb) == 1:
        b = lb.pop()
        l = lin(b, x)
        if l is not None and nz(l[1]) != 0:
            v = sp.Dummy('v')
            g = sp.powsimp(f.subs(x, (v - l[1]) / l[0]) / l[0])
            g = g.replace(lambda t: t.is_Pow and t.exp.is_Rational is False or (t.is_Pow and not t.exp.is_Integer), lambda t: sp.Pow(sp.expand(t.base), t.exp))
            yield 'shift', sp.expand(g) if g.is_Add else g, v, b
    pw = {t.exp for t in srt(f.atoms(sp.Pow)) if t.base == x and not t.exp.has(x) and t.exp != 1}
    for n in sorted(pw, key=sp.default_sort_key)[:3]:
        n = -n if n.is_negative else n
        if n.is_Rational and not n.is_Integer:
            n = sp.Rational(1, n.q)
        g = sp.powsimp(sp.powdenest(f.subs(x, u ** (1 / n)) * u ** (1 / n - 1) / n, force=True))
        if g.count_ops() <= f.count_ops() + 6:
            yield 'power', g, u, x ** n


def unlog(e, u, x):
    """u = log(x) with exp(k u) written x^k"""
    def g(t):
        l = lin(expo(t), u)
        return x ** l[0] * sp.exp(l[1]) if l else t
    return e.replace(lambda t: isinstance(t, sp.exp) and t.has(u), g).subs(u, sp.log(x))


def grouped(ts, x):
    """terms with the same exponentials, logarithms and roots taken together, the rational factor in lowest terms"""
    o = {}
    for t in ts:
        r, k = S.One, S.One
        for u in sp.Mul.make_args(t):
            if u.is_rational_function(x):
                r *= u
            else:
                k *= u
        o.setdefault(sp.powsimp(k), []).append(r)
    out = []
    for k, rs in o.items():
        r = sp.Add(*rs)
        if len(rs) > 1 or not r.is_polynomial(x):
            r = sp.cancel(sp.together(r))
            if r.is_polynomial(x):
                r = sp.expand(r)
        if r == 0:
            continue
        single = k.has(sp.log, sp.exp) and not k.is_rational_function(x)
        out += [r * k] if single and r.is_rational_function(x) and not r.is_polynomial(x) else [t * k for t in sp.Add.make_args(r)]
    return out


def by_terms(f, x, w, deep=1):
    """sum over the terms; each term by the first rule that gives a tested answer"""
    F, names, where = S.Zero, [], EVERY
    c, g = split_const(f, x)
    if deep and (g.is_Add or g.is_Mul and any(a.is_Add for a in g.args)):
        for r in (r_monomial,):
            try:
                v = r(g, x, w)
            except Late:
                raise
            except (sp.PolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError, AttributeError, KeyError, RecursionError):
                v = None
            if v is not None and not v.has(sp.nan, sp.zoo):
                return c * v, r.__name__[2:]
    ts = sp.Add.make_args(g)
    if not g.has(sp.Abs):
        e = sp.Add.make_args(sp.expand(g))
        ts = grouped(e, x) if len(e) <= 40 else ts
    ts = [(t, 0) for t in ts][::-1]
    while ts:
        t, split = ts.pop()
        w.check()
        for r in RULES:
            try:
                v = r(t, x, w)
            except Late:
                raise
            except (sp.PolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError, AttributeError, KeyError, RecursionError):
                v = None
            if v is not None and not v.has(sp.nan, sp.zoo):
                F += v
                names.append(r.__name__[2:])
                break
        else:                              # no rule for the whole term: once more in partial fractions
            R = [u for u in sp.Mul.make_args(t) if u.is_rational_function(x)]
            pp = poles(sp.Mul(*R), x) if R and not split else None
            if pp is None or len(pp[0]) + len(pp[1]) < 2:
                return None
            K = sp.Mul(*[u for u in sp.Mul.make_args(t) if not u.is_rational_function(x)])
            ts += [(k * x ** j * K, 1) for j, k in pp[0]] + [(k / (x - p) ** j * K, 1) for p, j, k in pp[1]]
    return c * F, '+'.join(dict.fromkeys(names))


def forms(f, x):
    yield f
    # exponents and exponentials with trig or a power of an exponential inside: simplified (real x: (e^a)^b = e^(a b))
    g = f.replace(lambda t: t.is_Pow and isinstance(t.base, sp.exp) and not t.exp.has(x), lambda t: sp.exp(sp.expand(t.base.args[0] * t.exp)))
    g = g.replace(lambda t: (isinstance(t, sp.exp) or t.is_Pow) and t.has(x) and t.args[-1].has(sp.sin, sp.cos, sp.tan) and sp.count_ops(t.args[-1]) < 60,
                  lambda t: t.func(*(t.args[:-1] + (sp.trigsimp(sp.together(t.args[-1].rewrite(sp.cos).rewrite(sp.sin))),))))
    g = g.replace(lambda t: isinstance(t, sp.exp) and t.has(x) and sp.count_ops(t.args[0]) < 80, lambda t: sp.exp(sp.cancel(sp.together(t.args[0]))))
    if g != f:
        yield sp.powsimp(g)
    if f.has(sp.sin, sp.cos) and any(a.args[0].is_Mul and a.args[0].args[0].is_Integer for a in srt(f.atoms(sp.sin, sp.cos)) if a.has(x)):
        e = sp.expand_trig(f)
        if e != f:
            yield e
    if f.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc, sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch):
        yield sp.powsimp(sp.expand(f.rewrite(sp.exp)))
        yield sp.together(f.rewrite(sp.exp))
    e = sp.powsimp(f)
    if e != f:
        yield e


def constants(f, x):
    """functions, roots and sums without x become letters: (f, {letter: constant})"""
    back = {}

    def go(e):
        if not e.args or e.is_Rational:
            return e
        if not e.has(x):
            if e.is_Pow and e.exp.is_Integer or e.is_Add or e.is_Mul:
                return e.func(*[go(a) for a in e.args])
            if not e.free_symbols and not e.atoms(sp.Function):
                return e
            if isinstance(e, sp.exp) or e.is_Pow or isinstance(e, sp.log) and e.args[0].is_Symbol:
                return e
            for k, v in back.items():
                if v == e:
                    return k
            k = sp.Dummy('k%d' % len(back))
            back[k] = e
            return k
        return e.func(*[go(a) for a in e.args])
    return go(f), back


def without_abs(f, x):
    """abs(e) -> e and sign(e) -> 1: (f0, ratio) with f = ratio * f0 and ratio locally constant, or None"""
    ab = [a for a in srt(f.atoms(sp.Abs, sp.sign)) if a.has(x)]
    if not ab:
        return None
    rep = {a: (a.args[0] if isinstance(a, sp.Abs) else S.One) for a in ab}
    f0 = f.xreplace(rep)
    if f0.has(sp.Abs, sp.sign):
        return None
    r = sp.Mul(*[(a / a.args[0]) ** k if isinstance(a, sp.Abs) else a ** k for a, k in
                 ((a, sp.Mul.make_args(f).count(a)) for a in ab)]) if False else None
    ratio = sp.powsimp(sp.cancel(sp.together(f / f0)))
    return f0, ratio


def huge(f, digits=40):
    """integers too long for SymPy's factoring and square roots of numbers"""
    return any(abs(a.p) > 10 ** digits or a.q > 10 ** digits for a in sp.sympify(f).atoms(sp.Rational))


def antiderivative(f, x, clock=None, assume=None, want=1):
    try:
        return _antiderivative_top(f, x, clock, assume, want)
    except Exception:                      # the caller's clock may raise its own exception; nothing half-tested goes out
        return []


def _antiderivative_top(f, x, clock=None, assume=None, want=1):
    f0 = sp.sympify(f)
    if huge(f0):
        return []
    wa = without_abs(f0, x)
    if wa is not None:
        g, ratio = wa
        r = antiderivative(g, x, clock, assume, want)
        out = []
        for a in r:
            j = judge(a.expr * ratio, f0, x, assume or {}, Watch(clock, 6))
            if j is not None:
                out.append(Anti(j[0], a.by + '+abs', j[1]))
        return out
    f = sp.sympify(f).replace(lambda t: t.is_Pow and t.base is not S.Exp1 and not t.base.has(x) and t.exp.has(x), lambda t: sp.exp(sp.expand(t.exp * sp.log(t.base))))
    f, back = constants(f, x)
    r = _anti(f, x, clock, assume, want)
    return [Anti(a.expr.xreplace(back), a.by, a.where) for a in r] if back else r


def _anti(f, x, clock, assume, want):
    assume = assume or {}
    w = Watch(clock)
    out, seen = [], set()
    if f.is_rational_function(x):
        rational = _algebraic().rational
        try:
            F = rational(f, x, w)
        except Late:
            F = None
        if F is not None:
            j = judge(F, f, x, assume, w)
            if j is not None:
                return [Anti(j[0], 'special.rational', j[1])]

    def add(F, by):
        F = sp.sympify(F)
        if F in seen or F.has(sp.nan, sp.zoo):
            return
        seen.add(F)
        j = judge(F, f, x, assume, w)
        if j is not None:
            out.append(Anti(j[0], 'special.' + by, j[1]))
    try:
        for g in forms(f, x):
            r = by_terms(g, x, w)
            if r is not None:
                add(*r)
            if sum(a.where == EVERY and elementary(a.expr) for a in out) >= want:
                break
        for how, g, u, back in (c for h in forms(f, x) for c in changes(h, x, w)):
            w.check()
            r = next((r for r in (by_terms(h, u, w) for h in forms(g, u)) if r is not None), None)
            if r is not None and back is None:
                add(unlog(r[0], u, x), how + ':' + r[1])
            elif r is not None:
                add(r[0].subs(u, back), how + ':' + r[1])
            if sum(a.where == EVERY and elementary(a.expr) for a in out) >= want:
                break
    except Late:
        pass
    order = {EVERY: 0, LOCAL: 1, UNTESTED: 2}
    return sorted(out, key=lambda a: (order[a.where], not elementary(a.expr), sp.count_ops(a.expr)))[:max(want, 1)]
