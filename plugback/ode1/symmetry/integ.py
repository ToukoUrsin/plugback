"""Antiderivatives: own rational-function routine, FriCAS as a separate program, elliptic and hypergeometric forms.
Every result is differentiated and compared numerically before it is used."""
import os, select, time, random, re
import sympy as sp
import mpmath as mp
from sympy import S, Symbol, Dummy, Rational
from ... import fricas
from ...integ import antiderivative
from ...signs import sign as balanced
from .core import *
from .core import acb, applied

# ---------------------------------------------------------------- FriCAS (BSD) through a pipe
class Fricas:
    def __init__(self):
        self.p = None
    def start(self):
        self.p = fricas.start(('-nosman', '-nox', '-noclef'), bufsize=0)
        if not self.p: raise Bad('no fricas')
        self.ask(')set messages type off\n)set messages time off\n)set output algebra off\n)set output length 200', 15)
    def stop(self):
        if self.p:
            fricas.stop(self.p)
        self.p = None
    def ask(self, cmd, sec):
        if self.p is None and not cmd.startswith(')set messages type'):
            self.start()
        tag = 'zq%dqz' % random.randrange(10**9)
        t1 = time.time() + sec
        self.p.stdin.write((cmd + '\n)set output algebra on\n"%s"\n)set output algebra off\n' % tag).encode())
        out = b''
        try:
            while True:
                r, _, _ = select.select([self.p.stdout], [], [], max(0.01, t1 - time.time()))
                if not r:
                    self.stop(); raise Bad('fricas time')
                b = os.read(self.p.stdout.fileno(), 65536)
                if not b:
                    self.stop(); raise Bad('fricas died')
                out += b
                if ('"%s"' % tag).encode() in out:
                    break
        except Timeout:
            self.stop()
            raise
        return out.decode(errors='replace')

FR = Fricas()

def to_fricas(e, ren):
    s = show(e, ren)
    s = re.sub(r'\bpi\b', '%pi', s)
    s = re.sub(r'\bE\b', '%e', s)
    s = re.sub(r'\bI\b', '%i', s)
    return s

_FF = {'dilog': lambda z: sp.polylog(2, 1 - z), 'Gamma': lambda *a: sp.gamma(a[0]) if len(a) == 1 else sp.uppergamma(a[0], a[1]),
       'pi': lambda: sp.pi, 'fresnelS': sp.fresnels, 'fresnelC': sp.fresnelc, 'erfi': sp.erfi,
       'ellipticF': lambda z, m: sp.elliptic_f(sp.asin(z), m), 'ellipticE': lambda z, m: sp.elliptic_e(sp.asin(z), m),
       'polylog': sp.polylog, 'besselJ': sp.besselj}

def fricas_integrate(e, v, sec=6):
    if fricas.paused(): return None
    syms = sorted(e.free_symbols, key=str)
    ren, back = {}, {}
    for i, s in enumerate(syms):
        n = 'x' if s == v else 'a%dq' % i
        ren[s] = n
        back[n] = s
    back.update({'%i': sp.I, '%pi': sp.pi, '%e': sp.E})
    if e.atoms(sp.core.function.AppliedUndef) or e.has(sp.Integral, sp.Derivative, rootsum, pw, sp.sign, sp.Abs):
        return None
    q = to_fricas(e, ren)
    out = FR.ask(')set output algebra on\nrr := integrate(%s, x);\nunparse(rr::InputForm)' % q, sec)
    m = re.search(r'\(\d+\)\s*"(.*?)"\s*\n', out, re.S)
    if not m:
        return None
    s = re.sub(r'\n\s*', '', m.group(1))
    if 'integral(' in s or 'rootOf' in s or 'weierstrass' in s or '%%' in s:
        return None
    if s.startswith('['):
        dep, cut = 0, None
        for i, ch in enumerate(s):
            if ch in '([': dep += 1
            if ch in ')]': dep -= 1
            if ch == ',' and dep == 1:
                cut = i
                break
        s = s[1:cut] if cut else s[1:-1]
    return Parser(back, _FF).parse(s)

# ---------------------------------------------------------------- rational functions
def _quad(q, v, num):
    """integral of num/q for an irreducible quadratic q"""
    a, b, c = q.all_coeffs()
    m, n = num.coeff_monomial(v), num.coeff_monomial(1)
    qe = q.as_expr()
    r = m/(2*a)*sp.log(qe)
    k = sp.factor(sp.cancel(n - m*b/(2*a)))
    if k != 0:
        D = sp.factor(sp.expand(b**2 - 4*a*c))
        if D.is_number and D < 0:
            s = sp.sqrt(-D)
            r += k*2/s*sp.atan((2*a*v + b)/s)
        else:
            s = sp.sqrt(D)
            r += k/s*sp.log((2*a*v + b - s)/(2*a*v + b + s))
    return r

def rational_integral(e, v):
    """Hermite reduction and Rothstein-Trager by roots (Bronstein, Symbolic Integration I, ch. 2); sums over roots stay as rootsum."""
    from sympy.integrals.rationaltools import ratint_ratpart
    e = sp.together(e)
    n, d = sp.fraction(sp.cancel(e, v))
    N, D = sp.Poly(n, v, field=True), sp.Poly(d, v, field=True)
    q, r = N.div(D)
    res = q.integrate(v).as_expr()
    if r.is_zero:
        return res
    if D.degree() > 0 and not D.gcd(D.diff(v)).is_ground:
        g, h = ratint_ratpart(r.as_expr(), D.as_expr(), v)
        res += sp.factor(g)
        n, d = sp.fraction(sp.cancel(h, v))
        r, D = sp.Poly(n, v, field=True), sp.Poly(d, v, field=True)
        if r.is_zero:
            return res
    c, fac = sp.factor_list(D.as_expr(), v)
    prod = sp.Poly(c, v, field=True)
    fs = [sp.Poly(f, v, field=True) for f, _ in fac if sp.Poly(f, v).degree() > 0]
    for f in fs: prod = prod*f
    r = r.quo_ground(sp.cancel(D.LC()/prod.LC())) if True else r
    D = prod
    for f in fs:
        rest = D.quo(f)
        num = (r*rest.invert(f)).rem(f) if f.degree() > 0 else r
        if num.is_zero: continue
        if f.degree() == 1:
            res += sp.factor(num.as_expr()/f.LC())*sp.log(f.as_expr())
        elif f.degree() == 2:
            res += _quad(f, v, num)
        else:
            t = Dummy('_t')
            fd = f.diff(v)
            pt = f.as_expr().subs(v, t)
            res += rootsum(pt, t, sp.factor((num.as_expr()/fd.as_expr()).subs(v, t))*sp.log(v - t))
    return res

# ---------------------------------------------------------------- special shapes
def binomial_integral(e, v):
    """c*v^m*(A + B*v^n)^q -> 2F1 (DLMF 15.6.1; Euler's integral)"""
    c, r = e.as_independent(v, as_Add=False)
    m, part = S.Zero, None
    for f in sp.Mul.make_args(r):
        b, k = f.as_base_exp()
        if b == v and not k.has(v):
            m += k
        elif part is None and not k.has(v):
            part = (b, k)
        else:
            return None
    if part is None:
        return None
    b, q = part
    b = sp.expand(b)
    A, B = b.as_independent(v, as_Add=True)
    if A == 0 or B.is_Add:
        # A v^n1 + B v^n2
        ts = sp.Add.make_args(b)
        if len(ts) != 2: return None
        (c1, w1), (c2, w2) = [t.as_independent(v, as_Add=False) for t in ts]
        k1, k2 = [w.as_base_exp()[1] if w.as_base_exp()[0] == v else None for w in (w1, w2)]
        if k1 is None or k2 is None: return None
        m, A, B, n = m + k1*q, c1, c2, sp.expand(k2 - k1)
    else:
        B, w = B.as_independent(v, as_Add=False)
        bb, n = w.as_base_exp()
        if bb != v or n.has(v): return None
    s = sp.cancel((m + 1)/n)
    if s.is_Integer and s <= 0 or m == -1:
        return None
    k = S.One if q.is_Integer or A.is_positive else LC((A + B*v**n)**q/(A**q*(1 + B*v**n/A)**q))
    return k*c*v**(m + 1)*A**q/(m + 1)*sp.hyper((-q, s), (s + 1,), -B*v**n/A)

def binomial_sum(e, v):
    """sum of c v^m (A + B v^n)^q after expansion of the numerator"""
    e = sp.powsimp(sp.factor(e))
    rad = [f for f in sp.Mul.make_args(e) if f.is_Pow and f.has(v) and f.base != v and not f.exp.is_Integer]
    if len(rad) != 1: return None
    rest = sp.expand(e/rad[0])
    if not rest.is_Add: return None
    out = S.Zero
    for t in rest.args:
        r = binomial_integral(t*rad[0], v)
        if r is None: return None
        out += r
    return out

def beta_integral(e, v):
    """c*(a1*v+b1)^p*(a2*v+b2)^q -> 2F1 (incomplete beta, DLMF 8.17.7), with the locally constant factor kept"""
    c, r = e.as_independent(v, as_Add=False)
    lin = {}
    for f in sp.Mul.make_args(r):
        b, k = f.as_base_exp()
        if k.has(v): return None
        for g, j in sp.factor_list(b, v)[1]:
            if sp.degree(g, v) != 1: return None
            lin[g] = lin.get(g, 0) + j*k
    if len(lin) != 2: return None
    (g1, p), (g2, q) = lin.items()
    if p == -1 or (p + 1).is_Integer and p + 1 <= 0:
        (g1, p), (g2, q) = (g2, q), (g1, p)
        if p == -1 or (p + 1).is_Integer and p + 1 <= 0: return None
    a1, a2 = g1.coeff(v), g2.coeff(v)
    A, B = -g1.subs(v, 0)/a1, -g2.subs(v, 0)/a2
    z = sp.factor((v - A)/(B - A))
    return LC(e/(z**p*sp.factor(1 - z)**q))*(B - A)*z**(p + 1)/(p + 1)*sp.hyper((-q, p + 1), (p + 2,), z)

def euler_integral(e, v):
    """R(v, sqrt(a v^2 + b v + c)) by Euler's substitutions (Fichtenholz II, sec. 281), R(v, (a v + b)^(1/n))"""
    rs = [a for a in e.atoms(sp.Pow) if a.exp.is_Rational and not a.exp.is_Integer and a.base.has(v)]
    if not rs: return None
    bs = {sp.expand(a.base) for a in rs}
    if len(bs) != 1: return None
    Q = bs.pop()
    if not Q.is_polynomial(v): return None
    P = sp.Poly(Q, v)
    n = 1
    for a in rs: n = sp.ilcm(n, a.exp.q)
    t = Dummy('t', real=True)
    rad = Dummy('rad')
    ee = e.replace(lambda a: a.is_Pow and a.exp.is_Rational and not a.exp.is_Integer and a.base.has(v), lambda a: rad**(a.exp*n))
    if P.degree() == 1:
        V = (t**n - P.nth(0))/P.nth(1)
        back = [(t, Q**Rational(1, n))]
        R = t
    elif P.degree() == 2 and n == 2:
        a, b, c = P.all_coeffs()
        sa, sc = sp.sqrt(sp.factor(a)), sp.sqrt(sp.factor(c))
        if c != 0 and not sc.has(sp.Pow) and sa.has(sp.Pow) or c != 0 and sc.is_Rational:
            V = (b - 2*sc*t)/(t**2 - a)                    # sqrt(Q) = t v + sc
            R = sp.together(t*V + sc)
            back = [(t, (sp.sqrt(Q) - sc)/v)]
        else:
            V = (t**2 - c)/(b + 2*sa*t)                    # sqrt(Q) = t - sa v
            R = sp.together(t - sa*V)
            back = [(t, sp.sqrt(Q) + sa*v)]
    else: return None
    g = sp.cancel(sp.together(ee.subs({v: V, rad: R}, simultaneous=True)*sp.diff(V, t)))
    if not g.is_rational_function(t): return None
    I = rational_integral(g, t)
    return I.subs(back)

def elliptic_first_kind(e, v):
    """c/sqrt(P), deg P = 3 or 4: Legendre's normal form through the roots (Byrd-Friedman 1971, sections 250-260; DLMF 19.29).
    The locally constant factor f/F' is kept in the answer, so it holds on every interval."""
    if any(not a.exp.is_Rational or a.exp.q > 2 for a in e.atoms(sp.Pow) if a.has(v)) or e.is_Add: return None
    P = sp.cancel(sp.together(1/e**2))
    if not P.is_polynomial(v): return None
    P = sp.Poly(P, v)
    if P.degree() not in (3, 4): return None
    c0, fac = sp.factor_list(P.as_expr(), v)
    rt = []
    for f, k in fac:
        f = sp.Poly(f, v)
        if f.degree() == 0: continue
        if k > 1: return None
        if f.degree() <= 2:
            rt += sp.roots(f, multiple=True)
        elif f.degree() == 4 and f.nth(1) == 0 and f.nth(3) == 0:
            a, b, d = f.nth(4), f.nth(2), f.nth(0)
            q = sp.sqrt(b*b - 4*a*d)
            z1, z2 = sp.sqrt((-b + q)/(2*a)), sp.sqrt((-b - q)/(2*a))
            rt += [z1, -z1, z2, -z2]
        else:
            t = Dummy('_t', real=True)
            rt += [rootof(f.as_expr().subs(v, t), t, sp.Integer(k)) for k in range(f.degree())]
    if len(rt) != P.degree(): return None
    if len(rt) == 4:
        r1, r2, r3, r4 = rt
        z2 = (v - r1)*(r2 - r4)/((v - r2)*(r1 - r4))
        m = (r2 - r3)*(r1 - r4)/((r1 - r3)*(r2 - r4))
    else:
        r1, r2, r3 = rt
        z2 = (v - r1)/(r2 - r1)
        m = (r2 - r1)/(r3 - r1)
    z = sp.sqrt(z2)
    F = sp.elliptic_f(sp.asin(z), m)
    # F' = z2'/(2 z sqrt(1-z2) sqrt(1-m z2))
    dF = sp.factor(sp.diff(z2, v))/(2*z*sp.sqrt(sp.factor(1 - z2))*sp.sqrt(sp.factor(1 - m*z2)))
    return LC(e/dF)*F

# ---------------------------------------------------------------- the front door
def good_antiderivative(F, e, v, tries=10):
    """share of real points where F' = e (points where e is finite)"""
    from sympy.core.function import AppliedUndef
    D = sp.diff(F, v)
    if D.has(sp.nan, sp.Derivative, sp.Subs) and not e.has(sp.Derivative): return 0
    e2, D2 = concrete([e, D])
    ok = bad = 0
    rnd = random.Random(5)
    syms = (e2.free_symbols | D2.free_symbols)
    with mp.workdps(40):
        for i in range(tries):
            env = {s: rnd_real(rnd, s) for s in order(syms)}
            for j, s in enumerate(q for q in order(syms) if q != v and not q.is_positive): env[s] = abs(env[s])*balanced(i, j)
            try:
                a, b = val(e2, env), val(D2, env)
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError, mp.libmp.NoConvergence):
                continue
            if is_zero(a - b, abs(a) + abs(b), 25): ok += 1
            else: bad += 1
    return ok/(ok + bad) if ok + bad >= 3 else 0

def rnd_real(rnd, s=None):
    v = mp.mpf(rnd.randrange(10**11, 3*10**12))/10**12 + mp.mpf(rnd.randrange(10**15))/mp.mpf(10)**27
    q = rnd.random()
    if q < .2: v = v*3
    elif q < .4: v = v/7
    if s is not None and s.is_positive: return v
    return v if rnd.random() < .5 else -v

def concrete(es):
    """Arbitrary functions of one variable get their values inside val and jet (core.fun_value); others are replaced here."""
    from sympy.core.function import AppliedUndef
    es = [sp.sympify(e) for e in es]
    out = []
    for e in es:
        m = [a for a in e.atoms(AppliedUndef) if len(a.args) > 1]
        for a in m:
            k = fun_index(a.func.__name__)
            body = Rational(4 + k, 7) + sum(sp.sin(w*Rational(3 + k, 5 + k) + Rational(j + k, 7))*Rational(4, 5 + j) + w/Rational(5 + k) for j, w in enumerate(a.args))
            e = e.subs(a, body)
        out.append(e)
    return out

def arcsine(e, v):
    """1/sqrt(a v^2 + b v + c) with a < 0 (DLMF 4.26.13): regular where the forms with a logarithm or atan(1/v) have poles"""
    if not (e.is_Pow and e.exp == -S.Half and e.base.is_polynomial(v) and sp.degree(e.base, v) == 2): return None
    a, b, c = sp.Poly(e.base, v).all_coeffs()
    D = sp.factor(b*b - 4*a*c)
    if not a.is_negative or D.is_nonpositive: return None
    return sp.asin(-(2*a*v + b)/sp.sqrt(D))/sp.sqrt(-a)

_cache = {}
def integrate(e, v, sec=8, arb=True):
    """Antiderivative valid (piecewise) on the real line, or None. With arbitrary functions an Integral may stay."""
    from sympy.core.function import AppliedUndef
    e = sp.sympify(e)
    if not e.has(v): return e*v
    if e.is_Mul:
        c, g = e.as_independent(v, as_Add=False)
        if c != 1:
            r = integrate(g, v, sec, arb)
            return None if r is None else c*r
    r = arcsine(e, v)
    if r is not None: return r
    key = (e, v)
    if key in _cache: return _cache[key]
    r = antiderivative(e, v, sec, who='symmetry'); r = r[0].expr if r else None
    if r is not None and r.has(sp.sinh, sp.cosh) and any(a.args[0].has(sp.Function) for a in r.atoms(sp.sinh, sp.cosh)):
        # exp(-A) must not be written as cosh(A) - sinh(A)
        q = attempt(lambda: sp.powsimp(sp.expand(r.replace(lambda a: isinstance(a, (sp.sinh, sp.cosh)) and a.args[0].has(sp.Function), lambda a: a.rewrite(sp.exp)))), 2)
        if q is not None: r = q
    if r is None and arb and e.atoms(AppliedUndef):
        r = Integral_of(e, v)
    _cache[key] = r
    return r

def Integral_of(e, v):
    c, r = e.as_independent(v, as_Add=False)
    return c*sp.Integral(r, v)

def clean_exp(e):
    """exp(a*log(b)+c) -> b^a*exp(c)"""
    return sp.powsimp(e.replace(lambda a: isinstance(a, sp.exp) and a.args[0].is_Add, lambda a: sp.Mul(*[sp.exp(t) for t in sp.Add.make_args(sp.expand(a.args[0]))])))

def _integrate(e, v, sec):
    from sympy.core.function import AppliedUndef
    t0 = time.time()
    cst = {a: Dummy('k%d' % i, real=True) for i, a in enumerate(sorted((a for a in e.atoms(AppliedUndef, sp.Subs, sp.Derivative) if applied(a) and not a.has(v)), key=sp.default_sort_key))}
    if cst:
        r = _integrate(e.xreplace(cst), v, sec)
        return None if r is None else r.xreplace({b: a for a, b in cst.items()})
    if not e.has(sp.log, sp.exp, sp.sin, sp.cos, sp.tan) and e.is_rational_function(v):
        r = attempt(lambda: rational_integral(e, v), sec)
        if r is not None and attempt(lambda: good_antiderivative(r, e, v), 3, 0) >= .99: return r
    # linear splitting with respect to arbitrary functions
    if e.atoms(AppliedUndef):
        ex = attempt(lambda: sp.expand(e), 2, e)
        c, r = ex.as_independent(v, as_Add=False)
        # u'(v)*g(u) with u an arbitrary function
        for a in ex.atoms(AppliedUndef):
            d = a.diff(v)
            if ex.has(d) and d != 0:
                w = Dummy('w', positive=True)
                q = attempt(lambda: sp.cancel(ex/d), 2)
                if q is not None:
                    q = q.subs(a, w)
                    if not q.has(v):
                        r = _integrate(q, w, sec)
                        if r is not None: return r.subs(w, a)
        if ex.is_Add:
            free = [t for t in ex.args if not t.atoms(AppliedUndef)]
            rest = [t for t in ex.args if t.atoms(AppliedUndef)]
            out = S.Zero
            if free:
                r = _integrate(sp.Add(*free), v, sec)
                if r is None: return None
                out += r
            for t in rest:
                r = _integrate(t, v, sec)
                if r is None:
                    if len(rest) == 1 and not free: return None
                    r = Integral_of(t, v)
                out += r
            return out
        return None
    if e.has(sp.Integral, sp.Derivative): return None
    # abs/sign: a locally constant sign
    sg = [a for a in e.atoms(sp.sign, sp.Abs) if a.has(v)]
    if sg and not e.is_Add:
        e0 = e.replace(lambda a: isinstance(a, sp.Abs), lambda a: a.args[0]).replace(lambda a: isinstance(a, sp.sign), lambda a: S.One)
        if attempt(lambda: const_ratio(e/e0, v), 2, False):
            r = _integrate(e0, v, sec)
            if r is not None: return LC(e/e0)*r
    if sg and all(a.args[0] == v for a in sg):
        w = Dummy('w', positive=True)
        a, b = _integrate(e.subs(v, w), w, sec), _integrate(e.subs(v, -w), w, sec)
        if a is None or b is None: return None
        return pw(v, a.subs(w, v), -b.subs(w, -v))
    if sg:
        ee, back = e, {}
        for a in sg:
            u = a.args[0]
            s = Dummy('s', positive=True)
            ee = ee.subs(sp.Abs(u), s*u).subs(sp.sign(u), s)
            back[s] = sp.sign(u)
        if ee.has(sp.sign, sp.Abs): return None
        r = _integrate(sp.simplify(ee), v, sec)
        if r is None: return None
        r = r.subs(back)
        return r if good_antiderivative(r, e, v) >= .99 else None
    best = None
    def tryit(fn, s):
        nonlocal best
        r = attempt(fn, s)
        if r is None or r.has(sp.Integral, sp.nan, sp.zoo, sp.oo, sp.Piecewise): return None
        g = attempt(lambda: good_antiderivative(r, e, v), 4, 0)
        if g >= .99: return r
        if g > 0 and (best is None or g > best[0]): best = (g, r)
        return None
    cands = [e]
    pe = attempt(lambda: sp.powsimp(sp.expand_log(e)), 1)
    if pe is not None and pe != e: cands.append(pe)
    r = tryit(lambda: elliptic_first_kind(sp.factor(e), v), 4)
    if r is not None: return r
    r = tryit(lambda: binomial_sum(e, v), 4)
    if r is not None: return r
    for q in cands[:1]:
        r = tryit(lambda: fricas_integrate(q, v, min(sec, 6)), min(sec, 7))
        if r is not None: return tidy(r)
    for fn in (lambda: euler_integral(e, v), lambda: binomial_integral(sp.powsimp(sp.factor(e)), v), lambda: beta_integral(sp.factor(e), v)):
        r = tryit(fn, 3)
        if r is not None: return r
    from sympy.integrals.manualintegrate import manualintegrate
    r = tryit(lambda: manualintegrate(e, v), min(1, sec))
    if r is not None: return r
    if time.time() - t0 < sec:
        r = tryit(lambda: sp.integrate(e, v, risch=False), min(2, sec))
        if r is not None: return r
    if best:
        q = e/sp.diff(best[1], v)
        if attempt(lambda: const_ratio(q, v), 3, False): return LC(q)*best[1]
        if best[0] >= .3: return best[1]
    return None

def const_ratio(q, v):
    """q is locally constant in v"""
    q, = concrete([q])
    d = q.diff(v)
    rnd = random.Random(6)
    n = 0
    with mp.workdps(40):
        for t in range(25):
            env = {s: rnd_real(rnd, s) for s in order(q.free_symbols | {v})}
            try: a, b = abs(val(d, env)), abs(val(q, env))
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError, mp.libmp.NoConvergence): continue
            if a > 1e-22*(1 + b): return False
            n += 1
    return n > 5

def tidy(r):
    return r
