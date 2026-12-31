"""Integrals and output language. Rational functions: Hermite reduction and Lazard-Rioboo-Trager (SymPy ratint);
the rest: FriCAS (BSD), Risch-Bronstein-Trager, run as a separate program; SymPy as second choice.
Every antiderivative is differentiated and compared numerically before it is used."""
import os, re, time, select, random
import sympy as sp
import mpmath as mp
from sympy import S, Symbol, Rational, Integer, Function
from ... import clock, fricas
from ...integ import antiderivative
from .evalnum import rsum, ellipf

class Timeout(clock.Timeout):
    pass
limit = clock.limiter(Timeout)

def quiet(fn, sec, default=None):
    try:
        with limit(sec): return fn()
    except Timeout:
        if clock.top() and time.time() >= clock.top() - 0.005: raise
        return default
    except RecursionError: return default
    except Exception as e:
        if os.environ.get('ODE1_DEBUG') == '2': import traceback; print('quiet:', traceback.format_exc()[-400:])
        return default

# ---------------------------------------------------------------- FriCAS
class Fricas:
    def __init__(self): self.p = None
    def start(self):
        self.p = fricas.start(bufsize=0)
        if not self.p: raise RuntimeError('no fricas')
        self.raw(')set messages type off\n)set messages time off\n)set output length 245\n)set break resume\n)set streams calculate 0\n', 20)
    def raw(self, s, sec):
        mark = 'zq%dqz' % random.randrange(10**9)
        self.p.stdin.write((s + '\n"%s"\n' % mark).encode())
        out = b''; end = time.time() + sec
        while True:
            left = end - time.time()
            if left <= 0:
                self.kill(); raise Timeout()
            r, _, _ = select.select([self.p.stdout], [], [], left)
            if not r: continue
            c = os.read(self.p.stdout.fileno(), 65536)
            if not c:
                self.kill(); raise RuntimeError('fricas died')
            out += c
            t = out.decode('utf8', 'replace')
            if t.count('"%s"' % mark) >= 1 and re.search(r'"%s"\s' % mark, t):
                return t.split('"%s"' % mark)[0]
    def kill(self):
        if self.p:
            fricas.stop(self.p)
            self.p = None
    def strings(self, cmd, sec):
        if self.p is None: self.start()
        try:
            t = self.raw(cmd, sec)
        except BaseException:
            self.kill(); raise
        return t
FR = Fricas()

_f2 = {sp.log: 'log', sp.sin: 'sin', sp.cos: 'cos', sp.tan: 'tan', sp.cot: 'cot', sp.sec: 'sec', sp.csc: 'csc',
       sp.asin: 'asin', sp.acos: 'acos', sp.atan: 'atan', sp.acot: 'acot', sp.sinh: 'sinh', sp.cosh: 'cosh', sp.tanh: 'tanh',
       sp.asinh: 'asinh', sp.acosh: 'acosh', sp.atanh: 'atanh', sp.erf: 'erf', sp.Ei: 'Ei', sp.exp: 'exp'}

def to_fricas(e, names):
    if e.is_Integer: return '(%d)' % int(e)
    if e.is_Rational: return '(%d/%d)' % (int(e.p), int(e.q))
    if e is sp.pi: return '%pi'
    if e is sp.E: return '%e'
    if e is sp.I: return '%i'
    if e.is_Symbol:
        if e not in names: names[e] = 'zv%s' % ''.join(chr(97 + int(c)) for c in str(len(names)))
        return names[e]
    if e.is_Add: return '(' + '+'.join(to_fricas(a, names) for a in e.args) + ')'
    if e.is_Mul: return '(' + '*'.join(to_fricas(a, names) for a in e.args) + ')'
    if e.is_Pow:
        if e.base is sp.E: return 'exp(%s)' % to_fricas(e.exp, names)
        return '((%s)^(%s))' % (to_fricas(e.base, names), to_fricas(e.exp, names))
    if type(e) in _f2: return '%s(%s)' % (_f2[type(e)], to_fricas(e.args[0], names))
    raise ValueError('fricas cannot read %s' % type(e))

def from_fricas(s, names):
    s = re.sub(r'\n\s*', '', s)
    s = s.replace('%pi', 'pi').replace('%e', 'E').replace('%i', 'I').replace('pi()', 'pi').replace('^', '**')
    if '%' in s or 'rootOf' in s or 'rootSum' in s or 'operator' in s or 'integral' in s.lower():
        raise ValueError('fricas: ' + s[:80])
    loc = {v: k for k, v in names.items()}
    z = Symbol('z')
    loc.update({'Gamma': lambda a, b=None: sp.gamma(a) if b is None else sp.uppergamma(a, b), 'dilog': lambda u: sp.polylog(2, 1 - u),
                'Ei': sp.Ei, 'li': sp.li, 'Si': sp.Si, 'Ci': sp.Ci, 'erf': sp.erf, 'erfi': sp.erfi, 'pi': sp.pi, 'E': sp.E, 'I': sp.I,
                'fresnelS': sp.fresnels, 'fresnelC': sp.fresnelc, 'nthRoot': lambda a, n: a ** (S.One / n),
                'ellipticF': lambda a, m: ellipf(sp.asin(a), m)})
    r = sp.sympify(s, locals=loc)
    if r.atoms(sp.core.function.AppliedUndef) - set(): raise ValueError('fricas function ' + s[:80])
    return r

def fricas_eval(cmds, names, sec):
    """run commands, the last one must give a string (InputForm)"""
    t = FR.strings(cmds, sec)
    m = re.findall(r'\(\d+\)\s*"((?:[^"]|\n)*)"', t)
    return [from_fricas(u, names) for u in m], t

def fricas_int(f, v, sec=8):
    if fricas.paused(): return None
    names = {}
    s = to_fricas(f, names); to_fricas(v, names)
    cmd = 'zr := integrate(%s, %s);\nunparse((zr)::Expression(Integer)::InputForm)' % (s, names[v])
    if '%i' in s: cmd = cmd.replace('Expression(Integer)', 'Expression(Complex(Integer))')
    r, raw = fricas_eval(cmd, names, sec)
    if not r:
        cmd2 = 'unparse((zr.1)::InputForm)'
        r, raw = fricas_eval(cmd2, names, sec)
    return r[0] if r else None

# ---------------------------------------------------------------- numeric check of an antiderivative
_mods = ['mpmath']
def num(e, syms):
    from .evalnum import lam
    return lam(e, syms)

def check_int(F, f, v, n=6):
    """dF/dv = f at random points, real points preferred, complex accepted when f is not real"""
    pars = sorted((F.free_symbols | f.free_symbols) - {v}, key=str)
    try:
        dF = sp.diff(F, v)
        if dF.has(sp.Derivative, sp.Subs) and not f.has(sp.core.function.AppliedUndef): return False
        a = num(dF, [v] + pars); b = num(f, [v] + pars)
    except Exception:
        return False
    ok = bad = 0
    rnd = random.Random(5)
    with mp.workdps(30):
        for k in range(4 * n):
            pv = [mp.mpf(rnd.randint(200, 2500)) / 997 * (1 if k % 3 else -1) for _ in pars]
            r = [0.3, 1, 3, 8][k % 4]
            z = mp.mpf(rnd.uniform(-r, r))
            try:
                p = a(z, *pv); q = b(z, *pv)
                if not (mp.isfinite(p) and mp.isfinite(q)): continue
                if q == 0 and p == 0: continue
                if abs(p - q) <= mp.mpf(10) ** -18 * (abs(p) + abs(q)): ok += 1
                else: bad += 1
            except (ZeroDivisionError, ValueError, OverflowError, TypeError, mp.mp.NoConvergence): continue
            except Exception: continue
            if bad > 2 and ok == 0: return False
            if ok >= n and bad == 0: return True
    return ok >= 3 and bad == 0

def ratint_own(f, v):
    """partial fractions over the given field; factors of degree 1 and 2 in closed form, higher ones as a sum over the roots
    (residue N/D' at each simple root, Bronstein 2005, ch. 2). None if a higher factor is multiple"""
    n, d = sp.fraction(sp.cancel(sp.together(f)))
    q, r = sp.div(sp.Poly(n, v), sp.Poly(d, v))
    tot = sp.integrate(q.as_expr(), v)
    c, fl = sp.factor_list(d, v)
    if any(sp.degree(p, v) > 2 and k > 1 for p, k in fl): return None
    big = [p for p, k in fl if sp.degree(p, v) > 2]
    rest = S.One * c
    for p, k in fl:
        if sp.degree(p, v) <= 2: rest *= p ** k
    r = r.as_expr()
    dd = sp.Poly(d, v); dp = dd.diff(v)
    t = sp.Symbol('_t')
    R = r
    for p in big:
        P = sp.Poly(p, v)
        res = (sp.rem(sp.Poly(r, v), P).as_expr() / sp.rem(dp, P).as_expr()).subs(v, t)
        res = sp.cancel(res)
        if not res.has(t): tot += res * sp.log(p); continue
        tot += rsum(p.subs(v, t), t, res * sp.log(v - t))
    if big:
        # the part over the remaining factors: r/d = A/rest + B/prod(big)
        Bp = sp.Mul(*big)
        s, tt, g = sp.gcdex(sp.Poly(Bp, v), sp.Poly(rest, v))
        if sp.degree(rest, v) <= 0: return tot
        A = sp.rem(sp.Poly(r, v) * s, sp.Poly(rest, v)).as_expr() / g.as_expr()
        f2 = sp.cancel(A / rest)
    else: f2 = sp.cancel(r / d)
    if f2 == 0: return tot
    for a in sp.Add.make_args(sp.apart(f2, v)):
        nn, de = sp.fraction(sp.together(a))
        b, k = sp.factor(de).as_independent(v, as_Add=False)[1].as_base_exp()
        if sp.degree(b, v) == 1: tot += sp.integrate(a, v); continue
        if k != 1: return None
        co = de / b if not sp.cancel(de / b).has(v) else None
        P = sp.Poly(b, v); A2, B2, C2 = P.all_coeffs(); e, h = (sp.Poly(nn / sp.cancel(de / b), v).all_coeffs() if sp.degree(nn, v) == 1 else [S.Zero, nn / sp.cancel(de / b)])
        D = sp.factor(4 * A2 * C2 - B2 ** 2)
        tot += e / (2 * A2) * sp.log(b)
        k0 = sp.simplify(h - e * B2 / (2 * A2))
        if k0 != 0:
            if D.is_negative:
                s = sp.sqrt(-D); tot += k0 / s * sp.log((2 * A2 * v + B2 - s) / (2 * A2 * v + B2 + s))
            else:
                s = sp.sqrt(D); tot += k0 * 2 / s * sp.atan((2 * A2 * v + B2) / s)
    return tot

def ratint(f, v):
    f = sp.cancel(sp.together(f))
    from sympy.integrals.rationaltools import ratint as R
    return R(f, v, real=None)

def _radsub(f, v):
    """integrals with radicals of v only: v = t^q"""
    qs = [p.exp.q for p in f.atoms(sp.Pow) if p.exp.is_Rational and not p.exp.is_Integer and p.base == v]
    if not qs: return None
    q = sp.ilcm(1, *qs); t = sp.Dummy('t', positive=True)
    g = sp.powdenest(f.subs(v, t ** q), force=True) * q * t ** (q - 1)
    return sp.simplify(g) if not g.is_rational_function(t) else g, t, v ** Rational(1, q)

_cache = {}
def integrate(f, v, sec=10):
    """closed form antiderivative or None; Integral only over arbitrary functions"""
    f = sp.sympify(f)
    if f == 0: return S.Zero
    if not f.has(v): return f * v
    key = (f, v)
    if key in _cache: return _cache[key]
    r = antiderivative(f, v, sec, who='classes'); r = r[0].expr if r else None
    _cache[key] = r
    return r

def _good(F, f, v):
    return F is not None and not F.has(sp.Integral, sp.nan, sp.zoo, sp.oo, sp.Piecewise, sp.meijerg, sp.Limit) and quiet(lambda: check_int(F, f, v), 5, False)

def _integrate(f, v, sec):
    t0 = time.time()
    if f.is_Add or f.is_Mul:
        c, g = f.as_independent(v, as_Add=False)
        if c != 1 and g.has(v):
            r = integrate(g, v, sec); return None if r is None else c * r
    if f.has(sp.core.function.AppliedUndef):
        g = sp.expand(f)
        if any(a.has(v) for a in f.atoms(sp.core.function.AppliedUndef)):
            r = quiet(lambda: sp.integrate(g, v), 1)
            if r is not None and not r.has(sp.Integral) and _undef_ok(r, f, v): return r
            # split off what has no arbitrary function
            tot = S.Zero; rest = S.Zero
            for a in sp.Add.make_args(g):
                if any(b.has(v) for b in a.atoms(sp.core.function.AppliedUndef)): rest += a
                else:
                    q = integrate(a, v, sec)
                    if q is None: return None
                    tot += q
            return tot + sp.Integral(rest, v)
    if f.is_rational_function(v):
        r = quiet(lambda: ratint_own(f, v), min(sec, 5))
        if _good(r, f, v): return r
        r = quiet(lambda: ratint(f, v), min(sec, 5))
        if _good(r, f, v): return r
    r = quiet(lambda: fricas_int(f, v, min(sec, 8)), min(sec, 8) + 1)
    if _good(r, f, v): return r
    if r is not None and any(not p.exp.is_Integer for p in f.atoms(sp.Pow)) and not r.has(sp.Integral):
        # right up to a sign that changes between intervals: the quotient f/F' is locally constant
        r2 = quiet(lambda: r * f / sp.diff(r, v), 1)
        if _good(r2, f, v): return r2
    if time.time() - t0 < sec:
        h = quiet(lambda: _radsub(f, v), 2)
        if h:
            g, t, back = h
            tt = Symbol('_rt')
            r = _integrate(g.subs(t, tt), tt, max(1, sec - (time.time() - t0)))
            if r is not None:
                r = r.subs(tt, back)
                if _good(r, f, v): return r
    from .special import elliptic_int, power_exp_int, two_point_int
    for h in (power_exp_int, two_point_int, elliptic_int):
        r = quiet(lambda: h(f, v), 4)
        if _good(r, f, v): return r
    left = sec - (time.time() - t0)
    if left > 0.5:
        g = sp.expand(f)
        if g.is_Add and len(g.args) < 12:
            tot = S.Zero
            for a in g.args:
                q = quiet(lambda: fricas_int(a, v, 3), 4)
                if q is None or not _good(q, a, v):
                    q = quiet(lambda: sp.integrate(a, v), min(1.5, left))
                    if not _good(q, a, v): tot = None; break
                tot += q
            if tot is not None and _good(tot, f, v): return tot
        r = quiet(lambda: sp.integrate(f, v), min(2, max(0.5, sec - (time.time() - t0))))
        if _good(r, f, v): return r
    return None

def _undef_ok(r, f, v):
    return sp.simplify(sp.diff(r, v) - f) == 0
