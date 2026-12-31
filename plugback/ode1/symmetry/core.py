"""Expression language of SPEC <-> SymPy, numeric evaluation, second-order jets.
All variables and parameters are real symbols, so sqrt(x^2) becomes abs(x) and is right on the whole real line."""
import random, time
import sympy as sp
import mpmath as mp
import flint
from ... import clock
from sympy import S, Symbol, Function, Dummy, Integer, Rational

flint.ctx.prec = 200

# ---------------------------------------------------------------- time
class Timeout(BaseException):
    pass

_dead = [time.time() + 1e9]
limit = clock.limiter(Timeout)          # stops the body after sec seconds with Timeout

def set_deadline(sec):
    _dead[0] = time.time() + sec

def left():
    return _dead[0] - time.time()

def attempt(fn, sec, default=None):
    """fn() with a time limit; default on failure. The overall deadline is passed on."""
    try:
        with limit(sec):
            return fn()
    except Timeout:
        if left() <= 0.05:
            raise
        return default
    except (RecursionError, MemoryError):
        return default
    except Exception:
        return default

# ---------------------------------------------------------------- own heads
class rootsum(Function):
    """sum of expr(t) over the roots of poly(t); args (poly, t, expr)"""
    nargs = 3
    @classmethod
    def eval(cls, p, t, e):
        return None
    def _eval_derivative(self, v):
        p, t, e = self.args
        if v == t or p.has(v):
            return sp.nan
        d = e.diff(v)
        return S.Zero if d == 0 else rootsum(p, t, d)
    def _eval_subs(self, old, new):
        p, t, e = self.args
        if old == t:
            return self
    @property
    def free_symbols(self):
        p, t, e = self.args
        return (p.free_symbols | e.free_symbols) - {t}

class pw(Function):
    """pw(sx, x, a, b): a if sx*x>0 else b with sx=1 (locally constant choice)"""
    nargs = 3
    def _eval_derivative(self, v):
        c, a, b = self.args
        return pw(c, a.diff(v), b.diff(v))

class Sgn(Function):
    """sign of the real part: a locally constant factor"""
    nargs = 1
    def _eval_derivative(self, v):
        return S.Zero

class LC(Function):
    """a locally constant expression, printed as it is; its derivative is 0 by construction (checked numerically where it is made)"""
    nargs = 1
    def _eval_derivative(self, v):
        return S.Zero

class rootof(Function):
    """rootof(poly, t, k): real roots first, ascending, then complex by real and imaginary part (SPEC); constant coefficients only"""
    nargs = 3
    def _eval_derivative(self, v):
        return sp.nan if self.args[0].has(v) and self.args[1] != v else S.Zero
    def _eval_subs(self, old, new):
        if old == self.args[1]: return self
    @property
    def free_symbols(self):
        return self.args[0].free_symbols - {self.args[1]}

def ordered_roots(cs):
    r = [mp.mpc(z) for z in mp.polyroots(cs, maxsteps=300, extraprec=2*mp.mp.prec)]
    eps = mp.mpf(10)**(-mp.mp.dps//2)
    re_ = sorted(z.real for z in r if abs(z.imag) <= eps*(1 + abs(z)))
    co = sorted((z for z in r if abs(z.imag) > eps*(1 + abs(z))), key=lambda z: (mp.nstr(z.real, 12, strip_zeros=False) and round(float(z.real), 10), z.imag))
    return re_ + co

# ---------------------------------------------------------------- parser
_F1 = dict(exp=sp.exp, log=sp.log, sqrt=sp.sqrt, sin=sp.sin, cos=sp.cos, tan=sp.tan, cot=sp.cot, sec=sp.sec, csc=sp.csc,
           sinh=sp.sinh, cosh=sp.cosh, tanh=sp.tanh, coth=sp.coth, sech=sp.sech, csch=sp.csch,
           asin=sp.asin, acos=sp.acos, atan=sp.atan, abs=sp.Abs, sign=sp.sign, gamma=sp.gamma, loggamma=sp.loggamma,
           asinh=sp.asinh, acosh=sp.acosh, atanh=sp.atanh,
           acot=lambda z: sp.atan(1/z), acoth=lambda z: sp.atanh(1/z), asec=lambda z: sp.acos(1/z), acsc=lambda z: sp.asin(1/z),
           asech=lambda z: sp.acosh(1/z), acsch=lambda z: sp.asinh(1/z), atan2=sp.atan2,
           erf=sp.erf, erfc=sp.erfc, erfi=sp.erfi, fresnels=sp.fresnels, fresnelc=sp.fresnelc, Ei=sp.Ei, li=sp.li, Si=sp.Si, Ci=sp.Ci,
           Shi=sp.Shi, Chi=sp.Chi, expint=sp.expint, polylog=sp.polylog, zeta=sp.zeta,
           uppergamma=sp.uppergamma, lowergamma=sp.lowergamma,
           besselj=sp.besselj, bessely=sp.bessely, besseli=sp.besseli, besselk=sp.besselk,
           airyai=sp.airyai, airybi=sp.airybi, airyaiprime=sp.airyaiprime, airybiprime=sp.airybiprime,
           ellipk=sp.elliptic_k, ellipe=sp.elliptic_e, ellipf=sp.elliptic_f, ellipeinc=sp.elliptic_e, ellippiinc=lambda n, p, m: sp.elliptic_pi(n, p, m),
           hyp2f1=lambda a, b, c, z: sp.hyper((a, b), (c,), z), hyp1f1=lambda a, b, z: sp.hyper((a,), (b,), z), hyp0f1=lambda b, z: sp.hyper((), (b,), z))

def lambertw(*a):
    return sp.LambertW(a[0]) if len(a) == 1 else sp.LambertW(a[1], a[0])
_F1['lambertw'] = lambertw

class Unparsable(Exception):
    pass

class Parser:
    def __init__(self, names, funcs, consts=None):
        """names: name -> sympy object; funcs: name -> callable(args)"""
        self.names = names
        self.funcs = funcs

    def parse(self, s):
        import re
        self.t = re.findall(r'\d+\.\d+|\d+|[A-Za-z_%][A-Za-z_0-9%]*|\*\*|!=|<=|>=|\S', s) + ['$']
        self.i = 0
        e = self.sum()
        if self.t[self.i] == '=':
            self.i += 1
            e = e - self.sum()
        if self.t[self.i] != '$':
            raise Unparsable(s[:80] + ' at ' + self.t[self.i])
        return e

    def pop(self, c=None):
        t = self.t[self.i]
        if c and t != c:
            raise Unparsable('wanted %s got %s' % (c, t))
        self.i += 1
        return t

    def sum(self):
        if self.t[self.i] == '+':
            self.i += 1
        e = self.prod()
        terms = [e]
        while self.t[self.i] in '+-':
            o = self.pop()
            r = self.prod()
            terms.append(r if o == '+' else -r)
        return sp.Add(*terms)

    def prod(self):
        e = self.unary()
        while self.t[self.i] in ('*', '/'):
            o = self.pop()
            r = self.unary()
            e = e*r if o == '*' else e/r
        return e

    def unary(self):
        if self.t[self.i] == '-':
            self.i += 1
            return -self.unary()
        if self.t[self.i] == '+':
            self.i += 1
            return self.unary()
        return self.power()

    def power(self):
        b = self.atom()
        if self.t[self.i] in ('^', '**'):
            self.i += 1
            e = self.unary()
            if b == sp.E:
                return sp.exp(e)
            return b**e
        return b

    def atom(self):
        t = self.pop()
        if t == '(':
            e = self.sum()
            self.pop(')')
            return e
        if t[0].isdigit():
            return Rational(t)
        if self.t[self.i] == '(':
            self.i += 1
            a = []
            if self.t[self.i] != ')':
                a.append(self.arg())
                while self.t[self.i] == ',':
                    self.i += 1
                    a.append(self.arg())
            self.pop(')')
            if t in self.funcs:
                return self.funcs[t](*a)
            if t in _F1:
                return _F1[t](*a)
            raise Unparsable('function ' + t)
        if t in self.names:
            return self.names[t]
        if t in ('$', ')', ',', '='):
            raise Unparsable(t)
        s = Symbol(t, real=True)
        self.names[t] = s
        return s

    def arg(self):
        return self.sum()

class Problem:
    """F(x,y,p)=0 with p=y'"""
    pass

def shift_trig(e):
    """sin(u + c) with a rational multiple c of pi, written with sin(u) and cos(u)"""
    m = {}
    for a in e.atoms(sp.sin, sp.cos):
        u = a.args[0]
        c = sum((t for t in sp.Add.make_args(u) if t.is_number and (t/sp.pi).is_Rational), S.Zero)
        if c != 0 and c != u:
            w = u - c
            m[a] = sp.sin(w)*sp.cos(c) + sp.cos(w)*sp.sin(c) if isinstance(a, sp.sin) else sp.cos(w)*sp.cos(c) - sp.sin(w)*sp.sin(c)
    return sp.expand(e.xreplace(m)) if m else e

def read_problem(pr):
    P = Problem()
    vn, fn = pr['variable'], pr['function']
    x, y, p = Symbol(vn, real=True), Symbol(fn + '_', real=True), Symbol('p_', real=True)
    P.x, P.y, P.p, P.vn, P.fn = x, y, p, vn, fn
    P.arb = {}
    names = {vn: x, 'pi': sp.pi, 'E': sp.E, 'I': sp.I, 'EulerGamma': sp.EulerGamma, 'Catalan': sp.Catalan}
    yy = Dummy('yy')
    funcs = {}
    def F(*a):
        if a != (x,):
            raise Unparsable('delay')
        return yy
    funcs[fn] = F
    for n in pr.get('functions') or []:
        if n == fn:
            continue
        P.arb[n] = Function(n, real=True)
        funcs[n] = P.arb[n]
    def diff(e, *v):
        n = 1
        if len(v) == 2 and v[1].is_Integer:
            n = int(v[1])
        else:
            n = len(v)
            if any(w != x for w in v):
                raise Unparsable('diff')
        if v[0] != x:
            raise Unparsable('diff')
        if e == yy:
            if n != 1:
                raise Unparsable('order')
            return p
        if e.has(yy):
            return e.diff(yy)*p + e.diff(x) if n == 1 else 1/0
        return e.diff(x, n)
    funcs['diff'] = diff
    e = Parser(names, funcs).parse(pr['equation'])
    P.F = shift_trig(e.subs(yy, y))
    if not P.F.has(p) or not P.F.has(y) and False:
        raise Unparsable('no derivative')
    P.params = sorted(P.F.free_symbols - {x, y, p}, key=str)
    return P

# ---------------------------------------------------------------- printer
_NAMES = {'Abs': 'abs', 'elliptic_k': 'ellipk', 'elliptic_f': 'ellipf', 'LambertW': 'lambertw'}

class Unprintable(Exception):
    pass

def order(syms):
    """symbols in a fixed order, so that the test points do not depend on the hash seed"""
    return sorted(syms, key=lambda s: (s.name, getattr(s, 'dummy_index', 0)))

_xi = sp.Dummy('xi', real=True)
def canon(e):
    """one form for every derivative of an arbitrary function: f'(symbol) as Derivative, f'(other) as Subs"""
    m = {}
    for a in e.atoms(sp.Derivative, sp.Subs):
        w = applied(a)
        if w is None: continue
        f = sp.Function(w[0], real=True)
        u = w[2]
        b = f(u) if w[1] == 0 else sp.Derivative(f(u), (u, w[1])) if u.is_Symbol else sp.Subs(sp.Derivative(f(_xi), (_xi, w[1])), _xi, u)
        if b != a: m[a] = b
    return e.xreplace(m) if m else e

def show(e, ren):
    """SymPy -> SPEC text; ren: symbol -> text"""
    def par(a, lvl):
        s, l = go(a)
        return s if l >= lvl else '(' + s + ')'
    # levels: 0 sum, 1 product, 2 unary/neg, 3 power, 4 atom
    def go(a):
        if a in ren:
            return ren[a], 4
        if a.is_Integer:
            return (str(a), 4) if a >= 0 else (str(a), 0)
        if a.is_Rational:
            return '%d/%d' % (a.p, a.q), (1 if a.p >= 0 else 0)
        if a is sp.pi: return 'pi', 4
        if a is sp.E: return 'E', 4
        if a is sp.I: return 'I', 4
        if a is sp.EulerGamma: return 'EulerGamma', 4
        if a is sp.Catalan: return 'Catalan', 4
        if a.is_Symbol: return a.name, 4
        if a.is_Add:
            out = ''
            for t in a.args:
                s, l = go(t)
                if l < 1 and not s.startswith('-'):
                    s = '(' + s + ')'
                if out and not s.startswith('-'):
                    out += ' + ' + s
                elif out:
                    out += ' - ' + s[1:] if t.could_extract_minus_sign() and l != 0 else ' + (' + s + ')'
                else:
                    out = s if not (s.startswith('-') and l == 0 and t.is_Add) else '(' + s + ')'
            return out, 0
        if a.is_Mul:
            num, den = [], []
            c, r = a.as_coeff_Mul()
            neg = False
            if c.is_Rational:
                if c < 0:
                    neg = True
                    c = -c
                if c.p != 1: num.append(str(c.p))
                if c.q != 1: den.append(str(c.q))
            else:
                r = a
            for t in sp.Mul.make_args(r):
                if t.is_Pow and t.exp.is_Rational and t.exp < 0:
                    den.append(par(1/t, 3))
                else:
                    num.append(par(t, 3))
            s = '*'.join(num) or '1'
            if den:
                s += '/' + (den[0] if len(den) == 1 else '(' + '*'.join(den) + ')')
            return ('-' + s, 0.5) if neg else (s, 1)
        if isinstance(a, sp.exp):
            return 'exp(' + go(a.args[0])[0] + ')', 4
        if a.is_Pow:
            if a.exp == S.Half:
                return 'sqrt(' + go(a.base)[0] + ')', 4
            if a.exp.is_Rational and a.exp < 0:
                return '1/' + par(1/a, 3), 1
            return par(a.base, 4) + '^' + par(a.exp, 4), 3
        if isinstance(a, rootsum):
            pl, t, ex = a.args
            return 'rootsum(' + ', '.join(go(z)[0] for z in a.args) + ')', 4
        if isinstance(a, pw):
            c, u, v = a.args
            return 'piecewise(%s, %s > 0, %s)' % (go(u)[0], go(c)[0] if c.is_Symbol or c in ren else 're(' + go(c)[0] + ')', go(v)[0]), 4
        if isinstance(a, LC):
            return go(a.args[0])
        if isinstance(a, Sgn):
            return 'sign(re(' + go(a.args[0])[0] + '))', 4
        if isinstance(a, rootof):
            return 'rootof(' + ', '.join(go(z)[0] for z in a.args) + ')', 4
        if isinstance(a, sp.Integral):
            if len(a.limits) != 1:
                raise Unprintable('int')
            l = a.limits[0]
            if len(l) == 1:
                return 'Integral(%s, %s)' % (go(a.function)[0], go(l[0])[0]), 4
            return 'Integral(%s, (%s))' % (go(a.function)[0], ', '.join(go(z)[0] for z in l)), 4
        if isinstance(a, sp.Derivative):
            f = a.expr
            n = sum(c for _, c in a.variable_count)
            vs = {v for v, _ in a.variable_count}
            if len(vs) != 1:
                raise Unprintable('mixed')
            v = vs.pop()
            return ('diff(%s,%s)' % (go(f)[0], go(v)[0]) if n == 1 else 'diff(%s,%s,%d)' % (go(f)[0], go(v)[0], n)), 4
        if isinstance(a, sp.hyper):
            ap, bq, z = a.args
            nm = {(2, 1): 'hyp2f1', (1, 1): 'hyp1f1', (0, 1): 'hyp0f1'}.get((len(ap), len(bq)))
            if nm:
                return nm + '(' + ', '.join(go(q)[0] for q in list(ap) + list(bq) + [z]) + ')', 4
            return 'hyper([%s],[%s],%s)' % (','.join(go(q)[0] for q in ap), ','.join(go(q)[0] for q in bq), go(z)[0]), 4
        if isinstance(a, sp.elliptic_e):
            return ('ellipe(' if len(a.args) == 1 else 'ellipeinc(') + ', '.join(go(q)[0] for q in a.args) + ')', 4
        if isinstance(a, sp.elliptic_pi):
            return ('ellippi(' if len(a.args) == 2 else 'ellippiinc(') + ', '.join(go(q)[0] for q in a.args) + ')', 4
        if isinstance(a, sp.LambertW):
            q = a.args
            return 'lambertw(' + (go(q[0])[0] if len(q) == 1 else go(q[1])[0] + ', ' + go(q[0])[0]) + ')', 4
        if a.is_Function:
            n = a.func.__name__
            n = _NAMES.get(n, n)
            if n in _F1 or isinstance(a, sp.core.function.AppliedUndef):
                return n + '(' + ', '.join(go(q)[0] for q in a.args) + ')', 4
        if isinstance(a, (sp.floor, sp.ceiling, sp.re, sp.im, sp.atan2, sp.Abs, sp.sign)):
            return '%s(%s)' % ({'Abs': 'abs'}.get(a.func.__name__, a.func.__name__), ', '.join(go(t)[0] for t in a.args)), 4
        raise Unprintable(str(a)[:60])
    return go(e)[0]

# ---------------------------------------------------------------- numeric value (mpmath)
class Bad(Exception):
    pass

_fun = {}
def fun_index(name):
    return _fun.setdefault(name, len(_fun) + 1)

def fun_value(name, n, z, sin, cos, num):
    """n-th derivative at z of the fixed generic function that stands for an arbitrary one in numeric tests"""
    if name.endswith('mm') and len(name) > 2:              # mirrored function f(-x), see explicit.mirrored
        return (-1)**n*fun_value(name[:-2], n, -z, sin, cos, num)
    k = fun_index(name)
    a, b = num(3 + k, 5 + k), num(k, 7)
    t = a*z + b
    s = (sin(t), cos(t), -sin(t), -cos(t))[n % 4]*a**n*num(4, 5)
    return num(4 + k, 7) + s + z*num(1, 5 + k) if n == 0 else s + num(1, 5 + k) if n == 1 else s

def applied(a):
    """(name, order, argument) of f(u), Derivative(f(x), (x, n)), Subs(Derivative(f(xi), xi), xi, u); None otherwise"""
    from sympy.core.function import AppliedUndef
    if isinstance(a, AppliedUndef): return (a.func.__name__, 0, a.args[0]) if len(a.args) == 1 else None
    if isinstance(a, sp.Derivative):
        f = a.expr
        if isinstance(f, AppliedUndef) and len(f.args) == 1 and len(a.variable_count) == 1 and f.args[0] == a.variable_count[0][0]:
            return f.func.__name__, int(a.variable_count[0][1]), f.args[0]
        return None
    if isinstance(a, sp.Subs):
        r = applied(a.expr)
        if r and len(a.variables) == 1 and r[2] == a.variables[0]: return r[0], r[1], a.point[0]
    return None

_M = {'exp': mp.exp, 'log': mp.log, 'sin': mp.sin, 'cos': mp.cos, 'tan': mp.tan, 'cot': mp.cot, 'sec': mp.sec, 'csc': mp.csc,
      'sinh': mp.sinh, 'cosh': mp.cosh, 'tanh': mp.tanh, 'coth': mp.coth, 'sech': mp.sech, 'csch': mp.csch, 'asin': mp.asin, 'acos': mp.acos,
      'atan': mp.atan, 'asinh': mp.asinh, 'acosh': mp.acosh, 'atanh': mp.atanh, 'Abs': abs, 'gamma': mp.gamma,
      'loggamma': mp.loggamma, 'erf': mp.erf, 'erfc': mp.erfc, 'erfi': mp.erfi, 'Ei': mp.ei, 'li': mp.li, 'Si': mp.si, 'Ci': mp.ci, 'Shi': mp.shi, 'Chi': mp.chi,
      'fresnels': mp.fresnels, 'fresnelc': mp.fresnelc, 'expint': mp.expint, 'polylog': mp.polylog, 'uppergamma': lambda a, z: mp.gammainc(a, z), 'lowergamma': lambda a, z: mp.gammainc(a, 0, z),
      'besselj': mp.besselj, 'bessely': mp.bessely, 'besseli': mp.besseli, 'besselk': mp.besselk, 'airyai': mp.airyai, 'airybi': mp.airybi,
      'airyaiprime': lambda z: mp.airyai(z, derivative=1), 'airybiprime': lambda z: mp.airybi(z, derivative=1),
      'elliptic_k': mp.ellipk, 'elliptic_f': mp.ellipf, 'zeta': mp.zeta, 'polygamma': mp.polygamma, 'digamma': mp.digamma}

_T = {}                 # the shared table of special functions, for names that _M does not know

def _real(v):
    if isinstance(v, mp.mpc):
        if abs(v.imag) > mp.mpf(10)**(-mp.mp.dps//2)*(1 + abs(v.real)):
            raise Bad('order')
        return v.real
    return v

def val(e, env):
    """value of e at env (symbol -> mpf/mpc), principal branches"""
    memo = {}
    def go(a):
        if a in env:
            return env[a]
        r = memo.get(a)
        if r is None:
            r = memo[a] = go1(a)
        return r
    def go1(a):
        if a.is_Integer: return mp.mpf(int(a))
        if a.is_Rational: return mp.mpf(a.p)/a.q
        if a is sp.pi: return +mp.pi
        if a is sp.E: return +mp.e
        if a is sp.I: return mp.mpc(0, 1)
        if a is sp.EulerGamma: return +mp.euler
        if a is sp.Catalan: return +mp.catalan
        if a.is_Add: return mp.fsum(go(t) for t in a.args)
        if a.is_Mul:
            r = mp.mpf(1)
            for t in a.args: r = r*go(t)
            return r
        if a.is_Pow:
            b, ex = go(a.base), a.exp
            if ex.is_Integer:
                if b == 0 and ex < 0: raise Bad('0^-')
                return b**int(ex)
            if ex == S.Half: return mp.sqrt(b)
            x = go(ex)
            if b == 0: raise Bad('0^')
            if isinstance(b, mp.mpc) and b.imag == 0: b = b.real
            return mp.exp(x*mp.log(b))
        if isinstance(a, sp.sign):
            v = _real(go(a.args[0]))
            return mp.mpf(1 if v > 0 else -1 if v < 0 else 0)
        if isinstance(a, LC): return go(a.args[0])
        if isinstance(a, Sgn):
            v = mp.re(go(a.args[0]))
            return mp.mpf(1 if v > 0 else -1 if v < 0 else 0)
        if isinstance(a, rootof):
            return ordered_roots([go(c) for c in sp.Poly(a.args[0], a.args[1]).all_coeffs()])[int(a.args[2])]
        if isinstance(a, sp.Heaviside) or isinstance(a, sp.DiracDelta):
            return mp.mpf(0)
        if isinstance(a, pw):
            return go(a.args[1]) if mp.re(go(a.args[0])) > 0 else go(a.args[2])
        if isinstance(a, sp.hyper):
            return mp.hyper([go(q) for q in a.args[0]], [go(q) for q in a.args[1]], go(a.args[2]))
        if isinstance(a, sp.elliptic_e): return mp.ellipe(*[go(q) for q in a.args])
        if isinstance(a, sp.elliptic_pi): return mp.ellippi(*[go(q) for q in a.args])
        if isinstance(a, sp.LambertW):
            q = [go(z) for z in a.args]
            return mp.lambertw(q[0], int(q[1]) if len(q) > 1 else 0)
        if isinstance(a, rootsum):
            pl, t, ex = a.args
            cs = [go(c) for c in sp.Poly(pl, t).all_coeffs()]
            rts = mp.polyroots(cs, maxsteps=200, extraprec=mp.mp.prec)
            tot = mp.mpf(0)
            for z in rts:
                tot += val(ex, {**env, t: z})
            return tot
        if isinstance(a, sp.Integral):
            l = a.limits[0]
            if len(l) == 3: lo, hi = go(l[1]), go(l[2])
            elif len(l) == 1: lo, hi = mp.mpf('1.03'), go(l[0])
            else: raise Bad('lim')
            v = l[0]
            n = min(40, int(abs(hi - lo)/2) + 1)
            with mp.workdps(min(mp.mp.dps, 45)):
                r = mp.quad(lambda q: val(a.function, {**env, v: q}), mp.linspace(lo, hi, n + 1))
            return r
        if isinstance(a, sp.exp): return mp.exp(go(a.args[0]))
        w = applied(a)
        if w: return fun_value(w[0], w[1], go(w[2]), mp.sin, mp.cos, lambda p, q: mp.mpf(p)/q)
        if isinstance(a, sp.Subs): return val(a.expr, {**env, **{v: go(q) for v, q in zip(a.variables, a.point)}})
        if isinstance(a, sp.Derivative): return val(a.doit(), env)
        f = _M.get(a.func.__name__)
        if f is None:
            from ...nums import table
            if not _T: _T.update(table(mp.mp))
            f = _T.get(a.func.__name__)
        if f is None: raise Bad(a.func.__name__)
        return f(*[go(q) for q in a.args])
    r = go(e)
    if not mp.isfinite(r):
        raise Bad('inf')
    return r

def is_zero(v, scale=1, digits=None):
    d = digits or mp.mp.dps - 12
    return abs(v) <= mp.mpf(10)**(-d)*(abs(scale) + mp.mpf(10)**-20)

# ---------------------------------------------------------------- jets of order 2 in (x, y) over acb
acb = flint.acb
class Jet:
    __slots__ = ('c',)
    def __init__(s, c): s.c = c              # value, x, y, xx, xy, yy (Taylor derivatives, not divided)
    def __add__(s, o): return Jet([a + b for a, b in zip(s.c, o.c)])
    def __mul__(s, o):
        a, b = s.c, o.c
        return Jet([a[0]*b[0], a[0]*b[1] + a[1]*b[0], a[0]*b[2] + a[2]*b[0], a[0]*b[3] + 2*a[1]*b[1] + a[3]*b[0],
                    a[0]*b[4] + a[1]*b[2] + a[2]*b[1] + a[4]*b[0], a[0]*b[5] + 2*a[2]*b[2] + a[5]*b[0]])
    def fun(s, f0, f1, f2):
        a = s.c
        return Jet([f0, f1*a[1], f1*a[2], f1*a[3] + f2*a[1]*a[1], f1*a[4] + f2*a[1]*a[2], f1*a[5] + f2*a[2]*a[2]])

def _jf(n, z):
    o = acb(1)
    if n == 'exp': e = z.exp(); return e, e, e
    if n == 'log': return z.log(), 1/z, -1/(z*z)
    if n == 'sin': a, b = z.sin(), z.cos(); return a, b, -a
    if n == 'cos': a, b = z.sin(), z.cos(); return b, -a, -b
    if n == 'tan': t = z.tan(); return t, 1 + t*t, 2*t*(1 + t*t)
    if n == 'cot': t = z.cot(); return t, -1 - t*t, 2*t*(1 + t*t)
    if n == 'sec': c, t = 1/z.cos(), z.tan(); return c, c*t, c*(2*t*t + 1)
    if n == 'csc': c, t = 1/z.sin(), z.cot(); return c, -c*t, c*(2*t*t + 1)
    if n == 'sinh': a, b = z.sinh(), z.cosh(); return a, b, a
    if n == 'cosh': a, b = z.sinh(), z.cosh(); return b, a, b
    if n == 'tanh': t = z.tanh(); return t, 1 - t*t, -2*t*(1 - t*t)
    if n == 'coth': t = 1/z.tanh(); return t, 1 - t*t, -2*t*(1 - t*t)
    if n == 'sech': c, t = 1/z.cosh(), z.tanh(); return c, -c*t, c*(2*t*t - 1)
    if n == 'csch': c, t = 1/z.sinh(), 1/z.tanh(); return c, -c*t, c*(2*t*t - 1)
    if n == 'atan': d = 1/(1 + z*z); return z.atan(), d, -2*z*d*d
    if n == 'asin': d = 1/(1 - z*z); q = d.sqrt(); return z.asin(), q, z*q*d
    if n == 'acos': d = 1/(1 - z*z); q = d.sqrt(); return z.acos(), -q, -z*q*d
    if n == 'asinh': d = 1/(1 + z*z); q = d.sqrt(); return z.asinh(), q, -z*q*d
    if n == 'acosh': q = 1/((z - 1).sqrt()*(z + 1).sqrt()); return z.acosh(), q, -z*q**3
    if n == 'atanh': d = 1/(1 - z*z); return z.atanh(), d, 2*z*d*d
    if n == 'Abs':
        s = 1 if z.real.mid() > 0 else -1
        return z*s, acb(s), acb(0)
    if n == 'sign':
        return acb(1 if z.real.mid() > 0 else -1), acb(0), acb(0)
    raise Bad('jet ' + n)

def jet(e, env):
    """2-jet of e; env: symbol -> Jet"""
    memo = {}
    zero = acb(0)
    def const(v): return Jet([acb(v), zero, zero, zero, zero, zero])
    def go(a):
        if a in env: return env[a]
        r = memo.get(a)
        if r is None: r = memo[a] = go1(a)
        return r
    def go1(a):
        if a.is_Integer: return const(int(a))
        if a.is_Rational: return const(flint.fmpq(int(a.p), int(a.q)))
        if a is sp.pi: return const(flint.arb.pi())
        if a is sp.E: return const(flint.arb(1).exp())
        if a is sp.I: return const(acb(0, 1))
        if a is sp.EulerGamma: return const(flint.arb.const_euler())
        if a.is_Add:
            r = go(a.args[0])
            for t in a.args[1:]: r = r + go(t)
            return r
        if a.is_Mul:
            r = go(a.args[0])
            for t in a.args[1:]: r = r*go(t)
            return r
        if a.is_Pow:
            b = go(a.base)
            z = b.c[0]
            if a.exp.is_Rational:
                n = acb(flint.fmpq(int(a.exp.p), int(a.exp.q)))
                if a.exp.is_Integer and a.exp > 0:
                    k = int(a.exp)
                    return b.fun(z**k, k*z**(k-1), (k*(k-1)*z**(k-2)) if k > 1 else zero)
                f = z.sqrt() if a.exp == S.Half else z**(int(a.exp) if a.exp.is_Integer else n)
                return b.fun(f, n*f/z, n*(n-1)*f/(z*z))
            ex = go(a.exp)
            if all(q == 0 for q in ex.c[1:]):
                n = ex.c[0]
                f = (n*z.log()).exp()
                return b.fun(f, n*f/z, n*(n-1)*f/(z*z))
            l = b.fun(*_jf('log', z))
            m = l*ex
            return m.fun(*_jf('exp', m.c[0]))
        if isinstance(a, sp.exp):
            b = go(a.args[0])
            return b.fun(*_jf('exp', b.c[0]))
        w = applied(a)
        if w:
            b = go(w[2])
            num = lambda p, q: acb(flint.fmpq(p, q))
            return b.fun(*[fun_value(w[0], w[1] + i, b.c[0], lambda z: z.sin(), lambda z: z.cos(), num) for i in range(3)])
        if a.is_Function and len(a.args) == 1:
            b = go(a.args[0])
            return b.fun(*_jf(a.func.__name__, b.c[0]))
        raise Bad('jet ' + str(a.func))
    r = go(e)
    for q in r.c:
        if not q.is_finite(): raise Bad('inf')
    return r

def small(v, scale=1):
    """is the ball v zero to about 25 digits?"""
    return float(abs(v).mid()) <= 1e-25*(abs(float(scale)) + 1e-30)

def fl(v):
    return complex(float(v.real.mid()), float(v.imag.mid()))
