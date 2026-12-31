"""Shared helpers: time limits, integrals (FriCAS, SymPy, own real-safe formulas), algebraic solving."""
import time, random
import sympy as sp
import mpmath as mp
from .. import clock, fricas, integ
from ..zero import free, zero
from .fri import Fri, out, back
from ..check import CC, P_, Y, x, y
from ..lang import NATIVE, jacobisn, weierstrassp, show as _show
from ..lang import parse as _parse
from ..nums import ERR, flam, lam, rnd


def parse(text, funcs=()):
    """SPEC text -> tree with SymPy's own special functions, which this part works with"""
    return _parse(text, funcs, heads='sympy')


def show(e, arb=False):
    """integrals and derivatives may only stand when the problem has arbitrary functions"""
    return _show(e, arb)
p, q = Y[1], Y[2]
C1, C2 = CC[:2]

class Late(clock.Timeout): pass
limit = clock.limiter(Late)                               # with limit(sec): raises Late inside; nests
def tryit(sec, f, *a, default=None, **k):
    top = clock.top()
    try:
        with limit(sec): return f(*a, **k)
    except Late:
        if top and time.time() >= top-.01: raise
        return default
    except (NotImplementedError, ValueError, TypeError, NameError, ZeroDivisionError, AttributeError, IndexError, KeyError, RecursionError, sp.PolynomialError, OverflowError, ArithmeticError, RuntimeError, AssertionError, NoInt): return default
class NoInt(Exception): pass
def steps(sec, gen):
    """items of a generator, each step under the common time limit"""
    end = time.time()+sec
    while time.time() < end:
        try:
            with limit(end-time.time()): v = next(gen)
        except StopIteration: return
        except Late:
            if clock.top() and time.time() >= clock.top()-.01: raise
            return
        except (NotImplementedError, ValueError, TypeError, NameError, ZeroDivisionError, AttributeError, IndexError, KeyError, RecursionError, sp.PolynomialError, OverflowError, ArithmeticError, RuntimeError, AssertionError, NoInt): return
        yield v

class Env: fri = None
class NoFri: p = None
def fri():
    if fricas.paused(): return NoFri
    if Env.fri is None or Env.fri.p is None: Env.fri = Fri()
    return Env.fri

def size(e): return sp.count_ops(e)
def nf(e, sec=2):
    """shorter equal form"""
    best = e
    for f in (lambda t: sp.factor(t), lambda t: sp.cancel(sp.together(sp.powsimp(sp.expand(t)))), lambda t: sp.factor(sp.powsimp(sp.expand_power_base(sp.together(t)), force=False))):
        r = tryit(sec, f, e)
        if r is not None and not r.has(sp.nan, sp.zoo) and size(r) < size(best): best = r
    return best

def real_ok(F, f, v, n=14, seed=3):
    """dF/dv = f at real points where f is real, for constants of both signs: share of agreeing points, and the failures"""
    rng = random.Random(seed); syms = sorted((F.free_symbols | f.free_symbols) - {v}, key=str)
    a = [v]+syms; cx = f.has(sp.I); dF = flam(a, sp.diff(F, v)); ff = flam(a, f); good = bad = 0; fails = []
    for _ in range(260):
        pt = [rng.choice([1, -1])*rng.choice([rng.uniform(.05, 1), rng.uniform(.5, 5), rng.uniform(4, 30)]) for _ in a]
        try:
            u = complex(ff(*pt))
            if (abs(u.imag) > 1e-11*abs(u) and not cx) or abs(u) > 1e8 or abs(u) < 1e-9 or u != u: continue
            w = complex(dF(*pt))
        except (ZeroDivisionError, ValueError, OverflowError, TypeError, KeyError): 
            continue
        if abs(w-u) < 1e-5*abs(u): good += 1
        else: bad += 1; fails.append((pt, w/u))
        if good+bad >= n*3: break
    return good, bad, fails

def quad_int(f, v):
    """int R dv/sqrt(a v^2+b v+c), R = 1 or 1/v (Gradshteyn-Ryzhik 2.261, 2.266), in the form that holds for every sign"""
    f = sp.together(f)
    if f.is_rational_function(v): return None
    for m in (0, 1):
        g = sp.simplify(1/(f*v**m)**2) if size(f) < 60 else None
        if g is None: return None
        try: po = sp.Poly(g, v)
        except sp.PolynomialError: continue
        if po.degree() > 2 or po.degree() < 1 or any(c.has(v) for c in po.all_coeffs()): continue
        a, b, c = [po.coeff_monomial(v**k) for k in (2, 1, 0)]; S = sp.sqrt(a*v**2+b*v+c)
        if m == 0: F = sp.log(2*sp.sqrt(a)*S+2*a*v+b)/sp.sqrt(a) if a != 0 else 2*S/b
        else:
            if c == 0: continue
            F = -sp.log((2*c+b*v+2*sp.sqrt(c)*S)/v)/sp.sqrt(c)
        k = sp.simplify(sp.diff(F, v)/f)
        try: s = complex(k.subs({t: sp.Rational(17+3*i, 11) for i, t in enumerate(sorted(k.free_symbols, key=str))}))
        except TypeError: continue
        if abs(s-1) < 1e-9: return F
        if abs(s+1) < 1e-9: return -F
    return None

_ic = {}; SIGNED = {}
def delog(e):
    """exp(k log u) -> u^k"""
    def g(z):
        o = sp.S.One; rest = 0
        for s in sp.Add.make_args(z.args[0]):
            l = [f for f in sp.Mul.make_args(s) if isinstance(f, sp.log)]
            if len(l) == 1 and not (s/l[0]).has(sp.log): o *= l[0].args[0]**(s/l[0])
            else: rest += s
        return o*sp.exp(rest)
    return sp.sympify(e).replace(lambda z: isinstance(z, sp.exp) and z.args[0].has(sp.log), g)
def has_arb(e): return bool(e.atoms(sp.core.function.AppliedUndef))
def INT(f, v, sec=8, real=True):
    """antiderivative, right at every real point tested; raises NoInt"""
    f = delog(sp.sympify(f)); key = (f, v, real)
    if has_arb(f):                                        # arbitrary function: the integral stays (SPEC section 4)
        c, g = f.as_independent(v, as_Add=False)
        if not has_arb(g): return c*INT(g, v, sec, real)
        if sp.expand(g).is_Add: return c*sum(INT(t_, v, sec, real) for t_ in sp.expand(g).args)
        n = 1+max([int(str(a)[2:]) for a in g.atoms(sp.Symbol) if str(a).startswith('s_') and str(a)[2:].isdigit()]+[0]); d = sp.Symbol('s_%d' % n)
        return c*sp.Integral(g.subs(v, d), (d, 0, v))
    if key in _ic:
        if _ic[key] is None: raise NoInt(f)
        return _ic[key]
    r = integ.antiderivative(f, v, sec, who='order2', real=real); r = r[0].expr if r else None; _ic[key] = r
    if r is None: raise NoInt(str(f))
    return r
def gauss_int(f, v):
    """sums of polynomial * exp(quadratic), sines and cosines written as exponentials (Abramowitz-Stegun 7.4.32; integration by parts for the powers)"""
    ex = [e for e in f.atoms(sp.exp) if e.has(v)]
    if not any(sp.diff(e.args[0], v, 2) != 0 for e in ex): return None
    g = f
    if f.has(sp.sin, sp.cos, sp.sinh, sp.cosh, sp.tan): g = f.rewrite(sp.exp)
    g = sp.powsimp(sp.expand(sp.powsimp(sp.expand(g)))); tot = {}
    for s in sp.Add.make_args(sp.expand(g)):
        c, w = s.as_independent(v, as_Add=False); E = 0; po = sp.S.One
        for m in sp.Mul.make_args(w):
            if isinstance(m, sp.exp): E += m.args[0]
            else: po *= m
        E = sp.expand(E); tot[E] = tot.get(E, 0)+c*po
    out_ = 0
    for E, po in tot.items():
        Q = sp.Poly(E, v); R = sp.Poly(sp.expand(po), v)
        if Q.degree() > 2: return None
        a, b, c = [Q.coeff_monomial(v**k) for k in (2, 1, 0)]
        if a == 0:
            out_ += sum(co*mono(k, b, v) for (k,), co in R.terms())*sp.exp(c); continue
        h = sp.Dummy('h'); M = []
        neg = sp.sympify(a).could_extract_minus_sign(); r = sp.sqrt(-a) if neg else sp.sqrt(a)
        # exp(a v^2+b v+c)
        M.append(sp.sqrt(sp.pi)/(2*r)*sp.exp(sp.expand(c-b*b/(4*a)))*(sp.erf(r*v-b/(2*r)) if neg else sp.erfi(r*v+b/(2*r))))
        ee = sp.exp(E)
        for n in range(1, R.degree()+1): M.append((v**(n-1)*ee-(n-1)*(M[n-2] if n > 1 else 0)-b*M[n-1])/(2*a))
        out_ += sum(co*M[k] for (k,), co in R.terms())
    return out_
def mono(k, b, v):
    """int v^k exp(b v)"""
    if b == 0: return v**(k+1)/sp.Integer(k+1)
    return sp.exp(b*v)*sum((-1)**j*sp.ff(k, j)*v**(k-j)/b**(j+1) for j in range(k+1))
def beta_int(f, v, ps):
    """int (a+b v)^al (c+d v)^be dv (DLMF 8.17.7)"""
    if any(e.exp.has(v) or sp.diff(e.base, v, 2) != 0 for e in ps): return None
    c0 = sp.simplify(f/ps[0]/ps[1])
    if c0.has(v): return None
    e1, e2 = ps if ps[0].exp != -1 else ps[::-1]; al, be = e1.exp, e2.exp; a, b, c, d = e1.base.subs(v, 0), sp.diff(e1.base, v), e2.base.subs(v, 0), sp.diff(e2.base, v)
    if al == -1: return None
    D = sp.simplify((b*c-a*d)/b)
    if D == 0: return None
    return c0*D**be*e1.base**(al+1)/(b*(al+1))*sp.hyper([-be, al+1], [al+2], sp.simplify(-d*e1.base/(b*D)))
def binomial(f, v):
    """int v^m (A+B v^n)^q dv as a Gauss function (DLMF 8.17.7, 15.6.1)"""
    f = sp.powdenest(sp.powsimp(sp.together(f)), force=True); ps = [e for e in f.atoms(sp.Pow) if e.base.is_Add and e.base.has(v) and not e.exp.has(v)]
    if len(ps) == 2: return beta_int(f, v, ps)
    if len(ps) != 1: return None
    b, q_ = ps[0].base, ps[0].exp; r = sp.simplify(f/ps[0]); c, r = r.as_independent(v, as_Add=False); m = sp.simplify(v*sp.diff(r, v)/r)
    A, B = b.as_independent(v, as_Add=True); n = sp.simplify(v*sp.diff(B, v)/B)
    if m.has(v) or n.has(v) or A == 0 or m == -1: return None
    a = (m+1)/n
    return c*A**q_*v*r/(m+1)*sp.hyper([-q_, a], [a+1], sp.simplify(-B/A))
def gamma_int(f, v):
    """int c v^k exp(b v^m) dv = -v^(k+1)/m (-b v^m)^(-s) Gamma(s,-b v^m), s=(k+1)/m (DLMF 8.2.2)"""
    f = sp.powsimp(sp.expand(f)); ex = [e for e in f.atoms(sp.exp) if e.has(v)]
    if len(ex) != 1 or not f.is_Mul and f != ex[0]: return None
    w = ex[0].args[0]; c0, w1 = w.as_independent(v, as_Add=True); m = sp.simplify(v*sp.diff(w1, v)/w1); r = f/ex[0]; k = sp.simplify(v*sp.diff(r, v)/r)
    if m.has(v) or k.has(v) or m == 0: return None
    s = (k+1)/m
    return -r*sp.exp(c0)*v/m*(-w1)**(-s)*sp.uppergamma(s, -w1)
def substs(f, v):
    """v = X(u), u = inv(v): remove a logarithm, an exponential or the root of a linear expression"""
    u = sp.Dummy('u', positive=True)
    logs = [e for e in f.atoms(sp.log) if e.has(v)]; rad = {e.base for e in f.atoms(sp.Pow) if e.exp.is_Rational and e.exp.q == 2 and e.base.has(v)}
    ex = [e for e in f.atoms(sp.exp) if e.has(v)]; o = []
    if logs and all(e.args[0] == v for e in logs): o.append((sp.exp(u), u, sp.log(v)))
    for b in rad:
        d = sp.diff(b, v)
        if not d.has(v): o.append(((u**2-b.subs(v, 0))/d, u, sp.sqrt(b)))
        elif not logs and ex:
            k = [e for e in ex if b.has(e)]
            if k:
                z = sp.Dummy('z'); e = k[0]; B = b.subs(e, z); a = sp.diff(e.args[0], v)
                if not B.has(v) and not a.has(v) and not sp.diff(B, z).has(z):
                    o.append((sp.log((u**2-B.subs(z, 0))/sp.diff(B, z))/a-e.args[0].subs(v, 0)/a, u, sp.sqrt(b)))
    if ex and not logs and not rad: 
        a = sp.diff(ex[0].args[0], v)
        if a.is_number: o.append((sp.log(u)/abs(a), u, sp.exp(abs(a)*v)))
    return o
def _int(f, v, sec, real, depth=0):
    if not f.has(v): return f*v
    if f.has(sp.Integral): return None
    if isinstance(f, (sp.tan, sp.cot)) and not sp.diff(f.args[0], v).has(v):
        return (-sp.log(sp.cos(f.args[0])) if isinstance(f, sp.tan) else sp.log(sp.sin(f.args[0])))/sp.diff(f.args[0], v)
    # pull out constants
    c, g = f.as_independent(v, as_Add=False)
    if c != 1:
        try: return c*INT(g, v, sec, real)
        except NoInt: return None
    cands, part = [], []; signed = SIGNED.setdefault((f, v), [])
    def offer(F):
        if F is None or F.has(sp.Integral, sp.nan, sp.zoo, sp.oo, sp.Piecewise): return None
        F = F.replace(lambda e: isinstance(e, sp.log) and e.args[0].is_Add and any(e.args[0].subs(T_, 0) == 1 and sp.expand(e.args[0]-1-T_**2) == 0 for T_ in e.args[0].atoms(sp.tan)),
                      lambda e: -2*sp.log(sp.cos(list(e.args[0].atoms(sp.tan))[0].args[0])))        # no hidden |cos|
        a, b, fails = tryit(4, real_ok, F, f, v, default=(0, 1, []))
        if a and not b: return F
        if fails and all(abs(abs(k)-1) < 1e-5 and abs(complex(k).imag) < 1e-5 for _, k in fails): signed.append(F)
        if a: part.append((a/(a+b), F))
        elif a+b == 0 and zero(sp.diff(F, v)-f): part.append((.5, F))       # real nowhere we looked
        return None
    r = offer(tryit(3, quad_int, f, v))
    if r is not None: return r
    if any(e.exp.free_symbols and e.base.has(v) and not e.exp.has(v) for e in f.atoms(sp.Pow)):      # symbolic powers: nothing elementary to wait for
        r = offer(tryit(3, binomial, f, v)) or offer(tryit(3, gamma_int, f, v))
        if r is not None: return r
        if signed: return None                            # right up to a constant sign; the caller may use that
    r = offer(tryit(6, gauss_int, f, v))
    if r is not None: return r
    for u in [e for e in f.atoms(sp.erf, sp.erfi, sp.Ei, sp.li, sp.Si, sp.Ci, sp.atan, sp.asin, sp.log) if e.has(v)][:4]:     # int g(u) u' dv
        z = sp.Dummy('z'); g = nf(sp.powsimp(sp.expand(sp.powdenest(f/sp.diff(u, v), force=True))), 1).subs(u, z)
        if not g.has(v) and g.is_polynomial(z):
            r = offer(sp.integrate(g, z).subs(z, u))
            if r is not None: return r
    t0 = time.time()
    fr = fri()
    if fr.p and f.free_symbols:
        t = fr.ask('integrate(%s,%s)' % (out(f), out(v)), sec)
        F = back(t, f.free_symbols)
        for G in (F if isinstance(F, (list, tuple)) else [F]):
            r = offer(G) if G is not None else None
            if r is not None: return r
    if f.is_Add or f.expand().is_Add:
        try: return sum(INT(t, v, sec, real) for t in f.expand().args) if len(f.expand().args) < 12 else None
        except NoInt: pass
    from sympy.integrals.manualintegrate import manualintegrate
    r = offer(tryit(min(4, sec), manualintegrate, f, v))
    if r is not None: return r
    if depth < 2:
        for g_ in [e for e in list(f.atoms(sp.sin, sp.cos, sp.tan, sp.exp))+[v**2, v**3, 1/v] if e.has(v)][:6]:       # f = h(g) g'
            z = sp.Dummy('z'); d_ = sp.diff(g_, v); q_ = f/d_
            if isinstance(g_, (sp.sin, sp.cos)):
                o_ = (sp.cos if isinstance(g_, sp.sin) else sp.sin)(g_.args[0]); q_ = q_.subs({sp.tan(g_.args[0]): g_/o_ if isinstance(g_, sp.sin) else o_/g_}); q_ = nf(q_, 1); q_ = nf(sp.expand(q_).subs({o_**2: 1-g_**2, o_**-2: 1/(1-g_**2), o_**4: (1-g_**2)**2}), 1)
            else: q_ = nf(q_, 1)
            h_ = q_.subs(g_, z) if g_ != v**2 else sp.powdenest(q_.subs(v, sp.sqrt(sp.Symbol('zz_', positive=True)))).subs(sp.Symbol('zz_', positive=True), z)
            if h_.has(v) or size(h_) >= size(f)+3: continue
            G = tryit(sec, _int, h_, z, sec, False, depth+1)
            if G is not None:
                r = offer(G.subs(z, g_))
                if r is not None: return r
    if depth < 3:
        for X, u, inv_u in substs(f, v):
            g = tryit(1.5, lambda: nf(sp.powdenest(sp.expand_log(sp.powsimp((f.subs(v, X)*sp.diff(X, u))), force=True), force=True), 1))
            if g is None or g.has(v): continue
            G = tryit(sec, _int, g, u, sec, False, depth+1)
            if G is not None:
                r = offer(G.subs(u, inv_u))
                if r is not None: return r
    r = offer(tryit(3, binomial, f, v)) or offer(tryit(3, gamma_int, f, v))
    if r is not None: return r
    if part:
        part.sort(key=lambda t: -t[0])
        for s, F in part[:3]:
            r = offer(patch(F, f, v))
            if r is not None: return r
        if not real or part[0][0] >= .3: return part[0][1]
    return None
def patch(F, f, v):
    """locally constant factor: where F' = -f"""
    return None

def solve_for(e, v, sec=4):
    """all roots of e=0 for v, both real branches of odd and even roots"""
    r = tryit(4, one_log, e, v) or tryit(2, one_sn, e, v)
    if r: return r
    e = sp.numer(sp.together(e)); outp = []
    try: facs = [a for a, _ in sp.factor_list(e)[1]] or [e]
    except sp.PolynomialError: facs = [e]
    for g in facs:
        if not g.has(v): continue
        # A*v^m = B
        done = False
        try:
            po = sp.Poly(g, v)
            if not any(c.has(v) for c in po.all_coeffs()):
                t = po.as_dict(); ms = sorted(m[0] for m in t)
                if len(ms) == 1: outp.append(sp.S.Zero); done = True
                elif len(ms) == 2 and ms[0] == 0:
                    m = ms[1]; R = nf(-t[(0,)]/t[(m,)], 1)
                    outp += powers(R, m); done = True
                elif ms == [0, 1, 2]:
                    a, b, c = [t.get((k,), 0) for k in (2, 1, 0)]; D = root2(nf(b*b-4*a*c, 1)); outp += [(-b+D)/(2*a), (-b-D)/(2*a)]; done = True
                elif ms == [0, 2, 4]:
                    a, b, c = [t.get((k,), 0) for k in (4, 2, 0)]; D = root2(nf(b*b-4*a*c, 1))
                    for s in (1, -1): outp += powers((-b+s*D)/(2*a), 2)
                    done = True
        except sp.PolynomialError: pass
        if not done:
            r = tryit(sec, sp.solve, g, v)
            if r: outp += [t for t in r if not isinstance(t, (sp.Piecewise, dict))]
            elif r is None or r == []: return None if not outp else outp
    return outp
def root2(R):
    """a square root of R with squares taken out and the denominator outside the root (either sign may come out)"""
    try:
        if R.has(sp.tan, sp.cot, sp.sin, sp.cos):
            Q = tryit(2, lambda: sp.trigsimp(R)); Q = Q if Q is not None and size(Q) < size(R) else R; R = Q.rewrite(sp.cos) if Q.has(sp.sec, sp.csc) else Q
        n, d = sp.fraction(sp.together(R)); o = i = sp.S.One
        c, fs = sp.factor_list(n*d)
        for f, e in fs: o *= f**(e//2); i *= f**(e % 2)
        c = sp.nsimplify(c); a, b = sp.Rational(c).p, sp.Rational(c).q
        t = sp.sqrt(sp.Rational(abs(a)*b)); k, rest = t.as_coeff_Mul()
        return o*k/b/d*sp.sqrt((rest**2 if a > 0 else -rest**2)*i)
    except (sp.PolynomialError, TypeError, ValueError, NotImplementedError): return sp.sqrt(R)
def one_sn(e, v):
    """a + b sn(k v + c, m) = 0: both arguments in one period (DLMF 22.15; 22.4)"""
    L = [f for f in e.atoms(NATIVE['jacobisn'], NATIVE['jacobicn']) if f.has(v)]
    if len(L) != 1: return None
    h = sp.Dummy('h'); g = e.subs(L[0], h); b = sp.diff(g, h); u, m = L[0].args; k = sp.diff(u, v)
    if g.has(v) or b.has(h) or m.has(v) or k.has(v) or k == 0: return None
    s = nf(-g.subs(h, 0)/b, 1); f = sp.elliptic_f(sp.asin(s) if isinstance(L[0], NATIVE['jacobisn']) else sp.acos(s), m); c = u.subs(v, 0)
    return [(f-c)/k, ((2*sp.elliptic_k(m)-f if isinstance(L[0], NATIVE['jacobisn']) else -f)-c)/k]
def one_log(e, v):
    """a+b log G(v, sqrt(linear in v)) = 0: exponentiate, make the root the unknown"""
    L = [l for l in e.atoms(sp.log) if l.has(v)]
    if len(L) != 1: return None
    l = L[0]; h = sp.Dummy('h'); f = e.subs(l, h)
    if f.has(v) or sp.diff(f, h).has(h): return None
    rad = {t.base for t in l.args[0].atoms(sp.Pow) if t.exp.is_Rational and t.exp.q == 2 and t.base.has(v)}
    if len(rad) != 1: return None
    b = rad.pop(); k = sp.diff(b, v)
    if k.has(v): return None
    K = sp.Dummy('K'); w = sp.Dummy('w', positive=True); G = sp.powdenest(l.args[0].subs(v, (w**2-b.subs(v, 0))/k), force=True)
    r = solve_for(sp.numer(sp.together(sp.expand(sp.powdenest(sp.simplify(G), force=True))-K)), w, 3)
    if not r or len(r) > 3: return None
    E = sp.exp(sp.expand(-f.subs(h, 0)/sp.diff(f, h)))
    o = [nf(((t**2-b.subs(v, 0))/k), 1).subs(K, E) for t in r]
    return [t for t in o if t.has(E)] or None
def powers(R, m):
    """v^m = R: branches that are real where they can be"""
    r = R**sp.Rational(1, m) if m != 2 else root2(R)
    return [r] if m == 1 else [r, -r] if m % 2 == 0 else [r, -(-R)**sp.Rational(1, m)]
