"""solve(problem, seconds): first-order equations of solvable classes. See the module heads for the sources of each method."""
import os, time, traceback
import sympy as sp
from sympy import S, Symbol, Rational
from . import integ
from .integ import limit, quiet, Timeout, integrate
from .tower import Tower, TowerError, Frac
from . import rhs, riccati as ric, abel as ab
from ...lang import parse_classes as parse, show, show_classes, Unprintable, Untranslatable
from ...check import first_order as check, as_returned
from .verify import real_somewhere
from .evalnum import lam

from sympy.core.function import AppliedUndef

X = Symbol('x'); Y = Symbol('y'); PP = Symbol('_p')
DEBUG = os.environ.get('ODE1_DEBUG')

def note(*a):
    if DEBUG: print('   ', *a, flush=True)

# ---------------------------------------------------------------- one branch y' = f(x, y)
class Branch:
    def __init__(self, f, assume, budget):
        self.f = f; self.assume = assume; self.end = time.time() + budget; self.seen = set(); self.failed = False; self.only = None; self.empty = False; self.method = ''; self.partial = {}; self.failname = ''
    def left(self): return self.end - time.time()
    def ok(self, Phi, name):
        if Phi is None: return None
        Phi = Phi.replace(lambda e: isinstance(e, sp.exp) and e.exp.has(sp.log), lambda e: rhs.tidy_exp(e.exp)) if Phi.has(sp.exp) else Phi
        cands = [Phi]
        for P in cands:
            r = quiet(lambda: check(P, self.f, X, Y, self.assume, debug=bool(DEBUG), only=self.only), min(12, max(1, self.left())))
            note('check', name, r, str(P)[:300])
            if r == 'empty': self.empty = True; return None
            if r: self.method = name; return P
            self.failed = True; self.failname = name
            if r is False and self.only is None and any(not p.exp.is_Integer and p.has(X, Y) for p in self.f.atoms(sp.Pow)):
                for q in range(4):
                    if q not in self.partial and quiet(lambda: check(P, self.f, X, Y, self.assume, only=q), 2) is True: self.partial[q] = P
        return None
    def run(self):
        stages = [('direct', 12), ('swapped', 12)]
        if self.f.has(sp.Abs, sp.sign): return self.quadrants()
        r = self.core(self.f)
        if r is not None: return r
        if self.failed and self.left() > 3 and any(not p.exp.is_Integer and p.has(X, Y) for p in self.f.atoms(sp.Pow)): return self.quadrants()
        return None
    def quadrants(self):
        """roots and absolute values: solve for x>0, x<0, y>0, y<0 on their own and join with piecewise"""
        x, y = sp.symbols('x y', positive=True)
        res = {}; f0 = self.f; end = self.end
        known = []
        for P in self.partial.values():
            if P not in known: known.append(P)
        first = self.failname
        for q, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
            hit = None
            for P in known + ['new']:
                if isinstance(P, str):
                    g = f0.subs({X: sx * x, Y: sy * y}, simultaneous=True) * sx * sy
                    g = radical_factors(g.xreplace({x: X, y: Y}))
                    B = Branch(g, self.assume, max(2, (end - time.time()) / (4 - q)))
                    B.only = 0; B.failname = first
                    P = B.core(g)
                    if P is None and B.empty: hit = 'empty'; break
                    if P is None: return None
                    P = P.subs({X: sx * X, Y: sy * Y}, simultaneous=True); self.method = 'quadrants ' + B.method
                r = quiet(lambda: check(P, f0, X, Y, self.assume, only=q), 8)
                note('quadrant', q, r, str(P)[:200])
                if r == 'empty': hit = 'empty'; break
                if r: hit = P; break
            if hit is None: return None
            res[q] = hit
            if hit != 'empty' and hit not in known: known.append(hit)
        if not known: return None
        if len(known) == 1: return known[0]
        d = known[0]
        a = [res[q] if res[q] != 'empty' else None for q in range(4)]
        def half(u, v):
            if u is None or v is None: return u if v is None else v
            return u if u == v else sp.Piecewise((u, Y > 0), (v, True))
        r, l = half(a[0], a[1]), half(a[2], a[3])
        if r is None or l is None or r == l: return r if l is None else l
        return sp.Piecewise((r, X > 0), (l, True))
    def core(self, f):
        self.f = f
        if self.failname.startswith('new unknown') or any(a.has(X) and a.has(Y) for a in f.atoms(sp.core.function.AppliedUndef)):
            r = self.mixed(not self.failname)
            if r is None: r = self.inner(True)
            if r is not None: return r
        for part in (lambda: self.view(self.f, X, Y, False), self.swapped, self.inner):
            r = part()
            if r is not None: return r
        return None
    def swapped(self):
        return self.view((1 / self.f).subs({X: Y, Y: X}, simultaneous=True), X, Y, True)
    def unknowns(self):
        r = self.inner()
        return self.mixed() if r is None else r
    def back(self, Phi, swapped):
        if Phi is None: return None
        return Phi.subs({X: Y, Y: X}, simultaneous=True) if swapped else Phi
    def attempt(self, name, fn, sec, swapped):
        if self.left() < 0.5: return None
        t0 = time.time()
        try:
            with limit(min(sec, self.left())): Phi = fn()
        except Timeout: note(name, 'timeout'); return None
        except (TowerError, ZeroDivisionError, ValueError, TypeError, NotImplementedError, AttributeError, KeyError, IndexError, RecursionError, sp.PolynomialError, RuntimeError, OverflowError, AssertionError) as e:
            note(name, type(e).__name__, str(e)[:100], traceback.format_exc()[-300:] if DEBUG == '2' else ''); return None
        note(name, 'none' if Phi is None else 'found', round(time.time() - t0, 2))
        if Phi is None: return None
        return self.ok(self.back(Phi, swapped), name)
    def view(self, f, x, y, sw):
        box = {}
        def towers():
            box['K'] = Tower([f], x, y)
            try: box['S'] = Tower([f], x, y, split=True)
            except TowerError: box['S'] = None
        try:
            with limit(min(5, max(0.5, self.left()))): towers()
        except Timeout: return None
        except Exception as e: note('tower', type(e).__name__, str(e)[:200]); return None
        K = box['K']; Ks = box['S']; F = K.el[0]
        self.K = K
        tag = 'x<->y ' if sw else ''
        if Ks is not None:
            r = self.attempt(tag + 'lie-scheffers', lambda: self.ls(Ks, x, y), 22, sw)
            if r is not None: return r
        r = self.attempt(tag + 'linear symmetry', lambda: rhs.linear_symmetry(K, F), 10, sw)
        if r is not None: return r
        def ch():
            q = rhs.chini(K, F)
            return None if isinstance(q, tuple) else q
        r = self.attempt(tag + 'chini', ch, 10, sw)
        if r is not None: return r
        r = self.attempt(tag + 'abel', lambda: ab.abel(K, F, y), 20, sw)
        if r is not None: return r
        if not sw:
            r = self.attempt('exact', lambda: exact(K, F, x, y), 8, sw)
            if r is not None: return r
        return None
    def ls(self, K, x, y):
        c = rhs.ycoeffs(K, K.el[0])
        if c is not None and len(c) == 3:
            return ric.riccati(*[rhs.xonly(K, a) for a in c], x, y)
        q = rhs.lie_scheffers(K, K.el[0])
        if q is None: return None
        note('lie-scheffers', q[0])
        if q[0] == 'separable': return rhs.separable(K, q[1], q[2])
        u = Symbol('_u'); Xs = rhs.xonly(K, q[1], 1)
        if q[0] == 'linear':
            r = rhs.linear(rhs.xonly(K, q[2]), rhs.xonly(K, q[3]), x, u)
        else:
            r = ric.riccati(*[rhs.xonly(K, c) for c in q[2]], x, u)
        return None if r is None else r.subs(u, Xs)
    def inner(self, first=False):
        """new unknown u = h(y) taken from the way y enters the equation, then the linear symmetry class"""
        hs = []
        f = self.f
        u = Symbol('_u')
        for v, w in ((Y, X), (X, Y)):
            hs.append((v, sp.log(v), sp.exp(u)))
            hs.append((v, 1 / v, 1 / u))
            for p in sorted(f.atoms(sp.Pow), key=lambda p: (not any(a.has(p) for a in f.atoms(sp.core.function.AppliedUndef)), sp.count_ops(p), str(p))):
                if p.base == v and not p.exp.has(X, Y) and p.exp not in (1, -1):
                    k = p.exp
                    if (v, k) not in hs: hs.append((v, v ** k, u ** (1 / k)))
            for p in f.atoms(sp.exp):
                c, r = p.exp.as_independent(v, as_Add=True)
                if r != 0 and sp.diff(r, v, 2) == 0 and not sp.diff(r, v).has(X, Y): hs.append((v, sp.exp(sp.diff(r, v) * v), sp.log(u) / sp.diff(r, v)))
            for tr in (sp.sin, sp.cos, sp.tan):
                if any(a.args[0].has(v) for a in f.atoms(tr)): hs.append((v, tr(v), {sp.sin: sp.asin, sp.cos: sp.acos, sp.tan: sp.atan}[tr](u)))
        if f.has(sp.core.function.AppliedUndef): hs.sort(key=lambda t: not t[1].is_Pow or t[1].exp == -1)
        if first:
            args = [a for a in f.atoms(sp.core.function.AppliedUndef)]
            hs = [t for t in hs if t[1].is_Pow and not t[1].exp.is_number and any(a.has(t[1]) for a in args)]
        else:
            r = self.mixed()
            if r is not None: return r
        done = set()
        for v, h, hi in hs:
            if (v, h) in done or self.left() < 1: continue
            done.add((v, h))
            def go():
                if v == Y: g = sp.diff(h, Y) * f; g = g.subs(Y, hi).subs(u, Y)
                else: g = (f / sp.diff(h, X)).subs(X, hi).subs(u, X)
                g = sp.powsimp(sp.powdenest(sp.expand_trig(sp.simplify(g)) if g.has(sp.asin, sp.acos, sp.atan) else g, force=True))
                for sw in (False, True):
                    gg = (1 / g).subs({X: Y, Y: X}, simultaneous=True) if sw else g
                    K = Tower([gg], X, Y)
                    r = rhs.linear_symmetry(K, K.el[0])
                    if r is None:
                        r = rhs.chini(K, K.el[0])
                        if isinstance(r, tuple): r = None
                    if r is None: r = ab.abel(K, K.el[0], Y)
                    if r is not None:
                        if sw: r = r.subs({X: Y, Y: X}, simultaneous=True)
                        return r.subs(v, h)
                return None
            r = self.attempt('inner %s' % h, go, 8, False)
            if r is not None: return r
        return None

    def mixed(self, first=False):
        """new unknown w = h(x, y) taken from the equation (arguments of functions and roots, y/x, x y); the equation for w(x)
        is tried in both roles, so that x^k may enter as in a Bernoulli equation. Source: Kamke I, A 4.6-4.9 (new variables)"""
        f = self.f; w = Symbol('_w9'); hs = []
        def put(h):
            h = sp.factor(sp.together(h))
            if h.has(X) and h.has(Y) and h not in hs: hs.append(h)
        for a in sorted(f.atoms(sp.Function), key=sp.count_ops): put(a.args[0])
        if not first: put(Y / X); put(X * Y)
        for p in sorted(f.atoms(sp.Pow), key=sp.count_ops):
            if not p.exp.is_Integer: put(p.base)
            if isinstance(p, sp.exp): put(p.exp)
        for h in hs[:5]:
            if self.left() < 1: return None
            if first:
                k = h.as_independent(Y, as_Add=True)[1].as_independent(Y, as_Add=False)[1]
                if k != Y: continue
            def go():
                c, r = h.as_independent(Y, as_Add=True)
                m, r2 = r.as_independent(Y, as_Add=False)
                b, k = r2.as_base_exp()
                if b != Y or not k.is_Rational: return None
                H = ((w - c) / m) ** (1 / k) if k != 1 else (w - c) / m
                g = (sp.diff(h, X) + sp.diff(h, Y) * f).subs(Y, H)
                g = radical_factors(g).subs(w, Y)
                if not k.is_Integer or k != 1: g = sp.simplify(g)
                r = self.quick(g)
                return None if r is None else r.subs(Y, h)
            r = self.attempt('new unknown %s' % h, go, 9, False)
            if r is not None: return r
        return None
    def quick(self, g):
        for sw in (False, True):
            gg = (1 / g).subs({X: Y, Y: X}, simultaneous=True) if sw else g
            back = (lambda r: r.subs({X: Y, Y: X}, simultaneous=True)) if sw else (lambda r: r)
            try: Ks = Tower([gg], X, Y, split=True)
            except TowerError: Ks = None
            if Ks is not None:
                r = quiet(lambda: self.ls(Ks, X, Y), 6)
                if r is not None: return back(r)
            K = Tower([gg], X, Y)
            for m in (rhs.linear_symmetry, rhs.chini):
                r = quiet(lambda: m(K, K.el[0]), 4)
                if r is not None and not isinstance(r, tuple): return back(r)
            r = quiet(lambda: ab.abel(K, K.el[0], Y), 6)
            if r is not None: return back(r)
        return None

def radical_factors(g):
    """x > 0, y > 0: roots of products are split"""
    def split(t):
        if not t.exp.is_Rational:
            return sp.powdenest(sp.expand_power_base(sp.factor(sp.together(t.base)) ** t.exp, force=True), force=True)
        out = S.One; rest = S.One
        for a in sp.Mul.make_args(sp.factor(sp.together(t.base))):
            b, k = a.as_base_exp()
            if b.is_Symbol and not k.has(X, Y): out *= b ** (k * t.exp)
            elif k.is_Integer and k % 2 == 0 and t.exp.q == 2: out *= sp.Abs(b) ** (k * t.exp) if False else 1; rest *= a
            else: rest *= a
        return out * sp.expand(rest) ** t.exp
    g = g.replace(lambda t: t.is_Pow and not t.exp.is_Integer and not isinstance(t, sp.exp), split)
    return sp.powsimp(g)

def exact(K, F, x, y):
    """M + N y' = 0 from numerator and denominator; multipliers mu(x), mu(y). Source: Euler 1763; Boole, Differential Equations, ch. 4-5"""
    M = -Frac(K, F.n); N = Frac(K, F.d)
    d = M.dy() - N.dx()
    mu = S.One
    if not d.is_zero():
        a = d / N
        if a.dy().is_zero(): mu = rhs.expint_x(K, a)
        else:
            b = -(d / M)
            if not b.dx().is_zero(): return None
            e = integrate(rhs.xonly(K, b, 1), y)
            mu = None if e is None else rhs.tidy_exp(e)
        if mu is None: return None
    Ms = sp.expand(mu * K.to_sympy(M)); Ns = sp.expand(mu * K.to_sympy(N))
    P = integrate(Ms, x)
    if P is None: return None
    r = sp.simplify(Ns - sp.diff(P, y))
    if r.has(x): return None
    Q = integrate(r, y)
    return None if Q is None else P + Q

# ---------------------------------------------------------------- problem level
def branches(problem):
    fun = problem['function']; var = problem['variable']
    l, r = problem['equation'].split('=', 1)
    fs = problem.get('functions') or []
    E = parse(l, fun, var, fs) - parse(r, fun, var, fs)
    x0 = Symbol(var); yf = sp.Function(fun)(x0)
    E = E.xreplace({sp.Derivative(yf, x0): PP})
    if E.has(sp.Derivative) and any(d.has(yf) for d in E.atoms(sp.Derivative)): return None
    E = E.xreplace({yf: Symbol('_Y')})
    if E.has(sp.Function(fun)): return None
    ren = {}
    for s in E.free_symbols:
        if s.name in ('x', 'y') and s != x0: ren[s] = Symbol('par_' + s.name)
    E = E.xreplace(ren).xreplace({x0: X}).xreplace({Symbol('_Y'): Y})
    E = E.doit()
    back = {v: k for k, v in ren.items()}
    if not E.has(PP): return None
    # solve for p
    num = None
    d = sp.diff(E, PP)
    if not d.has(PP):
        f = sp.cancel(-E.subs(PP, 0) / d) if not E.has(sp.Pow) else -E.subs(PP, 0) / d
        return [f], back
    E2 = sp.numer(sp.together(E))
    if not E2.is_polynomial(PP): return None
    out = []
    fl = sp.factor_list(sp.expand(E2), PP) if E2.has(PP) else None
    for g, k in fl[1]:
        if not g.has(PP): continue
        p = sp.Poly(g, PP)
        if p.degree() == 1: a, b = p.all_coeffs(); out.append(-b / a)
        elif p.degree() == 2:
            a, b, c = p.all_coeffs(); D = sp.factor(b * b - 4 * a * c)
            q = sp.sqrt(D)
            sqf = S.One; rest = S.One
            for t in sp.Mul.make_args(D):
                bb, kk = t.as_base_exp()
                if kk.is_Integer and kk % 2 == 0: sqf *= bb ** (kk / 2)
                elif t.is_Rational and t > 0 and sp.sqrt(t).is_Rational: sqf *= sp.sqrt(t)
                else: rest *= t
            q = sqf * sp.sqrt(sp.expand(rest) if rest != 1 else rest)
            out += [(-b + q) / (2 * a), (-b - q) / (2 * a)]
        else:
            n = p.degree(); cs = p.all_coeffs()
            if all(c == 0 for c in cs[1:-1]):
                R = sp.factor(-cs[-1] / cs[0]); k = Rational(1, n)
                if n % 2: out += [root_of(R, n), -root_of(-R, n)]
                else: out += [root_of(R, n), -root_of(R, n)]
            else: return None
    return (out, back) if out else None

def root_of(R, n):
    """principal n-th root; perfect powers are not taken out because the branch would change"""
    return R ** Rational(1, n)

def finish(problem, f, P, back, ass):
    """Phi that passed the test -> solutions in the names of the problem, tested again as they leave"""
    var = Symbol(problem['variable'])
    names = {**back, X: var, Y: sp.Function(problem['function'])(var)}
    for Q in (quiet(lambda: neat(P), 3), P):
        if Q is None: continue
        out = Q.xreplace(names)
        if not quiet(lambda: as_returned(out, P, names, f, X, Y, ass), 12, False): note('not the tested answer any more'); continue
        try: text = show(out)
        except (ValueError, NotImplementedError, Unprintable, Untranslatable): text = show_classes(out)
        return [{'kind': 'implicit', 'relation': text + ' - C1'}]
    return None

def flat(u):
    """a sum in its shortest form: constants inside brackets come together"""
    if u.is_rational_function(X, Y): return sp.factor_terms(sp.factor(u))
    v = sp.expand(u)
    return sp.factor_terms(v if sp.count_ops(v) <= sp.count_ops(u) else u)

def neat(P):
    """the same first integral without constant terms, and without constant factors inside logarithms and in front of all"""
    if P.has(sp.Integral, sp.Derivative, sp.Piecewise, AppliedUndef): return None
    terms = []
    k0, P0 = P.as_independent(X, Y, as_Add=False)
    if not P0.is_Add: return P0
    for t in P0.args:
        if not t.has(X, Y): continue
        c, l = t.as_independent(X, Y, as_Add=False)
        c = k0 * c
        l = l.replace(lambda a: a.is_Pow and a.exp.is_Integer and a.exp < 0 and a.base.is_Add, lambda a: flat(a.base) ** a.exp)
        if isinstance(l, sp.log):
            u = flat(l.args[0])
            l = sp.log(u.as_independent(X, Y, as_Add=False)[1])
        terms.append((c, l))
    if not terms: return None
    q = [sp.sympify(c).as_coeff_Mul()[0] for c, _ in terms]
    if not all(a.is_Rational for a in q): return None
    k = Rational(sp.ilcm(1, *[a.q for a in q]), sp.igcd(0, *[a.p for a in q]))
    return sp.Add(*[c * k * l for c, l in terms]) if k.is_finite else None

def all_branches(problem, fs, back, seconds):
    """one first integral for each slope y' = f(x, y)"""
    t0 = time.time()
    ass = {k: v for k, v in (problem.get('assume') or {}).items()}
    sols = []; meth = []
    if len(fs) > 1:
        fs = [f for f in fs if quiet(lambda: real_somewhere(f, X, Y, ass), 3, True)]
        if not fs: return None
    for f in fs:
        B = Branch(f, ass, (seconds - (time.time() - t0)) / (len(fs) - len(sols)) - 0.5)
        P = B.run()
        if P is None: return None
        meth.append(B.method)
        s = finish(problem, f, P, back, ass)
        if s is None: return None
        sols += s
    return {'solutions': sols, 'method': '; '.join(meth)}

def clear():
    integ._cache.clear(); integ.FR.p = None; ab.DEPTH = 0

def reset():
    from .. import solve
    solve.reset()

def run(problem, seconds, log=None):
    """the door that plugback/solve.py knows: all first-order methods, see ../solve.py"""
    from .. import solve
    return solve.run(problem, seconds, log)
