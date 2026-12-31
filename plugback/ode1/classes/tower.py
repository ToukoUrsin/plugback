"""Differential field Q(gens) with two derivations d/dx and d/dy, generators built from the
kernels of the equation (exponentials, logs, tan of half angles, radicals, unknown functions).
Source: Bronstein, Symbolic Integration I (2005), ch. 3 and 9 (monomial towers, structure theorems);
here independence of the generators is assumed, every final answer is checked numerically."""
import random
import sympy as sp
import flint
from ... import field as FD
from sympy import S, Symbol, Rational, Integer
from math import gcd as igcd

class TowerError(Exception):
    pass

_cnt = [0]

class Frac:
    __slots__ = ('n', 'd', 'K')
    def __init__(self, K, n, d=None, red=True):
        self.K = K
        if d is None:
            d = K.one_p
        elif red:
            if d == 0:
                raise ZeroDivisionError
            n, d = FD.cancel(n, d)
        self.n = n; self.d = d
    def _c(self, o):
        if isinstance(o, Frac):
            return o
        if isinstance(o, int):
            return Frac(self.K, self.K.one_p * o)
        if isinstance(o, (sp.Rational,)):
            return Frac(self.K, self.K.one_p * int(o.p), self.K.one_p * int(o.q))
        raise TypeError(type(o))
    def __add__(self, o):
        o = self._c(o)
        return self.K.low(*FD.add_frac(self.n, self.d, o.n, o.d))
    __radd__ = __add__
    def __neg__(self):
        return Frac(self.K, -self.n, self.d, False)
    def __sub__(self, o):
        return self + (-self._c(o))
    def __rsub__(self, o):
        return (-self) + o
    def __mul__(self, o):
        o = self._c(o)
        return self.K.low(*FD.mul_frac(self.n, self.d, o.n, o.d))
    __rmul__ = __mul__
    def __truediv__(self, o):
        o = self._c(o)
        if o.is_zero():
            raise ZeroDivisionError
        return self.K.low(*FD.mul_frac(self.n, self.d, *((-o.d, -o.n) if o.n.leading_coefficient() < 0 else (o.d, o.n))))
    def __rtruediv__(self, o):
        return self._c(o) / self
    def __pow__(self, k):
        if k < 0:
            return (1 / self) ** (-k)
        if self.K.algs:
            r = self._c(1)
            for _ in range(k):
                r = r * self
            return r
        return Frac(self.K, FD.power(self.n, k), FD.power(self.d, k), False)
    def is_zero(self):
        return self.n == 0
    def __eq__(self, o):
        return (self - o).is_zero()
    def __hash__(self):
        return hash(str(self))
    def dx(self):
        return self.K.deriv(self, 0)
    def dy(self):
        return self.K.deriv(self, 1)
    def sym(self):
        return self.K.to_sympy(self)
    def has(self, i):
        return self.n.degrees()[i] > 0 or self.d.degrees()[i] > 0
    def __repr__(self):
        return '(%s)/(%s)' % (self.n, self.d)

def _lin_terms(u, x, y):
    """u -> {monomial: rational}"""
    u = sp.expand(u)
    out = {}
    for t in sp.Add.make_args(u):
        c, m = t.as_coeff_Mul()
        if not c.is_Rational:
            c, m = S.One, t
        out[m] = out.get(m, 0) + c
    return {m: c for m, c in out.items() if c != 0}

def _basis(vecs, split):
    """list of dict -> (basis list of dict, coords function)"""
    keys = []
    for v in vecs:
        for k in v:
            if k not in keys:
                keys.append(k)
    if not keys:
        return [], None
    M = sp.Matrix([[sp.Rational(v.get(k, 0)) for k in keys] for v in vecs])
    if split:
        basis = [{k: S.One} for k in keys]
    else:
        # greedy independent subset, simplest first
        order = sorted(range(len(vecs)), key=lambda i: (len(vecs[i]), sum(abs(c) for c in vecs[i].values())))
        rows = []; basis = []
        for i in order:
            R = sp.Matrix(rows + [list(M.row(i))])
            if R.rank() == len(rows) + 1:
                rows.append(list(M.row(i))); basis.append(dict(vecs[i]))
    B = sp.Matrix([[b.get(k, 0) for k in keys] for b in basis])
    # coordinates of every vec, then scale the basis so that all are integers
    coords = []
    G = (B * B.T)
    Gi = G.inv()
    for i in range(len(vecs)):
        coords.append(list(M.row(i) * B.T * Gi))
    for j in range(len(basis)):
        den = 1; num = 0
        for c in coords:
            den = sp.ilcm(den, c[j].q)
        for c in coords:
            num = sp.igcd(num, int(c[j] * den))
        f = sp.Rational(num, den) if num else S.One
        basis[j] = {k: v * f for k, v in basis[j].items()}
    return basis, None

def tidy_exp(B):
    """exp(B) with c*log(b) written as b^c (the same principal value)"""
    r = S.One; rest = S.Zero
    for t in sp.Add.make_args(sp.expand(B)):
        c, l = t.as_independent(sp.log)
        if isinstance(l, sp.log) and not c.has(sp.log): r *= l.args[0] ** sp.cancel(c)
        else: rest += t
    return r * sp.exp(rest)

class Gen:
    def __init__(self, sym, val, kind):
        self.sym = sym; self.val = val; self.kind = kind
        self.dx = self.dy = None
        self.alg = None      # (q, base expr in symbols)

class Tower:
    def __init__(self, exprs, x, y=None, split=False, maxgen=44, extra=()):
        self.x = x; self.y = y; self.split = split; self.maxgen = maxgen
        self.gens = {}       # key -> Gen
        self.order = []
        self.elim = {}       # variable -> expr in gens
        self.exp_basis = []; self.trig_basis = []
        exprs = [sp.sympify(e) for e in exprs]
        exprs = [self._pre(e) for e in exprs]
        allx = exprs + [self._pre(e) for e in extra]
        if any(e.has(sp.sin, sp.cos, sp.sec, sp.csc) for e in allx):
            allx = [self._trig(e) for e in allx]; allx = self._even(allx)
        self._scan(allx)
        self.nex = [self._norm(e) for e in allx]
        self._close()
        self._build()
        self.el = [self.from_sym(e) for e in self.nex]

    # --- preprocessing -------------------------------------------------
    def _pre(self, e):
        e = e.replace(lambda t: isinstance(t, sp.Abs), lambda t: t.args[0] * sp.sign(t.args[0])) if e.has(sp.Abs) else e
        if e.has(sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch):
            e = e.rewrite(sp.exp)
        if e.has(sp.log):
            e = e.replace(sp.log, self._explog)
        return sp.powsimp(e, deep=True, combine='exp') if e.has(sp.exp) else e

    def _trig(self, e):
        """sin(u + c), c a number -> sums; if only even combinations of sin u, cos u occur, everything is written in tan u
        (the angle u itself instead of u/2 keeps the degrees low)"""
        TR = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
        def shift(t):
            u = sp.expand(t.args[0]); c, r = u.as_independent(*[s for s in (self.x, self.y) if s is not None], as_Add=True)
            if c == 0 or r == 0 or not c.is_number: return t
            s, k = sp.sin(r) * sp.cos(c) + sp.cos(r) * sp.sin(c), sp.cos(r) * sp.cos(c) - sp.sin(r) * sp.sin(c)
            return {sp.sin: s, sp.cos: k, sp.tan: s / k, sp.cot: k / s, sp.sec: 1 / k, sp.csc: 1 / s}[type(t)]
        e = e.replace(lambda t: isinstance(t, TR), shift)
        return e
    def _even(self, exprs):
        TR = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)
        args = {t.args[0] for e in exprs for t in e.atoms(*TR)}
        if not args or not any(e.has(sp.sin, sp.cos, sp.sec, sp.csc) for e in exprs): return exprs
        a = sorted(args, key=sp.count_ops)[0]
        ks = [sp.cancel(b / a) for b in args]
        if not all(k.is_Rational for k in ks): return exprs
        g = ks[0]
        for k in ks: g = sp.gcd(g, k)
        u = a * g; s, c, T = sp.symbols('_sn _cs _tn')
        def one(t):
            k = int(sp.cancel(t.args[0] / u)); m = abs(k); sg = 1 if k > 0 else -1
            z = sp.expand((c + sp.I * s) ** m); re = z.subs(sp.I, 0); im = sp.expand((z - re) / sp.I) * sg
            return {sp.sin: im, sp.cos: re, sp.tan: im / re, sp.cot: re / im, sp.sec: 1 / re, sp.csc: 1 / im}[type(t)]
        out = []
        for e in exprs:
            f = e.replace(lambda t: isinstance(t, TR), one)
            if not f.has(s, c): out.append(f); continue
            f = f.subs(s, T * c)
            f = sp.cancel(sp.together(f)) if f.is_rational_function(c) else None
            if f is None: return exprs
            n, d = sp.fraction(f)
            pn, pd = sp.Poly(n, c), sp.Poly(d, c)
            par = {m[0] % 2 for m in pn.monoms()} | {m[0] % 2 for m in pd.monoms()}
            if len(par) > 1: return exprs
            q = 1 / (1 + T ** 2); o = par.pop()
            half = lambda P: sum(co * q ** ((m[0] - o) // 2) for m, co in P.terms())
            out.append((half(pn) / half(pd)).subs(T, sp.tan(u)))
        return out

    def _explog(self, a):
        if a.is_number:
            return sp.log(a)
        a = sp.factor(sp.together(a))
        out = S.Zero
        for f in sp.Mul.make_args(a):
            b, k = f.as_base_exp()
            if b is sp.E or isinstance(f, sp.exp):
                out += (f.exp if isinstance(f, sp.exp) else k)
            elif f.is_number:
                if f.is_negative:
                    f = -f
                if f != 1:
                    out += sp.log(f)
            else:
                if b.could_extract_minus_sign():
                    b = -b
                out += k * sp.log(b)
        return out

    def _dep(self, e):
        return e.has(self.x) or (self.y is not None and e.has(self.y))

    def _scan(self, exprs):
        ev = []; tv = []; pows = []
        def exparg(u):
            t = _lin_terms(u, self.x, self.y)
            t.pop(S.One, None)
            for k in [k for k, c in t.items() if isinstance(k, sp.log) and c.is_Integer]: t.pop(k)
            if t: ev.append(t)
        seen = set()
        for e in exprs:
            for t in sp.preorder_traversal(e):
                if t in seen: continue
                seen.add(t)
                if isinstance(t, sp.exp):
                    exparg(t.exp)
                elif isinstance(t, sp.Pow):
                    if t.base is sp.E:
                        exparg(t.exp)
                    elif t.exp.is_Integer:
                        pass
                    elif t.exp.is_Rational:
                        pows.append((t.base, t.exp))
                    else:
                        exparg(sp.expand(t.exp) * sp.log(t.base, evaluate=False) if not t.base.is_number else t.exp * sp.log(t.base))
                elif isinstance(t, (sp.sin, sp.cos, sp.sec, sp.csc)):
                    v = _lin_terms(t.args[0], self.x, self.y)
                    tv.append({k: c / 2 for k, c in v.items()})
                elif isinstance(t, (sp.tan, sp.cot)):
                    tv.append(_lin_terms(t.args[0], self.x, self.y))
        self.exp_basis = _basis(ev, self.split)[0] if ev else []
        self.trig_basis = _basis(tv, self.split)[0] if tv else []
        # radicals: one variable can be eliminated by a radical whose base is Moebius in it
        bases = {}
        for b, k in pows:
            b = sp.factor(sp.together(b))
            bases[b] = sp.ilcm(bases.get(b, 1), k.q)
        self.radq = bases
        for v in ([self.y] if self.y is not None else []) + [self.x]:
            c = [b for b in bases if b.has(v) and not (b.is_number)]
            c = [b for b in c if self._moeb(b, v)]
            if not c: continue
            c.sort(key=lambda b: (b != v, sp.count_ops(b)))
            b = c[0]
            if any(b.has(w) and w in self.elim for w in (self.x, self.y) if w is not None): continue
            if len(self.elim) and v is self.x and any(ee.has(self.x) and v in b.free_symbols for ee in self.elim.values()):
                # y already expressed through x and a radical: still fine, x is replaced below
                pass
            q = bases[b]
            g = self._new(('rad', b), b ** Rational(1, q), 'rad')
            r = Symbol('_z')
            sol = sp.solve(sp.numer(sp.together(b - r)), v)
            if len(sol) != 1: raise TowerError('moebius')
            self.elim[v] = sol[0].subs(r, g.sym ** q)
            self.radq.setdefault(b, q)
        # clean: eliminated y may still mention x that is eliminated too
        if self.x in self.elim and self.y in self.elim:
            self.elim[self.y] = self.elim[self.y].subs(self.x, self.elim[self.x])

    def _moeb(self, b, v):
        o = self.x if v is self.y else self.y
        if not b.is_rational_function(v): return False
        n, d = sp.fraction(sp.together(b))
        try:
            return (sp.degree(n, v) <= 1 and sp.degree(d, v) <= 1 and sp.Poly(sp.diff(b, v), v) is not None) if d.has(v) else sp.degree(n, v) == 1
        except Exception:
            return sp.degree(n, v) <= 1 and sp.degree(d, v) <= 1

    def _new(self, key, val, kind):
        if key in self.gens:
            return self.gens[key]
        if len(self.gens) > self.maxgen:
            raise TowerError('too many generators')
        _cnt[0] += 1
        g = Gen(Symbol('_g%d' % _cnt[0]), val, kind)
        self.gens[key] = g; self.order.append(g)
        return g

    # --- normal form: rational expression in generator symbols ---------
    def _var(self, v):
        if v in self.elim:
            return self.elim[v]
        return v

    def _coords(self, u, basis):
        t = _lin_terms(u, self.x, self.y)
        rest = t.pop(S.One, S.Zero)
        out = [0] * len(basis)
        if t:
            keys = sorted({k for b in basis for k in b} | set(t), key=str)
            A = sp.Matrix([[b.get(k, 0) for b in basis] for k in keys])
            rhs = sp.Matrix([t.get(k, 0) for k in keys])
            syms = sp.symbols('c0:%d' % len(basis))
            sol = sp.linsolve((A, rhs), *syms)
            if not sol: return None
            s = list(sol)[0]
            if any(not z.is_Integer for z in s): return None
            out = [int(z) for z in s]
        return out, rest

    def _exp(self, u):
        pre = S.One
        if u.has(sp.log):                       # exp(k log b) = b^k for whole k
            t = _lin_terms(u, self.x, self.y)
            for k, co in t.items():
                if isinstance(k, sp.log) and co.is_Integer: pre *= self._norm(k.args[0]) ** co; u = u - co * k
            u = sp.expand(u)
            if u == 0: return pre
        c = self._coords(u, self.exp_basis)
        if c is None:
            t = _lin_terms(u, self.x, self.y); t.pop(S.One, None)
            self.exp_basis.append(t)
            c = self._coords(u, self.exp_basis)
        ks, rest = c
        r = S.One
        for k, b in zip(ks, self.exp_basis):
            if k:
                arg = sp.Add(*[co * m for m, co in b.items()])
                g = self._new(('exp', arg), tidy_exp(arg), 'exp'); g.arg = arg
                r *= g.sym ** k
        if rest != 0:
            g = self._new(('const', 'E', rest.q), sp.exp(Rational(1, rest.q)), 'const')
            r *= g.sym ** rest.p
        return pre * r

    def _tan(self, u):
        """tan(u) through tan of the basis angles"""
        c = self._coords(u, self.trig_basis)
        if c is None:
            t = _lin_terms(u, self.x, self.y)
            t.pop(S.One, None)
            if t: self.trig_basis.append(t)
            c = self._coords(u, self.trig_basis)
        ks, rest = c
        tot = S.Zero
        terms = []
        for k, b in zip(ks, self.trig_basis):
            if k:
                arg = sp.Add(*[co * m for m, co in b.items()])
                g = self._new(('tan', arg), sp.tan(arg), 'tan')
                terms.append((k, g.sym))
        if rest != 0:
            g = self._new(('const', 'tan', rest), sp.tan(rest), 'const')
            terms.append((1, g.sym))
        def add(a, b):
            return sp.cancel((a + b) / (1 - a * b))
        first = True
        for k, t in terms:
            a = abs(k); m = None
            for _ in range(a):
                m = t if m is None else add(m, t)
            if k < 0: m = -m
            tot = m if first else add(tot, m)
            first = False
        return tot

    def _norm(self, e):
        if e.is_Rational:
            return e
        if e.is_Symbol:
            return self._var(e)
        if e is S.ImaginaryUnit:
            g = self._new(('alg', 'I'), S.ImaginaryUnit, 'alg'); g.alg = (2, Integer(-1)); return g.sym
        if e.is_Add:
            return sp.Add(*[self._norm(a) for a in e.args])
        if e.is_Mul:
            return sp.Mul(*[self._norm(a) for a in e.args])
        if isinstance(e, sp.exp):
            return self._exp(e.exp)
        if e.is_Pow:
            b, k = e.args
            if b is sp.E: return self._exp(k)
            if k.is_Integer: return self._norm(b) ** k
            if k.is_Rational: return self._rad(b, k)
            if b.is_number: return self._exp(k * sp.log(b))
            return self._exp(sp.expand(k) * sp.log(b, evaluate=False))
        if isinstance(e, sp.log):
            if e.args[0].is_number:
                return self._new(('const', e), e, 'const').sym
            return self._new(('log', e.args[0]), e, 'log').sym
        if isinstance(e, sp.tan): return self._tan(e.args[0])
        if isinstance(e, sp.cot): return 1 / self._tan(e.args[0])
        if isinstance(e, (sp.sin, sp.cos, sp.sec, sp.csc)):
            t = self._tan(e.args[0] / 2)
            s = 2 * t / (1 + t ** 2); c = (1 - t ** 2) / (1 + t ** 2)
            return {sp.sin: s, sp.cos: c, sp.sec: 1 / c, sp.csc: 1 / s}[type(e)]
        if not self._dep(e):
            return self._new(('const', e), e, 'const').sym
        return self._new(('fun', e), e, 'fun').sym

    def _rad(self, b, k):
        b0 = b
        b = sp.factor(sp.together(b))
        if b.is_Rational and b > 0 and False: pass
        if b.is_Mul and b.args[0].is_number and b.args[0].is_positive and not b.args[0].is_Integer:
            pass
        q = self.radq.get(b)
        if q is None or q % k.q: q = k.q if q is None else sp.ilcm(q, k.q)
        if ('rad', b) in self.gens:
            g = self.gens[('rad', b)]
            q = sp.Pow(g.val, 1).as_base_exp()[1].q if g.kind == 'rad' else g.alg[0]
            if q % k.q: raise TowerError('radical index')
        else:
            g = self._new(('rad', b), b ** Rational(1, q), 'alg')
            g.alg = (int(q), self._norm(b))
        e = int(k * q)
        w, r = divmod(e, int(q))
        return self._norm(b) ** w * g.sym ** r

    # --- derivations ---------------------------------------------------
    def _close(self):
        i = 0
        depth = {}
        while i < len(self.order):
            g = self.order[i]; i += 1
            if g.kind == 'const' or (g.alg and not self._dep(g.val)):
                g.dx = g.dy = S.Zero; continue
            dv = depth.get(g.sym, 0)
            if dv > (6 if self.y is not None and g.val.has(self.y) else 4):
                g.dx = sp.nan if g.val.has(self.x) else S.Zero; g.dy = sp.nan if self.y is not None and g.val.has(self.y) else S.Zero; continue
            n0 = len(self.order)
            if g.kind == 'rad':
                b, k = g.val.as_base_exp()
                q = k.q
                nb = self._norm(b)
                g.dx = g.sym * self._norm(sp.diff(b, self.x)) / nb / q
                g.dy = g.sym * self._norm(sp.diff(b, self.y)) / nb / q if self.y is not None else S.Zero
            elif g.kind == 'exp':
                a = g.arg
                g.dx = g.sym * self._norm(self._pre(sp.diff(a, self.x).doit()))
                g.dy = g.sym * self._norm(self._pre(sp.diff(a, self.y).doit())) if self.y is not None else S.Zero
            elif g.alg:
                b, k = g.val.as_base_exp()
                g.dx = g.sym * self._norm(sp.diff(b, self.x)) / g.alg[1] / g.alg[0]
                g.dy = g.sym * self._norm(sp.diff(b, self.y)) / g.alg[1] / g.alg[0] if self.y is not None else S.Zero
            else:
                g.dx = self._norm(self._pre(sp.diff(g.val, self.x).doit()))
                g.dy = self._norm(self._pre(sp.diff(g.val, self.y).doit())) if self.y is not None else S.Zero
            for h in self.order[n0:]:
                depth[h.sym] = dv + (1 if g.kind == 'fun' else 0)

    def _build(self):
        free = set()
        for e in self.nex: free |= e.free_symbols
        for g in self.order:
            for e in (g.dx, g.dy, g.alg[1] if g.alg else None):
                if e is not None and e is not sp.nan: free |= e.free_symbols
        gs = {g.sym for g in self.order}
        self.params = sorted([s for s in free if s not in gs and s != self.x and s != self.y], key=str)
        if self.y is not None and self.y not in self.elim: free.add(self.y)
        if self.x not in self.elim: free.add(self.x)
        self.vars = []
        for v in (self.y, self.x):
            if v is not None and v not in self.elim: self.vars.append(v)
        self.syms = [g.sym for g in self.order] + self.vars + self.params
        # y (or the radical that replaces it) is moved to the front
        self.names = tuple('v%d' % i for i in range(len(self.syms)))
        self.idx = {s: i for i, s in enumerate(self.syms)}
        self.ctx = flint.fmpz_mpoly_ctx.get(self.names, flint.Ordering.lex)
        self.nv = len(self.syms)
        self.one_p = self.ctx.constant(1)
        self.zero_p = self.ctx.constant(0)
        self.algs = []
        self.gp = [self.ctx.gen(i) for i in range(self.nv)]
        self.one = Frac(self, self.one_p); self.zero = Frac(self, self.zero_p)
        algs = []
        for g in self.order:
            if g.alg:
                algs.append((self.idx[g.sym], int(g.alg[0]), self.from_sym(g.alg[1])))
        self.algs = algs
        self.D = [[None] * self.nv, [None] * self.nv]
        bysym = {g.sym: g for g in self.order}
        for i, s in enumerate(self.syms):
            if s in bysym:
                for j, e in enumerate((bysym[s].dx, bysym[s].dy)):
                    if e is sp.nan: self.D[j][i] = None
                    else: self.D[j][i] = self.from_sym(e)
            else:
                self.D[0][i] = self.one if s == self.x else self.zero
                self.D[1][i] = self.one if s == self.y else self.zero
        self.vals = {g.sym: g.val for g in self.order}
        self.xgens = [i for i in range(self.nv) if self.D[0][i] is None or not self.D[0][i].is_zero()]
        self.ygens = [i for i in range(self.nv) if self.D[1][i] is None or not self.D[1][i].is_zero()]

    # --- arithmetic ----------------------------------------------------
    def mk(self, n, d):
        f = Frac(self, n, d)
        if self.algs:
            f = self._red(f)
        return f

    def low(self, n, d):
        """n/d is in lowest terms already"""
        f = Frac(self, n, d, False)
        return self._red(f) if self.algs else f

    def _red(self, f):
        for i, q, B in self.algs:
            dn = f.n.degrees()[i]; dd = f.d.degrees()[i]
            if dn >= q or dd >= q:
                f = self._redp(f.n, i, q, B) / self._redp(f.d, i, q, B)
        # rationalise square roots in the denominator
        for i, q, B in self.algs:
            if q == 2 and f.d.degrees()[i] == 1:
                c = self.coeffs_p(f.d, i)
                a = c.get(0, self.zero_p); b = c.get(1, self.zero_p)
                conj = a - b * self.gp[i]
                num = FD.mul(f.n, conj)
                den = Frac(self, FD.mul(a, a)) - Frac(self, FD.mul(b, b)) * B
                nn = self._redp(num, i, q, B)
                f = Frac(self, *FD.mul_frac(nn.n, nn.d, den.d, den.n))
        return f

    def _redp(self, p, i, q, B):
        c = self.coeffs_p(p, i)
        acc = {}
        res = Frac(self, self.zero_p)
        m = max(c) if c else 0
        Bp = {0: Frac(self, self.one_p)}
        for k in range(1, m // q + 1):
            Bp[k] = Frac(self, FD.mul(Bp[k - 1].n, B.n), FD.mul(Bp[k - 1].d, B.d))
        num = self.zero_p; D = Bp[m // q].d if m // q else self.one_p
        for k, a in c.items():
            w, r = divmod(k, q)
            num += FD.mul(FD.mul(a * self.gp[i] ** r, Bp[w].n), D // Bp[w].d)
        return Frac(self, num, D)

    def coeffs_p(self, p, i):
        out = {}
        for e, c in p.to_dict().items():
            k = e[i]
            e2 = e[:i] + (0,) + e[i + 1:]
            out.setdefault(k, {})[e2] = c
        return {k: self.ctx.from_dict(v) for k, v in out.items()}

    def deriv(self, f, j):
        r = None
        n, d = f.n, f.d
        D = self.D[j]
        tot = self.zero
        def dp(p):
            t = self.zero; dg = p.degrees()
            for i in range(self.nv):
                if dg[i] <= 0: continue
                if D[i] is None: raise TowerError('derivative depth')
                if not D[i].is_zero(): t = t + self.mk(p.derivative(i), self.one_p) * D[i]
            return t
        dn, dd = dp(n), dp(d)           # (n/d)' = (n' - n d'/d) / d, and d'/d has few factors
        r = dn if dd.is_zero() else dn - Frac(self, n) * (dd / Frac(self, d))
        return r / Frac(self, d)

    def gen(self, i):
        return Frac(self, self.gp[i])

    def const(self, r):
        r = sp.Rational(r)
        return Frac(self, self.one_p * int(r.p), self.one_p * int(r.q))

    def from_sym(self, e):
        e = sp.sympify(e)
        if e.is_Rational:
            return self.const(e)
        if e.is_Symbol:
            if e not in self.idx: raise TowerError('unknown symbol %s' % e)
            return self.gen(self.idx[e])
        if e.is_Add:
            r = self.zero
            for a in e.args: r = r + self.from_sym(a)
            return r
        if e.is_Mul:
            r = self.one
            for a in e.args: r = r * self.from_sym(a)
            return r
        if e.is_Pow and e.exp.is_Integer:
            return self.from_sym(e.base) ** int(e.exp)
        raise TowerError('not rational: %s' % e)

    def conv(self, e):
        """sympy expression in x, y whose kernels are already known"""
        n0 = len(self.order)
        r = self._norm(self._pre(e))
        if len(self.order) != n0: raise TowerError('new kernel')
        return self.from_sym(r)

    def poly_sym(self, p):
        s = S.Zero
        terms = []
        for e, c in p.to_dict().items():
            t = Integer(int(c))
            for i, k in enumerate(e):
                if k: t *= self.syms[i] ** k
            terms.append(t)
        return sp.Add(*terms)

    def to_sympy(self, f, factor=True):
        def fp(p):
            if not factor: return self.poly_sym(p)
            c, fs = FD.factor(p)
            r = Integer(int(c))
            for q, k in fs: r *= self.poly_sym(q) ** int(k)
            return r
        r = fp(f.n) / fp(f.d)
        return r.xreplace({s: v for s, v in self.vals.items()})
