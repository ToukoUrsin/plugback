"""Darboux polynomials and first integrals I = sum c_i log p_i + g/h for y' = f(x, y), f rational in x, y and
exp, log, sin, cos, tan, powers of them (a differential polynomial ring closed under D).
Sources: Darboux 1878; Prelle, Singer 1983 (Trans. AMS 279); extactic curves: Pereira 2001 and
Bostan, Cheze, Cluzeau, Weil 2013 (arXiv:1310.2778); exponential factors: Christopher 1999, Llibre, Zhang 2009."""
import itertools, math, random, time
import sympy as sp
import flint
from sympy import S, Dummy, Rational
from .core import *
from .integ import integrate
from ...check import quadrant
from ... import linalg
from ...field import Field
from .explicit import clean_exp, simp, numzero
from sympy.core.function import AppliedUndef

class NoTower(Exception):
    pass

class Tower:
    """x, y > 0. gens: symbols with value (expression), and total derivative along the flow."""
    def __init__(self, f, x, y):
        self.x, self.y = x, y
        self.consts = None
        self.val = {}                     # symbol -> expression in x, y
        self.sub = {}
        f = f.replace(lambda a: isinstance(a, sp.log), lambda a: sp.expand_log(a, force=True))
        f = f.rewrite([sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch], sp.exp) if f.has(sp.sinh, sp.cosh, sp.tanh, sp.coth, sp.sech, sp.csch) else f
        if f.atoms(AppliedUndef) or f.has(sp.Integral, sp.Derivative, sp.sign, sp.Abs): raise NoTower()
        self.params = sorted(f.free_symbols - {x, y}, key=str)
        # roots of x and y
        dx = dy = 1
        for a in f.atoms(sp.Pow):
            if a.exp.is_Rational and not a.exp.is_Integer:
                if a.base == x: dx = math.lcm(dx, int(a.exp.q))
                elif a.base == y: dy = math.lcm(dy, int(a.exp.q))
        self.X, self.Y = Dummy('X', positive=True), Dummy('Y', positive=True)
        self.gens = [self.X, self.Y]
        self.val[self.X], self.val[self.Y] = x**Rational(1, dx), y**Rational(1, dy)
        self.f = f
        self.xx, self.yy = self.X**dx, self.Y**dy
        self.expo = {}
        self.trig = {}
        self.only_tan = {}
        args = {}
        for a in f.atoms(sp.exp):
            for t in sp.Add.make_args(sp.expand(a.args[0])):
                c, m = t.as_coeff_Mul()
                args.setdefault(m, []).append(c)
        for a in f.atoms(sp.Pow):
            if isinstance(a, sp.exp) or a.exp.is_Rational: continue
            if a.base in (x, y) and not a.exp.has(x, y):
                for t in sp.Add.make_args(sp.expand(a.exp)):
                    c, m = t.as_coeff_Mul()
                    if m != 1: args.setdefault(m*sp.log(a.base), []).append(c)
            elif not a.base.has(x, y):
                for t in sp.Add.make_args(sp.expand(a.exp*sp.log(a.base))):
                    c, m = t.as_coeff_Mul()
                    args.setdefault(m, []).append(c)
            else: raise NoTower()
        for m, cs in args.items():
            if any(not c.is_Rational for c in cs): raise NoTower()
            L = 1
            for c in cs: L = math.lcm(L, int(c.q))
            g = 0
            for c in cs: g = math.gcd(g, int(c*L))
            k = Rational(g, L)
            s = Dummy('E', positive=True)
            self.expo[m] = (s, k)
            self.gens.append(s)
            self.val[s] = clean_exp(sp.exp(k*m))
        tr = {}
        for a in f.atoms(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
            u = a.args[0]
            if u.could_extract_minus_sign(): u = -u
            tr.setdefault(u, set()).add(a.func)
        # multiples of the same angle
        base = {}
        for u in tr:
            for b in base:
                q = sp.cancel(u/b)
                if q.is_Rational:
                    base[b].append((u, q)); break
            else: base[u] = [(u, S.One)]
        for b, l in base.items():
            L = 1
            for u, q in l: L = math.lcm(L, int(q.q))
            g = 0
            for u, q in l: g = math.gcd(g, int(q*L))
            k = Rational(g, L)
            only_tan = all(tr[u] <= {sp.tan, sp.cot} for u, q in l)
            # cos(2u), sin(2u) are rational in tan(u)
            if not only_tan and all(int(q/k) % 2 == 0 for u, q in l): only_tan = True
            s = Dummy('T', real=True)
            w = b*k if only_tan else b*k/2
            self.gens.append(s)
            self.val[s] = sp.tan(w) if only_tan else sp.sin(b*k)/(1 + sp.cos(b*k))
            self.only_tan[s] = only_tan and all(tr[u] <= {sp.tan, sp.cot} for u, q in l)
            self.trig[s] = (w, sorted([(u, int(q/k)*(1 if only_tan else 2)) for u, q in l], key=lambda t: t[1]))
        self.logs = {}
        for a in f.atoms(sp.log):
            u = a.args[0]
            s = Dummy('L', real=True)
            self.gens.append(s)
            self.val[s] = a
            self.logs[a] = s
        if len(self.gens) > 6: raise NoTower()
        F = self.conv(f)
        # derivatives along the flow
        self.D0 = {}
        ring = set(self.gens) | set(self.params)
        for s in self.gens:
            v = self.val[s]
            if s in self.trig:
                w = self.trig[s][0]
                fac = 1 + s**2
            elif s in (self.X, self.Y):
                w, fac = None, None
            elif s in self.logs.values():
                w, fac = v, 1
            else:
                w = next(m*k for m, (q, k) in self.expo.items() if q == s)
                fac = s
            if w is None:
                b = self.X if s == self.X else self.Y
                n = dx if s == self.X else dy
                self.D0[s] = b**(1 - n)/n*(1 if s == self.X else F)
            else:
                self.D0[s] = fac*(self.conv(w.diff(x)) + F*self.conv(w.diff(y)))
        self.F = F
        self.Fy = f.diff(y)
        self.R = Ring(self.gens, self.params)
        fr = [sp.fraction(sp.cancel(sp.together(self.D0[s]))) for s in self.gens]
        L = S.One
        for n, d in fr: L = sp.lcm(L, d)
        ex = [sp.expand(sp.cancel(n*L/d)) for n, d in fr]
        c = 1
        for e in ex:
            for t in sp.Poly(e, *self.R.all).coeffs(): c = math.lcm(c, int(t.q)) if t.is_Rational else 1/0
        L = L*c
        polys = [self.R.poly(e*c) for e in ex]
        g = polys[0]
        for p in polys[1:]: g = g.gcd(p)
        if not g.is_zero() and len(g.to_dict()) and not g.is_constant():
            polys = [self.R.div(p, g) for p in polys]
        self.scale = sp.cancel(L/self.R.expr(g))              # D = scale * d/dx
        self.D = polys

    def conv(self, e):
        """expression in x, y -> rational expression in the generators"""
        x, y = self.x, self.y
        e = e.replace(lambda a: isinstance(a, sp.log), lambda a: sp.expand_log(a, force=True))
        mp_ = {}
        for a in e.atoms(sp.log): 
            if a not in self.logs: raise NoTower()
            mp_[a] = self.logs[a]
        def ex(m_arg):
            r = S.One
            for t in sp.Add.make_args(sp.expand(m_arg)):
                c, m = t.as_coeff_Mul()
                if m not in self.expo:
                    raise NoTower()
                s, k = self.expo[m]
                q = c/k
                if not q.is_Integer: raise NoTower()
                r *= s**q
            return r
        def rec(a):
            if a == x: return self.xx
            if a == y: return self.yy
            if a in mp_: return mp_[a]
            if a.is_Atom: return a
            if isinstance(a, sp.exp): return ex(a.args[0])
            if a.is_Pow:
                if a.exp.is_Rational:
                    if a.exp.is_Integer: return rec(a.base)**a.exp
                    if a.base == x: return self.X**(a.exp*sp.degree(self.xx, self.X))
                    if a.base == y: return self.Y**(a.exp*sp.degree(self.yy, self.Y))
                    if not a.base.has(x, y): raise NoTower()
                    raise NoTower()
                if a.base in (x, y):
                    c = sum((t for t in sp.Add.make_args(sp.expand(a.exp)) if t.is_Rational), S.Zero)
                    return ex(sp.expand((a.exp - c)*sp.log(a.base))) * rec(a.base**c)
                return ex(sp.expand(a.exp*sp.log(a.base)))
            if a.is_Add or a.is_Mul: return a.func(*[rec(q) for q in a.args])
            if a.func in (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
                u, sg = a.args[0], 1
                if u.could_extract_minus_sign(): u, sg = -u, -1
                for s, (w, l) in self.trig.items():
                    n = sp.cancel(u/w)
                    if n.is_Integer:
                        n = int(n)
                        z = sp.Poly(sp.expand((1 + sp.I*s)**n), s)
                        c = sum(sp.re(k)*s**m[0] for m, k in z.terms())
                        d = sum(sp.im(k)*s**m[0] for m, k in z.terms())
                        # (1+is)^n = (1+s^2)^(n/2) (cos + i sin)
                        if a.func == sp.tan: return sg*d/c
                        if a.func == sp.cot: return sg*c/d
                        if n % 2: raise NoTower()
                        q = (1 + s**2)**(n//2)
                        return {sp.sin: sg*d/q, sp.cos: c/q, sp.sec: q/c, sp.csc: sg*q/d}[a.func]
            raise NoTower()
        return rec(e)

    def flow(self, p):
        r = self.R.zero
        for i, d in enumerate(self.D):
            q = p.derivative(i)
            if not q.is_zero(): r = r + q*d
        return r

    def value(self, e):
        return e.subs(self.val, simultaneous=True)

class Ring:
    def __init__(self, gens, params):
        self.g, self.pr = list(gens), list(params)
        self.names = ['g%d' % i for i in range(len(gens))] + ['a%d' % i for i in range(len(params))]
        self.ctx = flint.fmpz_mpoly_ctx.get(self.names, 'degrevlex')
        self.all = self.g + self.pr
        self.zero = self.ctx.from_dict({})
        self.one = self.ctx.from_dict({(0,)*len(self.all): 1})
    def poly(self, e):
        e = sp.sympify(e)
        P = sp.Poly(sp.expand(e), *self.all)
        d = {}
        L = 1
        for m, c in P.terms():
            if not c.is_Rational: raise NoTower()
            L = math.lcm(L, int(c.q))
        for m, c in P.terms(): 
            if c: d[tuple(int(i) for i in m)] = int(c*L)
        if L != 1: raise NoTower()
        return self.ctx.from_dict(d)
    def expr(self, p):
        return sp.Add(*[sp.Integer(int(c))*sp.Mul(*[g**int(k) for g, k in zip(self.all, m)]) for m, c in p.to_dict().items()])
    def div(self, a, b):
        q, r = divmod(a, b)
        if not r.is_zero(): raise NoTower()
        return q
    def mono(self, *ks):
        m = [0]*len(self.all)
        for i, k in ks: m[i] += k
        return self.ctx.from_dict({tuple(m): 1})

def cofactor(T, p):
    d = T.flow(p)
    if d.is_zero(): return T.R.zero
    q, r = divmod(d, p)
    return q if r.is_zero() else None

def darboux_polys(T, sec=12):
    """irreducible p with p | D p: factors of the data, then factors of extactic determinants of small monomial spaces"""
    R = T.R
    found = {}
    ng = len(T.gens)
    t1 = time.time() + sec
    def test(p):
        if p.is_constant() or p.is_zero(): return
        ex = p.to_dict()
        if all(not any(m[:ng]) for m in ex): return
        lc = p.leading_coefficient()
        if lc < 0: p = -p
        k = str(p)
        if k in found or k in tried: return
        tried.add(k)
        K = cofactor(T, p)
        if K is not None: found[k] = (p, K)
    tried = set()
    def facs(p):
        if p.is_zero(): return
        for q, _ in p.factor()[1]: test(q)
    for i in range(ng): test(R.mono((i, 1)))
    for p in T.D: facs(p)
    for s in T.trig: test(R.poly(1 + s**2))
    n, d = sp.fraction(sp.together(T.F))
    for e in (n, d): facs(R.poly(e))
    # monomial pool
    X, Y = (0, 1), (1, 1)
    one = R.one
    x, y = R.mono(X), R.mono(Y)
    oth = [R.mono((i, 1)) for i in range(2, ng)]
    spaces = [[one, x, y], [one, x, x*y], [one, y, x*y], [x, y, x*y], [one, x, y*y], [one, y, x*x], [one, x*y, x*x], [one, x*y, y*y], [x, x*x, y], [y, y*y, x]]
    for g in oth:
        spaces += [[one, x, g], [one, y, g], [x, y, g], [x, g, x*g], [y, g, y*g], [one, x*y, g], [x, g, y*g], [y, g, x*g], [one, x*g, y*g], [x, y, x*g], [x, y, y*g], [one, x, x*g], [one, y, y*g], [one, x, y*g], [one, y, x*g], [one, x*y, x*g], [one, x*y, y*g], [one, g*g, x]]
    for g, h in itertools.combinations(oth, 2):
        spaces += [[x, g, h], [y, g, h], [one, g, h], [one, x*g, h], [one, y*g, h], [one, x*h, g], [one, y*h, g], [x, g*h, one], [y, g*h, one], [x, y, g*h], [one, x*y, h], [x*y, g, h], [x, y*g, h], [x, y*h, g], [y, x*g, h], [y, x*h, g]]
    big = [[one, x, y, x*y], [one, x*x, x*y, y*y], [one, x, y, x*x], [one, x, y, y*y], [x, y, x*x, x*y], [x, y, y*y, x*y]]
    for g in oth: big += [[one, x, y, g], [one, x, g, x*g], [one, y, g, y*g], [x, y, x*y, g], [one, x*y, g, x], [one, x*y, g, y]]
    big.append([one, x, y, x*x, x*y, y*y])
    mon = [m for m in monomials(T, 4 if ng == 2 else 3 if ng == 3 else 2)]
    pairs = [[a, b] for a, b in itertools.combinations(mon, 2) if a.gcd(b) == one]
    tri = [[a, b, c] for a, b, c in itertools.combinations([m for m in mon if m.total_degree() <= 3], 3) if a.gcd(b).gcd(c) == one] if ng <= 3 else []
    tri.sort(key=lambda V: sum(v.total_degree() for v in V))
    seen = set()
    if ng == 4:
        tri = [[a, b, c] for a, b, c in itertools.combinations(mon, 3) if a.gcd(b).gcd(c) == one]
        tri.sort(key=lambda V: sum(v.total_degree() for v in V))
    # sin and cos have the common denominator d = 1 + T^2: spaces of m, m sin(k u), m cos(k u) with d^k for 1
    trs = []
    for i, s in enumerate(T.gens):
        if s not in T.trig or T.only_tan[s]: continue
        d, sn, cs = R.poly(1 + s**2), R.poly(2*s), R.poly(1 - s**2)
        ms = [one, x, y] + [R.mono((j, 1)) for j in range(2, ng) if j != i]
        ms += [a*b for a, b in itertools.combinations(ms[1:], 2)]
        for D1, fs in ((d, [sn, cs]), (d*d, [sn*cs, cs*cs - sn*sn, sn*d, cs*d, sn*sn])):
            yd = y*D1
            L = [m*D1 for m in ms if str(m) != str(y)] + [m*f for m in ms for f in fs]
            trs += [[yd, a] for a in L] + [[one*D1, a] for a in L if str(a) != str(one*D1)]
            trs += [[yd, a, b] for a, b in itertools.combinations(L, 2)][:260]
    for V in spaces[:11] + pairs + trs[:60] + spaces[11:] + trs[60:] + big + tri[:1200]:
        if time.time() > t1: break
        k = tuple(sorted(str(v) for v in V))
        if k in seen: continue
        seen.add(k)
        E = attempt(lambda: extactic(T, V), min(4, max(.2, t1 - time.time())))
        if E is None: continue
        if E.is_zero(): 
            found['rational'] = found.get('rational') or V
            continue
        attempt(lambda: facs(E), min(5, max(.2, t1 - time.time())))
    rat = found.pop('rational', None)
    return list(found.values()), rat

def extactic(T, V):
    rows = [V]
    for _ in range(len(V) - 1): rows.append([T.flow(v) for v in rows[-1]])
    # strip contents by row to keep things small
    return det(rows)

def det(M):
    n = len(M)
    if n == 1: return M[0][0]
    if n == 2: return M[0][0]*M[1][1] - M[0][1]*M[1][0]
    r = None
    for j in range(n):
        if M[0][j].is_zero(): continue
        s = det([row[:j] + row[j+1:] for row in M[1:]])*M[0][j]
        if j % 2: s = -s
        r = s if r is None else r + s
    return r if r is not None else M[0][0]*0

def split_quadratic(T, p):
    """p = (2a z + b)^2 - d q^2 up to a factor, d a non-square constant: the two factors over Q(sqrt d) and their cofactor difference"""
    ng = len(T.gens)
    dg = p.degrees()
    for i in range(ng):
        if dg[i] != 2: continue
        z = T.gens[i]
        P = sp.Poly(T.R.expr(p), z)
        a, b, c = P.nth(2), P.nth(1), P.nth(0)
        disc = sp.expand(b*b - 4*a*c)
        ct, fl = sp.factor_list(disc)
        d, q = ct, S.One
        ok = True
        for g, k in fl:
            if k % 2:
                if g.free_symbols & set(T.gens): ok = False; break
                d *= g
            q *= g**(k//2)
        if not ok or d == 0: continue
        n, m = sp.fraction(sp.together(d))
        if d.is_Rational:
            s = sp.sqrt(abs(d))
            if s.is_Rational: q, d = q*s, sp.sign(d)
            if d == 1: continue
        u = 2*a*z + b
        # K1 - K2 for p1,2 = u +- sqrt(d) q: D(p1)/p1 - D(p2)/p2 = 2 sqrt(d) (u Dq - q Du)/(q'^2..)
        U, Q = T.R.poly(u), None
        try: Q = T.R.poly(q)
        except NoTower: continue
        num = U*T.flow(Q) - Q*T.flow(U)
        # u^2 - d q^2 = 4 a p
        den = T.R.poly(4*a)*p
        try: k = divmod(num*T.R.one, den)
        except Exception: continue
        if not k[1].is_zero(): continue
        r = sp.sqrt(d) if not (d.is_Rational and d < 0) else sp.sqrt(-d)
        # derivative of L is 2*k: L = log((u + r q)/(u - r q))/r   or   -2*atan(u/(r q))/r = 2*atan(r q/u)/r
        L = sp.log((u + r*q)/(u - r*q))/r if not (d.is_Rational and d < 0) else 2*sp.atan(r*q/u)/r
        return L, k[0]*2
    return None

def nullspace(T, cols):
    """linear relations between the polynomials cols over Q(params)"""
    ng = len(T.gens)
    npar = len(T.params)
    rows = {}
    for j, p in enumerate(cols):
        for m, c in p.to_dict().items():
            rows.setdefault(tuple(m[:ng]), {}).setdefault(j, {})[tuple(m[ng:])] = int(c)
    if not npar:
        rs = list(rows.values())
        M = flint.fmpq_mat(len(rs), len(cols), [flint.fmpq(r.get(j, {}).get((), 0)) for r in rs for j in range(len(cols))]) if rs else None
        if M is None: return [[S(int(i == j)) for i in range(len(cols))] for j in range(len(cols))]
        Rr, rk = M.rref()
        piv = []
        for i in range(rk):
            j = 0
            while Rr[i, j] == 0: j += 1
            piv.append(j)
        out = []
        for fr in range(len(cols)):
            if fr in piv: continue
            v = [S.Zero]*len(cols)
            v[fr] = S.One
            for i, pj in enumerate(piv):
                q = -Rr[i, fr]
                v[pj] = Rational(int(q.p), int(q.q))
            out.append(v)
        return out
    F = T.consts
    if F is None:
        F = T.consts = Field(None)
        for i, s in enumerate(T.params): F.add('k%d' % i, s, 'c')
        F.freeze()
    pad = (0,)*(F.nv - npar)
    mat = [{j: F.ctx.from_dict({m + pad: c for m, c in d.items()}) for j, d in r.items()} for r in rows.values()]
    return [[c.expr() for c in v] for v in linalg.const_nullspace(F, mat, len(cols), len(cols))]

def monomials(T, deg, free=0):
    """monomials up to a total degree; with free > 0 the tangent generators run up to that power on their own"""
    ng = len(T.gens)
    out = []
    tr = [i for i, g in enumerate(T.gens) if free and g in T.trig]
    for m in itertools.product(*[range((free if i in tr else deg) + 1) for i in range(ng)]):
        if sum(k for i, k in enumerate(m) if i not in tr) <= deg: out.append(T.R.mono(*[(i, k) for i, k in enumerate(m) if k]))
    return out

def first_integral(T, sec=20, log=None):
    """linear algebra: sum c_i K_i + D(g/h) = 0"""
    t1 = time.time() + sec
    polys, rat = darboux_polys(T, sec*.6)
    if log is not None: log.append(('darboux', len(T.gens), [str(T.value(T.R.expr(p)))[:60] for p, K in polys]))
    R = T.R
    logs = [(sp.log(R.expr(p)), K) for p, K in polys]
    # exponentials: log E is an expression itself, keep log form
    extra = []
    for p, K in polys:
        s = attempt(lambda: split_quadratic(T, p), 2)
        if s: extra.append(s)
    base = logs + extra
    ng = len(T.gens)
    lp = [(p, K) for p, K in polys]
    # denominators
    hs = [(R.one, R.zero)]
    tr = [R.poly(1 + s**2) for s in T.trig if not T.only_tan[s]]
    trs = {str(p) for p in tr}
    small_ = sorted([t for t in lp if str(t[0]) not in trs], key=lambda t: (len(t[0].to_dict()), t[0].total_degree()))[:7]
    for tot in (1, 2, 3, 4):
        for cmb in itertools.combinations_with_replacement(range(len(small_)), tot):
            if tot > 2 and len(set(cmb)) > 2: continue
            h, Kh = R.one, R.zero
            for i in cmb: h, Kh = h*small_[i][0], Kh + small_[i][1]
            hs.append((h, Kh))
    hm = (6, 4, 2)[min(len(small_)//3, 2)]
    for cmb in itertools.product(range(4), repeat=min(len(small_), 3)):
        if sum(cmb) > 4 and sum(cmb) <= hm:
            h, Kh = R.one, R.zero
            for i, k in enumerate(cmb):
                for _ in range(k): h, Kh = h*small_[i][0], Kh + small_[i][1]
            hs.append((h, Kh))
    c0 = [K for _, K in base]
    N = nullspace(T, c0) if c0 else []
    best = pick(T, N, base, [], None)
    if best is not None: return best, polys
    t = R.one
    Kt = R.zero
    for p in tr: t, Kt = t*p, Kt + cofactor(T, p)
    def attempt_h(h, Kh, dg, free):
        while True:
            ms = monomials(T, dg, free)
            if len(ms) <= 260 or dg <= 1: break
            dg -= 1
        if len(ms) > 400: return None
        hm = str(h)
        ms = [m for m in ms if str(m) != hm]
        cols = [K*h for K in c0] + [T.flow(m) - Kh*m for m in ms]
        N = nullspace(T, cols)
        return pick(T, N, base, ms, h)
    for h, Kh in hs:
        if time.time() > t1: break
        dg = h.total_degree()
        for dd in ((2, 4) if h == R.one else (2,)):
            I = attempt(lambda: attempt_h(h, Kh, dg + dd, 0) if not tr else attempt_h(h*t, Kh + Kt, dg + dd, 2), max(.3, min(8, t1 - time.time())))
            if I is not None: return I, polys
    return None, polys

def pick(T, N, base, ms, h):
    """the simplest non-constant relation"""
    R = T.R
    cand = []
    for v in N:
        I = S.Zero
        c0 = next((c for c in v if c != 0), S.One)
        if T.params: v = [sp.factor(sp.cancel(c/c0)) for c in v]
        for c, (L, K) in zip(v, base): I += c*L
        if ms:
            g = sum((c*R.expr(m) for c, m in zip(v[len(base):], ms)), S.Zero)
            I += sp.factor(sp.together(g/R.expr(h))) if g != 0 else 0
        E = T.value(I)
        if const(E, T.x, T.y): continue
        cand.append((sum(1 for c in v if c != 0), sp.count_ops(E), len(cand), E))
    return min(cand)[3] if cand else None

def const(E, x, y):
    if not (E.has(x) or E.has(y)): return True
    return numzero(E.diff(x)) and numzero(E.diff(y))

def integrating_factor(T, polys, f, x, y, sec=10, log=None):
    """D log mu = -f_y with mu = prod p_i^c_i exp(g/h), then two integrals (Prelle-Singer, Singer 1992)"""
    R = T.R
    # field a d/dx + b d/dy with a = D x, b = D y; m with D log m = -(a_x + b_y) makes m (a dy - b dx) exact
    a0 = T.value(T.scale)
    b0 = T.value(sp.cancel(sp.together(T.scale*T.F)))
    try: rhs = T.conv(sp.expand(a0.diff(x) + b0.diff(y)))
    except NoTower: return None
    n, d = sp.fraction(sp.cancel(sp.together(rhs)))
    try: rhs, di = R.poly(n), R.poly(d)
    except NoTower: return None
    # roots of x or y: X = x^(1/n) may enter the factor although D X is not divisible by X
    rg = [i for i, s in enumerate((T.X, T.Y)) if T.val[s] not in (x, y)]
    extra = R.one
    for i in rg: extra = extra*R.mono((i, 1))
    have = {str(p) for p, _ in polys}
    roots = [(i, R.div(T.D[i]*extra, R.mono((i, 1)))) for i in rg if str(R.mono((i, 1))) not in have]
    t1 = time.time() + sec
    small_ = sorted(polys, key=lambda t: (len(t[0].to_dict()), t[0].total_degree()))[:5]
    hs = [(R.one, R.zero, 0)] + [(p, K, 1) for p, K in small_] + [(p*p, K + K, 2) for p, K in small_] + [(a[0]*b[0], a[1] + b[1], 2) for a, b in itertools.combinations(small_, 2)]
    ng = len(T.gens)
    for h, Kh, _ in hs:
        for dg in ((0,) if h == R.one else ()) + (min(h.total_degree() + 1, 3 if ng == 2 else 2),):
            if time.time() > t1: return None
            ms = [m for m in monomials(T, dg) if str(m) != str(h)] if dg else []
            cols = [K*h*di*extra for _, K in polys] + [(T.flow(m) - Kh*m)*di*extra for m in ms] + [K*h*di for _, K in roots] + [rhs*h*extra]
            N = attempt(lambda: nullspace(T, cols), 5, [])
            for v in N:
                if v[-1] == 0: continue
                c = [sp.cancel(a/v[-1]) for a in v[:-1]]
                g = sum((a*R.expr(m) for a, m in zip(c[len(polys):], ms)), S.Zero)
                mu = a0*sp.Mul(*[T.val[T.gens[i]]**a for (i, _), a in zip(roots, c[len(polys) + len(ms):])])*sp.Mul(*[T.value(R.expr(p))**a for (p, _), a in zip(polys, c)])*clean_exp(sp.exp(T.value(sp.expand(sp.cancel(g/R.expr(h))))))
                if log is not None: log.append(('mu', str(mu)[:200]))
                I = attempt(lambda: from_factor(mu, f, x, y), 12)
                if I is not None: return I
    return None

def from_factor(mu, f, x, y):
    """I with dI = mu (dy - f dx)"""
    mu = sp.powsimp(mu)
    for (a, b, A, B) in ((y, x, mu, simp(-mu*f)), (x, y, simp(-mu*f), mu)):
        G = integrate(simp(A), a, 6)
        if G is None or G.has(sp.Integral): continue
        rest = B - G.diff(b)
        if not G.has(sp.hyper): rest = attempt(lambda: sp.simplify(rest), 5, rest)
        if rest.has(a):
            for a0 in (0, 1, 2, sp.Rational(1, 2)):
                q = attempt(lambda: sp.simplify(rest.subs(a, a0)), 2)
                if q is not None and not q.has(sp.nan, sp.zoo) and numzero(rest - q):
                    rest = q; break
            else: continue
        H = integrate(rest, b, 6)
        if H is None: continue
        return G + H
    return None

def from_curves(T, polys, f, x, y, log):
    """an invariant curve y = r(x) or x = r(y) as new coordinate: with one particular solution Riccati's equation is Bernoulli's"""
    from .explicit import Points, classify, solve_pair
    P = None
    for p, K in polys:
        e = T.R.expr(p)
        for a, b, A, B in ((x, y, T.X, T.Y), (y, x, T.Y, T.X)):
            if T.val[B] != b or sp.degree(e, B) != 1 or not (e.free_symbols & set(T.gens) - {B}): continue
            q = sp.Poly(e, B)
            if any(g in q.nth(1).free_symbols | q.nth(0).free_symbols and T.value(g).has(b) for g in T.gens if g != B): continue
            u = b + simp(T.value(sp.cancel(q.nth(0)/q.nth(1))))
            if u == b: continue
            P = P or Points(f, x, y, 4)
            c = classify(P, a, u)
            if log is not None: log.append(('curve coordinate', str(u)[:80], c and c[0]))
            if c is None: continue
            I = attempt(lambda: solve_pair(f, x, y, a, u, c), 12)
            if I is None or I.has(sp.nan, sp.zoo): continue
            ok, bad = attempt(lambda: quadrant(I, f, x, y), 6, (0, 1))
            if ok and not bad: return I
    return None

def solve_darboux(f, x, y, log=None, sec=22):
    try:
        T = attempt(lambda: Tower(f, x, y), 5)
    except NoTower:
        T = None
    if T is not None and any(d is None for d in T.D): T = None
    if T is None:
        if log is not None: log.append('no tower')
        return None
    r = attempt(lambda: first_integral(T, sec, log), sec + 2)
    if r is None: return None
    I, polys = r
    if I is not None:
        ok, bad = attempt(lambda: quadrant(I, f, x, y), 6, (0, 1))
        if log is not None: log.append(('first integral', ok, bad))
        if ok and not bad: return I
    I = attempt(lambda: from_curves(T, polys, f, x, y, log), 16)
    if I is not None: return I
    I = attempt(lambda: integrating_factor(T, polys, f, x, y, 10, log), 14)
    if I is not None:
        ok, bad = attempt(lambda: quadrant(I, f, x, y), 6, (0, 1))
        if log is not None: log.append(('factor', ok, bad))
        if ok and not bad: return I
    return None
