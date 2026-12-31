"""Abel equations that become linear or Riccati equations for x as a function of an invariant v.
Sources: Liouville, Acta Math. 27 (1903); Cheb-Terrab and Roche, Abel ODEs (2000) math-ph/0001037 and the AIR class
math/0002059. Instead of a table of classes the class is recognised directly: with the special solutions y1, y2, y3
(some may coincide) of the equation as v = oo, 0, 1 it reads dx/dv = (v - g(x))/(M(x) c(v)), c = 1, v, v(v-1), and it is
linear or Riccati exactly when 1/M d/dx and g/M d/dx generate an algebra of dimension 2 or 3 (Lie-Scheffers), that is
D^2 g = const or D^3 g = k D g with D = 1/M d/dx."""
import sympy as sp
from sympy import S, Symbol, Rational
from .tower import Tower, Frac, TowerError
from .rhs import expint_x, ycoeffs, xonly, express, linear, tidy_exp, sqrt_const, is_square
from .integ import integrate, quiet
from . import riccati as R, ratsol

V = Symbol('_v'); U = Symbol('_u'); DEPTH = 0
PTS = [S.One, Rational(1, 2), S(2), Rational(1, 3), Rational(3, 2), S(3)]

def konst(e, x):
    if not e.has(x): return e
    best = None
    for p in PTS[:2] + [S.Zero] + PTS[2:]:
        v = sp.simplify(e.subs(x, p))
        if v.has(sp.nan, sp.zoo, sp.oo): continue
        if not v.has(sp.exp, sp.tan, sp.sin, sp.cos, sp.log, sp.E): return v
        if best is None: best = v
    return best

def subs_frac(K, G, m):
    """replace generators i by elements m[i]"""
    def ev(p):
        tot = K.zero; pw = {}
        groups = {}
        for e, c in p.to_dict().items():
            key = tuple(e[i] for i in m); e2 = tuple(0 if i in m else k for i, k in enumerate(e))
            groups.setdefault(key, {})[e2] = c
        for key, d in groups.items():
            t = Frac(K, K.ctx.from_dict(d))
            for i, k in zip(m, key):
                if k: t = t * m[i] ** k
            tot = tot + t
        return tot
    return ev(G.n) / ev(G.d)

class Abel:
    def __init__(self, K, F):
        """F cubic in y"""
        self.K = K; self.F = F
        c = ycoeffs(K, F)
        self.c = c + [K.zero] * (4 - len(c))
        self.x = K.x; self.yy = K.conv(K.y)
    def at(self, Y, k=0):
        a = self.c
        if k == 0: return a[0] + Y * (a[1] + Y * (a[2] + Y * a[3]))
        if k == 1: return a[1] + Y * (a[2] * 2 + Y * a[3] * 3)
        if k == 2: return a[2] + Y * a[3] * 3
    def tot(self, G): return G.dx() + self.F * G.dy()
    def issol(self, Y): return (Y.dx() - self.at(Y)).is_zero()
    cpoly = None
    def constant_solutions(self):
        """common roots in y of all x-coefficients"""
        K = self.K; i = K.idx[K.y]
        g = None
        n = self.F.n
        xg = set(K.xgens); gr = {}
        for e, c in n.to_dict().items():
            k = tuple(v if j in xg else 0 for j, v in enumerate(e)); m = tuple(0 if j in xg else v for j, v in enumerate(e))
            gr.setdefault(k, {})[m] = c
        for d in gr.values():
            p = K.ctx.from_dict(d); g = p if g is None else g.gcd(p)
        self.cpoly = g
        return self.linroots(g)
    def linroots(self, p):
        K = self.K; i = K.idx[K.y]; out = []
        if p is None or p == 0: return out
        for q, k in p.factor()[1]:
            if q.degrees()[i] == 1:
                c = K.coeffs_p(q, i)
                out.append(-(Frac(K, c.get(0, K.zero_p)) / Frac(K, c[1])))
        return out
    def solutions_from(self, G):
        out = []
        for Y in self.linroots(G.n):
            if not any((Y - z).is_zero() for z in out) and self.issol(Y): out.append(Y)
        return out

    # D^2 g, D^3 g tests. Everything is kept as (exponent of alpha) * element of K
    def triple(self, Y, tot):
        F1, F2, f3 = self.at(Y, 1), self.at(Y, 2), self.c[3]
        q = F2 / f3
        R1 = (tot(q) - F1 * q) / f3
        return F1, F2, f3, R1
    def triple_conditions(self, Y, tot):
        F1, F2, f3, R1 = self.triple(Y, tot)
        E0 = tot(R1) - F1 * R1 * 3
        R3 = None; E1 = None
        if not F2.is_zero():
            R3 = E0 / F2                       # D^2 g1 / g1 = alpha^4 * E0/f3 * f3/F2
            E1 = tot(R3) - F1 * R3 * 4
        return R1, E0, R3, E1
    def try_triple(self, Y, y):
        """v = 1/(alpha (y-y1)) + g"""
        K = self.K; x = self.x; d = lambda G: G.dx()
        R1, E0, R3, E1 = self.triple_conditions(Y, d)
        F1, F2, f3 = self.at(Y, 1), self.at(Y, 2), self.c[3]
        if not (R1.is_zero() or E0.is_zero() or (E1 is not None and E1.is_zero())): return None
        al = expint_x(K, -F1)
        if al is None: return None
        w = 1 / (y - xonly(K, Y))
        f3s = xonly(K, f3); F2s = xonly(K, F2)
        if R1.is_zero():
            b = konst(sp.powsimp(-al * F2s / f3s), x)
            if b is None: return None
            tau = integrate(sp.powsimp(-f3s / al ** 2), x)
            if tau is None: return None
            if F2.is_zero(): return (w / al) ** 2 / 2 - tau
            v = w / al + b * tau
            return (tau - v / b + 1 / b ** 2) * sp.exp(b * v)
        g1 = sp.powsimp(-al * F2s / f3s)
        if E0.is_zero():
            a = konst(sp.powsimp(al ** 3 * xonly(K, R1)), x)
            if a is None: return None
            a = a / 2; tau = g1 / (2 * a)
            v = w / al + a * tau ** 2
            Phi = R.riccati(V, S.Zero, -a, V, U)
            return None if Phi is None else Phi.subs({V: v, U: tau}, simultaneous=True)
        # D^2 g1 = (-al^2/f3) d/dx (al^3 R1) = -al^5 E0/f3, g1 = -al F2/f3, quotient = al^4 E0/F2
        lam = konst(sp.powsimp(al ** 4 * xonly(K, R3)), x)
        if lam is None or lam == 0: return None
        g = sp.powsimp(al ** 3 * xonly(K, R1)) / lam
        v = w / al + g
        return self.expo(lam, g, g1, S.Zero, v, S.One, x)
    def expo(self, lam, g, g1, C, v, cv, x):
        """dtau/dv = (v - C - g)/cv(v), g'' = lam g; X = g + g1/k"""
        k = R.tidy_sqrt(sp.factor(lam))
        X = sp.simplify(sp.powsimp(g + g1 / k)); Y = sp.simplify(sp.powsimp(g - g1 / k))
        q = konst(sp.simplify(sp.powsimp(X * Y)), x)
        if q is None: return None
        if X == 0: X, Y, k = Y, X, -k
        Phi = R.riccati(sp.cancel(-k * q / 2 / cv), sp.cancel(k * (V - C) / cv), sp.cancel(-k / 2 / cv), V, U)
        return None if Phi is None else Phi.subs({V: v, U: X}, simultaneous=True)

    def dbl_quant(self, Y1, Y2, tot):
        """y1 double, y2 simple: v = alpha (w - w2), alpha'/alpha = F1, g = -alpha w2, M = alpha f3/w2"""
        F1, F2, f3 = self.at(Y1, 1), self.at(Y1, 2), self.c[3]
        w2 = 1 / (Y2 - Y1)
        g1 = w2 * F2 / f3 + 1
        d1 = tot(g1) * w2 / f3                 # D g1 = d1/alpha
        e0 = tot(d1) - F1 * d1
        l = e0 * w2 / f3                       # D^2 g1 = l / alpha^2
        r = l / g1 if not g1.is_zero() else None
        e1 = (tot(r) - F1 * r * 2) if r is not None else None
        return F1, f3, w2, g1, d1, e0, r, e1
    def try_double(self, Y1, Y2, y):
        K = self.K; x = self.x
        F1, f3, w2, g1, d1, e0, r, e1 = self.dbl_quant(Y1, Y2, lambda G: G.dx())
        if not (d1.is_zero() or e0.is_zero() or (e1 is not None and e1.is_zero())): return None
        al = expint_x(K, F1)
        if al is None: return None
        w2s = xonly(K, w2)
        v = al * (1 / (y - xonly(K, Y1)) - w2s); g = -al * w2s
        return self.finish(xonly(K, g1), sp.powsimp(xonly(K, d1) / al), None if r is None else sp.powsimp(xonly(K, r) / al ** 2), g,
                           d1.is_zero(), e0.is_zero(), v, V, x, lambda: xonly(K, f3 / w2) * al)
    def finish(self, g1, dg1, lam, g, flat, quad, v, cv, x, M):
        if flat:
            b = konst(sp.simplify(g1), x)
            if b is None: return None
            if b == 0:
                tau = integrate(M(), x); c = konst(sp.simplify(g), x)
                if tau is None or c is None: return None
                I = integrate(sp.cancel((V - c) / cv), V)
                return None if I is None else I.subs(V, v) - tau
            Phi = linear(sp.cancel(b * V / cv), sp.cancel(-b / cv), V, U)
            return None if Phi is None else Phi.subs({V: v, U: g}, simultaneous=True)
        if quad:
            a = konst(sp.simplify(dg1), x)
            if a is None: return None
            a = a / 2; tau = g1 / (2 * a); c = konst(sp.simplify(g - a * tau ** 2), x)
            if c is None: return None
            Phi = R.riccati(sp.cancel((V - c) / cv), S.Zero, sp.cancel(-a / cv), V, U)
            return None if Phi is None else Phi.subs({V: v, U: tau}, simultaneous=True)
        l = konst(sp.simplify(lam), x)
        if l is None: return None
        gg = sp.simplify(dg1 / l); C = konst(sp.simplify(g - gg), x)
        if C is None: return None
        return self.expo(l, gg, g1, C, v, cv, x)

    def tri_quant(self, Y1, Y2, Y3, tot):
        f3 = self.c[3]; w2 = 1 / (Y2 - Y1); w3 = 1 / (Y3 - Y1)
        g = -(w2 / (w3 - w2)); M = -(f3 / (w2 * w3))
        g1 = tot(g) / M; d1 = tot(g1) / M; e0 = tot(d1); l = e0 / M
        r = l / g1 if not g1.is_zero() else None
        e1 = tot(r) if r is not None else None
        return g, M, g1, d1, e0, r, e1
    def try_simple(self, Y1, Y2, Y3, y):
        K = self.K; x = self.x
        g, M, g1, d1, e0, r, e1 = self.tri_quant(Y1, Y2, Y3, lambda G: G.dx())
        if not (d1.is_zero() or e0.is_zero() or (e1 is not None and e1.is_zero())): return None
        y1, y2, y3 = [xonly(K, Y) for Y in (Y1, Y2, Y3)]
        v = sp.simplify((y - y2) * (y3 - y1) / ((y - y1) * (y3 - y2)))
        return self.finish(xonly(K, g1), xonly(K, d1), None if r is None else xonly(K, r), xonly(K, g), d1.is_zero(), e0.is_zero(),
                           v, V * (V - 1), x, lambda: xonly(K, M))

    def try_pair(self, Y1, y):
        """y1 known; the other two special solutions are conjugate: w2 + w3 = s, w2 w3 = p with s, p in the field (w = 1/(y-y1)),
        found by a search mod p. With v = (w - s/2)/h, 4 h^2 = s^2 - 4 p: v' = M (v^2-1)/(v - g), g = -s/(2h), M = -f3/p"""
        x = self.x
        K = Tower([xonly(self.K, e) for e in (self.at(Y1, 1), self.at(Y1, 2), self.c[3])], x, None)
        F1, F2, f3 = K.el[:3]
        for S0, P0 in quiet(lambda: ratsol.pair_solutions(K, F1, F2, f3), 14, []) or []:
            d = S0 * S0 - P0 * 4
            if d.is_zero(): continue
            r = sqrt_const(K, d)
            h = xonly(K, r) / 2 if r is not None else R.tidy_sqrt(K.to_sympy(d)) / 2
            ss = xonly(K, S0); g = -ss / (2 * h)
            w = 1 / (y - xonly(self.K, Y1)); v = (w - ss / 2) / h
            M = lambda: -xonly(K, f3 / P0)
            if S0.is_zero(): return self.finish(S.Zero, S.Zero, None, S.Zero, True, True, v, V ** 2 - 1, x, M)
            D = lambda G: -(P0 / f3) * G.dx()
            h2 = (F2 * P0 / (S0 * f3) + 1) * 2          # D g = g h2, D^2 g = g h3, D^3 g = g h4
            h3 = h2 * h2 + D(h2); h4 = h2 * h3 + D(h3)
            exp_ = not h2.is_zero() and D(h4 / h2).is_zero()
            if not (h3.is_zero() or h4.is_zero() or exp_): continue
            res = self.finish(g * xonly(K, h2), g * xonly(K, h3), None if h2.is_zero() else xonly(K, h4 / h2), g, h3.is_zero(), h4.is_zero(),
                              v, V ** 2 - 1, x, M)
            if res is not None: return res
        return None

    def solve(self, y, extra=()):
        K = self.K; Y = self.yy
        sols = [s for s in self.constant_solutions() + list(extra) if self.issol(s)]
        for s in sols:
            r = self.try_triple(s, y)
            if r is not None: return r
        R1, E0, R3, E1 = self.triple_conditions(Y, self.tot)
        for E in (R1, E0, E1):
            if E is None or E.is_zero(): continue
            for s in self.solutions_from(E):
                if any((s - z).is_zero() for z in sols): continue
                r = self.try_triple(s, y)
                if r is not None: return r
                sols.append(s)
        base = list(sols)
        rat = quiet(lambda: ratsol.special_solutions(K, self.F), 6, []) or []
        if rat != 'family':
            for s in rat:
                if not any((s - z).is_zero() for z in sols):
                    r = self.try_triple(s, y)
                    if r is not None: return r
                    sols.append(s)
        def more(quant, args):
            q = quant(*args, self.tot)
            out = []
            for E in q[-4:]:
                if E is None or E.is_zero(): continue
                for s in self.solutions_from(E):
                    if not any((s - z).is_zero() for z in out): out.append(s)
            return out
        for s in list(sols):
            for args, put in (((s, Y), 1), ((Y, s), 0)):
                for t in quiet(lambda: more(self.dbl_quant, args), 5, []) or []:
                    if (t - s).is_zero(): continue
                    if not any((t - z).is_zero() for z in sols): sols.append(t)
        for a in sols:
            for b in sols:
                if (a - b).is_zero(): continue
                r = self.try_double(a, b, y)
                if r is not None: return r
        import itertools
        for a, b in itertools.combinations(list(sols), 2):
            for t in quiet(lambda: more(self.tri_quant, (a, b, Y)), 5, []) or []:
                if not any((t - z).is_zero() for z in sols): sols.append(t)
        for t in itertools.combinations(sols, 3):
            r = self.try_simple(*t, y)
            if r is not None: return r
        self.sols = sols
        for s in sols:
            r = self.try_pair(s, y)
            if r is not None: return r
        for s in sols:
            r = self.inverse(s, y)
            if r is not None: return r
        return None
    def inverse(self, Y, y):
        """v' = M/(v-g): x as a function of v is again an Abel equation in x or 1/(x-c) when 1/M and g/M are cubic there
        (Cheb-Terrab and Roche, class AIA)"""
        global DEPTH
        K = self.K; x = self.x
        if DEPTH >= 1: return None
        F1, F2, f3 = self.at(Y, 1), self.at(Y, 2), self.c[3]
        al = expint_x(K, -F1)
        if al is None: return None
        g = integrate(sp.powsimp(xonly(K, F2) / al), x)
        if g is None: return None
        v = 1 / (y - xonly(K, Y)) / al + g
        def by_g():
            """X = g + c or 1/(g + c): dX/dv cubic in X"""
            gK, aK = K.conv(g), K.conv(al)
            if gK.dx().is_zero(): return None
            H = -(gK.dx() * aK * aK / f3)
            cands = []
            r = express(K, H, [K.one, gK, gK * gK])
            if r is not None: cands.append((sum((K.to_sympy(a) * U ** k for k, a in enumerate(r)), S.Zero) * (V - U), g))
            else:
                r = express(K, H, [K.one / gK, K.one, gK])
                if r is not None: cands.append((sp.cancel(-U ** 2 * sum((K.to_sympy(a) * U ** (1 - k) for k, a in enumerate(r)), S.Zero) * (V - 1 / U)), 1 / g))
            return cands
        for h, back in quiet(by_g, 4, []) or []:
            r = self.recurse(h, back, v)
            if r is not None: return r
        if not g.is_rational_function(x): return None
        iM = sp.cancel(-al ** 2 / xonly(K, f3)); a, b = iM, sp.cancel(-g * iM)
        if not (a.is_rational_function(x) and b.is_rational_function(x)): return None
        den = sp.lcm(sp.fraction(sp.together(a))[1], sp.fraction(sp.together(b))[1])
        cs = [None] + ([-p.subs(x, 0) / sp.diff(p, x) for p, k in sp.factor_list(den, x)[1] if p.has(x) and sp.degree(p, x) == 1] or [S.Zero])
        for c in cs[:4]:
            T_, vv = K.y, x                         # unknown T_(vv)
            rhs = (a * V + b)
            if c is None: h = rhs.subs(x, U); back = x
            else: h = (-(rhs) / (x - c) ** 2).subs(x, c + 1 / U); back = 1 / (x - c)
            h = sp.cancel(sp.together(h))
            nn, dd = sp.fraction(h)
            if sp.degree(nn, U) > 3 or sp.degree(dd, U) > 1 or (sp.degree(dd, U) == 0 and sp.degree(nn, U) < 3): continue
            r = self.recurse(h, back, v)
            if r is not None: return r
        return None
    def recurse(self, h, back, v):
        """dU/dV = h(V, U), again an Abel equation; back substitution U = back, V = v"""
        global DEPTH
        T_, vv = self.K.y, self.x
        K2 = Tower([sp.expand(h.subs({U: T_, V: vv}, simultaneous=True))], vv, T_)
        DEPTH += 1
        try: r = abel(K2, K2.el[0], T_)
        finally: DEPTH -= 1
        if r is None: return None
        return r.subs({vv: V, T_: U}, simultaneous=True).subs({V: v, U: back}, simultaneous=True)

def halve(K, F, y):
    """invariance under x -> -x, y -> (-1)^s y: with u = x^s y the equation is one in t = x^2 (Lie, discrete symmetry)"""
    x = K.x
    if x not in K.idx or K.xgens != [K.idx[x]] or K.algs: return None
    i = K.idx[x]; X_ = K.gen(i); Y_ = K.conv(K.y); j = K.idx[K.y]
    for s in (0, 1):
        if s == 0: G = F
        else: G = Y_ / X_ + X_ * subs_frac(K, F, {j: Y_ / X_})
        G = G / (X_ * 2)
        pn = {e[i] % 2 for e in G.n.to_dict()}; pd = {e[i] % 2 for e in G.d.to_dict()}
        if len(pn) == 1 and pn == pd:
            o = pn.pop()
            h = lambda p: K.ctx.from_dict({tuple((k - o) // 2 if a == i else k for a, k in enumerate(e)): c for e, c in p.to_dict().items()})
            H = Frac(K, h(G.n), h(G.d))
            r = abel(K, H, y)
            return None if r is None else r.subs({x: x ** 2, y: x ** s * y}, simultaneous=True)
    return None

def abel(K, F, y):
    """first kind (cubic in y) or second kind (cubic over linear in y)"""
    if K.y not in K.idx or len(K.ygens) != 1: return None
    r = halve(K, F, y)
    if r is not None: return r
    i = K.idx[K.y]; dn = F.n.degrees()[i]; dd = F.d.degrees()[i]
    if dd == 0 and dn == 3:
        A = Abel(K, F); r = A.solve(y)
        if r is not None or not A.K.algs == []: return r
        # two conjugate constant solutions: adjoin their square root
        g = A.cpoly
        if g is None: return None
        for q, k in g.factor()[1]:
            if q.degrees()[i] == 2:
                cc = K.coeffs_p(q, i); c0, c1, c2 = [K.poly_sym(cc[j]) if j in cc else S.Zero for j in range(3)]
                D = sp.factor(c1 * c1 - 4 * c2 * c0)
                rr = sp.sqrt(D); K2 = Tower([K.to_sympy(F), rr], K.x, K.y)
                a, b = K2.conv(c2) * 2, K2.conv(c1); e = K2.el[1]
                return Abel(K2, K2.el[0]).solve(y, [(e - b) / a, (-e - b) / a])
        return None
    if dd == 1 and dn <= 3:
        c = K.coeffs_p(F.d, i); g = -(Frac(K, c.get(0, K.zero_p)) / Frac(K, c[1]))
        # w = 1/(y-g): w' = -w^2 (F - g')
        Y = K.conv(y)
        n = K.coeffs_p(F.n, i); iw = 1 / Y
        val = K.zero
        for k, p in n.items(): val = val + Frac(K, p) * (g + iw) ** k
        G = -(Y * Y) * (val / (Frac(K, c[1]) * iw) - g.dx())
        if G.d.degrees()[i] > 0 or G.n.degrees()[i] != 3: return None
        r = abel(K, G, y)
        return None if r is None else r.subs(y, 1 / (y - xonly(K, g)))
    return None
