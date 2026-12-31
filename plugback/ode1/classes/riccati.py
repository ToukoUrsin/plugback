"""Riccati equations y' = f0 + f1 y + f2 y^2 through second order linear equations."""
import operator
import sympy as sp, flint, random, time
from sympy import S, Symbol, Rational
from ... import clock
from .tower import Tower, Frac, TowerError
from .rhs import *
from .rhs import express, nullspace, vectorise, is_square, sqrt_const, xonly, linear, tidy_exp
from . import integ, ratsol
from .integ import integrate, quiet, fricas_eval, to_fricas, Timeout
from .evalnum import hyp1f1, hyperu, hyp2f1

P31 = 2147483647

# ---------------------------------------------------------------- symmetric square in the coefficient field
class Vec(list):
    """a list of whole numbers with arithmetic element by element"""
    __slots__ = ()
    def _do(self, o, f): return Vec([f(a, b) for a, b in zip(self, o)] if isinstance(o, list) else [f(a, o) for a in self])
    def __add__(self, o): return self._do(o, operator.add)
    def __sub__(self, o): return self._do(o, operator.sub)
    def __mul__(self, o): return self._do(o, operator.mul)
    def __mod__(self, o): return self._do(o, operator.mod)
    def __rsub__(self, o): return Vec([o - a for a in self])
    __radd__, __rmul__ = __add__, __mul__
    def __neg__(self): return Vec([-a for a in self])
def same(n, v=0): return Vec([v] * n)
def _powmod(a, e): return Vec([pow(v, e, P31) for v in a])

class ModEval:
    """random points mod p of the tower (radicals are drawn so that their relation holds)"""
    def __init__(self, K, n, seed=7):
        self.K = K; rng = random.Random(seed)
        N = 6 * n + 40 if K.algs else n
        self.v = [Vec([rng.randrange(2, P31 - 1) for _ in range(N)]) for _ in range(K.nv)]
        if any(q != 2 for i, q, B in K.algs): raise TowerError('radical index mod p')
        keep = [True] * N
        for i, q, B in sorted(K.algs, key=lambda t: t[0]):
            b = self.frac(B); r = _powmod(b, (P31 + 1) // 4)
            keep = [k and u * u % P31 == v for k, u, v in zip(keep, r, b)]; self.v[i] = r
        self.v = [Vec([u for u, k in zip(a, keep) if k][:n]) for a in self.v]
        self.n = len(self.v[0]) if self.v else 0
        if self.n < n: raise TowerError('points')
    def poly(self, p):
        tot = same(len(self.v[0]))
        for e, c in p.to_dict().items():
            t = same(len(tot), int(c) % P31)
            for i, k in enumerate(e):
                if k: t = t * _powmod(self.v[i], k) % P31
            tot = (tot + t) % P31
        return tot
    def frac(self, f):
        d = self.poly(f.d)
        return self.poly(f.n) * _powmod(d, P31 - 2) % P31

def smul(a, b):
    n = min(len(a), len(b)); out = []
    for k in range(n):
        s = same(len(a[0]))
        for i in range(k + 1): s = (s + a[i] * b[k - i]) % P31
        out.append(s)
    return out

def sym_square(K, f0, f1, f2, maxmon=700, lam=None):
    """quadratic first integral form q = A y^2 + B y + C with coefficients in K, q' = (2 f2 y + f1) q along solutions:
    the symmetric square of the linear equation. Source: Kovacic 1986 / Ulmer and Weil 1996 (case 2); the coefficients are
    found by undetermined coefficients over the monomials of the tower as in the parallel Risch method (Norman, Davenport)."""
    ng = [i for i in K.xgens if any(f.has(i) for f in (f0, f1, f2)) and K.D[0][i] is not None]
    dens = {}
    for f in (f0, f1, f2, 1 / f2):
        for p, k in f.d.factor()[1]:
            if any(p.degrees()[i] > 0 for i in ng): dens[str(p)] = (p, max(dens.get(str(p), (p, 0))[1], int(k)))
    laur = {}; others = []
    for p, k in dens.values():
        d = p.to_dict()
        if len(d) == 1:
            for i, e in enumerate(list(d)[0]):
                if e and i in ng: laur[i] = max(laur.get(i, 0), k * e)
        else: others.append((p, k))
    exps = [i for i in ng if K.D[0][i].d.degrees()[i] == 0 and set(j for j, e in enumerate(K.D[0][i].n.degrees()) if e) <= {i} | set(range(K.nv)) and all(e[i] == 1 for e in K.D[0][i].n.to_dict())]
    degs = {}
    for i in ng:
        m = 0
        for f in (f0, f1, f2): m = max(m, f.n.degrees()[i], f.d.degrees()[i])
        degs[i] = m
    algidx = {i: q for i, q, B in K.algs}
    import itertools
    def attempt(up, low, denp):
        ranges = []
        for i in ng:
            if i in algidx: ranges.append(range(0, algidx[i])); continue
            lo = -low if (i in laur or i in exps) else 0
            ranges.append(range(lo, up + 1))
        tot = 1
        for r in ranges: tot *= len(r)
        lim = up + (1 if len(ng) > 2 else 2)
        mons = []
        for t in itertools.product(*ranges):
            if sum(abs(a) for a in t) <= max(lim, up) or tot <= maxmon // 2: mons.append(t)
            if len(mons) > maxmon: return None
        n = len(mons) + 12
        M = ModEval(K, n)
        ts = {}
        for i in ng:
            g = K.gen(i); s = [M.frac(g)]; fac = 1; d = g
            for k in range(1, 4):
                d = d.dx(); fac *= k
                s.append(M.frac(d) * pow(fac, P31 - 2, P31) % P31)
            ts[i] = s
        def ser(f, m=4):
            s = [M.frac(f)]; d = f; fac = 1
            for k in range(1, m):
                d = d.dx(); fac *= k; s.append(M.frac(d) * pow(fac, P31 - 2, P31) % P31)
            return s
        def inv(a):
            i0 = _powmod(a[0], P31 - 2); out = [i0]
            for k in range(1, len(a)):
                s = same(len(i0))
                for j in range(1, k + 1): s = (s + a[j] * out[k - j]) % P31
                out.append((P31 - s) % P31 * i0 % P31)
            return out
        F0, F1, F2 = ser(f0), ser(f1), ser(f2); iF2 = inv(F2)
        if lam is not None:                              # common factor theta with theta'/theta = lam
            l = ser(lam); th = [same(n, 1)]
            for k in range(1, 4):
                s = same(n)
                for j in range(k): s = (s + l[j] * th[k - 1 - j]) % P31
                th.append(s * pow(k, P31 - 2, P31) % P31)
        def dd(a): return [a[k] * k % P31 for k in range(1, len(a))]
        def add(a, b, c=1): n = min(len(a), len(b)); return [(a[k] + c * b[k]) % P31 for k in range(n)]
        half = (P31 + 1) // 2
        one = same(n, 1); zero = same(n)
        cs = []
        for j in range(4):                              # operator on t^j gives the coefficients of A^(j)/j!
            A = [one if k == j else zero for k in range(4)]
            B = smul(add(dd(A), smul(F1, A)), iF2)
            C = [c * half % P31 for c in smul(add(dd(B), [2 * c % P31 for c in smul(F0, A)]), iF2)]
            E = add(add(dd(C), smul(B, F0)), smul(F1, C), P31 - 1)
            cs.append(E[0])
        pw = {}
        def power(i, e):
            if (i, e) in pw: return pw[(i, e)]
            if e == 0: r = [one, zero, zero, zero]
            elif e == 1: r = ts[i]
            elif e == -1: r = inv(ts[i])
            elif e > 0: r = smul(power(i, e - 1), ts[i])
            else: r = smul(power(i, e + 1), power(i, -1))
            pw[(i, e)] = r; return r
        base = [one, zero, zero, zero] if lam is None else th
        for p, k in denp:
            s = inv(ser(K.mk(p, K.one_p)))
            for _ in range(k): base = smul(base, s)
        pre = {(): base}
        cols = []
        for t in mons:
            cur = base; key = ()
            for i, e in zip(ng, t):
                key += (e,)
                if key not in pre: pre[key] = smul(cur, power(i, e)) if e else cur
                cur = pre[key]
            cols.append((cur[0] * cs[0] % P31 + cur[1] * cs[1] % P31 + cur[2] * cs[2] % P31 + cur[3] * cs[3] % P31) % P31)
        mat = flint.nmod_mat(n, len(mons), [int(v) for row in zip(*cols) for v in row], P31)
        X, nul = mat.nullspace()
        if nul == 0: return None
        rows = [[int(X[r, c]) for r in range(len(mons))] for c in range(nul)]
        Rm, rk = flint.nmod_mat(nul, len(mons), [v for r in rows for v in r], P31).rref()
        sols = []
        for r in range(rk):
            sup = [c for c in range(len(mons)) if int(Rm[r, c]) != 0]
            sols.append(sup)
        sols.sort(key=len)
        out = []
        dn = K.one
        for p, k in denp: dn = dn * K.mk(p, K.one_p) ** k
        for sup in sols:
            if len(sup) > 40: continue
            els = []
            for c in sup:
                e = 1 / dn
                for i, k in zip(ng, mons[c]): e = e * K.gen(i) ** k
                els.append(e)
            abc = [form_from_A(K, a, f0, f1, f2, lam) for a in els]
            rel = nullspace(K, vectorise(K, [t[3] for t in abc]))
            for r in rel:
                A = sum((a * c for a, c in zip(els, r)), K.zero)
                if not A.is_zero(): out.append(form_from_A(K, A, f0, f1, f2, lam)[:3])
            if len(out) >= 3: break
        return out or None
    mx = max(degs.values()) if degs else 0
    tries = [(2, 2, []), (4, 3, [])]
    if others: tries = [(2, 2, []), (2, 2, [(p, 1) for p, k in others]), (4, 2, [(p, 1) for p, k in others]), (5, 3, [(p, 2) for p, k in others])]
    if lam is not None: tries = tries[:2]
    elif len(ng) == 1: tries = [(6, 6, [])] + [(14, 6, [(p, 1) for p, k in others])] + [(20, 8, [(p, 2) for p, k in others])] + [(24, 8, [(p, max(3, k)) for p, k in others])]
    for t in tries:
        r = attempt(*t)
        if r: return r
    return None

def form_from_A(K, A, f0, f1, f2, lam=None):
    D = (lambda G: G.dx()) if lam is None else (lambda G: G.dx() + lam * G)
    B = (D(A) + f1 * A) / f2
    C = (D(B) + f0 * A * 2) / (f2 * 2)
    E = D(C) + B * f0 - f1 * C
    return A, B, C, E

def from_form(K, form, f0, f1, f2, x, y):
    A, B, C = form
    D = B * B - A * C * 4
    a2 = xonly(K, f2)
    if D.is_zero():
        y1 = -(B / (A * 2))
        ys = xonly(K, y1)
        F = linear(-a2, xonly(K, -(f1 + f2 * y1 * 2)), x, Symbol('_u'))
        return None if F is None else F.subs(Symbol('_u'), 1 / (y - ys))
    s = sqrt_const(K, D)
    Ds = None
    if s is not None:
        y1 = xonly(K, (s - B) / (A * 2)); y2 = xonly(K, (-s - B) / (A * 2)); w = xonly(K, f2 * s / A)
        J = integrate(w, x)
        if J is None: return None
        return sp.log((y - y1) / (y - y2)) - J
    s = sqrt_const(K, -D)
    if s is not None:                              # complex pair: arctangent form
        re = xonly(K, -B / (A * 2)); im = xonly(K, s / (A * 2)); w = xonly(K, f2 * s / (A * 2))
        J = integrate(w, x)
        if J is None: return None
        return sp.atan((y - re) / im) - J
    Ds = xonly(K, D); As = xonly(K, A); Bs = xonly(K, B)
    r = tidy_sqrt(Ds)
    J = integrate(sp.powsimp(a2 * r / As), x)
    if J is None: return None
    return sp.log((y - (r - Bs) / (2 * As)) / (y - (-r - Bs) / (2 * As))) - J

def tidy_sqrt(D):
    D = sp.factor(D); out = S.One; rest = S.One
    for f in sp.Mul.make_args(D):
        b, k = f.as_base_exp()
        if isinstance(f, sp.exp): out *= sp.exp(f.exp / 2)
        elif k.is_Integer and k % 2 == 0: out *= b ** (k / 2)
        else: rest *= f
    return out * sp.sqrt(rest)

# ---------------------------------------------------------------- rational normal form w'' = r(t) w
def series_exponents(p, t):
    return {m[0]: c for m, c in sp.Poly(p, t).terms()}

def bessel_pair(al, N, ga, T):
    """T^2 r = al T^N + ga: w = sqrt(T) Z_nu(2 sqrt(-al) T^(N/2)/N), DLMF 10.13.1"""
    nu = sp.sqrt(sp.factor(4 * ga + 1)) / N; nu = sp.powdenest(nu, force=True) if nu.is_number is False else sp.nsimplify(nu) if nu.is_Rational else nu
    if nu.could_extract_minus_sign(): nu = -nu
    if not al.is_number and not al.is_positive and not al.is_negative:
        # sign unknown: J and H1 stay independent and well conditioned for real and for imaginary arguments
        z = 2 * sp.sqrt(-al) / N * T ** (Rational(N) / 2); Z = (sp.besselj, sp.hankel1)
    elif al.is_negative or (al.is_number and sp.re(al) < 0):
        z = 2 * sp.sqrt(-al) / N * T ** (Rational(N) / 2)
        Z = (sp.besselj, sp.bessely if N % 2 == 0 else (sp.hankel1 if N % 4 == 1 else sp.hankel2))
    else:
        z = 2 * sp.sqrt(al) / N * T ** (Rational(N) / 2); Z = (sp.besseli, sp.besselk)
    if nu.is_Rational and nu.q == 2:
        # elementary: Z_(k+1/2) = z^(-1/2) * (polynomial in 1/z) * exp(+-z), DLMF 10.49(ii), 10.47
        k = int(nu - S.Half); zz = z if Z[0] is not sp.besselj else sp.I * z
        if Z[1] in (sp.hankel1, sp.hankel2): Z = (None, None)          # sign unknown: exponentials are good for both
        th = lambda s: sum(sp.factorial(k + j) / sp.factorial(j) / sp.factorial(k - j) * (-s / (2 * zz)) ** j for j in range(k + 1))
        e1, e2 = th(1), th(-1)
        if Z[0] is sp.besselj:
            c = sp.expand((e1 + e2) / 2); s = sp.expand((e1 - e2) / (2 * sp.I))
            # exp(iz)e1, exp(-iz)e2 -> real pair
            u = [sp.expand(c) * sp.cos(z) - s * sp.sin(z), c * sp.sin(z) + s * sp.cos(z)]
        else: u = [e1 * sp.exp(zz), e2 * sp.exp(-zz)]
        return ((2 - Rational(N)) / 4 / T, u)
    return (1 / (2 * T), [Z[0](nu, z), Z[1](nu, z)])

def whittaker_pair(al, be, ga, n, T):
    """T^2 r = al T^(2n) + be T^n + ga: Whittaker functions, DLMF 13.14.1-3"""
    ra = sp.sqrt(al)
    ka = -be / (2 * n * ra)
    mu = sp.sqrt(sp.factor(4 * ga + 1)) / (2 * n); mu = sp.powdenest(mu, force=True)
    z = 2 * ra / n * T ** n
    a = sp.simplify(mu - ka + S.Half); b = sp.simplify(1 + 2 * mu)
    L = (Rational(1, 1) * (1 - n) / 2 + n * (mu + S.Half)) / T - sp.diff(z, T) / 2
    pre = S.One
    if a.is_Integer and a <= 0:
        u1 = pre * poly1f1(a, b, z)
        u2 = pre * sp.exp(z) * hyperu(b - a, b, -z)
        return (L, [u1, u2])
    if (b - a).is_Integer and b - a <= 0:
        return (L, [pre * sp.exp(z) * poly1f1(b - a, b, -z), pre * hyperu(a, b, z)])
    return (L, [pre * hyp1f1(a, b, z), pre * hyperu(a, b, z)])

def cbrt(a):
    """real cube root, also for a parameter of unknown sign (|a| and sign are constants)"""
    if a.is_Rational: return sp.real_root(a, 3)
    if a.is_positive: return a ** Rational(1, 3)
    if a.has(sp.I): return a ** Rational(1, 3)
    if a.is_number: return sp.sign(a) * abs(a) ** Rational(1, 3)
    return sp.sign(a) * sp.Abs(a) ** Rational(1, 3)

def poly1f1(a, b, z):
    n = -int(a); s = S.Zero; t = S.One
    for k in range(n + 1):
        s += t
        t = t * (a + k) / (b + k) * z / (k + 1)
    return s

def gauss_pair(la, mu, nu, z, one_minus, var):
    """exponent differences la, mu, nu at 0, 1, oo; DLMF 15.10, 15.11"""
    def F(l, m, zz, oz):
        a = sp.simplify((1 + l + m + nu) / 2); b = sp.simplify((1 + l + m - nu) / 2)
        return ((1 + l) / 2, (1 + m) / 2, hyp2f1(a, b, sp.simplify(1 + l), zz))
    def pack(A, B, zz, oz):
        (p, q, f), (p2, q2, g) = A, B
        return (p * DLOG(zz) + q * DLOG(oz), [f, zz ** (p2 - p) * oz ** (q2 - q) * g])
    DLOG = lambda e: sp.diff(e, var) / e
    if not (la.is_Integer):
        return pack(F(la, mu, z, one_minus), F(-la, mu, z, one_minus), z, one_minus)
    if not (mu.is_Integer):
        return pack(F(mu, la, one_minus, z), F(-mu, la, one_minus, z), one_minus, z)
    p, q, f = F(abs(la), abs(mu), z, one_minus); q2, p2, g = F(abs(mu), abs(la), one_minus, z)
    return (p * DLOG(z) + q * DLOG(one_minus), [f, z ** (p2 - p) * one_minus ** (q2 - q) * g])

def solve_normal(r, t):
    """w'' = r(t) w for rational r; two solutions or None"""
    r = sp.factor(sp.together(r))
    if r == 0: return (S.Zero, [S.One, t])
    n, d = sp.fraction(r)
    if not (n.is_polynomial(t) and d.is_polynomial(t)): return None
    poles = {}
    for f, k in sp.factor_list(d, t)[1]:
        if not f.has(t): continue
        dg = sp.degree(f, t)
        if dg == 1: poles[sp.cancel(-f.subs(t, 0) / sp.diff(f, t))] = k
        elif dg == 2:
            for q in sp.roots(sp.Poly(f, t)): poles[sp.simplify(q)] = k
        else:
            rs = sp.roots(sp.Poly(f, t))
            if sum(rs.values()) == dg:
                for q in rs: poles[q] = k
            else: return power_pull(r, t, None)
    oo_ord = sp.degree(d, t) - sp.degree(n, t)
    irr = [p for p, k in poles.items() if k > 2]
    irr_oo = bool(oo_ord < 2)
    if len(irr) + irr_oo > 1: return None
    if irr_oo or irr:
        if irr:
            c = irr[0]; T = Symbol('_T')
            r2 = sp.factor(sp.cancel(sp.together(r.subs(t, c + 1 / T) / T ** 4)))
            s = solve_normal(r2, T)
            return None if s is None else (1 / (t - c) - s[0].subs(T, 1 / (t - c)) / (t - c) ** 2, [u.subs(T, 1 / (t - c)) for u in s[1]])
        if len(poles) == 0:
            p = sp.Poly(n / d, t); dg = p.degree()
            if dg == 0:
                k = sp.sqrt(p.LC()); return (S.Zero, [sp.exp(k * t), sp.exp(-k * t)])
            if dg == 1:
                a, b = p.all_coeffs(); z = cbrt(a) * (t + b / a)
                return (S.Zero, [sp.airyai(z), sp.airybi(z)])
            c = sp.cancel(-p.all_coeffs()[1] / (dg * p.LC()))
        elif len(poles) == 1: c = list(poles)[0]
        else: return None
        T = Symbol('_T')
        q = sp.cancel(sp.together((r * (t - c) ** 2).subs(t, T + c)))
        if not q.is_polynomial(T): return None
        ex = series_exponents(q, T); ga = ex.pop(0, S.Zero); ks = sorted(ex)
        if len(ks) == 1: u = bessel_pair(ex[ks[0]], ks[0], ga, T)
        elif len(ks) == 2 and ks[1] == 2 * ks[0]: u = whittaker_pair(ex[ks[1]], ex[ks[0]], ga, ks[0], T)
        else: return None
        return (u[0].subs(T, t - c), [v.subs(T, t - c) for v in u[1]])
    # Fuchsian
    sing = [p for p in poles]
    if oo_ord < 4: sing.append(sp.oo)
    if len(sing) <= 2:
        if len(sing) == 2 and sp.oo in sing: 
            c = [p for p in sing if p is not sp.oo][0]; ga = sp.cancel(r * (t - c) ** 2)
            if ga.has(t): return None
            m = sp.sqrt(sp.factor(1 + 4 * ga))
            if m == 0: return (1 / (2 * (t - c)), [S.One, sp.log(t - c)])
            return ((1 + m) / 2 / (t - c), [S.One, (t - c) ** (-m)])
        if len(sing) == 2:
            c = sing[0]; T = Symbol('_T')
            r2 = sp.factor(sp.cancel(sp.together(r.subs(t, c + 1 / T) / T ** 4)))
            s = solve_normal(r2, T)
            return None if s is None else (1 / (t - c) - s[0].subs(T, 1 / (t - c)) / (t - c) ** 2, [u.subs(T, 1 / (t - c)) for u in s[1]])
        return None
    if len(sing) == 3:
        return gauss3(r, t, sing)
    return power_pull(r, t, sing)

def expdiff(r, t, p):
    if p is sp.oo: c = sp.limit(sp.cancel(r * t ** 2), t, sp.oo) if r.free_symbols == {t} else sp.LC(sp.fraction(sp.together(r * t ** 2))[0], t) / sp.LC(sp.fraction(sp.together(r * t ** 2))[1], t) if sp.degree(sp.fraction(sp.together(r * t ** 2))[0], t) == sp.degree(sp.fraction(sp.together(r * t ** 2))[1], t) else S.Zero
    else: c = sp.cancel(sp.together(r * (t - p) ** 2)).subs(t, p)
    return sp.powdenest(sp.sqrt(sp.factor(sp.simplify(1 + 4 * c))), force=True)

def gauss3(r, t, sing):
    fin = [p for p in sing if p is not sp.oo]
    if len(fin) == 2: a, b, c = fin[0], fin[1], sp.oo
    else: a, b, c = fin
    if all(p.is_number and p.is_real for p in fin): 
        fin = sorted(fin)
        if len(fin) == 2: a, b = fin
        else: a, b, c = fin
    la, mu, nu = expdiff(r, t, a), expdiff(r, t, b), expdiff(r, t, c)
    if c is sp.oo:
        z = sp.cancel((t - a) / (b - a)); oz = sp.cancel((b - t) / (b - a)); pre = S.One
    else:
        z = sp.factor((t - a) * (b - c) / ((t - c) * (b - a))); oz = sp.factor(sp.cancel(1 - z)); pre = (t - c)
    L, us = gauss_pair(la, mu, nu, z, oz, t)
    return (sp.simplify(L + (0 if pre == 1 else 1 / (t - c))), us)

def power_pull(r, t, sing):
    """pull-back by (T)^n of a three point equation: singular points c, oo and the n-th roots of s1"""
    T = Symbol('_T'); s = Symbol('_s')
    cand = [S.Zero] if sing is None else [p for p in sing if p is not sp.oo]
    pairs = [(c, sp.oo) for c in cand] + ([(a, b) for a in cand for b in cand if a != b] if sing else [])
    for a, b in pairs[:12]:
        if b is sp.oo: r2 = sp.cancel(sp.together(r.subs(t, T + a))); back = t - a; pre = S.One
        else:
            # t = (a + b*T)/(1+T): T = (t-a)/(b-t)
            tt = (a + b * T) / (1 + T); r2 = sp.cancel(sp.together(r.subs(t, tt) * (b - a) ** 2 / (1 + T) ** 4))
            back = (t - a) / (b - t); pre = (b - t)
        q = sp.cancel(r2 * T ** 2); nu, de = sp.fraction(q)
        try: exs = [m[0] for m in sp.Poly(nu, T).monoms()] + [m[0] for m in sp.Poly(de, T).monoms()]
        except Exception: continue
        g = 0
        for e in exs: g = sp.igcd(g, e)
        for n in sorted(sp.divisors(g), reverse=True) if g > 1 else []:
            # s = T^n: r3 = (q + 1/4)/(n^2 s^2) - 1/(4 s^2)
            q3 = sum(co * s ** (m[0] // n) for m, co in sp.Poly(nu, T).terms()) / sum(co * s ** (m[0] // n) for m, co in sp.Poly(de, T).terms())
            r3 = sp.factor(sp.together(((q3 + Rational(1, 4)) / n ** 2 - Rational(1, 4)) / s ** 2))
            ds = sp.factor_list(sp.fraction(r3)[1], s)[1]
            if sum(sp.degree(f, s) for f, k in ds) > 3: continue
            u = solve_normal(r3, s)
            if u:
                f = pre * back ** (Rational(1 - n, 2)); bn = back ** n
                return (sp.diff(f, t) / f + u[0].subs(s, bn) * sp.diff(bn, t), [v.subs(s, bn) for v in u[1]])
    return None

def kovacic(r, t):
    """Liouvillian solutions: Kovacic 1986 as implemented in FriCAS (BSD), run as a separate program"""
    names = {}
    s = to_fricas(sp.together(r), names); v = to_fricas(t, names)
    cmd = 'zy := operator zy;\nzs := solve(D(zy(%s),%s,2) = (%s)*zy(%s), zy, %s);\nzb := zs.basis;\n#zb\nconcat [concat(unparse((ze)::InputForm), " @@ ") for ze in zb]' % (v, v, s, v, v)
    t0 = integ.FR.strings(cmd, 8)
    import re
    m = re.findall(r'\(\d+\)\s*"((?:[^"]|\n)*)"', t0)
    if not m: return None
    parts = [p for p in re.sub(r'\n\s*', '', m[-1]).split(' @@') if p.strip()]
    if len(parts) < 2: return None
    u = [integ.from_fricas(p, names) for p in parts[:2]]
    return (S.Zero, u)

def heads(K, r):
    """new independent variables t with t' and w'' = r~(t) w rational in t alone (Liouville transformation, DLMF 1.13(iv));
    t runs over the generators and over the monomials in them that r depends on"""
    t = Symbol('_t')
    cands = []
    for i in K.xgens:
        if K.D[0][i] is None or (not r.has(i) and any(r.has(j) for j in K.xgens)): continue
        if any(i == a[0] for a in K.algs): continue
        cands.append({i: 1})
    # lattice of exponents in r: one monomial t = prod g^k
    vs = [e for p in (r.n, r.d) for e in p.to_dict()]
    xg = [i for i in K.xgens]
    M = [[e[i] - vs[0][i] for i in xg] for e in vs[1:]]
    M = [row for row in M if any(row)]
    M2 = []
    for p in (r.n, r.d):
        es = list(p.to_dict()); M2 += [[e[i] - es[0][i] for i in xg] for e in es[1:]]
    M2 = [row for row in M2 if any(row)]
    for MM in (M2, M):
        if MM and sp.Matrix(MM).rank() == 1:
            b = MM[0]; g = 0
            for v in b: g = sp.igcd(g, v)
            b = [int(v // g) for v in b]
            if [v for v in b if v][0] < 0: b = [-v for v in b]
            c = {i: v for i, v in zip(xg, b) if v}
            if sum(1 for v in c.values()) > 1 or abs(list(c.values())[0]) > 1: cands.append(c)
    out = []
    for c in cands:
        g = K.one
        for i, k in c.items(): g = g * K.gen(i) ** k
        try: d1 = g.dx(); d2 = d1.dx(); d3 = d2.dx()
        except TowerError: continue
        if d1.is_zero(): continue
        sch = d3 / d1 - (d2 / d1) ** 2 * Rational(3, 2)
        rt = (r + sch * Rational(1, 2)) / (d1 * d1)
        if len(c) == 1 and list(c.values()) == [1]:
            i = list(c)[0]
            if any(rt.has(j) for j in K.xgens if j != i): continue
            rs = (K.poly_sym(rt.n) / K.poly_sym(rt.d)).xreplace({K.syms[i]: t}).xreplace(K.vals)
        else:
            i = [j for j, k in c.items() if abs(k) == 1]
            if not i: continue
            i = i[0]
            # function of t alone: d log rt / d log t is the same through every generator; test by scaling, then put the others to 1
            sub = {K.syms[j]: S.One for j in c if j != i}; sub[K.syms[i]] = t if c[i] == 1 else 1 / t
            e = K.poly_sym(rt.n) / K.poly_sym(rt.d)
            rs = sp.cancel(e.xreplace(sub))
            if any(rs.has(K.syms[j]) for j in K.xgens): continue
            back = rs.xreplace({t: sp.Mul(*[K.syms[j] ** k for j, k in c.items()])})
            if not sp.cancel(back - e) == 0: continue
            rs = rs.xreplace(K.vals)
        out.append((g, d1, d2, rs, sum(rt.n.degrees()) + sum(rt.d.degrees())))
    return out

def riccati(f0, f1, f2, x, y, want=None, deep=True):
    """Phi(x, y) for y' = f0 + f1 y + f2 y^2 (sympy coefficients)"""
    f0, f1, f2 = [sp.sympify(f) for f in (f0, f1, f2)]
    if f2 == 0: return linear(f0, f1, x, y)
    K = Tower([f0, f1, f2], x, None)
    F0, F1, F2 = K.el[:3]
    if F2.is_zero(): return linear(f0, f1, x, y)
    if F0.is_zero():
        r = linear(-f2, -f1, x, Symbol('_u')); return None if r is None else r.subs(Symbol('_u'), 1 / y)
    def share(sec):
        """no way takes more than a third of what is left: the last one needs time too"""
        end = clock.top()
        return sec if end is None else min(sec, max(.7, .3*(end - time.time())))
    forms = quiet(lambda: sym_square(K, F0, F1, F2), share(8))
    if forms:
        for fo in forms:
            r = quiet(lambda: from_form(K, fo, F0, F1, F2, x, y), share(9))
            if r is not None: return r
    r = quiet(lambda: twisted(K, F0, F1, F2, x, y), share(10))
    if r is not None: return r
    if len(K.xgens) <= 3 and not K.algs:
        r = quiet(lambda: one_solution(f0, f1, f2, x, y), share(10))
        if r is not None: return r
    # the point at infinity can be y = oo or y = 0: the simpler normal form goes first
    var = []
    for (a0, a1, a2), yy in (((F0, F1, F2), y), ((-F2, -F1, -F0), 1 / y)):
        P = a1 + a2.dx() / a2
        r = P * P * Rational(1, 4) - P.dx() * Rational(1, 2) - a0 * a2
        var.append((sum(r.n.degrees()) + sum(r.d.degrees()), len(var), P, r, xonly(K, a2), yy))
    var.sort(key=lambda t: t[:2])
    for _, _, P, r, a2, yy in var:
        Phi = quiet(lambda: by_heads(K, P, r, a2, x, yy, deep), share(15))
        if Phi is not None: return Phi
    return quiet(lambda: through_linear(f0, f1, f2, x, y, 7), 8) if deep else None

def through_linear(f0, f1, f2, x, y, sec):
    """the linear equation of second order solved by plugback/linear, when its functions have a word in the language of this folder"""
    from ..riccati import integral
    from ...lang import translate
    r = integral(f0, f1, f2, x, y, time.time() + sec, lambda e: translate(e, 'classes'))
    return None if r is None else r[0]

def twisted(K, F0, F1, F2, x, y):
    """coefficients of the quadratic form in K times a square root of a product of irreducible factors"""
    import itertools
    ps = []
    for e in (F0, F1, F2):
        for q in (e.n, e.d):
            for p, k in q.factor()[1]:
                if any(p.degrees()[i] > 0 for i in K.xgens) and not any(p == o for o in ps) and sum(p.degrees()) <= 4: ps.append(p)
    if len(ps) > 5: ps = ps[:5]
    dl = [Frac(K, p).dx() / Frac(K, p) * Rational(1, 2) for p in ps]
    for m in range(1, len(ps) + 1):
        for c in itertools.combinations(range(len(ps)), m):
            lam = sum((dl[i] for i in c), K.zero)
            fs = quiet(lambda: sym_square(K, F0, F1, F2, 300, lam), 2)
            for fo in fs or []:
                r = quiet(lambda: from_form(K, fo, F0, F1, F2, x, y), 6)
                if r is not None: return r
    return None

def one_solution(f0, f1, f2, x, y):
    """a rational solution y1 found by series mod p; z = 1/(y - y1) is linear"""
    Y = Symbol('_yy')
    K = Tower([f0 + f1 * Y + f2 * Y ** 2], x, Y)
    s = ratsol.special_solutions(K, K.el[0])
    if not s or s == 'family': return None
    y1 = xonly(K, s[0])
    F = linear(-f2, sp.cancel(sp.together(-(f1 + 2 * f2 * y1))), x, Symbol('_u'))
    return None if F is None else F.subs(Symbol('_u'), 1 / (y - y1))

def by_heads(K, P, r, f2, x, y, deep):
    t = Symbol('_t')
    hs = heads(K, r)
    hs.sort(key=lambda h: h[4])
    def assemble(w, g, d1, d2):
        gs = xonly(K, g); q = xonly(K, d2 / d1 * Rational(-1, 2) + P * Rational(1, 2)) + f2 * y
        ds = xonly(K, d1)
        L, us = w
        q = q + sp.simplify(L).subs(t, gs) * ds
        a = [sp.diff(u, t).subs(t, gs) * ds + q * u.subs(t, gs) for u in us]
        return a[1] / a[0]
    for g, d1, d2, rs, _ in hs:
        w = quiet(lambda: solve_normal(rs, t), 6)
        if w: return assemble(w, g, d1, d2)
        if deep and not rs.has(sp.I):
            w = quiet(lambda: kovacic(rs, t), 9)
            if w: return assemble(w, g, d1, d2)
    return None
