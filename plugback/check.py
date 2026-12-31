"""The tests of an answer, one file for all parts; judge(problem, answer) tests a finished answer as text.

    linear, linear_arbitrary, linear_system, linear_start     a basis and a particular solution go into the equation (jets, 25 of 40 digits); arbitrary
                                                              functions are replaced by concrete ones
    order_n(Tester, solutions), system(ST, solutions)         the constants are fitted to random data, the highest derivative is compared (60 digits and
                                                              more); every real choice of constants through a datum must fit
    first_order, quadrant, implicit, start                    the tests of ode1/, until it uses these here"""
import random
import re
import time

import mpmath as mp
import sympy as sp
from sympy import S

from . import clock as ck
from . import lang
from .lang import late
from .signs import sign
from .nums import ERR, Bad, antider, const, draws, flam, jet, lam, points, rnd

first_order = late('plugback.ode1.classes.verify', 'check')
quadrant = late('plugback.ode1.symmetry.explicit', 'check_quadrant')
implicit = late('plugback.ode1.symmetry.implicit', 'verify')
start = late('plugback.ode1.symmetry.ivp', 'good')

x, y, P_ = sp.Symbol('x'), sp.Symbol('y'), sp.Symbol('_p')          # names inside order2/ and here: variable, unknown, parameter of a curve
Y = [y] + [sp.Symbol('y_%d' % i) for i in range(1, 9)]
CC = [sp.Symbol('C%d' % i) for i in range(1, 9)]
HEAVY = set(lang.RULES) - set('erf erfc erfi Ei li Si Ci Shi Chi fresnels fresnelc gamma loggamma digamma polygamma beta re im conj floor ceiling atan2 lambertw polylog zeta'.split())


def heavy(e):
    """holds a function that takes long to evaluate"""
    return any(f.func.__name__ == 'rootsum' or lang.word(f)[0] in HEAVY for f in e.atoms(sp.Function))


# ---------------------------------------------------------------- linear equations, linear systems
def linear(coefs, rhs, basis, part, x, npts=22, ndraw=3, digits=25, clock=None, assume=None):
    """coefs[i] multiplies y^(i). True when every basis function solves the homogeneous equation, part the full one,
    the basis is independent, at all usable real points (complex ones when the equation is real nowhere)."""
    n = len(coefs) - 1
    allv = set(rhs.free_symbols)
    for c in coefs:
        allv |= c.free_symbols
    for b in list(basis) + [part]:
        allv |= b.free_symbols
    params = allv - {x}
    old = mp.mp.dps
    mp.mp.dps = 40
    try:
        used = degen = 0
        if not params:
            ndraw = 1
        for k in range(ndraw):
            env0 = {p: const(v, n + 1) for p, v in draws(params, k, assume).items()}
            for cplx in (0, 1):
                got = 0
                for x0 in points(k, npts if params else npts + 8):
                    if clock and clock():
                        return used >= 6
                    if cplx:
                        x0 = x0 + mp.mpc(0, 1) * (abs(x0) + mp.mpf('0.3')) * mp.mpf('0.61')
                    env = dict(env0)
                    env[x] = [mp.mpmathify(x0), mp.mpf(1)] + [mp.mpf(0)] * (n - 1)
                    try:
                        memo = {}
                        cs = [jet(c, env, n + 1, memo)[0] for c in coefs]
                        R = jet(rhs, env, n + 1, memo)[0]
                    except (Bad, ZeroDivisionError, ValueError, OverflowError):
                        continue
                    if not cplx and any(abs(mp.im(t)) > 1e-30 * (1 + abs(t)) for t in cs + [R]):
                        continue
                    if abs(cs[n]) < mp.mpf(10) ** -8:
                        continue
                    try:
                        js = [jet(b, env, n + 1, memo) for b in basis]
                        P = jet(part, env, n + 1, memo)
                    except (Bad, ZeroDivisionError):
                        return False
                    except (ValueError, OverflowError, mp.libmp.NoConvergence):
                        continue
                    for j, rr in [(j, mp.mpf(0)) for j in js] + [(P, R)]:
                        t = [cs[i] * j[i] * mp.factorial(i) for i in range(n + 1)]
                        size = max([abs(u) for u in t] + [abs(rr)])
                        if size == 0:
                            if j is P or any(u != 0 for u in j):
                                continue
                            return False
                        if abs(mp.fsum(t) - rr) > size * mp.mpf(10) ** -digits:
                            return False
                    M = mp.matrix(n, n)
                    for a in range(n):
                        s = max(abs(js[a][i]) for i in range(n)) or 1
                        for b in range(n):
                            M[a, b] = js[a][b] / s
                    if abs(mp.det(M)) < mp.mpf(10) ** -33:
                        degen += 1
                    got += 1
                used += got
                if got >= 4:
                    break
        return used >= 6 and degen <= 0.3 * used
    finally:
        mp.mp.dps = old


SAMPLES = [lambda x: sp.exp(x / 3) + 2, lambda x: x ** 2 / 5 + sp.sin(x) / 3 + 3, lambda x: sp.cosh(x / 2) + x / 7]


def linear_arbitrary(coefs, rhs, funcs, basis, part, x, clock=None):
    """arbitrary functions replaced by three concrete choices; integrals over them by numbers"""
    for k in range(2):
        rep = {f: SAMPLES[(k + i) % 3](x) for i, f in enumerate(funcs)}

        def put(e):
            e = sp.sympify(e)
            return e.subs(rep).doit() if not e.has(sp.Integral) else e.replace(
                lambda u: isinstance(u, sp.Integral), lambda u: antider(put(u.function), x)).subs(rep).doit()
        cs = [put(c) for c in coefs]
        r = S.Zero if part is None else put(rhs)
        if not linear(cs, r, [put(b) for b in basis], put(part) if part is not None else S.Zero, x, npts=10, ndraw=1, clock=clock):
            return False
    return True


def linear_system(A, b, H, part, x, clock, npts=14):
    """columns of H solve z'=Az, part solves z'=Az+b, H regular; 40 digits"""
    n = A.shape[0]
    par = (A.free_symbols | b.free_symbols | (H.free_symbols if H is not None else set()) | part.free_symbols) - {x}
    old = mp.mp.dps
    mp.mp.dps = 40
    fun = [f for f in (A.atoms(sp.core.function.AppliedUndef) | b.atoms(sp.core.function.AppliedUndef)) if not f.func.__name__.startswith('sf_')]
    if fun:
        rep = {f: SAMPLES[i % 3](x) for i, f in enumerate(fun)}
        q = lambda M: M.applyfunc(lambda e: e.replace(lambda u: isinstance(u, sp.Integral), lambda u: antider(u.function, x)).subs(rep).doit()) if M is not None else None
        A, b, H, part = q(A), q(b), q(H), q(part)
    try:
        used = degen = 0
        cplx = A.has(sp.I) or b.has(sp.I)
        for k in range(3 if par else 1):
            env0 = {q: const(v, 2) for q, v in draws(par, k).items()}
            got = 0
            for x0 in points(k, npts):
                if clock():
                    return False
                env = dict(env0)
                env[x] = [x0, mp.mpf(1)]
                memo = {}
                try:
                    a = [[jet(A[i, j], env, 2, memo)[0] for j in range(n)] for i in range(n)]
                    bb = [jet(b[i], env, 2, memo)[0] for i in range(n)]
                except (Bad, ZeroDivisionError, ValueError, OverflowError):
                    continue
                if not cplx and (any(abs(mp.im(t)) > 1e-30 * (1 + abs(t)) for r in a for t in r) or any(abs(mp.im(t)) > 1e-30 * (1 + abs(t)) for t in bb)):
                    continue
                try:
                    P = [jet(part[i], env, 2, memo) for i in range(n)]
                    Z = [[jet(H[i, j], env, 2, memo) for i in range(n)] for j in range(n)] if H is not None else []
                except (Bad, ZeroDivisionError):
                    return False
                except (ValueError, OverflowError, mp.libmp.NoConvergence):
                    continue
                for z, rr in [(q, [0] * n) for q in Z] + [(P, bb)]:
                    for i in range(n):
                        t = [a[i][j] * z[j][0] for j in range(n)]
                        size = max([abs(u) for u in t] + [abs(rr[i]), abs(z[i][1])])
                        if abs(mp.fsum(t) + rr[i] - z[i][1]) > size * mp.mpf(10) ** -24:
                            return False
                if Z:
                    W = mp.matrix(n, n)
                    for j in range(n):
                        s = max(abs(Z[j][i][0]) for i in range(n)) or 1
                        for i in range(n):
                            W[j, i] = Z[j][i][0] / s
                    if abs(mp.det(W)) < mp.mpf(10) ** -33:
                        degen += 1
                got += 1
            used += got
        return used >= 5 and degen <= 0.3 * used
    finally:
        mp.mp.dps = old


def linear_start(y, cs, rhs, x, cd, funcs=()):
    """with 40 digits, and with 200 when that fails: exp(100) - exp(100) in the constants"""
    return _linear_start(y, cs, rhs, x, cd, funcs, 40) or _linear_start(y, cs, rhs, x, cd, funcs, 200)


def _linear_start(y, cs, rhs, x, cd, funcs, digits):
    """equation at points on both sides of the start, and the conditions; arbitrary functions are replaced by concrete ones"""
    if funcs:
        g = {f: SAMPLES[i % 3] for i, f in enumerate(funcs)}

        def put(e):
            return sp.sympify(e).replace(lambda u: u.func.__name__ in g, lambda u: g[u.func.__name__](*u.args))
        y, cs, rhs, cd = put(y), [put(c) for c in cs], put(rhs), [(k, put(a), put(v)) for k, a, v in cd]
    old = mp.mp.dps
    mp.mp.dps = digits
    try:
        n = len(cs) - 1
        syms = set().union(*[c.free_symbols for c in cs], rhs.free_symbols, y.free_symbols, *[v.free_symbols | q.free_symbols for _, q, v in cd]) - {x}
        for k in range(2):
            env0 = {p: const(v, n + 2) for p, v in draws(syms, k).items()}
            for kk, pt, val in cd:
                a = jet(pt, env0, n + 2, {})[0]
                env = dict(env0)
                env[x] = [a, mp.mpf(1)] + [mp.mpf(0)] * n
                try:
                    j = jet(y, env, n + 2, {})
                    v = j[kk] * mp.factorial(kk)
                except Bad:
                    # continue from a point close by
                    env[x][0] = a + mp.mpf(10) ** -18
                    v = jet(y, env, n + 2, {})[kk] * mp.factorial(kk)
                    if abs(v - jet(val, env0, 1, {})[0]) > mp.mpf(10) ** -8:
                        return False
                    continue
                if abs(v - jet(val, env0, 1, {})[0]) > mp.mpf(10) ** -25 * (1 + abs(v)):
                    return False
                near = []                       # a jump of the answer at the very start would hide here
                for h in (1, -1):
                    env[x][0] = a + h * mp.mpf(10) ** -18
                    try:
                        near.append(abs(jet(y, env, n + 2, {})[kk] * mp.factorial(kk) - v) < mp.mpf(10) ** -9 * (1 + abs(v)))
                    except (Bad, ValueError, ZeroDivisionError):
                        pass
                if near and not any(near) or len(near) == 2 and not all(near):
                    return False
            a0 = jet(cd[0][1], env0, n + 2, {})[0]
            good = 0
            for s in (0.01, -0.013, 0.05, -0.04, 0.12, -0.1, 0.3, -0.25, 0.6, -0.55, 1.1, -0.9, 2.3, -2.1, 4.7, -3.9):
                env = dict(env0)
                env[x] = [a0 + mp.mpf(s), mp.mpf(1)] + [mp.mpf(0)] * n
                try:
                    c = [jet(t, env, n + 2, {})[0] for t in cs]
                    r = jet(rhs, env, n + 2, {})[0]
                except Bad:
                    continue
                if abs(s) > 0.02 and any(abs(mp.im(t)) > 1e-30 for t in c + [r]):
                    continue
                try:
                    j = jet(y, env, n + 2, {})
                except Bad:
                    return False
                t = [c[i] * j[i] * mp.factorial(i) for i in range(n + 1)]
                if abs(mp.fsum(t) - r) > (max(abs(u) for u in t) + abs(r)) * mp.mpf(10) ** -24:
                    return False
                good += 1
            if good < 2:
                return False
        return True
    finally:
        mp.mp.dps = old


def joins(cd, x):
    """cd: [(expression in x, order k, point, value)]: do the k-th derivatives take the values from both sides? A jump of a logarithm there would not
    show at the point itself"""
    with mp.workdps(40):
        syms = set().union(*[sp.sympify(e).free_symbols for y, _, a, v in cd for e in (y, a, v)]) - {x}
        for i in range(2 if syms else 1):
            env = {p: const(v, 1) for p, v in draws(syms, i).items()}
            for y, k, a, v in cd:
                try:
                    near, w = [], jet(v, env, 1, {})[0]
                except Bad:                 # an arbitrary function in the value
                    continue
                for h in (1, -1):
                    e = {p: [j[0]] + [mp.mpf(0)] * (k + 1) for p, j in env.items()}
                    e[x] = [jet(a, env, 1, {})[0] + h * mp.mpf(10) ** -18, mp.mpf(1)] + [mp.mpf(0)] * k
                    try:
                        near.append(abs(jet(y, e, k + 2, {})[k] * mp.factorial(k) - w) < mp.mpf(10) ** -9 * (1 + abs(w)))
                    except (Bad, ValueError, ZeroDivisionError, OverflowError):
                        pass
                if near and not any(near) or len(near) == 2 and not all(near):
                    return False
    return True


# ---------------------------------------------------------------- equations of order two and more
def total(R, n):
    """R(x,y) and its n total derivatives."""
    L = [R]
    for k in range(n):
        r = L[-1]
        L.append(sp.diff(r, x) + sum(sp.diff(r, Y[j])*Y[j+1] for j in range(k+1)))
    return L

def mag(e):
    """size of the terms of a sum: the yardstick for a residual"""
    return sum(sp.Abs(a) for a in sp.Add.make_args(e))+sp.Rational(1, 10**40)
def numjac(f, k, ctx):
    def F(*a):
        a = list(a); v = list(f(*a)); cols = []
        for i in range(k):
            j = len(a)-k+i; h = (1e-7 if ctx is mp.fp else mp.mpf(10)**(-mp.mp.dps//3))*(1e-3+abs(a[j]))
            b, c = list(a), list(a); b[j] = a[j]+h; c[j] = a[j]-h
            cols.append([(s-t)/(2*h) for s, t in zip(f(*b), f(*c))])
        return v+[cols[i][m] for m in range(len(v)) for i in range(k)]
    return F

class Tester:
    """one equation E(x,y,y_1,..,y_n)=0"""
    def __init__(s, E, n, params=(), assume=None, seed=1):
        s.E, s.n, s.params, s.assume, s.rng = E, n, list(params), assume or {}, random.Random(seed)
        num = sp.numer(sp.together(E)); s.top = None
        try:
            po = sp.Poly(sp.expand(num), Y[n])
            if not any(c.has(Y[n]) for c in po.all_coeffs()): s.top = lam([x]+Y[:n]+s.params, po.all_coeffs())
        except sp.PolynomialError: pass
        if s.top is None:
            r = sp.solve(E, Y[n]); s.topx = lam([x]+Y[:n]+s.params, r)
        s.f = lam([x]+Y[:n+1]+s.params, E)
        s.data = []; a = [t.args[0] for t in E.atoms(sp.exp, sp.sinh, sp.cosh)]; s.ex = lam([x]+Y[:n]+s.params, a) if a and not any(t.has(Y[n]) for t in a) else None
    def follows(s, d, pv, q):
        """does the slope q satisfy the equation, whether the search for slopes found it or not?"""
        if not hasattr(s, 'sizes'): s.sizes = lam([x]+Y[:s.n+1]+s.params, [s.E]+list(sp.Add.make_args(s.E)))
        try:
            v = [mp.mpmathify(t) for t in s.sizes(*d, q, *pv)]
            return bool(mp.isfinite(v[0]) and abs(v[0]) < mp.mpf(10)**-20*sum(abs(t) for t in v[1:]))
        except ERR: return False
    def draw(s, i):
        out = []
        for j, p in enumerate(s.params):
            v = rnd(s.rng); a = s.assume.get(str(p), '')
            v = abs(v)*(1 if a in ('positive', 'nonnegative') else sign(i, j))
            if a == 'negative': v = -abs(v)
            if a == 'integer': v = mp.mpf(s.rng.randint(1, 4))
            out.append(v)
        return out
    def tops(s, d, pv):
        mp.mp.dps = 60
        if s.top:
            c = [mp.mpmathify(t) for t in s.top(*d, *pv)]
            while c and c[0] == 0: c = c[1:]
            if len(c) < 2 or any(mp.im(t) != 0 or not mp.isfinite(t) for t in c): return []
            r = [-c[1]/c[0]] if len(c) == 2 else mp.polyroots(c, maxsteps=300, extraprec=200, error=False)
        else: r = s.topx(*d, *pv)
        return [mp.re(t) for t in r if abs(mp.im(t)) < 1e-35*(1+abs(t)) and mp.isfinite(t) and abs(t) < 1e12]
    def make_data(s, want=18):
        pvs = [s.draw(i) for i in range(8)] if s.params else [[]]
        t0 = time.time(); k = tries = 0
        while len(s.data) < want and tries < 600 and time.time()-t0 < 5:
            tries += 1; big = k % 3 == 2
            d = [rnd(s.rng, big and s.rng.random() < .6), rnd(s.rng, big and s.rng.random() < .6)] + [rnd(s.rng) for _ in range(s.n-1)]
            pv = pvs[k % len(pvs)] if tries < 300 else s.rng.choice(pvs)
            try: tt = s.tops(d, pv)
            except ERR: tt = []
            if tries % 7 == 0: k += 1
            if s.ex and tt and any(abs(t) > 150 for t in s.ex(*d, *pv)): tt = []        # numbers too large to compare
            if not tt: continue
            k += 1; s.data.append((d, pv, tt))
        return len(s.data)

class Sol:
    dps, until = 60, float('inf')
    def __init__(s, t, S):
        s.t, s.S, n = t, S, t.n; s.C = CC[:n]
        if S['kind'] == 'parametric':
            X, Yy = S['x'], S['y']; d = [Yy]
            dx = sp.diff(X, P_)
            for k in range(n): d.append(sp.diff(d[-1], P_)/dx)
            s.un = [P_] + s.C
            s.eqs = list(S.get('hint', [])) + [X-x] + [d[k]-Y[k] for k in range(n)]; s.last = (d[n], sp.Integer(1))
        else:
            R = y - S['y'] if S['kind'] == 'explicit' else S['relation']
            L = total(R, n); s.un = list(s.C)
            s.eqs = list(S.get('hint', [])) + L[:n]; Ry = sp.diff(R, y); s.last = (-L[n].subs(Y[n], 0), Ry)
        s.arb = {c for c in s.un if any(e.has(c) for e in s.eqs)}
        s.un = [c for c in s.un if c in s.arb]
        args = [x]+Y[:n]+t.params
        s.heavy = any(heavy(e) for e in s.eqs)
        s.steps = s.plan(args)
        s.g = lam(args+s.un, list(s.last)+[sum(abs(a) for a in [sp.Integer(1)])])
    def plan(s, args):
        """triangular order: equations with one still unknown constant first"""
        eqs, known, steps = list(s.eqs), [], []; S0 = s.S
        while eqs:
            best = min(eqs, key=lambda e: (e not in S0.get('hint', []), len(set(s.un) & e.free_symbols - set(known)), sp.count_ops(e)))
            un = [c for c in s.un if best.has(c) and c not in known]
            if len(un) > 1:
                un = [c for c in s.un if c not in known]; eqs = sorted(eqs, key=sp.count_ops); grp, eqs = eqs[:len(un)], eqs[len(un):]
            else: grp = [best]; eqs = [e for e in eqs if e is not best]
            chk = [e for e in eqs if un and not (set(s.un) & e.free_symbols - set(known) - set(un))]
            eqs = [e for e in eqs if e not in chk]
            J = sp.Matrix([[sp.diff(e, c) for c in un] for e in grp]) if un else None
            a = args+known+un; lin = False
            if un and any(e.has(sp.Derivative, sp.Subs) for e in J):       # no formula for d/dC: differences
                F, FF = numjac(lam(a, list(grp)), len(un), mp.mp), numjac(flam(a, list(grp)), len(un), mp.fp)
            else:
                body = list(grp)+(list(J) if un else [])
                lin = len(un) == len(grp) and not any(e.has(c) for e in J for c in un)
                F, FF = lam(a, body), flam(a, body)
            steps.append((un, len(grp), F, FF, lin, lam(a, chk+[mag(e) for e in chk]) if chk else None, lam(a, [mag(e) for e in grp]))); known = known+un
        s.order = known
        return steps
    def newton(s, F, ctx, args, z, m, k, it, tol):
        for i in range(it):
            v = F(*args, *z); r = v[:m]; J = v[m:]
            if k == 1 and m == 1:
                if J[0] == 0: return None
                dz = [r[0]/J[0]]
            elif k == 2 and m == 2:
                D = J[0]*J[3]-J[1]*J[2]
                if D == 0: return None
                dz = [(r[0]*J[3]-r[1]*J[1])/D, (J[0]*r[1]-J[2]*r[0])/D]
            else:
                A = mp.matrix(m, k); b = mp.matrix(m, 1)
                for a in range(m):
                    b[a] = r[a]
                    for c in range(k): A[a, c] = J[a*k+c]
                try: dz = list(mp.lu_solve(A, b))
                except (ZeroDivisionError, ValueError): return None
                if ctx is mp.fp: dz = [complex(t) if mp.im(t) else float(mp.re(t)) for t in dz]
            st = max(abs(d)/(1e-3+abs(w)) for d, w in zip(dz, z))
            if ctx is mp.fp and st > 3: dz = [d*(3/st) for d in dz]
            z = [w-d for w, d in zip(z, dz)]
            if st != st: return None
            if st < tol: return z
        return None
    def scan(s, F, a, around):
        """real starts next to sign changes"""
        if s.heavy: return []
        g = [10**(i/7-2.5) for i in range(33)]; pts = sorted({c+e*t for c in [0.0]+[v for v in around]+[-v for v in around] for t in g for e in (1, -1)}); o = []; last = None
        for z in pts:
            try: v = F(*a, z)[0]
            except ERR: last = None; continue
            if isinstance(v, complex): 
                if abs(v.imag) > 1e-14*abs(v): last = None; continue
                v = v.real
            v = float(v)
            if last and (last[1] < 0) != (v < 0):
                l, r, fl = last[0], z, last[1]
                for _ in range(30):
                    m_ = (l+r)/2
                    try: fm = complex(F(*a, m_)[0]).real
                    except ERR: break
                    if (fm < 0) == (fl < 0): l = m_
                    else: r = m_
                o.append([(l+r)/2])
                if len(o) >= 8: break
            last = (z, v)
        return o
    def fits(s, d, pv, cplx=False, n0=40):
        """all constants found that pass through the datum"""
        args = list(d)+list(pv); part = [[]]
        fargs = [float(a) for a in args]
        for un, m, F, FF, lin, chk, MG in s.steps:
            new = []
            for kn in part:
                if not un:
                    mp.mp.dps = s.dps
                    v = F(*args, *kn)[0]
                    if abs(v) < 1e-30*(1+max(abs(a) for a in args)): new.append(kn)
                    continue
                k = len(un); seen = []
                fkn = [complex(c) if mp.im(c) else float(mp.re(c)) for c in kn]
                starts = [[mp.mpf('0.7')]*k] if lin else []
                if not lin and k == 1 and m == 1 and not cplx: starts += s.scan(FF, fargs+fkn, fargs[:s.t.n+1])
                if not lin:
                    N = n0 if k == 1 else 3*n0
                    for i in range(N):
                        st = []
                        for _ in un:
                            v = float(s.t.rng.choice([1, -1]))*10**(s.t.rng.uniform(-2, 2) if i % 5 < 4 else s.t.rng.uniform(-25, 25))
                            if cplx: v = v*complex(mp.fp.cos(i), mp.fp.sin(i))
                            if i % 2: v += s.t.rng.choice([1, -1])*s.t.rng.choice(fargs[:s.t.n+1])
                            st.append(v)
                        starts.append(st)
                for ist, st in enumerate(starts):
                    if ist > 50 and len(seen) and ist > 25*len(seen) or time.time() > s.until: break
                    try:
                        if not lin:
                            z = s.newton(FF, mp.fp, fargs+fkn, st, m, k, 40, 1e-9)
                            if z is None or max(abs(c) for c in z) > 1e9: continue
                            z = [float(c.real) if isinstance(c, complex) and abs(c.imag) < 1e-7*(1e-6+abs(c)) else c for c in z]
                            if any(max(abs(a-b)/(1e-6+abs(a)) for a, b in zip(z, w)) < 1e-6 for w in seen): continue
                            seen.append(z)
                        else: z = st
                        mp.mp.dps = s.dps
                        zz = s.newton(F, mp.mp, args+kn, [mp.mpmathify(c) for c in z], m, k, 14, mp.mpf(10)**-45)
                        if zz is None: continue
                        zz = [mp.re(c) if abs(mp.im(c)) < mp.mpf(10)**-40*(1+abs(c)) else c for c in zz]
                        r = F(*args, *kn, *zz)[:m]
                        if any(abs(t) > 1e-28*g for t, g in zip(r, MG(*args, *kn, *zz))): continue
                        if chk:
                            cv = chk(*args, *kn, *zz); hf = len(cv)//2
                            if any(abs(t) > 1e-22*g for t, g in zip(cv[:hf], cv[hf:])): continue
                        new.append(kn+zz)
                    except ERR: continue
                    if len(new) >= (2 if s.heavy else 8)*max(1, len(part)): break
            part = new
        return part
    def elsewhere(s, d, pv, c, rng):
        """same constants, other points: every real y of the relation must follow the equation (order two)"""
        t = s.t
        if t.n != 2 or s.S['kind'] == 'parametric': return True
        if not hasattr(s, 'cv'):
            R = y-s.S['y'] if s.S['kind'] == 'explicit' else s.S['relation']; L = total(R, 2); a = [x]+Y[:2]+t.params+s.un
            b = [L[0], L[1].subs(Y[1], 0), sp.diff(R, y), L[2].subs(Y[2], 0)]; s.cv, s.fcv = lam(a, b), flam(a, b); s.y0 = lam([x]+t.params+s.un, s.S['y']) if s.S['kind'] == 'explicit' else None
        dd = dict(zip(s.order, c)); cs = [dd[u] for u in s.un]; fcs = [complex(v) if mp.im(v) else float(v) for v in cs]
        for x1 in (d[0], d[0]+mp.mpf(rng.uniform(.05, .6)), d[0]-mp.mpf(rng.uniform(.05, .6))):
            mp.mp.dps = 60; ys = []
            try:
                if s.y0: ys = [mp.mpmathify(s.y0(x1, *pv, *cs))]
                else:
                    F = lambda *a: [s.fcv(float(x1), a[0], 0.0, *map(float, pv), *fcs)[0]]; hv, s.heavy = s.heavy, False
                    try: ys = [z[0] for z in s.scan(F, [], [float(d[1])])]
                    finally: s.heavy = hv
            except ERR: continue
            for yy in ys[:6]:
                try:
                    yy = mp.mpmathify(yy)
                    if not s.y0:
                        for _ in range(9):
                            v = s.cv(x1, yy, 0, *pv, *cs); yy = yy-v[0]/v[2]
                    if abs(mp.im(yy)) > 1e-40 or not mp.isfinite(yy): continue
                    yy = mp.re(yy); v = s.cv(x1, yy, 0, *pv, *cs)
                    if not s.y0 and abs(v[0]) > 1e-40*(1+abs(yy)): continue
                    p1 = -v[1]/v[2]
                    if abs(mp.im(p1)) > 1e-40*(1+abs(p1)): continue
                    p1 = mp.re(p1); v = s.cv(x1, yy, p1, *pv, *cs); q1 = -v[3]/v[2]; tt = t.tops([x1, yy, p1], pv)
                    if abs(mp.im(q1)) > 1e-35*(1+abs(q1)) or not tt or abs(q1) > 1e15 or abs(p1) > 1e15: continue
                    if all(abs(q1-r) > 1e-15*(1+abs(r)+abs(p1)**3) for r in tt): return False
                except ERR: continue
        return True
    def second(s, d, pv, c):
        dd = dict(zip(s.order, c)); mp.mp.dps = s.dps
        a, b, _ = s.g(*d, *pv, *[dd[u] for u in s.un])
        if abs(b) < 1e-48: raise ZeroDivisionError
        return a/b

def order_n(t, sols, deadline, verbose=False, need=10):
    mp.mp.dps = 60; Sol.dps = 60
    return _judge(t, sols, deadline, verbose, need)
class Enough(Exception): pass
def shortcut(t, sols, deadline, slow):
    """The hint (constants as functions of x, y, y') picks one choice of constants; whoever reads the answer has only the answer. Every real choice
    through a datum must have the right slope. Answers with special functions: fewer data, and a false slope ends it, for no branch of a root explains it"""
    weak = ''
    for S in [Sol(t, {k: v for k, v in S.items() if k != 'hint'}) for S in sols if S['kind'] != 'parametric']:
        for d, pv, tt in t.data[:3 if slow else 6]:
            for mode in (False,) if slow else (False, True):
                if time.time() > deadline: break
                for c in S.fits(d, pv, mode, 16):
                    try: q = S.second(d, pv, c)
                    except ERR: continue
                    if slow and all(mp.im(z) == 0 for z in c) and all(abs(q-r) > 1e-8*(1+abs(r)) for r in tt): return 'false without the shortcut at %s c=%s' % ([mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in c])
                    if all(abs(q-r) > (1e-8 if slow else 1e-22)*(1+abs(r)) for r in tt):
                        real = all(mp.im(z) == 0 for z in c)
                        if not weak or real and not weak.startswith('partial real'): weak = 'partial%s: %s c=%s' % (' real' if real else '', [mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in c])
    return weak
def _judge(t, sols, deadline, verbose, need):
    """'correct' or a reason; 'partial: ..' when only complex constants gave a false slope, 'partial real: ..' when real ones did"""
    if not t.data: t.make_data()
    if len(t.data) < need: return 'few data %d' % len(t.data)
    SS = [Sol(t, S) for S in sols]; done = miss = 0; weak = ''
    if any(S.heavy for S in SS): need = min(need, 7)
    for S in SS: S.until = deadline
    # without the shortcut for the constants: is there a choice of constants whose slope is false?
    if any(S.get('hint') for S in sols):
        slow = any(S.heavy for S in SS)
        try:
            with ck.limit(6 if slow else 600, Enough): r = shortcut(t, sols, deadline, slow)
        except Enough: r = ''
        mp.mp.dps = 60
        if r.startswith('false'): return r
        weak = r
    for nd, (d, pv, tt) in enumerate(t.data):
        if done >= need and SS[0].heavy and nd >= 9: break
        left = list(tt); cx = []; had = set()
        for mode in (False, True):
            if not left and (nd >= 7 or weak): break
            for iS, S in enumerate(SS):
                if mode and iS in had: continue
                if time.time() > deadline:
                    return (weak or 'correct') if done >= need else 'time after %d' % done
                for c in S.fits(d, pv, mode):
                    real = all(mp.im(z) == 0 for z in c)
                    try: q = S.second(d, pv, c)
                    except ERR: continue
                    hit = [r for r in tt if abs(q-r) < 1e-22*(1+abs(r))]
                    if not hit and real and t.follows(d, pv, q): continue          # a slope that the search for slopes did not list
                    if verbose: print('  ', [mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in c], mp.nstr(q, 8), [mp.nstr(r, 8) for r in tt])
                    if real: had.add(iS)
                    if hit and nd < 8 and real and not S.elsewhere(d, pv, c, t.rng): return 'false factor at %s c=%s' % ([mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in c])
                    if not hit and Sol.dps == 60 and real:              # large constants eat the digits: once more with 250
                        Sol.dps = 250
                        try:
                            again = [(r, abs(S.second(d, pv, k)-r) < 1e-22*(1+abs(r))) for k in S.fits(d, pv, False) for r in tt if abs(S.second(d, pv, k)-r) < 1e-6*(1+abs(r)) or len(tt) == 1]
                            if again and all(ok for _, ok in again): hit = [r for r, _ in again]
                        except ERR: pass
                        Sol.dps = 60
                    if not hit:
                        if not real and not weak: weak = 'partial: %s c=%s' % ([mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in c])
                        if real: return 'false at %s c=%s: %s not %s' % ([mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in c], mp.nstr(q, 8), [mp.nstr(r, 8) for r in tt])
                        cx.append(c)
                    else: left = [r for r in left if r not in hit]
        if left and Sol.dps == 60 and not SS[0].heavy:      # tiny exponentials: once more with 250 digits
            for dg in (250, 1500):
                if not left or time.time() > deadline: break
                for S in SS:
                    if dg > 250 and not all(st[4] or not st[0] for st in S.steps): continue
                    Sol.dps = dg
                    for c in S.fits(d, pv, False)+S.fits(d, pv, True):
                        try: q = S.second(d, pv, c)
                        except ERR: continue
                        left = [r for r in left if abs(q-r) > 1e-22*(1+abs(r))]
                    Sol.dps = 60
        if left and time.time() > deadline: return (weak or 'correct') if done >= need else 'time after %d' % done
        if left and max(abs(v) for v in d) > 8 and miss < 7: miss += 1; continue       # far out: doubles may not find the constants
        if left: return 'incomplete at %s %s (%d complex false)' % ([mp.nstr(v, 5) for v in d], [mp.nstr(v, 5) for v in pv], len(cx))
        done += 1
    return weak or 'correct'


# ---------------------------------------------------------------- systems
class ST:
    def __init__(s, rhs_list, Z, params, assume, seed=2, arb=False):
        s.Z, s.params, s.assume, s.rng = Z, params, assume, random.Random(seed); s.F = [lam([x]+Z+params, r) for r in rhs_list]; s.data = []
        s.flat = rhs_list
    def make(s, want=14):
        tries = 0; t0 = time.time()
        while len(s.data) < want and tries < 500 and time.time()-t0 < 6:
            tries += 1; big = tries % 4 == 3
            pv = []
            for j, c in enumerate(s.params):
                v = abs(rnd(s.rng)); a = s.assume.get(str(c), ''); pv.append(v if a in ('positive', 'nonnegative') else -v if a == 'negative' else v*sign(tries - 1, j))
            d = [rnd(s.rng, big and s.rng.random() < .3)/(5 if big else 1)]+[rnd(s.rng, big and s.rng.random() < .3) for _ in s.Z]
            mp.mp.dps = 60; tt = []
            for F in s.F:
                try: r = [mp.mpmathify(a) for a in F(*d, *pv)]
                except ERR: continue
                if all(mp.isfinite(a) and abs(a) < 1e30 and abs(mp.im(a)) <= mp.mpf(10)**-40*(1+abs(a)) for a in r): tt.append([mp.re(a) for a in r])
            if tt: s.data.append((d, pv, tt))
        return len(s.data)

class SS(Sol):
    """explicit: list of expressions for Z; implicit: relations in x, Z; the variable is called x"""
    def __init__(s, T, S, n):
        s.t = T; T.n = len(T.Z); s.C = CC[:n] if n <= 8 else [sp.Symbol('C%d' % i) for i in range(1, n+1)]; Z = T.Z
        if 'values' in S: s.eqs = [z-e for z, e in zip(Z, S['values'])]; der = [sp.diff(e, x) for e in S['values']]
        else:
            R = S['relations']; J = sp.Matrix(R).jacobian(Z); s.eqs = list(R); der = None
        s.S = S; s.un = [c for c in s.C if any(e.has(c) for e in s.eqs)]; args = [x]+Z+T.params
        s.eqs = list(S.get('hint', []))+s.eqs
        s.heavy = any(heavy(e) for e in s.eqs)
        s.steps = s.plan(args)
        if der is not None: s.g = lam(args+s.un, der); s.J = None
        else: s.g = lam(args+s.un, list(-sp.Matrix(R).diff(x))); s.J = lam(args+s.un, list(J)); 
    def slope(s, d, pv, c):
        dd = dict(zip(s.order, c)); mp.mp.dps = s.dps; a = [*d, *pv, *[dd[u] for u in s.un]]; v = s.g(*a)
        if s.J:
            n = len(s.t.Z); J = mp.matrix(n, n); jv = s.J(*a)
            for i in range(n):
                for k in range(n): J[i, k] = jv[i*n+k]
            v = list(mp.lu_solve(J, mp.matrix(v)))
        return v

def system(T, sols, n, deadline, need=9):
    if not T.data: T.make()
    if len(T.data) < need: return 'few data %d' % len(T.data)
    L = [SS(T, S, n) for S in sols]; done = miss = 0; weak = ''
    for S in L: S.until = deadline
    if any(len(S.un) < n for S in L): return 'constants missing'
    for nd, (d, pv, tt) in enumerate(T.data):
        left = list(range(len(tt))); had = set()
        for mode in (False, True):
            if not left and nd >= 6: break
            for i, S in enumerate(L):
                if mode and i in had: continue
                if time.time() > deadline: return (weak or 'correct') if done >= need else 'time after %d' % done
                for c in S.fits(d, pv, mode, 30):
                    try: v = S.slope(d, pv, c)
                    except ERR: continue
                    real = all(mp.im(z) == 0 for z in c)
                    if real: had.add(i)
                    hit = [k for k, r in enumerate(tt) if all(abs(a-b) < 1e-20*(1+abs(b)+max(abs(q) for q in r)) for a, b in zip(v, r))]
                    if not hit:
                        if real: return 'false at %s c=%s: %s not %s' % ([mp.nstr(a, 5) for a in d], [mp.nstr(a, 5) for a in c], [mp.nstr(a, 5) for a in v], [[mp.nstr(a, 5) for a in r] for r in tt])
                        weak = weak or 'partial'
                    left = [k for k in left if k not in hit]
        if left and time.time() > deadline: return (weak or 'correct') if done >= need else 'time after %d' % done
        if left and max(abs(a) for a in d) > 5 and miss < 5: miss += 1; continue
        if left: return 'incomplete at %s' % [mp.nstr(a, 5) for a in d]
        done += 1
    return weak or 'correct'


# ---------------------------------------------------------------- after the names went back
def as_returned(out, tested, names, f, x, y, assume=None):
    """The test of Phi speaks of a tree with inner names; what leaves is another tree, with the names of the problem. Is it still an answer?
    out: Phi in the names of the problem; names: inner -> outer names, y -> y(x) included; tested: the Phi that passed; f: y' = f(x, y), inner names.
    Names are taken back here on their own way (one inner name for each outer one), so a wrong or double renaming cannot hide."""
    back = {}
    for a, b in names.items():
        if b in back:
            return False                # two different things got one name
        back[b] = a
    q = sp.sympify(out)
    fs = [b for b in back if not b.is_Symbol]
    hold = {b: sp.Dummy() for b in fs}
    q = q.xreplace(hold)
    q = q.xreplace({**{b: a for b, a in back.items() if b.is_Symbol}, **{hold[b]: back[b] for b in fs}})
    if q == tested:
        return True
    return first_order(q, f, x, y, assume) is True


# ---------------------------------------------------------------- a finished answer
class Untestable(Exception):
    pass


def judge(problem, answer, clock=None):
    """"right", or a text: "wrong: ...", "untested: ..." (no verdict), "incomplete: ..." """
    c = clock if hasattr(clock, 'left') else ck.Clock(clock or 20)
    try:
        with mp.workdps(60), ck.limit(c.left(), ck.Timeout):
            kind = problem.get('type') or 'ode'
            r = (_system if kind == 'system' else _start if kind == 'ivp' or problem.get('conditions') else _ode)(problem, answer['solutions'], c)
    except ck.Timeout:
        return 'untested: no time'
    except Untestable as e:
        return 'untested: %s' % e
    except (SyntaxError, TypeError, ValueError, KeyError, NameError, AttributeError, IndexError, NotImplementedError, RecursionError, ArithmeticError, sp.PolynomialError) as e:
        return 'untested: %s %s' % (type(e).__name__, str(e)[:80])
    if r == 'correct':
        return 'right'
    return ('wrong: ' if r.startswith(('false', 'linear fails')) else 'incomplete: ' if r.startswith(('incomplete', 'partial', 'constants')) else 'untested: ') + r


def _equation(p, texts):
    """equation E(x, y, y_1, ..) = 0 and the texts of the answer as trees with y for y(x)"""
    if p.get('functions'):
        raise Untestable('arbitrary functions')
    fn, v = p['function'], sp.Symbol(p['variable'])
    F, own = sp.Function(fn)(v), {}
    e = lang.parse(p['equation'], (fn,), heads='sympy')
    n = max([int(d.derivative_count) for d in e.atoms(sp.Derivative) if d.expr == F] or [0])
    if not n:
        raise Untestable('no derivative')
    T = [lang.parse(t, (fn,), heads='sympy') for t in texts]
    for s in set().union(e.free_symbols, *[t.free_symbols for t in T]) - {v}:
        if s in {x, y, *Y}:
            own[s] = sp.Symbol('par_' + s.name)
    for k in range(n, 0, -1):
        e = e.subs(sp.Derivative(F, (v, k)) if k > 1 else sp.Derivative(F, v), Y[k])
    names = {**own, v: x, F: y}
    e, T = e.subs(names, simultaneous=True), [t.subs(names, simultaneous=True) for t in T]
    if any(t.has(sp.Integral, sp.Derivative, sp.core.function.AppliedUndef) and any(not g.func.__name__.startswith(('jacobi', 'weier')) for g in t.atoms(sp.core.function.AppliedUndef)) for t in T):
        raise Untestable('unknown function in the answer')
    return e, n, T, sorted(e.free_symbols - {x} - set(Y), key=str), names


def _ode(p, sols, c):
    r = _linear(p, sols, c)
    if r:
        return _joined(p, sols, c) or r
    keys = [(s, k) for s in sols for k in ('y', 'x', 'relation') if k in s]
    E, n, T, params, _ = _equation(p, [s[k] for s, k in keys])
    from .follow import smooth
    E, T = smooth(E), [smooth(t) for t in T]
    out = []
    for s in sols:
        d = {'kind': s['kind']}
        d.update({k: t for (q, k), t in zip(keys, T) if q is s})
        out.append(d)
    r = order_n(Tester(E, n, params, p.get('assume')), out, time.time() + c.left() * .9)
    return _joined(p, sols, c) or r if r == 'correct' else r


STEPS = re.compile(r'\b(piecewise|sign|floor|ceiling)\(')


def _joined(p, sols, c):
    """true between the jumps is not enough: the parts must meet there. None, or why not"""
    from . import follow
    text = ' '.join(str(s.get('values') or [s.get(k) for k in ('y', 'x', 'relation')]) for s in sols)
    if not STEPS.search(text) or any(s.get('note') for s in sols):
        return None
    whole = 'floor(' in text or 'ceiling(' in text
    for s in sols:
        left = max(2.0, min(10.0, c.left() * .8 / len(sols)))
        w = follow.along_system(p, s, left, general=True) if 'values' in s else follow.along(p, s, left, general=True, draws=3)
        if w.state == 'false':
            return 'false: ' + str(w)[:200]
        if w.state != 'true' and whole:
            raise Untestable('the joins, %s' % w.why)
    return None


def _linear(p, sols, c):
    """a linear equation and an answer that is linear in its constants: basis and particular solution by jets, which know every function"""
    from .linear import solve as LS
    if len(sols) != 1 or sols[0].get('kind') != 'explicit' or p.get('functions'):
        return None
    try:
        q = LS.get_linear(p)
        if q is None:
            return None
        cs, rhs, v, n = q
        e = lang.parse(sols[0]['y'])
        own = set().union(rhs.free_symbols, *[t.free_symbols for t in cs])
        C = sorted([s for s in e.free_symbols - own - {v} if re.fullmatch(r'C\d+', s.name)], key=str)
        B = [sp.diff(e, s) for s in C]
        if len(C) != n or any(b.has(*C) for b in B) or e.has(sp.Integral, sp.Derivative):
            return None
        with mp.workdps(40):
            return 'correct' if linear(cs, rhs, B, e.subs({s: 0 for s in C}), v, clock=lambda: c.left() < 1, assume=p.get('assume')) else None
    except ck.Timeout:
        raise
    except (Bad, NotImplementedError, *ERR, AttributeError, KeyError, lang.ParseError, sp.PolynomialError):
        return None


def _start(p, sols, c):
    """the answer along the whole solution (follow.py), and an explicit one also in 60 digits beside the start"""
    from . import follow
    if len(sols) != 1:
        raise Untestable('several answers')
    w = follow.along(p, sols[0], max(2.0, c.left() * .6))
    if w.state == 'false':
        return 'correct' if _leaves(p, sols[0], w) else 'false: ' + str(w)[:200]
    try:
        r = _beside(p, sols, c) if sols[0].get('kind') == 'explicit' else 'untested: ' + w.why
        if w.state == 'true' and r.startswith('false'):          # large numbers eat digits
            r = _beside(p, sols, c, 300)
    except Untestable:
        if w.state != 'true':
            raise
        return 'correct'
    if w.state == 'true':
        return r if r.startswith('false') else 'correct'
    if w.why == 'unfinished':
        raise Untestable('an integral is left')
    if r == 'correct':
        return 'untested: only beside the start, %s' % w.why
    if r.startswith('untested'):
        raise Untestable(r[10:])
    return r


def _leaves(p, s, w):
    """a solution that leaves a constant one at the start (y' = 10/3 x y^(2/5), y(0) = 0): the equation alone cannot follow it there, so by numbers on both sides"""
    from . import finish
    if w.kind != 'value' or w.at is None or abs(w.at[0] - w.at[-1]) > 1e-9 or s.get('kind') != 'explicit' or s.get('valid_when'):
        return False
    st = finish.start_of(p)
    X, ys, L = finish.branches(p)
    if st is None or int(p.get('order') or 1) != 1 or not any(t.is_Pow and not t.exp.is_Integer and t.base.has(ys[0]) for f in L for t in sp.preorder_traversal(f)):
        return False
    e = lang.parse(s['y'], heads='sympy')
    if e.free_symbols - {X} or not e.has(X):
        return False
    return bool(finish.quiet(finish.holds, p, e, X, st[0], st[1][0], []))


def _beside(p, sols, c, digits=60):
    """explicit answer: the start values, and the equation at points on both sides of the start"""
    cs = [re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t) for t in p['conditions']]
    if not all(cs):
        raise Untestable('conditions')
    E, n, T, params, names = _equation(p, [sols[0]['y']] + [m.group(i) for m in cs for i in (4, 5)])
    e, at, val = T[0], T[1::2], T[2::2]
    if e.free_symbols - {x} - set(params) - set().union(*[t.free_symbols for t in at + val]):
        return 'constants left'
    params = sorted(set(params) | set().union(*[t.free_symbols for t in at + val]), key=str)
    ks = [int(m.group(1) or 1) if m.group(2) else 0 for m in cs]
    d = [e]
    for k in range(max([n] + ks)):
        d.append(sp.diff(d[-1], x))
    if any(t.has(sp.Derivative, sp.Subs) for t in d):
        raise Untestable('derivative')
    D, R, W = lam([x] + params, d), lam([x] + Y[:n + 1] + params, E), lam(params, at + val)
    rng, good = random.Random(5), 0
    for i in range(12 if params else 3):
        pv = [abs(rnd(rng))*(1 if (p.get('assume') or {}).get(str(s)) in ('positive', 'nonnegative') else sign(i, j)) for j, s in enumerate(params)]
        try:
            mp.mp.dps = digits
            w = [mp.mpmathify(v) for v in W(*pv)]
        except ERR:
            continue
        a, v = w[:len(ks)], w[len(ks):]
        for k, t, u in zip(ks, a, v):
            near = []
            for h in (mp.mpf('1e-40'), -mp.mpf('1e-40')):
                try:
                    near.append(abs(D(t + h, *pv)[k] - u) < mp.mpf(10) ** -15 * (1 + abs(u)))
                except ERR:
                    pass
            if near and not any(near):
                return 'false: a start value at %s' % mp.nstr(t, 5)
            if not near:
                raise Untestable('no value at the start')
        for sg in (1, -1):
            for j in range(1, 14):
                z = a[0] + sg * mp.mpf(j) * mp.mpf('0.0573')
                try:
                    q = D(z, *pv)
                    if any(abs(mp.im(t)) > 1e-30 * (1 + abs(t)) for t in q[:n + 1]):
                        break
                    r = R(z, *q[:n + 1], *pv)
                except ERR:
                    break
                if abs(r) > mp.mpf(10) ** -25 * (1 + max(abs(t) for t in q[:n + 1]) ** 3):
                    return 'false at %s: rest %s' % (mp.nstr(z, 5), mp.nstr(r, 3))
                good += 1
    return 'correct' if good >= 8 else 'few points %d' % good


def _system(p, sols, c):
    """explicit answers: one list of values for each solution, first-order form of the system"""
    from .follow import smooth
    from .order2 import systems as S2
    if p.get('conditions') and len(sols) == 1:
        from . import follow
        w = follow.along_system(p, sols[0], max(2.0, c.left() * .8))
        if w.state == 'open':
            raise Untestable(w.why)
        return 'correct' if w.state == 'true' else 'false: ' + str(w)[:200]
    if p.get('functions') or p.get('conditions') or any(s.get('kind') != 'explicit' for s in sols):
        raise Untestable('form of the system')
    st = S2.first_order_form(p)
    if st is None:
        raise Untestable('cannot solve for the highest derivatives')
    rhs, Z, params, own, order, V = st
    T, L = S2.ST(rhs, Z, params, p.get('assume') or {}), []
    for s in sols:
        v = []
        for f in p['functions_wanted']:
            e = smooth(lang.parse(s['values'][f], heads='sympy').subs({**own, V: S2.t}, simultaneous=True))
            for k in range(order[f]):
                v.append(e if not k else sp.diff(e, S2.t, k))
        L.append({'values': v})
    r = system(T, L, len(Z), time.time() + c.left() * .9)
    return _joined(p, sols, c) or r if r == 'correct' else r
