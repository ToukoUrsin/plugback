"""Symmetries xi = a x + b y + c, eta = d x + e y + g of y' = f(x, y) (the pattern [a x + b y + c, d x + e y + g] of Cheb-Terrab, Duarte,
da Mota 1996, gr-qc/9607037): translations, scalings, shears, rotations and spirals about any point. The determining equation
    eta_x + (eta_y - xi_x) f - xi_y f^2 - xi f_x - eta f_y = 0
is linear in the six constants: null vector from 2-jets, then exact. In canonical coordinates r, u (V r = 1, V u = 0) dr/du = h(u), and h is read
off on one curve that crosses the orbits (Lie; Olver, Applications of Lie Groups to Differential Equations, 2.5)."""
import random

import mpmath as mp
import sympy as sp
from sympy import S

from .core import Bad, Jet, attempt, jet, order, val
from .explicit import ONE, ZERO, fraction_of, rnd_acb, rref_rational, simp
from .integ import clean_exp, concrete, integrate, rnd_real


def columns(f, fx, fy, x, y):
    return [-f - x*fx, -f*f - y*fx, -fx, 1 - x*fy, f - y*fy, -fy]


def numeric(f, x, y, n=9, seed=4):
    """rows of the six columns at n points, one draw of the parameters"""
    fc, = concrete([f])
    rnd, rows, tries = random.Random(seed), [], 0
    par = {s: Jet([rnd_acb(rnd, s), ZERO, ZERO, ZERO, ZERO, ZERO]) for s in order(fc.free_symbols - {x, y})}
    while len(rows) < n and tries < 6*n:
        tries += 1
        X, Y = rnd_acb(rnd, x), rnd_acb(rnd, y)
        try:
            j = jet(fc, {**par, x: Jet([X, ONE, ZERO, ZERO, ZERO, ZERO]), y: Jet([Y, ZERO, ONE, ZERO, ZERO, ZERO])})
        except (Bad, ZeroDivisionError, ValueError, OverflowError):
            continue
        r = [mp.mpc(str(c.real.mid().str(45, radius=False)), str(c.imag.mid().str(45, radius=False))) for c in columns(j.c[0], j.c[1], j.c[2], X, Y)]
        m = max(abs(c) for c in r)
        if m > 0:
            rows.append([c/m for c in r])
    return rows if len(rows) == n else None


def null(rows, tol):
    """basis of the null space, or None when it is empty"""
    M, n, piv, k = [list(r) for r in rows], len(rows[0]), [], 0
    for c in range(n):
        b, i = max((abs(M[i][c]), i) for i in range(k, len(M))) if k < len(M) else (0, 0)
        if b <= tol:
            continue
        M[k], M[i] = M[i], M[k]
        q = M[k][c]
        M[k] = [z/q for z in M[k]]
        for i in range(len(M)):
            if i != k and M[i][c] != 0:
                q = M[i][c]
                M[i] = [a - q*b for a, b in zip(M[i], M[k])]
        piv.append(c)
        k += 1
    out = []
    for fr in (c for c in range(n) if c not in piv):
        v = [mp.mpf(0)]*n
        v[fr] = mp.mpf(1)
        for i, c in enumerate(piv):
            v[c] = -M[i][fr]
        out.append(v)
    return out


def symmetries(f, x, y):
    """exact (a, b, c, d, e, g), one for each dimension of the space"""
    with mp.workdps(45):
        rows = numeric(f, x, y)
        if rows is None:
            return []
        N = null(rows, mp.mpf(10)**-24)
        if not N or len(N) > 3:
            return []
        if not f.free_symbols - {x, y}:
            out = []
            for v in N:
                w = [fraction_of(c) for c in v]
                if None not in w:
                    out.append(w)
            return out
    fx, fy = f.diff(x), f.diff(y)
    R = []
    for p, q in ((3, 4), (4, 3), (5, 12), (12, 5), (8, 15), (15, 8), (6, 8), (20, 21)):      # x^2 + y^2 is a square: no new roots
        r = [c.subs({x: p, y: q}) for c in columns(f, fx, fy, x, y)]
        if not any(c.has(sp.nan, sp.zoo, sp.oo) for c in r):
            R.append(r)
    E = rref_rational(R)
    piv = [next(j for j in range(6) if E[i, j] != 0) for i in range(E.rows)]
    if 6 - len(piv) != len(N):
        return []
    out = []
    for fr in (c for c in range(6) if c not in piv):
        v = [S.Zero]*6
        v[fr] = S.One
        for i, c in enumerate(piv):
            v[c] = sp.factor(-E[i, fr])
        out.append(v)
    return out


def coordinates(v, x, y):
    """(r, u, t, (x(t), y(t)) on a curve across the orbits, u = u(t))"""
    a, b, c, d, e, g = v
    t = sp.Dummy('t', positive=True)
    M = sp.Matrix([[a, b], [d, e]])
    D, T = sp.simplify(M.det()), a + e
    if M == sp.zeros(2, 2):
        if c == 0:
            return y/g, x, t, (t, S.Zero), t
        return x/c, y - g*x/c, t, (S.Zero, t), t
    if D != 0:
        x0, y0 = [sp.simplify(q) for q in -M.inv()*sp.Matrix([c, g])]
        X, Y = x - x0, y - y0
        disc = sp.factor(T**2 - 4*D)
        if disc.is_negative or disc.is_negative is None and disc.free_symbols and b != 0 and d != 0 and a == e and sp.simplify(b + d) == 0:
            # focus: angle and radius of the quadratic form d X^2 + (e - a) X Y - b Y^2 that the field scales
            be = sp.sqrt(-disc)/2
            Z = (a - T/2)*X + b*Y                       # (X, Z/be) turns with angular speed -be
            th = -sp.atan(Z/(be*X))
            rho = sp.log(X**2 + Z**2/be**2)/2
            k = T/2/be
            p = sp.simplify(-(a - T/2)/b) if b != 0 else None
            return (None if p is None else (th/be, rho - k*th, t, (x0 + t, y0 + p*t), sp.log(t)))
        s = sp.sqrt(disc)
        if disc != 0 and not s.is_Rational and s.has(sp.Pow):
            return None
    else:
        s, x0, y0, X, Y = sp.sqrt(sp.factor(T**2)), S.Zero, S.Zero, x, y
        s = T
    if D == 0 or s != 0:
        l1, l2 = ((T + s)/2, (T - s)/2) if D != 0 else (T, S.Zero)
        if l1 == l2:                                    # nilpotent part and a translation: only the simplest forms
            return None
        def left(l):
            """row vector w with w M = l w"""
            w = (d, l - a) if d != 0 or l != a else (l - e, b)
            return w if any(q != 0 for q in w) else (S.One, S.Zero) if (l == a and d == 0) else (S.Zero, S.One)
        w1, w2 = left(l1), left(l2)
        P, Q = sum(p*q for p, q in zip(w1, (X, Y))), sum(p*q for p, q in zip(w2, (X, Y)))
        if D != 0:
            s1, s2, k = S.Zero, S.Zero, sp.cancel(l2/l1)
        else:
            s1, s2 = w1[0]*c + w1[1]*g, w2[0]*c + w2[1]*g        # P' = l1 P + s1, Q' = s2
            P = P + s1/l1
            k = None
        W = sp.Matrix([w1, w2])
        if sp.simplify(W.det()) == 0:
            return None
        # P = 1, Q = t
        X1, Y1 = W.inv()*sp.Matrix([1 - (s1/l1 if D == 0 else 0), t])
        r = sp.log(P)/l1
        u = Q*P**(-k) if D != 0 else Q - s2*r
        return r, u, t, (x0 + sp.simplify(X1), y0 + sp.simplify(Y1)), t
    # one eigenvalue l, not diagonal: P' = l P, Q' = l Q + P
    l = T/2
    N = M - l*sp.eye(2)
    if N == sp.zeros(2, 2):
        return sp.log(X)/l, Y/X, t, (x0 + 1, y0 + t), t
    w = N.row(0) if any(q != 0 for q in N.row(0)) else N.row(1)
    P = w[0]*X + w[1]*Y
    Q = X if N.row(0) == w else Y
    X1, Y1 = sp.Matrix([list(w), [1, 0] if Q == X else [0, 1]]).inv()*sp.Matrix([1, t])
    return sp.log(P)/l, Q/P - sp.log(P)/l, t, (x0 + X1, y0 + Y1), t


def side(f, u, x, y):
    """sign of u at a point where f is real"""
    fc, uc = concrete([f, u])
    rnd = random.Random(2)
    with mp.workdps(30):
        for _ in range(40):
            e = {s: rnd_real(rnd, s) for s in order(fc.free_symbols | uc.free_symbols | {x, y})}
            try:
                a, b = val(fc, e), val(uc, e)
            except (Bad, ZeroDivisionError, ValueError, OverflowError, TypeError):
                continue
            if abs(mp.im(a)) < 1e-20*(1 + abs(a)) and abs(mp.im(b)) < 1e-20*(1 + abs(b)) and b != 0:
                return S.One if mp.re(b) > 0 else S.NegativeOne
    return S.One


def solve_affine(f, x, y, log=None):
    """first integral through a symmetry of this form; x, y positive (one quadrant)"""
    for v in attempt(lambda: symmetries(f, x, y), 5, []):
        c = attempt(lambda: coordinates(v, x, y), 3)
        if log is not None:
            log.append(('affine', str(v), str(c)[:120]))
        if c is None:
            continue
        r, u, t, (X, Y), ut = c
        h = (r.diff(x) + r.diff(y)*f)/(u.diff(x) + u.diff(y)*f)
        s = S.One if ut != t else side(f, u, x, y)          # t > 0, u = s t
        z = attempt(lambda: h.subs({x: sp.sympify(X).subs(t, s*t), y: sp.sympify(Y).subs(t, s*t)}, simultaneous=True), 2)
        if z is None or z.has(sp.nan, sp.zoo, sp.oo):
            continue
        z = simp(s*z*sp.diff(ut, t))
        J = None if z.has(sp.nan, sp.zoo, sp.oo) else integrate(z, t)
        if J is None:
            continue
        back = s*u if ut == t else clean_exp(sp.exp(u))
        I = J.subs(t, back) - r
        if not I.has(sp.nan, sp.zoo, sp.oo):
            return I
    return None
