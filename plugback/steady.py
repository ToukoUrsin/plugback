"""Antiderivatives and answers without jumps.

atan(u(x)) jumps by pi where u has a pole although nothing happens to the solution. steady(e, x, x0) gives an equal tree (near x0) whose parts do not
jump. Sources: D. J. Jeffrey, The importance of being continuous, Math. Magazine 67 (1994); D. J. Jeffrey, A. D. Rich, The evaluation of
trigonometric integrals avoiding spurious discontinuities, ACM TOMS 20 (1994); atan of a quotient of polynomials as a sum of atan of polynomials:
R. Rioboo, in M. Bronstein, Symbolic Integration I, 2.8 (LogToAtan). For atan(a tan(t) + b): the angle between (cos t, sin t) and its image under a
linear map with positive determinant and trace never reaches pi, so t + atan2(cross, dot) is steady. Every form is tested by numbers before it is used."""
import random

import mpmath as mp
import sympy as sp

from . import clock as ck
from .nums import ERR, Bad, lam
from .signs import sign

TRIG = (sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc)


class Late(ck.Timeout):
    pass


def attempt(f, sec=2.0, default=None):
    import time
    top = ck.top()
    try:
        with ck.limit(sec, Late):
            return f()
    except Late:
        if top and time.time() >= top - .01:
            raise
        return default
    except (ArithmeticError, ValueError, TypeError, AttributeError, KeyError, IndexError, NotImplementedError, RecursionError, sp.PolynomialError, sp.CoercionFailed):
        return default


# ---------------------------------------------------------------- numbers
class Look:
    """values of trees at a few choices of the parameters, both signs"""
    def __init__(s, trees, x, x0, assume=None, more=()):
        s.x, s.ps = x, sorted(set().union(*[sp.sympify(t).free_symbols for t in trees], sp.sympify(x0).free_symbols, *[sp.sympify(m).free_symbols for m in more]) - {x}, key=str)
        rng, s.pvs = random.Random(5), []
        for i in range(1 if not s.ps else 4 if len(s.ps) < 3 else 6):
            s.pvs.append([(1 if (assume or {}).get(str(p)) in ('positive', 'nonnegative') else sign(i, j)) * mp.mpf(rng.randint(35, 270)) / 97 for j, p in enumerate(s.ps)])
        s.x0 = x0
        g = lam(s.ps, [sp.sympify(x0)])
        s.starts, s.span = [], 17
        slow = [sp.diff(f.args[0], x) for t in trees for f in sp.sympify(t).atoms(*TRIG) if f.has(x) and f.args[0].is_polynomial(x) and sp.degree(f.args[0], x) == 1]
        for a in slow[:12]:                             # slow angles: two turns must be seen
            for v in s.const(a):
                if v:
                    s.span = max(s.span, min(150, int(8 / abs(v)) + 1))
        for pv in s.pvs:
            try:
                s.starts.append(mp.re(mp.mpmathify(g(*pv)[0])))
            except ERR:
                s.starts.append(None)

    def fn(s, e):
        f = lam([s.x] + s.ps, [e])

        def g(X, pv):
            try:
                v = mp.mpmathify(f(X, *pv)[0])
            except (Bad,) + ERR:
                return None
            if not mp.isfinite(v) or abs(mp.im(v)) > 1e-9 * (1 + abs(v)):
                return None
            return mp.re(v)
        return g

    def const(s, e):
        """values of a tree without x"""
        f, o = lam(s.ps, [sp.sympify(e)]), []
        for pv in s.pvs:
            try:
                v = mp.mpmathify(f(*pv)[0])
                o.append(mp.re(v) if abs(mp.im(v)) < 1e-12 * (1 + abs(v)) else None)
            except (Bad,) + ERR:
                o.append(None)
        return o

    def sign(s, e):
        """1, -1, or 0 when it is not the same for all choices"""
        v = [t for t in s.const(e) if t is not None]
        return 0 if not v else 1 if all(t > 0 for t in v) else -1 if all(t < 0 for t in v) else 0


def jumps(g, pv, a, b, n=260, most=40):
    """places in (a, b) where g jumps: [(x, size)]"""
    out, last, X0 = [], None, None
    for i in range(n + 1):
        X = a + (b - a) * mp.mpf(i) / n + mp.mpf('.000137')
        v = g(X, pv)
        if v is not None and last is not None:
            l, r, vl, vr = X0, X, last, v
            for _ in range(60):
                if abs(vr - vl) < 1e-4 or r - l < 1e-9:
                    break
                m = (l + r) / 2
                vm = g(m, pv)
                if vm is None:
                    m = l + (r - l) * mp.mpf('.4871')
                    vm = g(m, pv)
                    if vm is None:
                        break
                if abs(vm - vl) > abs(vr - vm):
                    r, vr = m, vm
                else:
                    l, vl = m, vm
            if r - l < 1e-8 and abs(vr - vl) > 1e-4:
                if abs(vr) + abs(vl) < 1e5:
                    out.append(((l + r) / 2, vr - vl))
                if len(out) >= most:
                    return out
        last, X0 = v, X
    return out


def continuous(c, a, L):
    """c does not jump, and c - a is a constant on every piece"""
    span = L.span
    f, h = L.fn(c), L.fn(a)
    seen = 0
    for pv, x0 in zip(L.pvs, L.starts):
        if x0 is None:
            continue
        if jumps(f, pv, x0 - span, x0 + span, 150, 1):
            return False
        last, m = None, 60
        if sum(h(x0 - span + 2 * span * mp.mpf(i) / 60 + mp.mpf('.0113'), pv) is not None for i in range(60)) < 12:
            m = 700                                     # real only on a short piece
            if jumps(f, pv, x0 - span, x0 + span, 900, 1):
                return False
        for i in range(m):
            X = x0 - span + 2 * span * mp.mpf(i) / m + mp.mpf('.0113')
            for e in (0, mp.mpf(10) ** -5):
                u, v = f(X + e, pv), h(X + e, pv)
                if v is not None and u is None:
                    return False
                if v is None:
                    last = None
                    break
                if e and last is not None and abs((u - v) - last) > 1e-9 and abs(abs(u - v - last) - mp.pi) > 1e-6:
                    return False
                last = u - v
                seen += 1
    return seen > 8


# ---------------------------------------------------------------- atan(u)
def base(args):
    """t with args[i] = n_i t, whole numbers n_i without a common factor; None when there is none"""
    a = args[0]
    q = [sp.cancel(sp.expand(b) / a) for b in args]
    if not all(t.is_Rational for t in q):
        return None
    if len(set(args)) == 1:
        return a
    d = sp.ilcm(1, *[t.q for t in q])
    g = sp.igcd(0, *[t * d for t in q])
    return sp.expand(a * g / d)


def rational(u, x):
    """(rational function of w, w, t): w = tan(t) or w a steady function, or None"""
    w = sp.Dummy('w')
    trig = [f for f in u.atoms(*TRIG) if f.has(x)]
    if trig:
        t = base([f.args[0] for f in sorted(trig, key=sp.default_sort_key)])
        if t is None:
            return None
        if any(not isinstance(f, (sp.tan, sp.cot)) for f in trig):
            if all(sp.expand(f.args[0] - t) == 0 for f in trig):           # a function of tan(t) alone?
                c = sp.Dummy('c')
                R = {sp.sin: w * c, sp.cos: c, sp.tan: w, sp.cot: 1 / w, sp.sec: 1 / c, sp.csc: 1 / (w * c)}
                v = sp.cancel(sp.together(u.xreplace({f: R[f.func] for f in trig})))
                if not v.has(c) and not v.has(x):
                    return v, w, t, True
            t = t / 2
        T = {}
        for f in trig:
            n = int(sp.cancel(sp.expand(f.args[0]) / t))
            z = sp.expand((1 + sp.I * w) ** abs(n))
            c, s = z.subs(sp.I, 0) if not z.has(sp.I) else sp.re(z.subs(w, sp.Symbol('w_', real=True))), sp.im(z.subs(w, sp.Symbol('w_', real=True)))
            c, s = sp.expand(c).subs(sp.Symbol('w_', real=True), w), sp.expand(s).subs(sp.Symbol('w_', real=True), w) * (1 if n > 0 else -1)
            r = {sp.tan: s / c, sp.cot: c / s}
            if abs(n) % 2 == 0:
                q = (1 + w ** 2) ** (abs(n) // 2)
                r.update({sp.sin: s / q, sp.cos: c / q, sp.sec: q / c, sp.csc: q / s})
            T[f] = r[f.func]
        v = u.xreplace(T)
    else:
        t = None
        ex = [f for f in u.atoms(sp.exp) if f.has(x)]
        if ex:
            b = base([f.args[0] for f in sorted(ex, key=sp.default_sort_key)])
            if b is None:
                return None
            v, g = u.xreplace({f: w ** int(sp.cancel(sp.expand(f.args[0]) / b)) for f in ex}), sp.exp(b)
        else:
            v, g = u.subs(x, w), x
    if v.has(x) or not v.is_rational_function(w):
        return None
    return v, w, (t if t is not None else g), t is not None


def log_to_atan(A, B, zero):
    """atan(A/B) = sum of atan of polynomials + constant"""
    out = []
    for _ in range(12):
        if B.degree() < 0 or zero(B.LC()):
            return out
        if B.degree() == 0:
            return out + [A.quo_ground(B.LC())]
        if A.degree() < B.degree():
            A, B = -B, A
            continue
        q, r = A.div(B)
        if r.is_zero:
            return out + [q]
        D, C, G = B.gcdex(-A)
        out.append((A * D + B * C).quo(G))
        A, B = D, C
    return None


def linear_tan(a, b, t, L):
    """atan(a tan(t) + b) without jumps"""
    s = L.sign(a)
    if s == 0:
        s = sp.sign(a)
        a, b = sp.Abs(a), b * s
    else:
        a, b = [sp.radsimp(sp.simplify(q * s)) for q in (a, b)]
    c2, s2 = sp.cos(2 * t), sp.sin(2 * t)
    cross, dot = b + b * c2 + (a - 1) * s2, (a + 1) + (1 - a) * c2 + b * s2
    if b == 0 or L.sign(4 * a - b ** 2) == 1:
        k = 1 - a
        if b == 0 and L.sign(k):
            q = -s2 / (c2 + sp.radsimp(sp.simplify((1 + a) / k))) if k != 0 else sp.S.Zero
        else:
            q = whole(cross, dot)
        return s * (t + (sp.atan(q) if q != 0 else 0))
    return s * (t + sp.atan2(cross, dot))


def whole(n, d):
    """n/d with whole numbers without a common factor in front of the terms"""
    n, d = sp.expand(n), sp.expand(d)
    c = [t.as_coeff_Mul()[0] for q in (n, d) for t in sp.Add.make_args(q)]
    if not all(t.is_Rational for t in c):
        return n / d
    k = sp.Rational(sp.ilcm(1, *[t.q for t in c]), sp.igcd(0, *[t.p for t in c if t]) or 1)
    n, d = [sp.expand(q * k) for q in (n, d)]
    g = sp.igcd(0, *[t.as_coeff_Mul()[0] for q in (n, d) for t in sp.Add.make_args(q)]) or 1
    n, d = [sp.expand(q / g) for q in (n, d)]
    return n / d if not sp.Add.make_args(d)[0].could_extract_minus_sign() or not d.could_extract_minus_sign() else -n / -d


def poly_of(e, w):
    try:
        return sp.Poly(e, w, extension=True) if not (e.free_symbols - {w}) else sp.Poly(e, w, domain='EX')
    except (sp.PolynomialError, NotImplementedError, sp.CoercionFailed, ValueError):
        return sp.Poly(e, w, domain='EX')


def atan_forms(u, x, L):
    """trees equal to atan(u) up to constants, best first"""
    r = attempt(lambda: rational(sp.sympify(u), x), 2)
    last = []
    if r and r[3] and L.ps:                 # t may be real for some parameters and imaginary for others
        def both():
            a = sp.limit(r[0] / r[1], r[1], sp.oo)
            return [] if a == 0 or a.has(sp.oo, sp.zoo) else [sp.atan(u) + sp.pi * sp.sign(sp.re(a)) * sp.floor(sp.re(r[2]) / sp.pi + sp.S.Half)]
        last = attempt(both, 2, [])
    if r:
        v, w, g, istan = r
        zero = lambda c: sp.sympify(c) == 0 or L.sign(sp.sympify(c) ** 2) == 0 and all(t is not None and abs(t) < 1e-20 for t in L.const(c))

        def go():
            n, d = sp.fraction(sp.cancel(sp.together(v)))
            n, d = poly_of(n, w), poly_of(d, w)
            n, d = [q.to_field() for q in n.unify(d)]
            if istan and max(n.degree(), d.degree()) == 1:              # any quotient of linear functions: one map
                a, b, c, e = [sp.sympify(t) for t in (n.coeff_monomial(w), n.coeff_monomial(1), d.coeff_monomial(w), d.coeff_monomial(1))]
                if c != 0:
                    det = sp.simplify(a * e - b * c)
                    # turned so that the denominator is a constant of w: atan((a w + b)/(c w + e)) = -atan(((a^2 + c^2) w + a b + c e)/(b c - a e)) + const
                    return [linear_tan(sp.simplify((a ** 2 + c ** 2) / det), sp.simplify((a * b + c * e) / det), g, L)]
            P = log_to_atan(n, d, zero)
            if P is None:
                return []
            o = 0
            for p in P:
                e = p.as_expr()
                if not istan:
                    o += sp.atan(e.subs(w, g))
                elif p.degree() == 1:
                    o += linear_tan(sp.sympify(p.coeff_monomial(w)), sp.sympify(p.coeff_monomial(1)), g, L)
                else:
                    o += sp.atan(e.subs(w, sp.tan(g)))
                    if p.degree() % 2:
                        s = L.sign(p.LC()) or sp.sign(p.LC())
                        o += s * sp.pi * sp.floor(g / sp.pi + sp.S.Half)
            return [o]
        yield from attempt(go, 4, [])
        yield from last
    yield -sp.atan(1 / u)
    n, d = sp.fraction(sp.together(u))
    yield sp.atan2(n, d)
    yield sp.atan2(-n, -d)
    yield sp.atan2(-d, n)
    yield sp.atan2(d, -n)


def tied(c, a, x, x0, L):
    """c + constant, equal to a at x0; the constant as a multiple of pi when it is one"""
    if x0 is None:
        return c
    k = a.subs(x, x0) - c.subs(x, x0)
    v = [t for t in L.const(k) if t is not None]
    if v:
        m = [t / mp.pi for t in v]
        r = mp.nint(2 * m[0])
        if all(abs(2 * t - r) < 1e-12 for t in m):
            return c + sp.pi * int(r) / 2
    return c + k


def steady(e, x, x0=None, assume=None, more=(), log=None):
    """e with steady forms for every inverse tangent in x that jumps; None when nothing had to be done or nothing helps"""
    e = sp.sympify(e)
    L = Look([e], x, x0 if x0 is not None else sp.S.Zero, assume, more)
    rep, ok = {}, True
    with mp.workdps(25):
        for a in sorted([q for q in e.atoms(sp.atan, sp.acot) if q.has(x)], key=sp.count_ops):
            u = a.args[0] if isinstance(a, sp.atan) else 1 / a.args[0]
            b = a.xreplace(rep) if rep else a
            f = L.fn(a)
            if not any(jumps(f, pv, X - L.span, X + L.span, 150, 1) or any(t.is_Pow and not t.exp.is_Integer and t.has(x) for t in sp.preorder_traversal(a)) and jumps(f, pv, X - 17, X + 17, 900, 1) for pv, X in zip(L.pvs, L.starts) if X is not None):
                continue
            for c in atan_forms(u, x, L):
                if c.has(sp.nan, sp.zoo, sp.oo):
                    continue
                if attempt(lambda: continuous(c, a, L), 4, False):
                    rep[a] = tied(c, a, x, x0, L)
                    break
            else:
                ok = False
                if log is not None:
                    log.append('no steady form: %s' % str(a)[:120])
    if not rep:
        return None
    r = e.xreplace(rep)
    return r
