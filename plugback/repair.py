"""A false answer to a start-value equation is mended here or not given at all.

gate(problem, answer, clock) -> an answer that follows the true solution (follow.py), or None. What is tried, each form tested along the solution:
    steady.py            inverse tangents that jump; additive jumps at equal distances get a floor term (Jeffrey 1994)
    logarithms           c1 log(u) + c2 log(v) with a rational c1/c2 joined, so that zeros that cancel do no harm; log|u| (Jeffrey, Rich 1994)
    the sign of a root   y0 sqrt((y/y0)^2): the root that is positive at the start, for every sign of the parameters
    a constant           y + 2 pi n, when the equation allows it
    the constant         behind the place where y' = f(y) reaches it (stay); a condition on the letters (by_letters); the piece around the start (piece)
Jumps and corners of the equation itself are the matter of stepwise.py."""
import re
import time

import mpmath as mp
import sympy as sp

from . import clock as ck
from . import follow, lang, steady
from .steady import Look, attempt, jumps


def by_real_functions(e):
    """Ei(i a), exp(i a) and logarithms of negative numbers in real words (DLMF 6.2.12, 6.5.7); for a > 0, constants may change"""
    def ei(t):
        z = sp.expand(t.args[0] / sp.I)
        if z.has(sp.I):
            return t
        s = -1 if z.could_extract_minus_sign() else 1
        z = s * z
        return sp.Ci(z) + s * sp.I * (sp.Si(z) + sp.pi / 2)
    e = e.replace(lambda t: isinstance(t, sp.Ei), ei)
    e = e.replace(lambda t: isinstance(t, sp.expint) and t.args[0] == 1, lambda t: -ei(sp.Ei(-t.args[1])) if sp.expand(t.args[1] / sp.I).has(sp.I) is False else t)
    return e.replace(lambda t: isinstance(t, sp.exp) and t.has(sp.I), lambda t: sp.exp(sp.re(sp.expand(t.args[0])).doit()) * (sp.cos(sp.im(sp.expand(t.args[0]))) + sp.I * sp.sin(sp.im(sp.expand(t.args[0])))))


def unreal(problem, sol):
    """does the formula need complex numbers next to the start: I, a root or a logarithm of a negative number, atan2?"""
    st = start_of(problem) if problem.get('conditions') and 'equation' in problem else None
    text = sol.get('y') or sol.get('relation')
    if st is None or not text or sol.get('kind') not in ('explicit', 'implicit'):
        return False
    if re.search(r'\bI\b|atan2\(', text):
        return True
    if '^(' not in text and 'log(' not in text and 'sqrt(' not in text:
        return False
    return bool(_negative(problem, lang.parse(text, (problem['function'],), heads='sympy'), st))


def _negative(problem, e, st):
    """the powers and logarithms in e whose base is negative on both sides of the start"""
    x, v = sp.Symbol(problem['variable']), st[1].get(0)
    F, ass = sp.Function(problem['function'])(x), problem.get('assume') or {}
    if e.has(F) and v is None:
        return []
    at = {c: sp.Rational(7, 5) * (-1 if ass.get(str(c)) == 'negative' else 1) for c in set().union(e.free_symbols, st[0].free_symbols, *[t.free_symbols for t in st[1].values()]) - {x}}
    out = []
    for t in sp.preorder_traversal(e):
        b = t.base if t.is_Pow and not isinstance(t, sp.exp) and not t.exp.is_Integer else t.args[0] if isinstance(t, sp.log) else None
        if b is None:
            continue
        w = [sp.N(b.subs(F, v if v is not None else 0).subs(at).subs(x, st[0].subs(at) + d), 20) for d in (sp.Rational(1, 10 ** 7), -sp.Rational(1, 10 ** 7))]
        if all(q.is_number and q.is_real and q < 0 for q in w):
            out.append(t)
    return out


def turned(problem, e, st):
    """b^q = (-b)^q W^(q L), W = exp(i pi/L), log b = log(-b) + i pi where b < 0 at the start; W must cancel"""
    N = [t for t in _negative(problem, e, st) if t.is_Pow]
    if N and all(t.exp.is_Rational for t in N):
        L, W = 2 * sp.ilcm(1, *[t.exp.q for t in N]), sp.Symbol('W_', positive=True)
        q = e.subs(sp.I, W ** (L // 2))
        for _ in range(4):
            N = [t for t in _negative(problem, q.subs(W, 1), st) if t.is_Pow and t.exp.is_Rational and q.has(t)]
            if not N:
                break
            t = min(N, key=sp.count_ops)
            q = q.xreplace({t: sp.Pow(sp.expand(-t.base), t.exp) * W ** (t.exp * L)})
        for g in (lambda: q, lambda: q.replace(lambda t: t.is_Add, lambda t: sp.factor_terms(t)), lambda: sp.cancel(sp.together(q)), lambda: q.replace(lambda t: t.is_Pow and not t.exp.is_Integer, lambda t: sp.Pow(sp.cancel(sp.together(t.base)), t.exp))):
            r = attempt(g, 1.5)
            if r is None:
                continue
            r = sp.powsimp(r).replace(lambda t: t.is_Pow and t.base == W and t.exp.is_Integer, lambda t: (-1) ** ((int(t.exp) % (2 * L)) // L) * W ** (int(t.exp) % L))
            if not r.has(W):
                return r
    for _ in range(4):
        N = _negative(problem, e, st)
        if not N:
            break
        t = min(N, key=sp.count_ops)
        r = sp.Pow(sp.expand(-t.base), t.exp) * sp.exp(sp.I * sp.pi * t.exp) if t.is_Pow else sp.log(sp.expand(-t.args[0])) + sp.I * sp.pi
        e = e.xreplace({t: r})
    return e


def realer(problem, sol, res, log=None):
    """the same answer without complex numbers, tested like the first one; None when none is found"""
    st = start_of(problem)
    if st is None or re.search(r'\bI\b', problem['equation'] + str(problem['conditions'])):
        return None
    x0, v = st
    x, fn, kind = sp.Symbol(problem['variable']), problem['function'], sol['kind']
    e = lang.parse(sol['y' if kind == 'explicit' else 'relation'], (fn,), heads='sympy')
    first = []
    q = attempt(lambda: turned(problem, e, st), 2)
    if q is not None and q != e:
        q = sp.powsimp(q)
        if kind == 'implicit':
            q = sp.expand(q, deep=False)
            q = sp.Add(*[t for t in sp.Add.make_args(q) if t.has(x, sp.Function(fn)(x)) or not t.has(sp.I)])
        first = [q, sp.expand(q), sp.expand(q.replace(lambda t: isinstance(t, sp.log), lambda t: sp.expand_log(t)))]
    F, y = sp.Function(fn)(x), sp.Symbol('_y', real=True)
    R = {s: sp.Symbol(s.name, real=True) for s in e.free_symbols}
    B = {b: a for a, b in R.items()}
    e = e.subs(F, y).xreplace(R)

    def forms():
        yield from (t.subs(F, y).xreplace(R) for t in first)
        if kind == 'implicit' and 0 in v:
            at = {R.get(x, x): x0.xreplace(R), y: v[0].xreplace(R)}
            q = sp.expand(e.replace(lambda t: isinstance(t, sp.log), lambda t: sp.log(sp.Abs(t.args[0]))), deep=False)
            q = sp.Add(*[t for t in sp.Add.make_args(q) if not t.has(sp.I)])
            yield q
            yield q - q.subs(at, simultaneous=True)
        elif kind == 'explicit':
            q = sp.expand(by_real_functions(e))
            yield q if not q.has(sp.I) else sp.simplify(q)
            yield sp.Add(*[t for t in sp.Add.make_args(q) if not t.has(sp.I)])
            yield sp.simplify(sp.re(sp.expand(q, complex=True)))
    for q in forms():
        if q.has(sp.I, sp.nan, sp.zoo, sp.re, sp.im, sp.atan2, sp.arg):
            continue
        try:
            t = {'kind': kind, 'y' if kind == 'explicit' else 'relation': lang.show(q.xreplace(B).subs(y, F))}
        except lang.Unprintable:
            continue
        r = follow.along(problem, t, 5)
        if log is not None:
            log.append('real: %s' % r)
        if r.state == 'true' and r.reach >= min(res.reach, 7):
            return t
    return None


def has_start(p):
    return bool(p.get('conditions')) and 'equation' in p


def start_of(p):
    """(x0, {k: value}) as trees, or None when the conditions stand at several points"""
    x0, v = None, {}
    for t in p['conditions']:
        m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t)
        if not m:
            return None
        a = lang.parse(m.group(4), heads='sympy')
        if x0 is not None and sp.simplify(a - x0) != 0:
            return None
        x0 = a
        v[int(m.group(1) or 1) if m.group(2) else 0] = lang.parse(m.group(5), heads='sympy')
    return x0, v


# ---------------------------------------------------------------- logarithms
def shorter(u, x):
    """a product of functions of one angle, common factors cancelled"""
    r = steady.rational(u, x)
    if not r or not r[3]:
        return sp.cancel(sp.together(u))
    v, w, t, _ = r
    n, d = sp.fraction(sp.factor(sp.cancel(sp.together(v))))
    o, k = 1, 0
    for q, s in ((n, 1), (d, -1)):
        for f in sp.Mul.make_args(q):
            b, e = f.as_base_exp()
            if not b.has(w):
                o *= f ** s
                continue
            g = sp.Poly(b, w).degree()
            o *= sp.expand(sum(c * sp.sin(t) ** m[0] * sp.cos(t) ** (g - m[0]) for m, c in sp.Poly(b, w).terms())) ** (e * s)
            k += g * e * s
    o = o * sp.cos(t) ** (-k)
    a, b = attempt(lambda: sp.trigsimp(o), 1.5, o), o
    return min((a, b), key=sp.count_ops)


def join_logs(e, x, L):
    def one(a):
        logs, rest = [], []
        for t in sp.Add.make_args(sp.expand_mul(a)):
            c, l = t.as_independent(x, as_Add=False)
            if isinstance(l, sp.log):
                logs.append((c, l.args[0]))
            else:
                rest.append(t)
        out = list(rest)
        while logs:
            c0 = logs[0][0]
            g = [(sp.cancel(sp.radsimp(c / c0)), u) for c, u in logs]
            mine = [(q, u) for q, u in g if q.is_Rational]
            logs = [l for l, (q, _) in zip(logs, g) if not q.is_Rational]
            d = sp.ilcm(1, *[q.q for q, _ in mine])
            M = sp.Mul(*[u ** (q * d) for q, u in mine])
            M = attempt(lambda: shorter(M, x), 3, M)
            v = [f(X, pv) for f in [L.fn(M)] for pv, X in zip(L.pvs, L.starts) if X is not None]
            if v and all(t is not None and t < 0 for t in v):
                M = -M
            out.append(c0 / d * sp.log(M))
        return sp.Add(*out)
    tops = [a for a in e.atoms(sp.Add) if any(t.as_independent(x, as_Add=False)[1].func is sp.log for t in sp.Add.make_args(sp.expand_mul(a)))]
    if e.func is sp.log or e.is_Mul:
        tops.append(e)
    r = e
    for a in sorted(tops, key=sp.count_ops)[-3:]:
        r = r.xreplace({a: one(a)}) if r.has(a) else r
    return r


def real_logs(e, x):
    return e.replace(lambda t: isinstance(t, sp.log) and t.has(x) and not isinstance(t.args[0], sp.Abs) and not t.args[0].is_positive, lambda t: sp.log(sp.Abs(t.args[0])))


# ---------------------------------------------------------------- equal jumps at equal distances
def floors(e, x, x0, L):
    """e + J floor(..): for a sum whose value jumps by J at equal distances"""
    f, trig = L.fn(e), sorted([a for a in e.atoms(*steady.TRIG) if a.has(x) and a.args[0].is_polynomial(x) and sp.degree(a.args[0], x) == 1], key=sp.count_ops)
    Z = [(pv, X, jumps(f, pv, X - L.span * 1.2, X + L.span * 1.2, 300)) for pv, X in zip(L.pvs, L.starts) if X is not None]
    if not Z or not any(j for _, _, j in Z):
        return None
    for A in dict.fromkeys(a.args[0] for a in trig):
        g = L.fn(A)
        for k in (1, 2, 4):
            r = None
            for pv, X, J in Z:
                for z, _ in J:
                    q = g(z, pv) / mp.pi / k
                    q = (q - mp.floor(q)) * 4 * k           # in quarters of pi
                    m = int(mp.nint(q)) % (4 * k)
                    if abs(q - mp.nint(q)) > 1e-5 or r not in (None, m):
                        r = -1
                        break
                    r = m
                if r == -1:
                    break
            if r in (None, -1):
                continue
            if any(abs(abs(g(b[0], pv) - g(a[0], pv)) / mp.pi - k) > 1e-5 for pv, _, J in Z for a, b in zip(J, J[1:])) or k > 1 and all(len(J) < 2 for _, _, J in Z):
                continue
            r = sp.Rational(r, 4)
            a1 = sp.diff(A, x)
            place = sp.simplify((r * sp.pi - A.subs(x, 0)) / a1)
            size = attempt(lambda: exact_jump(e, x, place, L, f), 6)
            if size is None:
                continue
            s = L.sign(a1) or sp.sign(a1)
            N = sp.floor(A / (k * sp.pi) - r / k)
            return e - s * size * N + s * size * N.subs(x, x0)
    return None


def root_floors(e, x, x0, L):
    """sums over roots with log(tan(t) - r): each logarithm turns by pi where tan(t) has its pole, the sum of the residues is zero there"""
    out = e
    for s in e.atoms(lang.rootsum):
        p, r, g = s.args
        logs = [l for l in g.atoms(sp.log) if l.has(x)]
        T = {f for l in logs for f in l.atoms(sp.tan)}
        if len(T) != 1 or not logs:
            continue
        T, = T
        u, J = sp.Dummy('u'), sp.S.Zero
        ok = all(sp.expand(l.args[0].xreplace({T: u})).is_polynomial(u) and sp.degree(sp.expand(l.args[0].xreplace({T: u})), u) == 1 for l in logs)
        if not ok or L.sign(sp.diff(T.args[0], x)) == 0:
            continue
        # log(a (u - q)): from u = +oo to -oo the argument of u - q turns by -pi sign(im(-q)) .. for a real a
        m = {}
        for l in logs:
            w = sp.expand(l.args[0].xreplace({T: u}))
            a = w.coeff(u, 1)
            if not a.is_number or not a.is_real:
                ok = False
                break
            q = -w.coeff(u, 0) / a
            m[l] = sp.I * sp.pi * sp.sign(sp.im(-q)) * (1 if a > 0 else -1) * (1 if a > 0 else -1)
        if not ok:
            continue
        d = sp.expand_mul(g)
        j = sum((t.xreplace(m) for t in sp.Add.make_args(d) if any(t.has(l) for l in logs)), sp.S.Zero)
        N = sp.floor(T.args[0] / sp.pi + sp.S.Half) * L.sign(sp.diff(T.args[0], x))
        J = lang.rootsum(p, r, j)
        out = out - J * (N - (N.subs(x, x0) if x0 is not None else 0))
    return out if out != e else None


def exact_jump(e, x, place, L, f):
    """value to the right minus value to the left as a tree: from the limits when they agree with the numbers, else a number that is recognised"""
    p, v = L.const(place), []
    with mp.workdps(40):
        h = mp.mpf(10) ** -14
        for pv, z in zip(L.pvs, p):
            a, b = (f(z + h, pv), f(z - h, pv)) if z is not None else (None, None)
            v.append(None if a is None or b is None else a - b)
    if all(t is None for t in v):
        return None
    fits = lambda q: all(t is None or w is not None and abs(t - w) < 1e-9 * (1 + abs(t)) for t, w in zip(v, L.const(q)))
    q = attempt(lambda: sp.limit(e, x, place, '+') - sp.limit(e, x, place, '-'), 3)
    if q is not None and not q.has(sp.oo, sp.nan, sp.zoo, sp.Limit, sp.AccumBounds) and fits(q):
        return attempt(lambda: sp.simplify(q), 2, q)
    if not L.ps and v[0] is not None:
        for B in ([], [sp.pi], [sp.sqrt(2)], [sp.sqrt(3)], [sp.pi * sp.sqrt(2)], [sp.pi * sp.sqrt(3)], [sp.pi, sp.sqrt(2)], [sp.pi, sp.sqrt(3)]):
            q = attempt(lambda: sp.nsimplify(sp.Float(mp.nstr(v[0], 14), 14), B, tolerance=1e-11), 1)
            if q is not None and sp.count_ops(q) < 8 and max([t.q + abs(t.p) for t in q.atoms(sp.Rational)] + [0]) < 200 and fits(q):
                return q
    return None


# ---------------------------------------------------------------- candidates
def explicit_forms(e, x, x0, v, L, assume, kind):
    e1 = attempt(lambda: steady.steady(e, x, x0, assume), 8)
    if e1 is not None:
        yield e1
    b = e1 if e1 is not None else e
    if b.has(sp.log):
        e2 = attempt(lambda: join_logs(b, x, L), 6)
        if e2 is not None and e2 != b:
            yield e2
        e3 = real_logs(b, x)
        if e3 != b:
            yield e3
            f = attempt(lambda: floors(e3, x, x0, L), 6)
            if f is not None:
                yield f
    if b.has(lang.rootsum):
        f = attempt(lambda: root_floors(b, x, x0, L), 3)
        if f is not None:
            yield f
    f = attempt(lambda: floors(b, x, x0, L), 6)
    if f is not None:
        yield f
    ex = [t for t in b.atoms(sp.exp) if t.has(x)]
    for t in sorted(ex, key=sp.count_ops)[-2:]:             # the integral stands in an exponent
        f = attempt(lambda: floors(t.args[0], x, x0, L), 5)
        if f is not None:
            yield b.xreplace({t: sp.exp(f)})
    y0 = v.get(0)
    turned = [t for t in (attempt(lambda: L.const(b.subs(x, x0) / y0), 1, []) if y0 is not None and y0 != 0 else []) if t is not None]
    if any(abs(t + 1) < 1e-12 for t in turned) and all(abs(abs(t) - 1) < 1e-12 for t in turned):
        q = attempt(lambda: sp.factor(sp.cancel(sp.powdenest(sp.expand_power_base((b / y0) ** 2, force=True), force=True))), 3)
        if q is not None and q != b:
            yield y0 * sp.sqrt(q)
            yield y0 / sp.sqrt(sp.cancel(1 / q))
    if kind == 'start' and y0 is not None:
        k = attempt(lambda: [t / mp.pi for t in L.const(y0 - b.subs(x, x0)) if t is not None], 2, [])
        if k and all(abs(t - mp.nint(t)) < 1e-9 and mp.nint(t) == mp.nint(k[0]) for t in k) and mp.nint(k[0]) != 0:
            yield b + int(mp.nint(k[0])) * sp.pi


def polar_logs(R, x, y):
    """2 log(x) + log(1 + y^2/x^2) = log(x^2 + y^2): logarithms with a rational ratio joined; None when nothing is gained"""
    R = sp.expand_mul(R)
    logs, rest = [], []
    for t in sp.Add.make_args(R):
        c, l = t.as_independent(x, y, as_Add=False)
        (logs if isinstance(l, sp.log) else rest).append((c, l) if isinstance(l, sp.log) else t)
    if len(logs) < 2:
        return None
    c0, d = logs[0][0], 1
    q = [sp.cancel(sp.radsimp(c / c0)) for c, _ in logs]
    if not all(t.is_Rational for t in q):
        return None
    d = sp.ilcm(1, *[t.q for t in q])
    M = sp.factor(sp.cancel(sp.together(sp.Mul(*[l.args[0] ** (t * d) for t, (_, l) in zip(q, logs)]))))
    return sp.Add(*rest) + c0 / d * sp.log(M)


def by_angle(a, x, y, assume):
    """atan(u(tan(t))) with t = t(x, y): steady in t"""
    g = [f.args[0] for f in a.atoms(*steady.TRIG) if f.has(x, y)]
    if not g:
        return None
    t = steady.base(sorted(g, key=sp.default_sort_key))
    if t is None:
        return None
    T = sp.Dummy('T')
    b = a.xreplace({f: f.func(sp.cancel(sp.expand(f.args[0]) / t) * T) for f in a.atoms(*steady.TRIG) if f.has(x, y)})
    if b.has(x, y):
        return None
    c = steady.steady(b, T, None, assume)
    return None if c is None else c.subs(T, t)


def implicit_forms(R, x, y, x0, y0, assume):
    r = R
    s = attempt(lambda: steady.steady(r, x, x0, assume, more=[y0]) if any(a.has(x) and not a.has(y) for a in r.atoms(sp.atan)) else None, 6)
    if s is not None:
        r = s
        yield r
    own = [a for a in r.atoms(sp.atan) if a.has(y) and not a.has(x)]
    if own:
        s = attempt(lambda: steady.steady(sp.Add(*own), y, y0, assume, more=[x0]), 6)
        if s is not None:
            m = {}
            for a in own:
                t = attempt(lambda: steady.steady(a, y, y0, assume, more=[x0]), 5)
                if t is not None:
                    m[a] = t
            r = r.xreplace(m)
            yield r
    s = attempt(lambda: polar_logs(r, x, y), 2)
    if s is not None:
        k = attempt(lambda: r.subs({x: x0, y: y0}, simultaneous=True) - s.subs({x: x0, y: y0}, simultaneous=True), 1)
        yield s
        if k is not None and not k.has(sp.nan, sp.zoo, sp.oo):
            yield s + k
    m = {}
    for a in r.atoms(sp.atan):
        if a.has(y) and a.has(x):
            b = attempt(lambda: by_angle(a, x, y, assume), 4)
            if b is not None:
                k = a.subs({x: x0, y: y0}, simultaneous=True) - b.subs({x: x0, y: y0}, simultaneous=True)
                if not k.has(sp.nan, sp.zoo, sp.oo):
                    m[a] = b + k
    if m:
        r = r.xreplace(m)
        yield r
    for a in sorted([a for a in r.atoms(sp.atan) if a.has(y) and a.has(x)], key=sp.count_ops)[:2]:
        u = a.args[0]
        n, d = sp.fraction(sp.together(u))
        fs = [-sp.atan(1 / u)] + [sp.atan(sp.cancel((u - t) / (1 + t * u))) for t in (1, -1)] + [sp.atan2(n, d), sp.atan2(-n, -d), sp.atan2(-d, n), sp.atan2(d, -n)]
        for b in fs:
            k = a.subs({x: x0, y: y0}, simultaneous=True) - b.subs({x: x0, y: y0}, simultaneous=True)
            if not k.has(sp.nan, sp.zoo, sp.oo):
                yield r.xreplace({a: b + k})
    if r.has(sp.log):
        q = r.replace(lambda t: isinstance(t, sp.log) and t.has(x, y) and not isinstance(t.args[0], sp.Abs), lambda t: sp.log(sp.Abs(t.args[0])))
        if q != r:
            k = attempt(lambda: q.subs({x: x0, y: y0}, simultaneous=True), 1)
            yield q
            if k is not None and not k.has(sp.nan, sp.zoo, sp.oo):
                yield q - k


def mend(problem, sol, res, seconds, log=None):
    """another solution (dict) that is true along the solution, or None"""
    until = time.time() + seconds
    st = start_of(problem)
    if st is None or res.kind == 'beyond':
        return None
    x0, v = st
    x, fn = sp.Symbol(problem['variable']), problem['function']
    kind = sol['kind']
    F, y = sp.Function(fn)(x), sp.Dummy('y')
    e = lang.parse(sol['y' if kind == 'explicit' else 'relation'], (fn,), heads='sympy').subs(F, y)
    assume = problem.get('assume')
    if kind == 'explicit':
        L = Look([e], x, x0, assume, list(v.values()))
        forms = explicit_forms(e, x, x0, v, L, assume, res.kind)
    else:
        if 0 not in v:
            return None
        forms = implicit_forms(e, x, y, x0, v[0], assume)
    done, far = {e}, abs(res.at[0] - res.at[2]) if res.at and len(res.at) > 2 else 5.0
    with mp.workdps(25):
        while time.time() < until:
            try:
                c = next(forms, None)
            except (ArithmeticError, ValueError, TypeError, AttributeError, KeyError, IndexError, NotImplementedError, sp.PolynomialError, RecursionError) as q:
                if log is not None:
                    log.append('mend: %s %s' % (type(q).__name__, str(q)[:80]))
                return None
            if c is None:
                return None
            if c in done or c.has(sp.nan, sp.zoo, sp.oo, sp.Integral, sp.AccumBounds, sp.Limit):
                continue
            done.add(c)
            for d in variants(c):
                try:
                    s = {'kind': kind, 'y' if kind == 'explicit' else 'relation': lang.show(d.subs(y, F))}
                except lang.Unprintable:
                    continue
                r = follow.along(problem, s, max(1.0, min(8.0, until - time.time())))
                if log is not None:
                    log.append('mend: %s %s' % (r, str(d)[:100]))
                if r.state == 'true' and r.reach > min(7.0, 1.5 * far + 1):
                    return s
    return None


def holds_when(problem):
    """asin(A) = B, atan(tan(B)) and the like hold for values of B in the range of the inverse function only (DLMF 4.23(ii)): the condition as text, or None"""
    fn, x = problem['function'], sp.Symbol(problem['variable'])
    F, H = sp.Function(fn)(x), sp.pi / 2
    E = lang.parse(problem['equation'], (fn,), heads='sympy')
    out = []
    T = [t for t in E.atoms(sp.asin, sp.acos, sp.atan, sp.Pow) if t.has(sp.Derivative) and not (t.is_Pow and (t.exp != H / sp.pi or isinstance(t, sp.exp)))]
    for A in T:
        z = sp.Dummy('z')
        e = E.xreplace({A: z})
        k = sp.diff(e, z)
        if k == 0 or k.has(z) or e.has(sp.Derivative):
            continue
        B = sp.simplify(-e.subs(z, 0) / k)              # A = B with the slope inside A
        if not B.has(F, x):
            continue
        if isinstance(A, (sp.asin, sp.atan)):
            out.append('abs(%s) %s pi/2' % (lang.show(B), '<=' if isinstance(A, sp.asin) else '<'))
        elif isinstance(A, sp.acos):
            out += ['%s >= 0' % lang.show(B), '%s <= pi' % lang.show(B)]
        else:
            out.append('%s >= 0' % lang.show(B))
    for t in re.finditer(r'\b(atan\(tan|asin\(sin|acos\(cos)\(', problem['equation']):
        i, d = t.end(), 1
        while d and i < len(problem['equation']):
            d += {'(': 1, ')': -1}.get(problem['equation'][i], 0)
            i += 1
        u = problem['equation'][t.end():i - 1]
        if re.search(r'\b%s\(' % re.escape(fn), u) and 'diff' not in u and problem['equation'][i:i + 1] == ')':
            out += ['%s >= 0' % u, '%s <= pi' % u] if t.group(1).startswith('acos') else ['abs(%s) < pi/2' % u]
    return ' and '.join(dict.fromkeys(out)) or None


def general(problem, answer, seconds, log=None):
    """answers with constants: a part that jumps although the equation is regular gets a steady form when there is one; else the answer stays, for on each side
    of the jump it is right with its own constant"""
    out, until = [], time.time() + seconds
    if 'equation' not in problem or problem.get('functions'):
        return answer
    w = attempt(lambda: holds_when(problem), 1)
    for s in answer['solutions']:
        if w and 'valid_when' not in s:
            s = {**s, 'valid_when': w}
        out.append(s)
        t = s.get('y') or s.get('relation') or ''
        if time.time() > until - .5 or s.get('kind') not in ('explicit', 'implicit') or not re.search(r'\b(atan|acot|log|sign|abs|floor|asin|acos|piecewise)\(', t):
            continue
        r = follow.along(problem, s, min(2.5, until - time.time()), general=True, draws=3)
        if log is not None:
            log.append('along: %s' % r)
        if r.state != 'false' or r.kind not in ('value', 'undefined'):
            continue
        m = attempt(lambda: mend_general(problem, s, until, log), max(1.0, until - time.time() + 1))
        if m:
            out[-1] = {**s, **m}
        elif 'note' not in s and not s.get('valid_when'):
            out[-1] = {**s, 'note': another(problem, s, r)}
    return {**answer, 'solutions': out}


def another(problem, s, r):
    """a sentence for a general answer whose constant changes at a place where the solution goes on"""
    seen = []
    for d in (3, 5):                                    # the same place for different constants?
        q = follow.along(problem, s, 1.5, general=True, draws=d)
        if q.state == 'false' and q.at:
            seen.append(round(q.at[0], 4))
    x = problem['variable']
    if r.at and seen and all(abs(v - r.at[0]) < 1e-3 for v in seen) and abs(r.at[0] - round(r.at[0], 2)) < 1e-4:
        return 'The constant can have another value on the other side of %s = %g.' % (x, round(r.at[0], 2) + 0.0)
    return 'The constant can change along a solution, where a part of this answer jumps or has no value.'


def mend_general(problem, sol, until, log=None):
    x, fn, kind = sp.Symbol(problem['variable']), problem['function'], sol['kind']
    F, y, assume = sp.Function(fn)(x), sp.Dummy('y'), problem.get('assume')
    e = lang.parse(sol['y' if kind == 'explicit' else 'relation'], (fn,), heads='sympy').subs(F, y)

    def forms():
        if kind == 'explicit':
            L = Look([e], x, sp.S.One / 3, assume)
            b = attempt(lambda: steady.steady(e, x, None, assume), 5)
            if b is not None:
                yield b
            else:
                b = e
            if b.has(sp.log):
                q = attempt(lambda: join_logs(b, x, L), 4)
                if q is not None:
                    yield q
            for way in (root_floors, floors):
                q = attempt(lambda: way(b, x, sp.S.Zero, L), 4)
                if q is not None:
                    yield q
        else:
            m = {}
            for v, w in ((x, y), (y, x)):
                for a in e.atoms(sp.atan):
                    if a.has(v) and not a.has(w):
                        q = attempt(lambda: steady.steady(a, v, None, assume), 3)
                        if q is not None:
                            m[a] = q
            for a in e.atoms(sp.atan):
                if a.has(x) and a.has(y):
                    q = attempt(lambda: by_angle(a, x, y, assume), 3)
                    if q is not None:
                        m[a] = q
            r = e.xreplace(m) if m else e
            if m:
                yield r
            q = attempt(lambda: polar_logs(r, x, y), 2)
            if q is not None:
                yield q
                r = q
            for a in sorted([a for a in r.atoms(sp.atan) if a.has(y) and a.has(x)], key=sp.count_ops)[:2]:
                n, d = sp.fraction(sp.together(a.args[0]))
                for b in (-sp.atan(1 / a.args[0]), sp.atan2(n, d), sp.atan2(-d, n)):
                    yield r.xreplace({a: b})
    for c in forms():
        if time.time() > until:
            return None
        if c.has(sp.nan, sp.zoo, sp.oo, sp.Limit, sp.AccumBounds):
            continue
        s = {'kind': kind, 'y' if kind == 'explicit' else 'relation': lang.show(c.subs(y, F))}
        r = follow.along(problem, s, 2.5, general=True, draws=3)
        if log is not None:
            log.append('mend: %s %s' % (r, str(c)[:80]))
        if r.state == 'true':
            return s
    return None


def variants(c):
    """shorter first"""
    s = attempt(lambda: sp.simplify(c), 1.5) if sp.count_ops(c) < 90 and not c.has(sp.floor, sp.atan2) else None
    if s is not None and sp.count_ops(s) < sp.count_ops(c):
        yield s
    yield c


# ---------------------------------------------------------------- constants, and order two through two equations of order one
def constant(problem):
    """y = y0 when all given derivatives are zero and the equation holds for it exactly"""
    from .zero import exactly
    st = start_of(problem)
    if st is None or problem.get('functions'):
        return None
    x0, v = st
    n = int(problem.get('order') or 1)
    if set(v) != set(range(n)) or any(v[k] != 0 for k in range(1, n)):
        return None
    x, fn = sp.Symbol(problem['variable']), problem['function']
    if v[0].has(x):
        return None
    e = lang.parse(problem['equation'], (fn,), heads='sympy').replace(lambda t: isinstance(t, sp.Derivative), lambda t: sp.S.Zero).subs(sp.Function(fn)(x), v[0])
    if e.has(sp.nan, sp.zoo, sp.oo) or e.has(sp.core.function.AppliedUndef) or not exactly(e):
        return None
    return {'solutions': [{'kind': 'explicit', 'y': lang.show(v[0])}]}


def by_square(problem, ask, seconds, log=None):
    """y'^2 = a y^2 + b y + c: every solution that is no constant also solves y'' = a y + b/2, and the start gives y' = +-sqrt(..)"""
    st = start_of(problem)
    if st is None or problem.get('functions') or int(problem.get('order') or 1) != 1 or set(st[1]) != {0}:
        return None
    x0, y0 = st[0], st[1][0]
    fn, x = problem['function'], sp.Symbol(problem['variable'])
    F, y, p = sp.Function(fn)(x), sp.Dummy('y'), sp.Dummy('p')
    E = sp.expand(lang.parse(problem['equation'], (fn,), heads='sympy').subs(sp.Derivative(F, x), p).subs(F, y))
    if not E.is_polynomial(p, y) or E.has(x):
        return None
    q = sp.Poly(E, p)
    if q.degree() != 2 or q.coeff_monomial(p) != 0 or q.coeff_monomial(p ** 2).has(y):
        return None
    f = sp.expand(-q.coeff_monomial(1) / q.coeff_monomial(p ** 2))
    if sp.degree(f, y) > 2 or not f.has(y):
        return None
    r, out = sp.factor(f.subs(y, y0)), []
    if r == 0:
        return None
    for s in (1, -1):
        a = ask({**{k: v for k, v in problem.items() if k in ('function', 'variable', 'assume')}, 'type': 'ivp', 'order': 2, 'equation': 'diff(%s,%s,2) = %s' % (F, x, lang.show(sp.diff(f, y).subs(y, F) / 2)),
                 'conditions': ['%s(%s) = %s' % (fn, lang.show(x0), lang.show(y0)), 'D(%s)(%s) = %s' % (fn, lang.show(x0), lang.show(s * sp.sqrt(r)))]}, max(1.0, seconds / 2))
        if a and len(a['solutions']) == 1 and a['solutions'][0].get('kind') == 'explicit':
            out += a['solutions']
    return {'solutions': out} if out else None


def lower(problem, ask, seconds, log=None):
    """y'' = f(x, y') or y'' = f(y, y') with start values: p = y' as a function of x or of y first, then y (Ince, 2.6)"""
    st = start_of(problem)
    if st is None or problem.get('functions') or int(problem.get('order') or 1) != 2 or set(st[1]) != {0, 1}:
        return None
    x0, v = st
    x, fn = sp.Symbol(problem['variable']), problem['function']
    F = sp.Function(fn)(x)
    if any(t.has(x) or t.name in ('u_', 'p_') for q in (x0, *v.values()) for t in q.free_symbols):
        return None
    e = lang.parse(problem['equation'], (fn,), heads='sympy')
    a, b, c = sp.symbols('_a _b _c')
    e = e.subs(sp.Derivative(F, (x, 2)), c).subs(sp.Derivative(F, x), b).subs(F, a)
    k = sp.diff(e, c)
    if k == 0 or k.has(c) or e.has(sp.Derivative):
        return None
    f = sp.simplify(-e.subs(c, 0) / k)
    until = time.time() + seconds
    show = lang.show
    p1 = {q: w for q, w in problem.items() if q in ('assume',)}
    U = sp.Function('u_')
    t = sp.Symbol('p_')
    if not f.has(a):
        q = {**p1, 'type': 'ivp', 'order': 1, 'function': 'u_', 'variable': x.name, 'equation': 'diff(u_(%s),%s) = %s' % (x, x, show(f.subs(b, U(x)))), 'conditions': ['u_(%s) = %s' % (show(x0), show(v[1]))]}
    elif not f.has(x) and v[1] != 0:
        q = {**p1, 'type': 'ivp', 'order': 1, 'function': 'u_', 'variable': 'p_', 'equation': 'diff(u_(p_),p_) = %s' % show(sp.simplify(f / b).subs(b, U(t)).subs(a, t)), 'conditions': ['u_(%s) = %s' % (show(v[0]), show(v[1]))]}
    else:
        return None
    r = ask(q, max(1.0, seconds / 2))
    if not r or r['solutions'][0].get('kind') != 'explicit' or 'Integral' in r['solutions'][0]['y']:
        return None
    g = lang.parse(r['solutions'][0]['y'], (), heads='sympy')
    g = g if not f.has(a) else g.subs(t, F)
    q = {**p1, 'type': 'ivp', 'order': 1, 'function': fn, 'variable': x.name, 'equation': 'diff(%s,%s) = %s' % (F, x, show(g)), 'conditions': ['%s(%s) = %s' % (fn, show(x0), show(v[0]))]}
    r = ask(q, max(1.0, until - time.time()))
    if not r:
        return None
    w = follow.along(problem, r['solutions'][0], 8)
    if log is not None:
        log.append('lower: %s' % w)
    return r if w.state == 'true' else None


# ---------------------------------------------------------------- the gate
def unfold(problem, sol, res):
    """y'' = g(y) is symmetric about a turning point x_t: a relation that ends there goes on with x_t +- |x - x_t| in the place of x (Arnold, Mathematical Methods
    of Classical Mechanics, 2.11); x_t from the zero of the energy y'^2 = f(y)"""
    from .order2.orbit import energy
    if sol.get('kind') != 'implicit' or int(problem.get('order') or 1) != 2 or not res.at:
        return None
    st = start_of(problem)
    x, fn = sp.Symbol(problem['variable']), problem['function']
    F, y, t = sp.Function(fn)(x), sp.Dummy('y'), sp.Dummy('t')
    E = lang.parse(problem['equation'], (fn,), heads='sympy').subs(sp.Derivative(F, (x, 2)), t)
    k = sp.diff(E, t)
    if k == 0 or k.has(t):
        return None
    g = sp.simplify(-E.subs(t, 0) / k).subs(F, y)
    if g.has(x, t, sp.Derivative) or set(st[1]) != {0, 1}:
        return None
    x0, v = st
    f = energy(g, y, v[0], v[1])
    R = lang.parse(sol['relation'], (fn,), heads='sympy').subs(F, y)
    for r in sp.solve(f, y)[:6]:
        w = sp.limit(R, y, r) if R.subs(y, r).has(sp.nan, sp.zoo, sp.oo) else R.subs(y, r)
        a = sp.diff(R, x)
        if a.has(x, y) or a == 0:
            return None
        xt = x - w / a
        n = sp.N(xt.subs(x, 0) if xt.has(x) and sp.expand(xt).coeff(x, 1) == 0 else xt, 30)
        if abs(sp.im(n)) > 1e-12 or not n.is_number or abs(sp.re(n) - res.at[0]) > 1e-4 * (1 + abs(res.at[0])):
            continue
        xt = sp.simplify(xt)
        side = 1 if res.at[0] < float(sp.N(x0)) else -1
        return {**{q: s for q, s in sol.items() if q != 'valid_when'}, 'relation': lang.show(R.subs(x, xt + side * sp.Abs(x - xt)).subs(y, F))}
    return None


# ---------------------------------------------------------------- letters whose sign or size decides
def by_letters(problem, sol, seconds, log=None):
    """an answer that is true for some values of the letters: the same with the condition, a sign of a letter or of what stands under a root; or None"""
    until = time.time() + seconds
    fn, x = problem['function'], sp.Symbol(problem['variable'])
    E = lang.parse(problem['equation'], (fn,), heads='sympy')
    key = 'relation' if sol.get('kind') == 'implicit' else 'y'
    if sol.get('kind') not in ('explicit', 'implicit') or sol.get('valid_when') or problem.get('functions'):
        return None
    e, st = lang.parse(sol[key], (fn,), heads='sympy'), start_of(problem)
    if st is None:
        return None
    x0, v = st
    L = sorted((E.free_symbols | e.free_symbols | x0.free_symbols | set().union(*[t.free_symbols for t in v.values()])) - {x}, key=str)
    if not 0 < len(L) < 4 or any(not re.fullmatch(r'[A-Za-z]\w*', s.name) or s.name in (fn, problem['variable']) for s in L):
        return None
    Q = list(L)
    at = E.subs(sp.Function(fn)(x), v.get(0, sp.S.Zero)).subs(x, x0)
    for t in [*sp.preorder_traversal(E), *sp.preorder_traversal(e), *sp.preorder_traversal(at)]:
        q = t.base if t.is_Pow and not t.exp.is_Integer and not isinstance(t, sp.exp) else t.args[0] if isinstance(t, sp.log) else None
        if q is not None and q.free_symbols and q.free_symbols <= set(L):
            Q += [sp.factor(q)]
            Q += [sp.factor(f) for f in sp.Mul.make_args(sp.factor(q)) if f.is_Add]
    Q = list(dict.fromkeys(Q))[:12]
    rng, seen = __import__('random').Random(3), []
    from .signs import sign
    size = [sp.Rational(3, 7), sp.Rational(17, 8), sp.Rational(9, 10), sp.Rational(31, 9)]
    for i in range(12):
        if time.time() > until - 1:
            break
        m = {s: size[(i + 2 * j + rng.randrange(2)) % 4] * sign(i, j) for j, s in enumerate(L)}
        if any((problem.get('assume') or {}).get(s.name) in ('positive', 'nonnegative') and m[s] < 0 for s in L):
            continue

        def put(t):
            for s, w in m.items():
                t = re.sub(r'\b%s\b(?!\()' % re.escape(s.name), '(%s)' % w, t)
            return t
        p = {**{k: w for k, w in problem.items() if k != 'assume'}, 'equation': put(problem['equation']), 'conditions': [put(t) for t in problem['conditions']]}
        r = follow.along(p, {**sol, key: put(sol[key])}, min(3.0, until - time.time()))
        if r.state != 'open':
            seen.append((m, r.state == 'true'))
    good, bad = [m for m, ok in seen if ok], [m for m, ok in seen if not ok]
    if log is not None:
        log.append('letters: %d true, %d false' % (len(good), len(bad)))
    if len(good) < 2 or not bad:
        return None
    S = []
    for q in Q:
        for c in (1, -1):
            try:
                g = lambda m: sp.re(sp.N(q.subs(m))) * c > 0
                if all(g(m) for m in good):
                    S.append((q, c, [not g(m) for m in bad]))
            except (TypeError, ValueError):
                pass
    text = lambda *z: ' and '.join('%s %s 0' % (lang.show(q), '>' if c > 0 else '<') for q, c, _ in z)
    W = [text(a) for a in S if all(a[2])] + [text(a, b) for i, a in enumerate(S) for b in S[i + 1:] if not all(a[2]) and not all(b[2]) and all(p or q for p, q in zip(a[2], b[2]))]
    for w in sorted(W, key=len)[:3]:
        t = {**sol, 'valid_when': w}
        r = follow.along(problem, t, max(1.0, min(6.0, until - time.time())))
        if log is not None:
            log.append('if %s: %s' % (w, r))
        if r.state == 'true':
            return t
    return None


def stay(problem, sol, res, log=None):
    """y' = f(y) reaches a constant solution in finite time where f has a root like sqrt(q - y) there, and stays: the formula up to that place, the constant
    behind it (Ince, ch. 3, on solutions that are not unique backwards)"""
    if sol.get('kind') != 'explicit' or int(problem.get('order') or 1) != 1 or res.kind != 'beyond' or not res.at:
        return None
    fn, x = problem['function'], sp.Symbol(problem['variable'])
    F, y, p = sp.Function(fn)(x), sp.Dummy('y'), sp.Dummy('p')
    E = lang.parse(problem['equation'], (fn,), heads='sympy').subs(sp.Derivative(F, x), p).subs(F, y)
    k = sp.diff(E, p)
    if k == 0 or k.has(p):
        return None
    f = -E.subs(p, 0) / k
    e = lang.parse(sol['y'], (fn,), heads='sympy')
    x0 = start_of(problem)[0]
    ys = [t for t in sp.solve(sp.numer(sp.together(f)).replace(lambda t: t.is_Pow and t.exp == sp.S.Half, lambda t: t), y) if not t.has(x, y)][:3]
    m = {s: sp.Float(repr(float(res.pars.get(s.name, 1)))) for s in e.free_symbols | f.free_symbols if s not in (x, y)}
    num = lambda t: complex(sp.N(t.subs(m)))
    ends = {}
    for c in ys:
        xs = attempt(lambda: sp.solve(e - c, x), 3, [])
        for t in xs:
            if t.has(x):
                continue
            for q in [t] + ([t - 2 * sp.pi, t + 2 * sp.pi, t - sp.pi, t + sp.pi] if e.has(sp.sin, sp.cos) else []):
                v = num(q)
                if abs(v.imag) > 1e-9 or abs(num(e.subs(x, q) - c)) > 1e-7:
                    continue
                sg = 1 if v.real > num(x0).real else -1
                if sg not in ends or abs(v.real - num(x0).real) < abs(ends[sg][0] - num(x0).real):
                    ends[sg] = (v.real, sp.simplify(q), c)
    for use in ((1, -1), (1,), (-1,)):
        if any(s not in ends for s in use):
            continue
        t = lang.show(e)
        if len(use) == 2:
            t = 'piecewise(%s, %s < %s, %s, %s < %s, %s)' % (lang.show(ends[-1][2]), x, lang.show(ends[-1][1]), t, x, lang.show(ends[1][1]), lang.show(ends[1][2]))
        elif use[0] == 1:
            t = 'piecewise(%s, %s < %s, %s)' % (t, x, lang.show(ends[1][1]), lang.show(ends[1][2]))
        else:
            t = 'piecewise(%s, %s < %s, %s)' % (lang.show(ends[-1][2]), x, lang.show(ends[-1][1]), t)
        s = {'kind': 'explicit', 'y': t}
        r = follow.along(problem, s, 6)
        if log is not None:
            log.append('stay: %s' % r)
        if r.state == 'true':
            return s
        r = by_letters(problem, s, 10, log) if r.state == 'false' and m else None
        if r:
            return r
    return None


def bound(v, up):
    """a simple number just inside the place v"""
    for k in (1, 2, 3, 4):
        m = round(v * k / 3.141592653589793)
        if m and abs(m) < 60 and abs(v - m * 3.141592653589793 / k) < 2e-5:
            return sp.pi * m / k
    if abs(v - round(v)) < 5e-6 * (1 + abs(v)):
        return sp.Integer(round(v))
    q = sp.floor(sp.Float(v - 2e-5) * 1000) if up else sp.ceiling(sp.Float(v + 2e-5) * 1000)
    return sp.Rational(int(q), 1000)


def exact_place(problem, v):
    """the jump or corner of the equation at v, exact, or None"""
    from . import switch
    try:
        E = switch.normal(lang.parse(problem['equation'], (problem['function'],), heads='sympy'))
        if not switch.stepped(E):
            return None
        for q in switch.places(E, sp.Symbol(problem['variable']), {}, v - .2, v + .2):
            if abs(float(sp.N(q, 20)) - v) < 1e-5 * (1 + abs(v)):
                return q
    except (switch.Unclear, TypeError, ValueError):
        pass
    return None


def piece(problem, sol, seconds, log=None):
    """(length, solution with "valid_when"): the piece around the start on which an answer that leaves the solution later is true; None for letters, or when it
    is short"""
    if sol.get('valid_when'):
        return None
    st, cut = start_of(problem), {}
    if st is None:
        return None
    r = follow.along(problem, sol, seconds, cut=cut)
    if log is not None:
        log.append('piece: %s %s' % (r, cut))
    if r.state != 'true' or not cut:
        return None
    x0, v = float(sp.N(st[0], 20)), problem['variable']
    hi, lo = [(exact_place(problem, cut[s]) or bound(cut[s], s > 0)) if s in cut else None for s in (1, -1)]
    a, b = [x0 + s * follow.REACH if q is None else float(q) for q, s in ((lo, -1), (hi, 1))]
    if b - a < .3 or b <= x0 or a >= x0:
        return None
    t = ' and '.join(([] if lo is None else ['%s > %s' % (v, lang.show(lo))]) + ([] if hi is None else ['%s < %s' % (v, lang.show(hi))]))
    return b - a, {**sol, 'valid_when': t}


def system_gate(problem, answer, seconds, log=None):
    s, x = answer['solutions'][0], sp.Symbol(problem['variable'])
    r = follow.along_system(problem, s, min(12.0, max(2.0, seconds * .5)))
    if log is not None:
        log.append('along: %s' % r)
    if r.state != 'false':
        return answer
    m = re.match(r'[^()]*(?:\(\w+\))?\((.*)\)\s*=', problem['conditions'][0])
    x0, v = lang.parse(m.group(1), heads='sympy') if m else sp.S.Zero, {}
    for f, t in s['values'].items():
        e = lang.parse(t, heads='sympy')
        q = attempt(lambda: steady.steady(e, x, x0, problem.get('assume')), 6) if e.has(sp.atan) else None
        v[f] = lang.show(q if q is not None else e)
    t = {**s, 'values': v}
    r = follow.along_system(problem, t, 8)
    if log is not None:
        log.append('mend: %s' % r)
    return {**answer, 'solutions': [t]} if r.state == 'true' else None


def gate(problem, answer, seconds, log=None, partial=None):
    """the answer when it is true along the solution, a mended one, or None. Answers that cannot be tested pass as they are"""
    if problem.get('type') == 'system' and problem.get('conditions') and len(answer['solutions']) == 1:
        return system_gate(problem, answer, seconds, log)
    if not has_start(problem):
        return answer
    if len(answer['solutions']) != 1:                   # several slopes at the start: each by itself
        out = []
        for s in answer['solutions']:
            a = gate(problem, {'solutions': [s]}, max(2.0, seconds / len(answer['solutions'])), log)
            if a:
                out += a['solutions']
        if out and len(out) < len(answer['solutions']):
            out[0] = {**out[0], 'note': 'Another solution goes through the same point with another slope; it is not given here.'}
        return {**answer, 'solutions': out} if out else None
    s = answer['solutions'][0]
    if s.get('valid_when'):                             # true on a piece only: other ways first
        if partial is not None:
            partial.append((0.0, s))
        return None
    r = follow.along(problem, s, min(12.0, max(2.0, seconds * .5)))
    if log is not None:
        log.append('along: %s' % r)
    if r.state == 'open' and r.why == 'no time':
        return None                                     # it could be tested, but not far enough
    if r.state != 'false':
        t = attempt(lambda: realer(problem, s, r, log), 6) if r.state == 'true' and unreal(problem, s) else None
        return {**answer, 'solutions': [t]} if t else answer
    m = attempt(lambda: mend(problem, s, r, seconds, log), seconds + 2)
    if not m and r.kind != 'start':
        u = attempt(lambda: unfold(problem, s, r), 6)
        if u:
            q = follow.along(problem, u, 6)
            if log is not None:
                log.append('unfold: %s' % q)
            if q.state == 'true':
                m = u
            elif q.state == 'false' and partial is not None:
                q = attempt(lambda: piece(problem, u, 6, log), 8)
                if q:
                    partial.append(q)
    if not m and r.kind == 'beyond':
        m = attempt(lambda: stay(problem, s, r, log), 14)
    if not m and r.pars:
        m = attempt(lambda: by_letters(problem, s, 14, log), 16)
    if not m and partial is not None and r.kind != 'start':
        q = attempt(lambda: piece(problem, s, 6, log), 8)
        if q:
            partial.append(q)
    return {**answer, 'solutions': [m]} if m else None
