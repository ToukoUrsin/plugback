"""The last look at an answer with start values, after it was found true.

finish(problem, answer, ask, seconds) -> the answer, where needed changed:
    real     no imaginary unit and no root of a negative number when the start values are real: b^q = (-b)^q exp(i pi q) and log b = log(-b) + i pi for b < 0
             (DLMF 4.2, principal values), exp(i a) by Euler's formula; what then stands with i must cancel, tested by numbers
    ends     a condition ("valid_when") never reaches behind a pole or another end of the solution. The end is found by following the equation alone (follow.last_place)
             and named exactly where the formula has a zero of a denominator, a logarithm or a root there; else rounded to the inside
    notes    does another solution leave this one? That is so where the difference u of two solutions has u' = g(u) with g like u^p, p < 1, away from 0
             (Osgood 1898; Ince, Ordinary Differential Equations, 3.2), or where the equation has no slope at the start
Every changed answer is followed again (follow.py) before it takes the place of the old one."""
import re
import time

import mpmath as mp
import sympy as sp

from . import clock as ck
from . import follow, lang, switch
from .nums import ERR, lam
from .repair import has_start, realer, start_of, stay, unreal
from .steady import attempt


def quiet(f, *a):
    try:
        return f(*a)
    except ck.Timeout:
        raise
    except Exception:
        return None


def finish(p, a, ask, seconds, log=None):
    log = log if log is not None else []
    if not p.get('conditions') or p.get('functions') or not a.get('solutions'):
        return a
    until, S = time.time() + seconds, list(a['solutions'])
    left = lambda: until - time.time()
    for i, s in enumerate(S):
        if 'values' in s and left() > 1:
            r = attempt(lambda: quiet(real_system, p, s, log), min(6.0, left()))
            S[i] = s = r or s
        elif has_start(p) and left() > 1 and quiet(unreal, p, s):
            r = attempt(lambda: quiet(real_one, p, s, log), min(4.0, left()))
            S[i] = s = r or s
        if has_start(p) and s['kind'] == 'explicit' and not s.get('valid_when') and re.search(r'\^\(|sqrt\(', p['equation']):
            r = attempt(lambda: quiet(at_rest, p, s, log), min(9.0, left())) if left() > 2 else None
            S[i] = s = r or s
        if s.get('valid_when') and left() > 1:
            r = attempt(lambda: quiet(ends, p, s, min(6.0, left()), log), min(12.0, left()))
            S[i] = s = r or s
    if len(S) == 1 and has_start(p) and left() > 1:
        r = attempt(lambda: quiet(notes, p, S[0], ask, log), min(9.0, left()))
        S = r or S
    return {**a, 'solutions': S}


def followed(p, s, seconds, ways=None):
    return (follow.along_system if 'values' in s else follow.along)(p, s, seconds, ways=ways)


# ---------------------------------------------------------------- real form
def real_one(p, s, log):
    r = follow.along(p, s, 2.5)
    return realer(p, s, r, log) if r.state == 'true' else None


def real_system(p, s, log):
    from .repair import by_real_functions
    from .stepwise import brief
    V = {f: lang.parse(t, heads='sympy') for f, t in s['values'].items()}
    if not any(e.has(sp.I) for e in V.values()) or re.search(r'\bI\b', str(p['equations']) + str(p['conditions'])) or any(e.has(sp.Integral) for e in V.values()):
        return None
    names = sorted(set().union(*[e.free_symbols for e in V.values()]), key=str)
    R = {c: sp.Symbol(c.name, real=True) for c in names}
    B = {b: c for c, b in R.items()}
    out = {}
    for f, e in V.items():
        if not e.has(sp.I):
            out[f] = s['values'][f]
            continue
        q = sp.expand(by_real_functions(sp.expand(e.xreplace(R))))
        q = sp.Add(*[t for t in sp.Add.make_args(q) if not t.has(sp.I)])
        if q.has(sp.re, sp.im, sp.arg) or not same(e, q.xreplace(B), names):
            q = sp.expand(e.xreplace(R), complex=True)
            q = sp.Add(*[t for t in sp.Add.make_args(q) if not t.has(sp.I)])
        q = q.xreplace(B)
        if q.has(sp.I, sp.re, sp.im, sp.arg, sp.nan, sp.zoo) or not same(e, q, names):
            return None
        q = brief(q)
        if q.has(sp.I):
            return None
        out[f] = lang.show(q)
    t = {**s, 'values': out}
    r = followed(p, t, 5)
    log.append('real: %s' % r)
    return t if r.state != 'false' else None


def same(a, b, names):
    """equal numbers at a few points, the letters real"""
    f, seen = lam(names, [a, b]), 0
    with mp.workdps(40):
        for k in range(8):
            z = [mp.mpf(((k + 1) * (3 * i + 7) * 37) % 101 + 13) / 41 * (-1 if (k >> (i % 3)) & 1 else 1) for i in range(len(names))]
            try:
                u, v = [mp.mpmathify(t) for t in f(*z)]
            except ERR:
                continue
            if not mp.isfinite(u) or not mp.isfinite(v):
                continue
            if abs(u - v) > mp.mpf(10) ** -18 * (1 + abs(u)):
                return False
            seen += 1
    return seen > 2


# ---------------------------------------------------------------- where the solution comes to rest
def at_rest(p, s, log):
    """the formula stops being real where the solution reaches a constant one (y' = 2 (1 + y)^(1/3) backwards at y = -1): the constant from there on"""
    if int(p.get('order') or 1) != 1:
        return None
    x, ys, L = branches(p)
    if len(L) != 1 or not any(t.is_Pow and not t.exp.is_Integer and t.base.has(ys[0]) for t in sp.preorder_traversal(L[0])):
        return None
    W = []
    r = followed(p, s, 3, W)
    if r.state != 'true' or not any(w.why == 'end' for w in W):
        return None
    r.at, r.kind = (0, 0), 'beyond'
    t = stay(p, s, r, log)
    return {**s, **t} if t else None


# ---------------------------------------------------------------- where the solution ends
def split(text, x):
    """({1: [upper bounds], -1: [lower bounds]}, other parts) of a condition; None when it is no plain 'and'"""
    if ' or ' in text:
        return None
    B, rest = {1: [], -1: []}, []
    for t in text.split(' and '):
        m = re.fullmatch(r'\s*%s\s*(<=?|>=?)\s*(.+)' % re.escape(x.name), t)
        c = lang.parse(m.group(2), heads='sympy') if m else None
        if c is None or c.has(x):
            rest.append(t)
        else:
            B[1 if m.group(1)[0] == '<' else -1].append((c, t))
    return B, rest


def ends(p, s, seconds, log):
    x = sp.Symbol(p['variable'])
    q = split(s['valid_when'], x)
    if q is None or s['kind'] == 'parametric':
        return None
    B, rest = q
    W = []
    r = followed(p, s, seconds, W)
    if r.state == 'false' or not W:
        return None
    new = {}
    for sg in (1, -1):
        mine = [w for w in W if w.sg == sg]
        at = [(w, follow.last_place(w) if w.why in ('end', 'large', 'edge') else None) for w in mine]
        at = [(w, None if z is None or goes_on(w, z) else z) for w, z in at]
        gone = [(w, z) for w, z in at if z is not None]
        if not gone:
            continue
        if any(not w.pars for w, _ in gone):            # no letters: a number
            w, z = gone[0]
            if any(sg * (float(sp.N(c, 20)) - z) <= 1e-9 * (1 + abs(z)) for c, _ in B[sg]):
                continue                                # the condition stops there already
            c = exact(p, s, x, w, z, {})
            new[sg] = c if c is not None else inside(z, w.x0, sg)
        else:
            w, z = gone[0]
            c = exact(p, s, x, w, z, {sp.Symbol(k): v for k, v in w.pars.items()})
            num = lambda w: float(sp.N(c.subs({sp.Symbol(k): sp.Float(str(v), 30) for k, v in w.pars.items()}), 20))
            old = lambda w: any(sg * (float(sp.N(b.subs({sp.Symbol(k): sp.Float(str(v), 30) for k, v in w.pars.items()}), 20)) - z_) <= 1e-9 * (1 + abs(z_)) for b, _ in B[sg] for z_ in [dict(gone)[w]])
            if all(old(w) for w, _ in gone):
                continue
            if c is None or any(abs(num(w) - z) > 1e-7 * (1 + abs(z)) for w, z in gone) or any(sg * (num(w) - w.x0) <= 0 for w in mine):
                new['note'] = 'For some values of the letters the solution ends earlier, where this formula has no finite value.'
                continue
            new[sg] = c
    if not new:
        return None
    parts = []
    for sg in (-1, 1):
        have = [t for _, t in B[sg]]
        if sg in new:
            have = [t for c, t in B[sg] if c.free_symbols] + ['%s %s %s' % (x, '<' if sg > 0 else '>', lang.show(new[sg]))]
        parts += have
    t = {**s, 'valid_when': ' and '.join(dict.fromkeys(rest + parts))}
    if 'note' in new:
        t['note'] = (s['note'] + ' ' if s.get('note') else '') + new['note']
    t = trimmed(t, x, {k: v for k, v in new.items() if k != 'note'})
    r = followed(p, t, seconds)
    log.append('ends: %s %s' % (t['valid_when'], r))
    return t if r.state == 'true' or r.state == 'open' and t.get('y') == s.get('y') and t.get('values') == s.get('values') else None


def goes_on(w, z):
    """is the answer smooth over the place z, and right behind it? Then the equation only has no value there"""
    n, sg = len(w.u), w.sg

    def at(X):
        v = w.ans.state(X, w.pv, n - 1 if not w.system else 0, w.u[0])
        return None if v is None else [float(t) for t in v[:n]]
    try:
        with mp.workdps(40):
            L = [at(z + sg * d) for d in (-1e-5, -1e-7, 1e-7, 1e-5)]
            if any(v is None for v in L) or max(abs(a - b) for u, v in zip(L, L[1:]) for a, b in zip(u, v)) > 1e-3 * (1 + max(abs(t) for t in L[0])):
                return False
            for d in (1e-3, 1e-2, .05, .2):
                X, h = z + sg * d, 1e-5
                u, a, b = at(X), at(X - h), at(X + h)
                if None in (u, a, b):
                    return False
                f = w.f(X, u)
                if any(abs((q - r) / (2 * h) - t) > 1e-4 * (1 + abs(t)) for q, r, t in zip(b, a, f)):
                    return False
        return True
    except (follow.Singular, *ERR):
        return False


def inside(z, x0, sg):
    k = 3
    while 10.0 ** -k > abs(z - x0) / 50 and k < 12:
        k += 1
    q = sp.Float(z, 25) * 10 ** k
    return sp.Rational(int(sp.floor(q - sp.Float('1e-3')) if sg > 0 else sp.ceiling(q + sp.Float('1e-3'))), 10 ** k)


def exact(p, s, x, w, z, at):
    """the place z as an exact number: a zero of a denominator, of a root, of a logarithm in the formula; None"""
    at = {k: sp.Float(str(v), 30) for k, v in at.items()}
    good = []

    def take(L):
        for r in L:
            v = sp.N(r.subs(at), 25)
            if not r.has(x) and v.is_number and abs(complex(v) - z) < 1e-8 * (1 + abs(z)):
                good.append(r)
    if s['kind'] == 'explicit':
        T = list(s['values'].values()) if 'values' in s else [s['y']]
        for t in T:
            e = switch.cell(lang.parse(t, heads='sympy'), {**at, x: sp.Float(z - w.sg * 1e-6 * (1 + abs(z)), 25)})
            G = []
            for q in sp.preorder_traversal(e):
                if q.is_Pow and not isinstance(q, sp.exp) and (q.exp.could_extract_minus_sign() or not q.exp.is_Integer):
                    G.append(q.base)
                elif isinstance(q, sp.log):
                    G.append(q.args[0])
                elif isinstance(q, (sp.tan, sp.sec)):
                    G.append(sp.cos(q.args[0]))
                elif isinstance(q, (sp.cot, sp.csc)):
                    G.append(sp.sin(q.args[0]))
                elif isinstance(q, (sp.coth, sp.csch)):
                    G.append(sp.sinh(q.args[0]))
            for g in sorted({g for g in G if g.has(x)}, key=sp.count_ops):
                take(attempt(lambda: quiet(switch.zeros, g, x, at, z - .2, z + .2), 1.5) or [])
                if not good:
                    take(attempt(lambda: quiet(sp.solve, g, x), 1.5) or [])
                if good:
                    break
            if good:
                break
    elif s['kind'] == 'implicit':
        y = sp.Dummy('y', real=True)
        R = lang.parse(s['relation'], (p['function'],), heads='sympy').subs(sp.Function(p['function'])(x), y)
        Y = [sp.oo if w.u[0] > 0 else -sp.oo] if abs(w.u[0]) > 1e3 else [c for c in (sp.nsimplify(round(w.u[0], 6), rational=True),) if c.q < 30]
        for c in Y:
            q = attempt(lambda: quiet(sp.limit, R, y, c), 2)
            if q is not None and q.is_finite is not False and not q.has(y, sp.oo, sp.zoo, sp.nan):
                take(attempt(lambda: quiet(sp.solve, q, x), 2) or [])
    if not good:
        return None
    from .stepwise import brief
    return brief(min(good, key=sp.count_ops))


def trimmed(s, x, new):
    """without the pieces that lie outside of the condition"""
    def cut(t):
        e = lang.parse(t, heads='sympy')
        if not isinstance(e, sp.Piecewise) or not all(c == True or isinstance(c, sp.StrictLessThan) and c.lhs == x and c.rhs.is_number for _, c in e.args) or any(v.free_symbols for v in new.values()):       # noqa: E712
            return t
        hi, lo = [float(sp.N(new[k], 20)) if k in new else k * float('inf') for k in (1, -1)]
        out, a = [], -float('inf')
        for v, c in e.args:
            b = float('inf') if c == True else float(sp.N(c.rhs, 20))                                   # noqa: E712
            if b > lo + 1e-12 * (1 + abs(b)) and a < hi - 1e-12 * (1 + abs(a)):
                out.append((v, c, b))
            a = b
        if len(out) == len(e.args) or not out:
            return t
        if len(out) == 1:
            return lang.show(out[0][0])
        return 'piecewise(%s, %s)' % (', '.join('%s, %s < %s' % (lang.show(v), x, lang.show(c.rhs)) for v, c, _ in out[:-1]), lang.show(out[-1][0]))
    if s['kind'] != 'explicit':
        return s
    if 'values' in s:
        return {**s, 'values': {f: cut(t) for f, t in s['values'].items()}}
    return {**s, 'y': cut(s['y'])}


# ---------------------------------------------------------------- other solutions through the same start
def branches(p):
    """y^(n) = f(x, y, ..), every solution for y^(n); the symbols"""
    x, fn, n = sp.Symbol(p['variable']), p['function'], int(p.get('order') or 1)
    F, ys = sp.Function(fn)(x), [sp.Dummy('y%d' % k) for k in range(n + 1)]
    E = lang.parse(p['equation'], (fn,), heads='sympy')
    for k in range(n, 0, -1):
        E = E.subs(sp.Derivative(F, (x, k)) if k > 1 else sp.Derivative(F, x), ys[k])
    E = E.subs(F, ys[0])
    k = sp.diff(E, ys[n])
    f = [-E.subs(ys[n], 0) / k] if k != 0 and not k.has(ys[n]) else (attempt(lambda: sp.solve(E, ys[n]), 2) or [])[:4]
    return x, ys, f


def notes(p, s, ask, log):
    n = int(p.get('order') or 1)
    if n > 2 or s['kind'] != 'explicit':
        return None
    st = start_of(p)
    if st is None or any(k not in st[1] for k in range(n)):
        return None
    x, ys, L = branches(p)
    kinds = (sp.Abs, sp.sign, sp.floor, sp.ceiling, sp.Piecewise)
    rough = lambda f: any(t.is_Pow and not t.exp.is_Integer and t.base.has(*ys[:n]) or isinstance(t, kinds) and t.has(*ys[:n]) for t in sp.preorder_traversal(f))
    x0, y0 = st[0], st[1][0]
    edge = lambda f: n == 1 and sp.denom(sp.together(f)).subs(x, x0) == 0 or f.has(sp.log) and f.subs(x, x0).has(sp.zoo, sp.nan, sp.oo)
    L = [f for f in L if rough(f) or edge(f)]
    if not L:
        return None
    e = lang.parse(s['y'], heads='sympy')
    free = sorted(set().union(e.free_symbols, x0.free_symbols, y0.free_symbols, *[f.free_symbols for f in L]) - {x, *ys}, key=str)
    ass = p.get('assume') or {}
    draws = [{c: sp.Rational(7, 5) * (-1 if ass.get(str(c)) == 'negative' or i and str(c) not in ass else 1) for c in free} for i in range(2 if any(str(c) not in ass for c in free) else 1)]
    R = [look(s, e, x, x0, ys, [f.subs(m) for f in L], m, n, edge) for m in draws]
    later, first, every, singular = R[0]
    if len(R) > 1 and R[1] != R[0]:
        if not any(r[1] for r in R):
            return None
        return [{**s, 'note': joined(s, 'For %s values of the letters there are more solutions through this point: others stay at the start value for a while and then leave it.' % ('most' if all(r[1] for r in R) else 'some'))}]
    if singular and not later:
        return [{**s, 'note': joined(s, 'There are infinitely many solutions through this point: the equation gives no slope there.')}]
    if not later:
        return resting(p, s, x, x0, y0, L, ys, log) if n == 1 and not free else None
    v = p['variable']
    if first:
        when = {(1,): 'later', (-1,): 'earlier', (-1, 1): 'earlier or later'}[first]
        text = 'There are infinitely many solutions through this point: others %s %s%s %s.' % ('stay at %s and leave it at' % lang.show(e) if not e.has(x) else 'leave this one at', 'any ' if every else 'some ', when, v)
    else:
        text = 'This is one of infinitely many solutions: %s, where it comes to rest, others leave it again.' % ('farther on' if 1 in later else 'farther back')
    other = another_one(p, s, ask, x, x0, y0, free, log) if first and n == 1 else None
    return [{**s, 'note': joined(s, text)}] + ([other] if other else [])


STEPS = [mp.mpf(t) for t in ('1e-3', '.021', '.17', '.53', '1.13', '2.31', '4.17')]


def look(s, e, x, x0, ys, L, m, n, edge):
    """(sides on which another solution can leave this one, those where it can right at the start, at every place looked at?, no slope at the start?)"""
    e = e.subs(m)
    S = lam([x], [e, sp.diff(follow.smooth(e), x)] if n > 1 else [e])
    side, singular = {}, False

    def real(v):
        v = mp.mpmathify(v)
        return v.real if mp.isfinite(v) and abs(v.imag) <= mp.mpf(10) ** -40 * (1 + abs(v)) else None

    def leaves(g, sg):
        """does u' = g(u) (u'' = g(u) for sg = 0) lead away from 0 in finite time?"""
        for a in (1, -1):
            v = [real(g(a * mp.mpf(10) ** -k)) for k in (10, 14, 18)]
            if None in v or 0 in v or len({t > 0 for t in v}) > 1:
                continue
            q = [mp.log(abs(b / c)) / mp.log(mp.mpf(10) ** 4) for b, c in zip(v, v[1:])]
            if abs(q[0] - q[1]) < .02 and -.01 < q[1] < .95 and a * v[0] * (sg or 1) > 0:
                return True
        return False
    with mp.workdps(70):
        X0 = mp.mpmathify(sp.N(x0.subs(m), 60)).real
        for f in L:
            G = lam([x] + ys[:n], [f])
            den = [t for t in sp.Mul.make_args(sp.factor(sp.denom(sp.together(f)))) if t.has(x) and not t.has(*ys)]
            D = lam([x], den) if den else None
            for sg in (1, -1):
                sign = None
                for i, d in enumerate(STEPS):
                    X = X0 + sg * d
                    try:
                        w = [real(t) for t in S(X)]
                        if None in w or real(G(X, *w)[0]) is None:
                            break
                        if D:                           # not over a place where the equation has no value
                            z = [real(t) for t in D(X)]
                            z = None if None in z else [t > 0 for t in z]
                            if z is None or sign not in (None, z):
                                break
                            sign = z
                        b = G(X, *w)[0]
                        r = leaves(lambda u: G(X, w[0] + u, *w[1:])[0] - b, sg if n == 1 else 0) or n > 1 and leaves(lambda u: G(X, w[0], w[1] + u)[0] - b, sg)
                    except ERR:
                        break
                    side.setdefault(sg, {})[i] = side.get(sg, {}).get(i, False) or bool(r)
            if n == 1 and edge(f):
                try:
                    k = []
                    for d in (mp.mpf('1e-4'), mp.mpf('1e-7')):
                        a, b = [G(X0 + d, S(X0 + d)[0] + t)[0] for t in (mp.mpf('1e-20'), 0)]
                        k.append(real(d * (a - b) * 10 ** 20))
                    singular = singular or None not in k and abs(k[0] - k[1]) < .01 * abs(k[1]) and k[1] > .01
                except ERR:
                    pass
    later = tuple(sorted(sg for sg, v in side.items() if any(v.values())))
    first = tuple(sg for sg in later if side[sg].get(0))
    return later, first, bool(first) and all(all(side[sg].values()) for sg in first), bool(singular)


def joined(s, text):
    return s['note'] + ' ' + text if s.get('note') else text


def resting(p, s, x, x0, y0, L, ys, log):
    """the constant y0 as a second solution beside one that moves away"""
    e = lang.parse(s['y'], heads='sympy')
    if not e.has(x) or not any(sp.simplify(f.subs(ys[0], y0)) == 0 for f in L):
        return None
    t = {'kind': 'explicit', 'y': lang.show(y0)}
    r = follow.along(p, t, 3)
    log.append('resting: %s' % r)
    if r.state != 'true':
        return None
    return [{**s, 'note': joined(s, 'There are infinitely many solutions through this point: others stay at %s for a while first.' % lang.show(y0))}, t]


def holds(p, t, x, x0, y0, free):
    """is t real, equal to y0 at x0 and a solution on both sides, wherever it is looked at? (by numbers: the equation alone cannot follow it out of its start)"""
    _, ys, _ = branches(p)
    fn = p['function']
    F = sp.Function(fn)(x)
    E = lang.parse(p['equation'], (fn,), heads='sympy').subs(sp.Derivative(F, x), ys[1]).subs(F, ys[0])
    r, g = lam([x, ys[0], ys[1]] + free, [E]), lam([x] + free, [t, x0, y0])
    with mp.workdps(50):
        for k in range(1 if not free else 4):
            z = [mp.mpf(11 + 5 * i) / 13 * (-1 if (k >> (i % 2)) & 1 and str(c) not in (p.get('assume') or {}) else 1) for i, c in enumerate(free)]
            try:
                X0, Y0 = [mp.mpmathify(q).real for q in g(0, *z)[1:]]
                for d in (0, .01, .1, .3, .7, 1.2, 2, 3, 4.5, 6):
                    for sg in (1, -1):
                        X, h = X0 + sg * mp.mpf(d), mp.mpf('1e-12')
                        v = [mp.mpmathify(g(X + q, *z)[0]) for q in (0, h, -h)]
                        if any(not mp.isfinite(q) or abs(q.imag) > mp.mpf('1e-30') * (1 + abs(q)) for q in v):
                            return False
                        if d == 0:
                            if max(abs(q - Y0) for q in v) > 1e-6:
                                return False
                        elif abs(r(X, v[0], (v[1] - v[2]) / (2 * h), *z)[0]) > 1e-8 * (1 + abs(v[0])):
                            return False
            except ERR:
                return False
    return True


def another_one(p, s, ask, x, x0, y0, free, log):
    """one solution that leaves at the start, from the general answer"""
    fn = p['function']
    F, y = sp.Function(fn)(x), sp.Dummy('y')
    q = {k: v for k, v in p.items() if k != 'conditions'}
    r = ask({**q, 'type': 'ode'}, 5)
    for t0 in (r or {}).get('solutions', []):
        if t0.get('kind') not in ('explicit', 'implicit') or t0.get('valid_when'):
            continue
        e = lang.parse(t0['y' if t0['kind'] == 'explicit' else 'relation'], (fn,), heads='sympy').subs(F, y)
        C = [c for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)]
        if len(C) != 1:
            continue
        L = [e] if t0['kind'] == 'explicit' else attempt(lambda: quiet(sp.solve, e, y), 3) or []
        for t in L:
            for w in attempt(lambda: quiet(sp.solve, t.subs(x, x0) - y0, C[0]), 3) or []:
                z = sp.simplify(t.subs(C[0], w))
                if z.has(y, sp.nan, sp.zoo, C[0]) or sp.simplify(z - y0) == 0:
                    continue
                for g in (lang.show(z), 'piecewise(%s, %s < %s, %s)' % (lang.show(y0), x, lang.show(x0), lang.show(z)), 'piecewise(%s, %s < %s, %s)' % (lang.show(z), x, lang.show(x0), lang.show(y0))):
                    if attempt(lambda: holds(p, lang.parse(g, heads='sympy'), x, x0, y0, free), 3):
                        log.append('another: ' + g)
                        return {'kind': 'explicit', 'y': g}
    return None
