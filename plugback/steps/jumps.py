"""Equations with a jump at a point of the variable (switched inputs, signs, floors, atan(tan x)): the solution goes on there, and an answer has to go on with it.

    places(e, x, a, b)      where a function of x alone jumps between a and b
    follow_all(problem, solution, clock) -> None (the equation has no such place in reach) or {"state", "lo", "hi", "at", "say"}
The equation is integrated from the start to the first jump, stopped there, and started again behind it with the state that the NUMERICAL solution has, not
with that of the answer; in between the answer's own state is taken after every step that agreed, so that errors do not pile up (multiple shooting: Stoer,
Bulirsch, Introduction to Numerical Analysis, 7.3.5; jumps as switching points: the same, 7.2.18). As far as this gets, so far the answer is called tested."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import clock as ck
from .. import follow
from .. import lang
from ..nums import ERR, lam

REACH, GRID = follow.REACH, 3000
BREAKS = (sp.sign, sp.Abs, sp.floor, sp.ceiling, sp.Piecewise, sp.Heaviside, sp.atan, sp.acot, sp.asec, sp.acsc, sp.tanh, sp.coth, sp.arg, sp.atan2, sp.exp, sp.frac, sp.Mod)


def odd(t):
    """can this function jump, where its argument passes a pole, a zero or a whole number?"""
    if isinstance(t, (sp.exp, sp.tanh, sp.atan)):
        a = t.args[0]
        return any(q.is_Pow and q.exp.is_negative or isinstance(q, (sp.tan, sp.cot, sp.sec, sp.csc, sp.log) + BREAKS[:6]) for q in sp.preorder_traversal(a))
    return isinstance(t, BREAKS) or t.is_Pow and t.exp.is_Rational and not t.exp.is_Integer and not isinstance(t, sp.exp)


def parts(E, x):
    """the largest parts of E that hold only x and could jump, and whether a function that can jump holds the unknown too"""
    o, mixed = [], False

    def go(e):
        nonlocal mixed
        s = e.free_symbols
        if x not in s and not s:
            return
        if s <= {x}:
            if any(odd(t) for t in sp.preorder_traversal(e)):
                o.append(e)
            return
        if isinstance(e, BREAKS[:7]) and s & set(e.args[0].free_symbols if e.args and not isinstance(e, sp.Piecewise) else s):
            mixed = True
        if e.is_Add or e.is_Mul:                                # the factors and terms without the unknown stay together
            alone = [a for a in e.args if a.free_symbols <= {x}]
            if alone:
                go(e.func(*alone))
            for a in e.args:
                if a not in alone:
                    go(a)
            return
        for a in e.args:
            if isinstance(a, sp.Basic):
                go(a)
    go(E)
    return o, mixed


def places(e, x, a, b):
    """sorted places in (a, b) where e jumps by a finite step: seen on a grid, then halved down to the last digits; zeros of linear arguments exactly"""
    f = lam([x], [e])

    def val(t):
        try:
            v = mp.mpmathify(f(mp.mpf(t))[0])
            return float(v.real) if mp.isfinite(v) and abs(mp.im(v)) < 1e-9 * (1 + abs(v)) else None
        except (*ERR, OverflowError):
            return None
    out = set()
    with mp.workdps(20):
        def look(l, r):
            """is there a jump between l and r that stays when the piece gets as short as numbers allow?"""
            p, q = val(l), val(r)
            for _ in range(60):
                if p is None or q is None or max(abs(p), abs(q)) > 1e60 or abs(p - q) < 1e-7 * (1 + abs(p) + abs(q)):
                    return
                if r - l < 4e-13 * (1 + abs(l)):
                    break
                m = (l + r) / 2
                w = val(m)
                if w is None:
                    m = l + (r - l) * mp.mpf('0.4871')
                    w = val(m)
                    if w is None:
                        return
                if abs(w - p) >= abs(q - w):
                    r, q = m, w
                else:
                    l, p = m, w
            for d in (1e-7, 1e-5):                                 # a pole or a steep place looks different from a little farther away
                u, v = val(l - d), val(r + d)
                if u is None or v is None or abs(u - p) > .2 * abs(p - q) or abs(v - q) > .2 * abs(p - q):
                    return
            out.add(float((l + r) / 2))
        for t in sp.preorder_traversal(e):
            for c in [t.args[0]] if isinstance(t, (sp.sign, sp.Heaviside, sp.Abs)) else [c.lhs - c.rhs for c in t.atoms(sp.core.relational.Relational)] if isinstance(t, sp.Piecewise) else []:
                try:
                    z = -c.subs(x, 0) / sp.diff(c, x)
                    if not sp.diff(c, x).has(x) and a < z < b:
                        look(mp.mpf(sp.N(z, 20)) - mp.mpf('3e-9'), mp.mpf(sp.N(z, 20)) + mp.mpf('2e-9'))
                except (*ERR, TypeError, AttributeError):
                    pass
        h = mp.mpf(b - a) / GRID
        P = [a + h * (i + mp.mpf('0.317')) for i in range(-1, GRID + 1)]
        V = [val(t) for t in P]
        for i in range(1, len(P) - 2):
            if i % 200 == 0:
                ck.check()
            p, q = V[i], V[i + 1]
            if p is None or q is None or p == q:
                continue
            n = [abs(V[j + 1] - V[j]) for j in (i - 1, i + 1) if V[j] is not None and V[j + 1] is not None]
            if not n or abs(q - p) > 2.5 * min(n) + 1e-9 * (1 + abs(p)):
                look(P[i], P[i + 1])
    o = []
    for t in sorted(out):
        if a < t < b and (not o or t - o[-1] > 1e-9 * (1 + abs(t))):
            o.append(t)
    return o


def short(v):
    return '%.4g' % v


def follow_all(p, s, clock, general=False, reach=REACH, lo=None, hi=None):
    """state: "true", "false" (at: the place), "open"; lo, hi: how far the test went"""
    from .. import check
    kind = s.get('kind')
    if kind not in ('explicit', 'implicit') or p.get('type') == 'system' or p.get('functions'):
        return None
    text = s.get('relation' if kind == 'implicit' else 'y')
    cs = [re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t) for t in p.get('conditions') or []]
    if not text or not all(cs):
        return None
    E, n, T, params, _ = check._equation(p, [text] + [m.group(i) for m in cs for i in (4, 5)])
    x, y, Y = check.x, check.y, check.Y
    e, at, val = T[0], T[1::2], T[2::2]
    letters = sorted(((set(params) | e.free_symbols | E.free_symbols).union(*[t.free_symbols for t in at + val])) - {x, y} - set(Y), key=str)
    if bool(cs) == general or not any(odd(t) for t in sp.preorder_traversal(E)):
        return None
    if e.has(sp.Integral, sp.Derivative, sp.Subs) or general and kind != 'explicit':
        return {'state': 'open', 'lo': None, 'hi': None, 'at': None}
    rng, ass, seen, low, high, all_, over = random.Random(5), p.get('assume') or {}, 0, [], [], [], []
    from .where import draws
    names = [str(q) for q in letters if not re.fullmatch(r'C\d+', str(q))]
    fit = draws(names, ass, s['valid_when'], 3) if names and s.get('valid_when') and lo is None and hi is None else None      # letters that fit the condition of the answer
    if fit == []:
        return {'state': 'open', 'lo': None, 'hi': None, 'at': None}
    for i in range(1 if not letters else len(fit) if fit else 3):
        env = {}
        for j, q in enumerate(letters):
            v = sp.Rational(rng.randint(40, 260), 97)
            if fit and str(q) in fit[i]:
                env[q] = sp.Rational(fit[i][str(q)].numerator, fit[i][str(q)].denominator)
                continue
            env[q] = v if ass.get(str(q)) in ('positive', 'nonnegative') or i == 0 else -v if ass.get(str(q)) == 'negative' or (i + j) % 2 else v
        E1, e1, at1, val1 = E.subs(env), e.subs(env), [t.subs(env) for t in at], [t.subs(env) for t in val]
        if general:
            x0 = sp.Rational(rng.randint(-200, 200), 101)
        else:
            x0 = at1[0]
        x0f = float(sp.N(x0))
        a, b = x0f - reach, x0f + reach
        if lo is not None:
            a = max(a, lo)
        if hi is not None:
            b = min(b, hi)
        ps, mixed = parts(E1, x)
        J = sorted({t for q in ps for t in places(q, x, a, b)})
        J = [t for k, t in enumerate(J) if not k or t - J[k - 1] > 1e-9 * (1 + abs(t))]
        if not J and not mixed:
            if not letters:
                return None
            continue
        all_ += J
        eq = follow.Equation(E1, n, x, Y, [])
        ans = follow.Explicit(e1, x, [], n) if kind == 'explicit' else follow.Implicit(e1, x, y, [], n)
        r = one(eq, ans, n, x0f, {int(m.group(1) or 1) if m.group(2) else 0: float(sp.N(v)) for m, t, v in zip(cs, at1, val1) if t == at1[0]}, J, a, b, clock)
        if r['state'] == 'false':
            return r
        if r['state'] == 'open':
            continue
        seen += 1
        over += r['crossed']
        low.append((r['lo'], a, r['why'][-1]))
        high.append((r['hi'], b, r['why'][1]))
    if not seen:
        return {'state': 'open', 'lo': None, 'hi': None, 'at': None} if all_ else None
    l, h = max(low), min(high)
    return {'state': 'true', 'lo': l[0], 'hi': h[0], 'whole': all(q[0] <= q[1] + 1e-6 for q in low) and all(q[0] >= q[1] - 1e-6 for q in high), 'why': {-1: l[2], 1: h[2]}, 'jumps': [t for k, t in enumerate(sorted(all_)) if not k or t - sorted(all_)[k - 1] > 1e-8 * (1 + abs(t))], 'letters': bool(letters), 'at': None, 'crossed': over if not letters else [], 'large': any(q[2] == 'large' for q in low + high)}


def one(eq, ans, n, x0, given, J, a, b, clock):
    f, m = eq.rhs([]), n - 1 if eq.lin else n
    beside = {1: 3e-10, 2: 5e-10, 3: 5e-7}.get(n, 5e-6)            # farther from the jump than the points from which follow.py takes derivatives
    eps = lambda t: beside * (1 + abs(t))
    near = [t for t in J if abs(t - x0) < 1e-8 * (1 + abs(x0))]
    J = [t for t in J if t not in near]
    out, why, crossed, most = {}, {}, [], 0.0
    for sg in (1, -1):
        X = x0 + sg * (eps(x0) if near else 1e-13)
        g = given.get(0)
        if g is None and ans.implicit:
            return {'state': 'open'}
        v = ans.state(X, [], n, g)
        if v is None:
            v = ans.state(x0 + sg * 1e-6, [], n, g)
            if v is None:
                return {'state': 'open'}
        if any(abs(float(v[k]) - q) > 1e-6 * (1 + abs(q)) + 4 * abs(X - x0) * (1 + abs(float(v[k + 1]))) for k, q in given.items() if k < n):
            return {'state': 'false', 'at': x0, 'side': sg, 'kind': 'start'}
        u = [float(q) for q in v[:n]]                          # the start is right: from here on its own state, a little beside the place itself
        eq.last = float(v[n])
        end = b if sg > 0 else a
        stops = [t for t in (J if sg > 0 else J[::-1]) if (t - x0) * sg > 0 and (end - t) * sg > 0] + [end]
        why[sg] = ''
        for k, t in enumerate(stops):
            last = k == len(stops) - 1
            goal, h = t if last else t - sg * eps(t), .2
            while (goal - X) * sg > 1e-15 * (1 + abs(X)):
                ck.check()
                if clock.left() < .3:
                    why[sg] = 'time'
                    break
                h = min(h, abs(goal - X))
                loose = 0
                most = max([most] + [abs(q) for q in u])
                try:
                    w, X1 = follow.shoot(f, X, u, sg * h), X + sg * h
                except (follow.Singular, ArithmeticError, ValueError):
                    if max(abs(q) for q in u) > 1e10:
                        X, why[sg] = end, 'large'              # grown beyond what doubles can follow
                        break
                    if h > 1e-4 * (1 + abs(X)):
                        h /= 3
                        continue
                    if max(abs(q) for q in u) < 1e-8 * most and any(u):         # died away: rounding is larger than the solution
                        X, why[sg] = end, 'large'
                        break
                    r = follow.hop(f, X, u, sg)
                    if r is None:                                  # does the answer rest or go on smoothly where the equation stops to fix the way?
                        z = X + sg * 2e-3 * (1 + abs(X))
                        v = ans.state(z, [], n, u[0]) if len(crossed) < 6 and (end - z) * sg > 0 and not any(abs(q - X) < 1e-2 for q in crossed) else None
                        if v is None or any(abs(float(p) - q) > 1e-2 * (1 + abs(q)) for p, q in zip(v[:n], u)):
                            why[sg] = 'end'
                            break
                        crossed.append(X)
                        X, u, eq.last = z, [float(q) for q in v[:n]], float(v[n])
                        continue
                    (X1, w), loose = r, 1e-5
                v = ans.state(X1, [], m, w[0]) or ans.state(X1 + sg * 1.7e-9, [], m, w[0])
                top = max([abs(q) for q in u + w] + [1e-3])
                if v is None or any(abs(float(p) - q) > (1e-6 + loose) * (abs(q) + 1e-2 * top) for p, q in zip(v, w)):
                    if h > 3e-3:                                   # to name the place well
                        h /= 3
                        continue
                    return {'state': 'false', 'at': next((q for q in J if abs(q - X) < 1e-2), X), 'side': sg, 'kind': 'value' if v else 'undefined', 'after': any(abs(q - X) < 1e-2 for q in J)}
                X, u = X1, [float(q) for q in v[:n]]
                if not eq.lin:
                    eq.last = float(v[n])
                h = min(h * 2, .25 if len(stops) < 60 else .5)
            if why[sg]:
                break
            if last:
                X = t
                break
            # the jump: the state goes on, the highest derivative does not
            try:
                fl = f(X, u)
            except (follow.Singular, ArithmeticError, ValueError):
                fl = None
            X1 = t + sg * eps(t)
            v = ans.state(X1, [], n, u[0])
            top = max([abs(q) for q in u] + [1e-3])
            if v is None or any(abs(float(p) - q) > 1e-6 * (abs(q) + top) + 4 * eps(t) * (1 + abs(float(r))) for p, q, r in zip(v[:n], u, v[1:])):
                return {'state': 'false', 'at': t, 'side': sg, 'kind': 'value' if v else 'undefined', 'after': True}
            X, eq.last = X1, float(v[n])                          # u stays the numerical state, moved over the small gap with the slopes of both sides
            try:
                u = [q + sg * eps(t) * (a + b) for q, a, b in zip(u, fl or f(X, u), f(X, u))]
            except (follow.Singular, ArithmeticError, ValueError):
                u = [float(q) for q in v[:n]]
        out[sg] = X
    return {'state': 'true', 'lo': out[-1], 'hi': out[1], 'why': why, 'crossed': crossed}
