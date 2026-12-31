"""Equations whose right side or coefficients jump or have corners: solved between the places, joined there.

The solution and its derivatives below the order go through every place without a jump (Ince, ch. 3: one solution through each point on each side). So:
    a few places          from the start outward, piece by piece; without start values from the first place, with C1, C2, .. as the values there
    endless, periodic     constant coefficients: y = solution of a smooth equation + x^j Y_j(u), u = x - b - P floor((x - b)/P), Y_j the periodic
                          response, found on one period; harmonics in resonance are taken out before (Fourier coefficients; Coddington, Levinson,
                          Theory of Ordinary Differential Equations, ch. 3, 14)
    y' = s(x) h(y)        y' = h(y) in the time int s dx, whatever jumps s has
    else                  the pieces next to the start, with "valid_when" between two places, never over one that was not joined
    |y|, sign(y), ..      the sign at the start; the solution changes the piece where it meets the next place
switch.py finds the places from the expression. Every result is followed numerically before it is given (follow.py)."""
import re
import time

import mpmath as mp
import sympy as sp

from . import clock as ck
from . import follow, lang, switch
from .steady import attempt
from .switch import STEP, Unclear, cell, normal, places, stepped

NEAR = 3            # so many places to each side when there are endless ones


class NoSolution(Exception):
    pass


def quiet(f, *a):
    """None instead of a fault"""
    try:
        return f(*a)
    except ck.Timeout:
        raise
    except Exception:
        return None


class Step:
    def __init__(s, p, ask, seconds, log):
        s.p, s.ask, s.log, s.until = p, ask, log if log is not None else [], time.time() + seconds
        s.sys = 'equations' in p
        s.names = list(p['functions_wanted']) if s.sys else [p['function']]
        s.x = sp.Symbol(p['variable'])
        s.F = [sp.Function(f)(s.x) for f in s.names]
        s.E = [normal(lang.parse(t, s.names, heads='sympy')) for t in (p['equations'] if s.sys else [p['equation']])]
        s.n = {f: max([int(d.derivative_count) for e in s.E for d in e.atoms(sp.Derivative) if d.expr == F] or [0]) for f, F in zip(s.names, s.F)}
        s.slots = [(f, k) for f in s.names for k in range(s.n[f])]
        s.memo = {}
        s.when = []
        s.read_conditions()
        s.letters()

    def left(s):
        return s.until - time.time()

    # ------------------------------------------------------------ what is given
    def read_conditions(s):
        s.given = []
        for t in s.p.get('conditions') or []:
            m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t)
            if not m:
                raise Unclear('conditions')
            k, f = (int(m.group(1) or 1), m.group(2)) if m.group(2) else (0, m.group(3))
            s.given.append((f, k, lang.parse(m.group(4), heads='sympy'), lang.parse(m.group(5), heads='sympy')))
        s.start = None
        if s.given and {(f, k) for f, k, _, _ in s.given} == set(s.slots) and len(s.given) == len(s.slots) and all(sp.expand(a - s.given[0][2]) == 0 for _, _, a, _ in s.given):
            s.start = s.given[0][2], {(f, k): v for f, k, _, v in s.given}

    def letters(s):
        """numbers for the letters, so that places can be put in order; every order that depends on them becomes a condition"""
        free = set().union(*[e.free_symbols for e in s.E], *[a.free_symbols | v.free_symbols for _, _, a, v in s.given]) - {s.x}
        ass = s.p.get('assume') or {}
        s.at = {c: sp.Float(repr((1.37 + .83 * i) * (-1 if ass.get(str(c)) == 'negative' else 1)), 20) for i, c in enumerate(sorted(free, key=str))}

    def num(s, e):
        return float(switch.number(sp.sympify(e), s.at))

    def order(s, seq):
        """conditions for the order of exact places"""
        for a, b in zip(seq, seq[1:]):
            if (b - a).free_symbols:
                d = sp.simplify(b - a)
                c = d.as_coeff_Mul()
                t = '%s > 0' % lang.show(c[1] if c[0] > 0 else d)
                own = [q for q in d.free_symbols if (s.p.get('assume') or {}).get(str(q)) == 'positive']
                if not (d.is_Symbol and d in own) and t not in s.when:
                    s.when.append(t)

    # ------------------------------------------------------------ one smooth piece
    def text(s, E, at, vals):
        q = {k: v for k, v in s.p.items() if k not in ('equation', 'equations', 'conditions', 'type')}
        if s.sys:
            q.update(type='system', equations=[lang.show(e) + ' = 0' for e in E])
        else:
            q.update(type='ivp' if vals is not None else 'ode', equation=lang.show(E[0]) + ' = 0')
        if vals is not None:
            q['conditions'] = ['%s(%s) = %s' % (f if not k else 'D(%s)' % f if k == 1 else 'D%d(%s)' % (k, f), lang.show(at), lang.show(vals[f, k])) for f, k in s.slots]
        return q

    def parts(s, a):
        """the texts of an explicit answer as trees"""
        if not a or len(a['solutions']) != 1 or a['solutions'][0].get('kind') != 'explicit' or a['solutions'][0].get('valid_when'):
            return None
        r = a['solutions'][0]
        t = r['values'] if s.sys else {s.names[0]: r['y']}
        e = {f: lang.parse(t[f], heads='sympy') for f in s.names}
        return None if any(v.has(sp.Integral, sp.nan, sp.zoo, sp.oo) for v in e.values()) else e

    def linear(s, E):
        from .linear import solve as LS
        if s.sys:
            D = [sp.Dummy() for _ in range(9 * len(s.F))]
            m = {}
            for i, F in enumerate(s.F):
                m[F] = D[9 * i]
                for k in range(1, 9):
                    m[sp.Derivative(F, (s.x, k)) if k > 1 else sp.Derivative(F, s.x)] = D[9 * i + k]
            try:
                return all(sp.Poly(e.xreplace({k: v for k, v in m.items() if k != F0}), *[v for v in m.values()]).total_degree() <= 1 for e in E for F0 in [None])
            except sp.PolynomialError:
                return False
        return LS.get_linear(s.text(E, None, None)) is not None

    def smooth(s, E, at, vals):
        """the solution of the smooth equations E with these values at one point, a tree for each function"""
        key = (tuple(E), at)
        if key not in s.memo:
            s.memo[key] = None
            if s.linear(E):
                K = {c: sp.Symbol('K%d_' % i) for i, c in enumerate(s.slots)}
                r = attempt(lambda: s.at_once(E, at, [K[c] for c in s.slots]), 5)
                if r is None and not s.p.get('functions'):
                    from .linear import solve as LS
                    r = attempt(lambda: s.parts(quiet(LS.run, s.text(E, at, K), min(9.0, max(1.0, s.left() / 2)))), min(10.0, max(1.0, s.left())))
                    if r is None and not s.sys:
                        r = attempt(lambda: s.parts(s.ask(s.text(E, at, K), min(9.0, max(1.0, s.left() / 2)))), min(12.0, max(1.0, s.left())))
                s.memo[key] = (r, K) if r else None
        if s.memo[key]:
            r, K = s.memo[key]
            return {f: e.subs({K[c]: vals[c] for c in s.slots}, simultaneous=True) for f, e in r.items()}
        return s.parts(s.ask(s.text(E, at, vals), max(1.0, min(15.0, s.left() / 2))))

    def coefficients(s, E):
        """cs, f with sum cs[k] y^(k) = f, for one equation; None when it is not linear"""
        x, F, n = s.x, s.F[0], s.n[s.names[0]]
        D = [F] + [sp.Derivative(F, (x, k)) if k > 1 else sp.Derivative(F, x) for k in range(1, n + 1)]
        d = [sp.Dummy('d%d' % k) for k in range(n + 1)]
        q = sp.expand(E.xreplace(dict(zip(reversed(D), reversed(d)))))
        cs = [q.coeff(v, 1) for v in d]
        f = sp.expand(-(q - sum(c * v for c, v in zip(cs, d))))
        return None if cs[n] == 0 or f.has(*d) or f.has(F) or any(c.has(*d) or c.has(F) for c in cs) else (D, cs, f)

    def at_once(s, E, at, vals):
        """constant coefficients: the solution with these values, without the long way"""
        from .linear import constant, systems
        if s.sys:
            q = systems.read(s.text(E, None, None)) if not s.p.get('functions') else None
            if q is None or q[0] != [(f, k) for f, k in q[0] if k == 0] or q[1].has(s.x):
                return None
            z = constant.system_through(q[1], q[2], s.x, at, [vals[s.slots.index((str(f), k))] for f, k in q[0]])
            return z and {str(f): e for (f, _), e in zip(q[0], z)}
        q = s.coefficients(E[0])
        if q is None or any(c.has(s.x) for c in q[1]):
            return None
        y = constant.through(q[1], q[2], s.x, at, vals)
        return None if y is None else {s.names[0]: y}

    def values(s, Y, b):
        out = {}
        for f, k in s.slots:
            d = sp.diff(Y[f], s.x, k) if k else Y[f]
            v = d.subs(s.x, b)
            if v.has(sp.nan, sp.zoo, sp.oo):
                v = attempt(lambda: sp.limit(d, s.x, b), 2)
            v = v if v is None else brief(v)
            if v is None or v.has(sp.nan, sp.zoo, sp.oo, sp.AccumBounds, sp.Derivative, sp.Subs):
                raise Unclear('no value at a joint')
            out[f, k] = v
        return out

    # ------------------------------------------------------------ piece by piece
    def outward(s, E, P, at, vals):
        """P: places in order. {cell number: trees}, cell i lies before P[i]. s.ends: {side: place} where the solution, or what is known of it, ends"""
        s.ends = {}
        N = [s.num(p) for p in P]
        a = s.num(at)
        i0 = sum(v <= a + 1e-12 * (1 + abs(a)) for v in N)
        ends = [N[0] - 1] + N + [N[-1] + 1]
        Y = {}
        todo = [(i0, at, vals, 0)]
        if i0 and abs(N[i0 - 1] - a) <= 1e-12 * (1 + abs(a)):       # the start lies on a place
            todo = [(i0, at, vals, 1), (i0 - 1, at, vals, -1)]
        while todo:
            i, b, w, d = todo.pop(0)
            if s.left() < .5:
                raise Unclear('time')
            try:
                got = s.next(E, P, ends, i, b, w, i == i0)
            except Unclear as z:
                if i == i0 or not s.start:
                    raise
                s.ends[d] = b
                s.log.append('ends: %s' % z)
                continue
            Y[i] = got
            for q in ((1, -1) if d == 0 else (d,)):
                j = i + q
                if 0 <= j <= len(P):
                    p = P[i] if q > 0 else P[i - 1]
                    try:
                        if not s.survives(E, ends, i, b, w, p):
                            raise Unclear('the solution ends before')
                        todo.append((j, p, s.values(Y[i], p), q))
                    except Unclear as z:
                        if not s.start:
                            raise
                        s.ends[q] = p
                        s.log.append('ends: %s' % z)
        return Y

    def next(s, E, P, ends, i, b, w, first):
        mid = sp.Float(ends[i] + .4871 * (ends[i + 1] - ends[i]), 20)
        y = s.smooth([cell(e, {**s.at, s.x: mid}) for e in E], b, w)
        if y is None:
            z = Unclear('a piece has no answer')
            z.first = first
            raise z
        return y

    def survives(s, E, ends, i, b, w, p):
        """does the solution of a nonlinear equation get from b to the place p?"""
        from .nums import flam
        if s.sys or s.at or any(v.free_symbols for v in w.values()):
            return True
        x, F, n = s.x, s.F[0], s.n[s.names[0]]
        e = cell(E[0], {x: sp.Float(ends[i] + .4871 * (ends[i + 1] - ends[i]), 20)})
        ys = [sp.Dummy('y%d' % k) for k in range(n + 1)]
        for k in range(n, 0, -1):
            e = e.subs(sp.Derivative(F, (x, k)) if k > 1 else sp.Derivative(F, x), ys[k])
        e = e.subs(F, ys[0])
        k = sp.diff(e, ys[n])
        if k.has(ys[n]) or sp.Poly(e, *ys, extension=True).total_degree() < 2 if e.is_polynomial(*ys) else k.has(ys[n]):
            return True
        g = flam([x] + ys[:n], -e.subs(ys[n], 0) / k)

        def f(X, u):
            v = g(X, *u)
            if isinstance(v, complex):
                raise follow.Singular('complex')
            return [*u[1:], v]
        X, u, B = float(sp.N(b)), [float(sp.N(w[c])) for c in s.slots], float(sp.N(p))
        h, t = (B - X) / 12, time.time()
        while abs(B - X) > 1e-9 * (1 + abs(B)):
            if time.time() - t > 2:
                return True
            h = h if abs(h) < abs(B - X) else B - X
            try:
                u = follow.shoot(f, X, u, h)
            except (follow.Singular, ArithmeticError, ValueError, TypeError):
                h /= 3
                if abs(h) < 1e-7 * (1 + abs(X)):
                    return abs(B - X) < 1e-5 * (1 + abs(B))
                continue
            X += h
            h *= 1.6
            if max(abs(v) for v in u) > 1e9:
                return False
        return True

    def glue(s, Y, P, lo=None, hi=None):
        """texts of the whole; lo, hi: numbers of the first and last cell that count"""
        ids = sorted(i for i in Y if (lo is None or i >= lo) and (hi is None or i <= hi))
        out = {}
        for f in s.names:
            C = [(i, brief(Y[i][f])) for i in ids]
            m = []
            for i, e in C:                              # neighbours that are the same function
                if m and sp.expand(m[-1][1] - e) == 0:
                    m[-1] = (i, m[-1][1])
                else:
                    m.append((i, e))
            if len(m) == 1:
                out[f] = lang.show(m[0][1])
                continue
            t = 'piecewise(%s, %s)' % (', '.join('%s, %s < %s' % (lang.show(e), s.x.name, lang.show(P[i])) for i, e in m[:-1]), lang.show(m[-1][1]))
            if len(m) == 2:
                a, b = m[0][1], m[1][1]
                z = attempt(lambda: sp.simplify((a + b) / 2) + sp.factor(sp.simplify((b - a) / 2)) * sp.sign(s.x - P[m[0][0]]), 2)
                if z is not None and sp.count_ops(z) <= max(sp.count_ops(a), sp.count_ops(b)) + 2:      # else the halves cancel each other
                    t = lang.show(z)
            out[f] = t
        return out

    def answer(s, texts, when=()):
        r = {'kind': 'explicit', 'values': texts} if s.sys else {'kind': 'explicit', 'y': texts[s.names[0]]}
        w = [*s.when, *when]
        if w:
            r['valid_when'] = ' and '.join(dict.fromkeys(w))
        return r

    def constants(s):
        used = {c.name for e in s.E for c in e.free_symbols}
        C, i = [], 1
        while len(C) < len(s.slots):
            if 'C%d' % i in used:
                raise Unclear('names of constants')
            C.append(sp.Symbol('C%d' % i))
            i += 1
        return C

    def fit(s, Y, P, C):
        """constants from conditions at any points"""
        N = [s.num(p) for p in P]
        eqs = []
        for f, k, a, v in s.given:
            i = sum(t <= s.num(a) for t in N)
            if i not in Y:
                raise Unclear('a condition outside of the pieces')
            e = Y[i][f]
            eqs.append(brief((sp.diff(e, s.x, k) if k else e).subs(s.x, a)) - v)
        r = None
        A = sp.Matrix([[sp.expand(e).coeff(c, 1) for c in C] for e in eqs])
        if len(eqs) == len(C) and not A.has(*C):
            d = attempt(lambda: brief(A.det()), 3)
            if d is not None and not d.free_symbols and abs(sp.N(d, 30)) > 1e-12:           # Cramer
                b = sp.Matrix([-e.subs({c: 0 for c in C}) for e in eqs])
                r = [tuple(sum(p * q for p, q in zip(A.adjugate().row(i), b)) / d for i in range(len(C)))]
        r = r or attempt(lambda: quiet(sp.linsolve, eqs, *C), 6)
        if r is None:
            raise Unclear('constants')
        if not r:
            raise NoSolution
        r = list(r)[0]
        s.free = any(q.free_symbols & set(C) for q in r)
        m = {c: brief(q.subs({d: 0 for d in C})) for c, q in zip(C, r)}
        return {i: {f: e.subs(m) for f, e in y.items()} for i, y in Y.items()}

    def few(s, E, P, when=()):
        """answer for a finite list of places"""
        if not s.start and not s.given:
            try:
                return s.joined(E, P, when)
            except Unclear as z:
                s.log.append('apart: %s' % z)
                return s.apart(E, P, when)
        if s.start:
            s.order(sorted([*P, s.start[0]], key=s.num))
            Y = s.outward(E, P, *s.start)
            when = [*when, *['%s %s %s' % (s.x.name, '<' if q > 0 else '>', lang.show(p)) for q, p in sorted(s.ends.items())]]
            return s.answer(s.glue(Y, P), when)
        return s.joined(E, P, when)

    def apart(s, E, P, when=()):
        """a place where the equation has no value separates the solutions: every piece has its own constants"""
        s.order(P)
        N, Y, C = [s.num(p) for p in P], {}, s.constants()
        ends = [N[0] - 1] + N + [N[-1] + 1]
        for i in range(len(P) + 1):
            y = s.parts(s.ask(s.text([cell(e, {**s.at, s.x: sp.Float(ends[i] + .4871 * (ends[i + 1] - ends[i]), 20)}) for e in E], None, None), max(1.0, s.left() / 2)))
            if y is not None:
                y = {f: real_logs(e, s.x, ends[i], ends[i + 1]) if not s.at and e.has(sp.log) else e for f, e in y.items()}
            if y is None or None in y.values() or not {c.name for c in C} >= {c.name for e in y.values() for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)}:
                raise Unclear('a piece has no answer')
            Y[i] = y
        r = s.answer(s.glue(Y, P), when)
        r['note'] = 'The constant%s can have other values on the other side of %s.' % ('s' if len(C) > 1 else '', ', '.join('%s = %s' % (s.x.name, lang.show(p)) for p in P))
        return r

    def joined(s, E, P, when=()):
        s.order(P)
        C = s.constants()
        at = P[0] if not s.given or len(P) == 1 else min(P, key=lambda p: abs(s.num(p) - s.num(s.given[0][2])))
        Y = s.outward(E, P, at, dict(zip(s.slots, C)))
        if s.given:
            if not s.linear([cell(e, {**s.at, s.x: sp.Float(s.num(P[0]) - .5)}) for e in E]):
                raise Unclear('conditions of a nonlinear equation')
            Y = s.fit(Y, P, C)
        return s.answer(s.glue(Y, P), when)

    # ------------------------------------------------------------ endless places
    def window(s, E):
        """the pieces next to the start, joined, and only between places"""
        a = s.num(s.start[0]) if s.start else s.num(s.given[0][2]) if s.given else 0.0
        R = 3.0
        for _ in range(6):
            P = places(sp.Tuple(*E), s.x, s.at, a - R, a + R)
            N = [s.num(p) for p in P]
            if sum(v < a - 1e-9 for v in N) >= NEAR + 1 and sum(v > a + 1e-9 for v in N) >= NEAR + 1:
                break
            R *= 2.5
        i = sum(v <= a + 1e-12 * (1 + abs(a)) for v in N)
        l, h = max(0, i - NEAR - 1), min(len(P) - 1, i + NEAR)
        if h - l < 1:
            raise Unclear('places')
        inner = P[l + 1:h]
        r = None
        for k in range(NEAR):                           # fewer pieces when the far ones have no answer
            lo, hi, Q = P[l], P[h], inner
            try:
                w = ['%s > %s' % (s.x.name, lang.show(lo)), '%s < %s' % (s.x.name, lang.show(hi))]
                r = s.few(E, Q, w) if Q else None
                if not Q:
                    y = s.smooth([cell(e, {**s.at, s.x: sp.Float((s.num(lo) + s.num(hi)) / 2)}) for e in E], *s.start) if s.start else None
                    r = s.answer({f: lang.show(brief(e)) for f, e in y.items()}, w) if y else None
                if r:
                    return r
            except Unclear as z:
                s.log.append('window: %s' % z)
                if getattr(z, 'first', False):
                    break
            l, h = min(l + 1, i - 1), max(h - 1, i)
            inner = P[l + 1:h]
        return None

    def periodic(s, E):
        """constant coefficients and a right side sum x^j s_j(x), s_j periodic"""
        if s.sys:
            return None
        x, F, n = s.x, s.F[0], s.n[s.names[0]]
        q = s.coefficients(E[0])
        if q is None or any(c.has(x) or c.atoms(*STEP) for c in q[1]):
            return None
        D, cs, f = q
        cs, f = [c / cs[n] for c in cs], sp.expand(f / cs[n])
        # floor(v) = v - fraction; every step atom becomes a letter with a period
        whole, per = {}, []
        fl = {}
        for t in sorted(f.atoms(sp.floor, sp.ceiling), key=sp.count_ops):
            if t.has(x) and not t.args[0].atoms(*STEP):
                g = switch.linear(t.args[0], x)
                if g is None:
                    return None
                z = sp.Dummy('r')
                fl[z] = t.args[0] - t
                whole[t] = t.args[0] - z
                per.append(sp.Abs(1 / g[0]))
        f = sp.expand(f.xreplace(whole)) if not any(t.atoms(sp.floor) & set(whole) for t in f.atoms(*STEP) if t not in whole) else f
        inner = [t for t in f.atoms(*STEP) if t.has(x)]
        z0 = {}
        for t in sorted(inner, key=lambda t: -sp.count_ops(t)):
            if any(t in u.atoms(*STEP) and t != u for u in inner):
                continue
            z0[t] = sp.Dummy('s')
        f = sp.expand(f.xreplace(z0))
        mine = {v: k for k, v in z0.items()}
        for t in z0:
            u = [a.args[0] for a in t.atoms(*switch.TRIG) if a.has(x)]
            v = [a.args[0] for a in t.atoms(sp.floor, sp.ceiling) if a.has(x)]
            if not u and not v:
                return None
            for a in u:
                g = switch.linear(a, x)
                if g is None:
                    return None
                per.append(sp.Abs(2 * sp.pi / g[0]))
            for a in v:
                g = switch.linear(a, x)
                if g is None:
                    return None
                per.append(sp.Abs(1 / g[0]))
        moving = set(mine) | set(fl)
        rough = [t for t in sp.Add.make_args(f) if t.free_symbols & moving]
        plain = sp.Add(*[t for t in sp.Add.make_args(f) if not t.free_symbols & moving])
        if not rough:
            return None
        for t in rough:
            for a in t.atoms(*switch.TRIG):
                if a.has(x):
                    g = switch.linear(a.args[0], x)
                    if g is None:
                        return None
                    per.append(sp.Abs(2 * sp.pi / g[0]))
        P0 = per[0]
        R = [sp.simplify(q / P0) for q in per]
        if not all(r.is_Rational for r in R):
            return None
        P = P0 * sp.Rational(sp.ilcm(1, *[r.p for r in R]), sp.igcd(0, *[r.q for r in R]) if len(R) > 1 else R[0].q)
        back = {**mine, **fl}
        r = sp.Add(*rough)
        pol = sp.Dummy('X')                             # x outside of the periodic things
        hide = {a: sp.Dummy() for a in r.atoms(*switch.TRIG) if a.has(x)}
        r = sp.expand(r.xreplace(hide)).subs(x, pol)
        if r.has(sp.exp) and any(t.has(pol) for t in r.atoms(sp.exp)) or not r.is_polynomial(pol):
            return None
        pc = sp.Poly(r, pol)
        m = pc.degree()
        if m > 3:
            return None
        S = [pc.coeff_monomial(pol ** j).xreplace({v: k for k, v in hide.items()}).xreplace(back) for j in range(m + 1)]
        T = sp.Tuple(*S)
        pn = float(sp.N(P.subs(s.at)))
        B = places(T, x, s.at, -pn * 1.0001, pn * 2.0001)
        if not B:
            return None
        nb = [s.num(b) for b in B]
        half = P / 2                                    # a shorter period?
        if all(any(abs(v + pn / 2 - w) < 1e-9 for w in nb) for v in nb if v < pn):
            g = [sp.simplify(q.subs(x, x + half) - q) for q in S]
            ok = all(abs(complex(sp.N(q.subs(s.at).subs(x, t)))) < 1e-9 for q in g for t in (.1234, .9876, 1.777, 2.345, -.456))
            if ok:
                P, pn = half, pn / 2
        i = min(range(len(B)), key=lambda i: (abs(nb[i]) > 1e-12, nb[i] < 0, abs(nb[i])))
        b = B[i]
        cuts = [q for q, v in zip(B, nb) if s.num(b) - 1e-9 < v < s.num(b) + pn + 1e-9]
        if abs(s.num(cuts[-1]) - s.num(b) - pn) > 1e-7:
            cuts.append(b + P)
        u = sp.Dummy('u', real=True)
        cu = [sp.simplify(c - b) for c in cuts]
        g = [[] for _ in S]                             # S_j on every cell, as smooth functions of u
        for c, e in zip(cuts, cuts[1:]):
            mid = sp.Float((s.num(c) + s.num(e)) / 2, 20)
            for j, q in enumerate(S):
                g[j].append(sp.expand(cell(q, {**s.at, x: mid}).subs(x, b + u)))
        lam = sp.Dummy('l')
        pl = sp.Poly(sum(c * lam ** k for k, c in enumerate(cs)), lam)
        Y, more = {}, sp.S.Zero
        for j in range(m, -1, -1):
            h = list(g[j])
            for i_ in range(j + 1, m + 1):
                r_ = i_ - j
                dp = pl.as_expr()
                for _ in range(r_):
                    dp = sp.diff(dp, lam)
                dp = sp.Poly(dp, lam)
                for c in range(len(h)):
                    h[c] -= sp.binomial(i_, r_) * sum(dp.coeff_monomial(lam ** k) * sp.diff(Y[i_][c], u, k) for k in range(n))
            # harmonics that the equation itself has
            for w, mult in sp.roots(pl).items():
                c = sp.simplify(w * P / (2 * sp.pi * sp.I))
                if not (c.is_integer or c.is_number and abs(sp.N(c - sp.nsimplify(sp.re(sp.N(c, 15)), rational=True), 25)) < 1e-15 and sp.nsimplify(sp.re(sp.N(c, 15)), rational=True).is_integer):
                    continue
                if c == 0:
                    a = s.mean(h, cu, u, sp.S.One, P)
                    if a != 0:
                        h = [q - a for q in h]
                        more += x ** j * a
                elif sp.im(w) > 0:
                    om = sp.simplify(w / sp.I)
                    A, Bq = [brief(2 * s.mean(h, cu, u, t(om * u), P)) for t in (sp.cos, sp.sin)]
                    if (A, Bq) != (0, 0):
                        h = [q - A * sp.cos(om * u) - Bq * sp.sin(om * u) for q in h]
                        more += x ** j * (A * sp.cos(om * (x - b)) + Bq * sp.sin(om * (x - b)))
            Y[j] = s.response(cs, h, cu, u, n)
        # the smooth rest
        def rough_at(v):
            """u and the number of its cell at x = v (the cell to the right)"""
            k = sp.floor(sp.Float((s.num(v) - s.num(b)) / pn + 1e-13))
            t = v - b - P * int(k)
            c = max(i for i in range(len(cu) - 1) if s.num(cu[i]) <= s.num(t) + 1e-10)
            return t, c
        E1 = sum(c * v for c, v in zip(cs, D)) - plain - more
        U = x - b - P * sp.floor((x - b) / P)
        U = U if b != 0 else x - P * sp.floor(x / P)
        rest = {}
        for f_, k, a, v in s.given:
            t, c = rough_at(a)
            z = sum(sp.diff((b + u + q_) ** j * Y[j][c], u, k) for j in range(m + 1) for q_ in [a - b - t])
            rest[k, a] = brief(v - z.subs(u, t))
        q = s.text([E1], None, None)
        if s.given:
            q['type'] = 'ivp'
            q['conditions'] = ['%s(%s) = %s' % (s.names[0] if not k else 'D(%s)' % s.names[0] if k == 1 else 'D%d(%s)' % (k, s.names[0]), lang.show(a), lang.show(v)) for (k, a), v in rest.items()]
        y = attempt(lambda: s.at_once([E1], s.start[0], [rest[k, a] for f_, k, a, v in sorted(s.given, key=lambda t: t[1])]), 5) if s.start else None
        y = y or s.parts(s.ask(q, max(2.0, min(20.0, s.left() / 2))))
        if y is None:
            return None
        if all(len(Y[j]) == 1 for j in Y):
            return s.answer({s.names[0]: lang.show(brief(sum((x ** j * Y[j][0].subs(u, U) for j in Y), y[s.names[0]])))})
        t = lang.show(brief(y[s.names[0]]))
        for j in range(m + 1):
            z = [brief(q) for q in Y[j]]
            if all(q == 0 for q in z):
                continue
            if all(sp.expand(q - z[0]) == 0 for q in z):
                w = lang.show(z[0].subs(u, U))
            else:
                w = 'piecewise(%s, %s)' % (', '.join('%s, %s < %s' % (lang.show(e.subs(u, U)), lang.show(U), lang.show(c)) for e, c in zip(z[:-1], cu[1:])), lang.show(z[-1].subs(u, U)))
            t = ('' if t == '0' else t + ' + ') + ('%s*(%s)' % (lang.show(x ** j), w) if j else '(%s)' % w if w[0] == '-' else w)
        return s.answer({s.names[0]: t})

    def mean(s, h, cu, u, w, P):
        out = sp.S.Zero
        for q, a, c in zip(h, cu, cu[1:]):
            if q == 0:
                continue
            I = attempt(lambda: sp.integrate(sp.expand(q * w), (u, a, c)), 5)
            if I is None or I.has(sp.Integral):
                raise Unclear('mean')
            out += I
        return brief(out / P)

    def response(s, cs, h, cu, u, n):
        """the periodic solution of sum cs[k] Y^(k) = h on the cells cu"""
        from .linear import constant, solve as LS
        K = [sp.Symbol('K%d_' % i) for i in range(n)]
        vals, out = list(K), []
        z = sp.Function('z_')
        t = sp.Symbol('u_')
        for q, a, c in zip(h, cu, cu[1:]):
            y = attempt(lambda: constant.through(cs, sp.expand(q), u, a, vals), 4)
            if y is not None:
                out.append(y)
                vals = [sp.expand((sp.diff(y, u, k) if k else y).subs(u, c)) for k in range(n)]
                continue
            e = sum(c_ * (sp.Derivative(z(t), (t, k)) if k > 1 else sp.Derivative(z(t), t) if k else z(t)) for k, c_ in enumerate(cs)) - q.subs(u, t)
            M = [sp.Symbol('M%d_' % i) for i in range(n)]
            p = {'type': 'ivp', 'function': 'z_', 'variable': 'u_', 'order': n, 'equation': lang.show(e) + ' = 0',
                 'conditions': ['%s(%s) = M%d_' % ('z_' if not k else 'D(z_)' if k == 1 else 'D%d(z_)' % k, lang.show(a), k) for k in range(n)]}
            r = attempt(lambda: LS.run(p, min(8.0, max(1.0, s.left() / 2))), min(9.0, max(1.0, s.left())))
            if not r:
                raise Unclear('response')
            y = lang.parse(r['solutions'][0]['y'], heads='sympy').subs(dict(zip(M, vals)), simultaneous=True).subs(t, u)
            if y.has(sp.Integral):
                raise Unclear('response')
            out.append(y)
            vals = [sp.expand((sp.diff(y, u, k) if k else y).subs(u, c)) for k in range(n)]
        eqs = [sp.expand(v - k) for v, k in zip(vals, K)]
        A = sp.Matrix([[sp.simplify(e.coeff(k, 1)) for k in K] for e in eqs])
        b = sp.Matrix([brief(-e.subs({k: 0 for k in K})) for e in eqs])
        d = brief(A.det())
        if d == 0:                                      # the harmonics are out: any of them will do
            r = sp.linsolve((A, b), *K)
            if not r:
                raise Unclear('resonance')
            r = [q.subs({k: 0 for k in K}) for q in list(r)[0]]
        else:
            r = [brief(q) / d for q in A.adjugate() * b]
        return [y.subs(dict(zip(K, r)), simultaneous=True) for y in out]

    def in_time(s, E):
        """y' = s(x) h(y): the smooth equation y' = h(y) in the time int s"""
        if s.sys or s.n[s.names[0]] != 1 or s.given and not s.start:
            return None
        x, F, y, p = s.x, s.F[0], sp.Dummy('y'), sp.Dummy('p')
        e = E[0].subs(sp.Derivative(F, x), p).subs(F, y)
        k = sp.diff(e, p)
        if k == 0 or k.has(p):
            return None
        f = sp.factor(sp.together(-e.subs(p, 0) / k))
        a, h = f.as_independent(y, as_Add=False)
        if h.has(x) or not stepped(a) or h == 1 or stepped(h):
            return None
        n = s.names[0]
        q = {'type': 'ivp', 'function': 'S_', 'variable': x.name, 'order': 1, 'equation': 'diff(S_(%s),%s) = %s' % (x, x, lang.show(a)), 'assume': s.p.get('assume') or {}}
        if s.start:
            x0, v = s.start
        else:
            B = places(a, x, s.at, *((-20.0, 20.0) if switch.endless(a, x) else (None, None)))
            x0, v = min(B, key=lambda b: abs(s.num(b))), {(n, 0): s.constants()[0]}
        q['conditions'] = ['S_(%s) = 0' % lang.show(x0)]
        S = solve(q, s.ask, max(1.0, s.left() * .6), s.log)
        if not S or S['solutions'][0].get('valid_when'):
            return None
        S = lang.parse(S['solutions'][0]['y'], heads='sympy')
        t, Y = sp.Symbol('tau_'), sp.Function(n)
        r = s.ask({'type': 'ivp', 'function': n, 'variable': 'tau_', 'order': 1, 'equation': 'diff(%s(tau_),tau_) = %s' % (n, lang.show(h.subs(y, Y(t)))),
                   'conditions': ['%s(0) = %s' % (n, lang.show(v[n, 0]))], 'assume': s.p.get('assume') or {}}, max(1.0, s.left()))
        if not r or len(r['solutions']) != 1 or r['solutions'][0].get('valid_when'):
            return None
        r = r['solutions'][0]
        if r['kind'] == 'explicit':
            return s.answer({n: lang.show(brief(lang.parse(r['y'], heads='sympy')).subs(t, S))})
        if r['kind'] == 'implicit' and s.start:
            e = lang.parse(r['relation'], (n,), heads='sympy').subs(Y(t), y).subs(t, S).subs(y, F)
            return {'kind': 'implicit', 'relation': lang.show(e)}
        return None

    # ------------------------------------------------------------ |y|, sign(y), ..
    def by_value(s, E):
        """general answer of y' = f(x, y) whose pieces are chosen by y. y' = a(x) h(y): the integral of 1/h joined at the places; when the place itself is a
        constant solution nothing gets past it, and the start value C1 = y(0) says which piece counts. y' = f(a x + b y): u = a x + b y"""
        if s.sys or s.n[s.names[0]] != 1:
            return None
        x, F, y, p = s.x, s.F[0], sp.Dummy('y'), sp.Dummy('p')
        e = E[0].subs(sp.Derivative(F, x), p).subs(F, y)
        k = sp.diff(e, p)
        if k == 0 or k.has(p):
            return None
        f = sp.factor_terms(sp.together(-e.subs(p, 0) / k)) if not k.is_number else sp.expand(-e.subs(p, 0) / k)
        G = [g for _, g in switch.switches(f) if g.has(y)]
        C, X = s.constants()[0], sp.Symbol('u_')
        if f.has(x):
            L = switch.linear(G[0], x) if G else None
            a, h = f.as_independent(y, as_Add=False) if f.is_Mul else (sp.S.One, f)
            if h.has(x):                                # f(a x + b y)
                M = switch.linear(G[0], y)
                if L is None or M is None or L[0].has(y) or M[0].has(x) or L[0].free_symbols or M[0].free_symbols:
                    return None
                h = sp.simplify(f.subs(y, (X - L[0] * x) / M[0]))
                if h.has(x):
                    return None
                S = s.primitive(1 / (L[0] + M[0] * h), X)
                return S and {'kind': 'implicit', 'relation': lang.show(S.subs(X, L[0] * x + M[0] * F) - x - C)}
        else:
            a, h = sp.S.One, f
        A = attempt(lambda: sp.integrate(a, x), 4) if a.has(x) else a * x
        if A is None or A.has(sp.Integral) or stepped(a):
            return None
        c = sp.solve(G[0], y) if len(G) == 1 else []
        if len(c) == 1 and not c[0].free_symbols and a == 1:
            lim = [sp.simplify(cell(h, {**s.at, y: sp.N(c[0], 25) + t * sp.Float('1e-9')}).subs(y, c[0])) for t in (1, -1)]
            if lim == [0, 0]:
                Y = [s.smooth([(sp.Derivative(F, x) - cell(h, {**s.at, y: sp.N(c[0], 25) + t * sp.Float('1e-9')})).subs(y, F)], sp.S.Zero, {(s.names[0], 0): C}) for t in (1, -1)]
                if None not in Y:
                    t = [lang.show(brief(q[s.names[0]])) for q in Y]
                    r = s.answer({s.names[0]: 'piecewise(%s, C1 > %s, %s)' % (t[0], lang.show(c[0]), t[1]) if t[0] != t[1] else t[0]})
                    if follow.along(s.p, r, 4.0, general=True).state == 'true':
                        return r
        S = s.primitive(1 / h.subs(y, X), X)
        return S and {'kind': 'implicit', 'relation': lang.show(S.subs(X, F) - A - C)}

    def primitive(s, h, u):
        """a primitive that goes on through every place, or None"""
        r = solve({'type': 'ode', 'function': 'S_', 'variable': u.name, 'order': 1, 'equation': 'diff(S_(%s),%s) = %s' % (u, u, lang.show(h)), 'assume': s.p.get('assume') or {}}, s.ask, max(1.0, s.left() / 2), s.log)
        if not r or r['solutions'][0].get('valid_when') or r['solutions'][0].get('note') or r['solutions'][0]['kind'] != 'explicit':
            return None
        return real_logs(lang.parse(r['solutions'][0]['y'], heads='sympy').subs(sp.Symbol('C1'), 0), u)

    # ------------------------------------------------------------ along the solution
    def crossing(s, E):
        """the pieces are chosen by y: from the start along the solution, a new piece where the solution meets a place"""
        if s.sys or not s.start or s.at:
            return None
        x, F, n, f = s.x, s.F[0], s.n[s.names[0]], s.names[0]
        ys = [sp.Dummy('y%d' % k) for k in range(n + 1)]
        e = E[0]
        for k in range(n, 0, -1):
            e = e.subs(sp.Derivative(F, (x, k)) if k > 1 else sp.Derivative(F, x), ys[k])
        e = e.subs(F, ys[0])
        x0, v = s.start
        v = [v[f, k] for k in range(n)]
        G = [t for t in switch.switches(e) if t[1].free_symbols & set(ys)]
        if any(g.has(ys[n]) or g.atoms(*STEP) and k == 'int' for k, g in G):
            return None

        def walls(D, X):
            """functions of x that are zero at the next place, for the piece just begun"""
            out = []
            for k, g in G:
                h = g.subs(D)
                if k == 'zero':
                    out.append(h)
                else:                                   # between two whole numbers
                    m = sp.floor(sp.N(h.subs(x, sp.N(X, 25) + sg * sp.Float('1e-7')), 25))
                    out += [h - m, h - m - 1]
            return out
        first = [t for t in switch.switches(e) if not t[1].free_symbols & set(ys) and t[1].has(x)]

        def on(at):
            """is this point a place?"""
            for k, g in G + first:
                v = sp.N(g.subs(at), 25)
                if not v.is_number or not v.is_real or abs(v - (0 if k == 'zero' else sp.floor(v + sp.S.Half))) < 1e-6:
                    return True
            return False

        def mode(X, val, sg):
            """the smooth equation just beside X; twice, because the way itself may decide"""
            c, at = None, {x: X, **dict(zip(ys, val))}
            for d in (sp.Float('1e-9'), sp.Float('1e-7')):
                X1, seen = at[x] + sg * d, []
                try:
                    if not on(at):
                        return cell(e, {**at, x: X1})
                except Unclear:
                    pass
                for m, t in [(0, 0)] + [(m, t * a) for a in (sp.Float('1e-12'), 50 * d) for m in range(n) for t in (1, -1)]:
                    z = {**at, x: X1, ys[m]: at[ys[m]] + t}
                    try:                                # one step of the candidate must lead into its own piece
                        q = cell(e, z)
                        if q in seen:
                            continue
                        seen.append(q)
                        top = sp.solve(q, ys[n])[0].subs({**at, x: X1})
                        w = {**at, x: X1, ys[0]: at[ys[0]] + sg * d * (at[ys[1]] if n > 1 else top) + (sg * d) ** 2 / 2 * (top if n == 2 else 0)}
                        if n > 1:
                            w[ys[n - 1]] = at[ys[n - 1]] + sg * d * top
                        try:
                            if cell(e, w) == q:
                                break
                        except Unclear:                 # it stays on the place: right when the equation does not jump there
                            o = cell(e, {**z, ys[m]: at[ys[m]] - t})
                            if abs(sp.N((o - q).subs(ys[n], 0).subs({**z, ys[m]: at[ys[m]]}))) < 1e-9 * (1 + d):
                                break
                    except (Unclear, IndexError):
                        continue
                else:
                    raise Unclear('the solution ends on a place')
                if c is not None and q != c:
                    raise Unclear('several places at once')
                c = q
            return c
        way, ends = {1: [], -1: []}, {}                 # to each side [tree, the place where it ends]
        for sg in (1, -1):
            X, val, i = x0, list(v), 0
            while True:
                if s.left() < 1:
                    raise Unclear('time')
                q = mode(sp.N(X, 25), [sp.N(t, 25) for t in val], sg)
                z = q
                for k in range(n, 0, -1):
                    z = z.subs(ys[k], sp.Derivative(F, (x, k)) if k > 1 else sp.Derivative(F, x))
                r = s.smooth([z.subs(ys[0], F)], X, {(f, k): t for k, t in enumerate(val)})
                if r is None:
                    if i == 0:
                        return None
                    ends[sg] = X
                    break
                r = r[f]
                way[sg].append([r, None])
                D = {ys[k]: sp.diff(r, x, k) for k in range(n)}
                b = s.meet(walls(D, X) + [g for _, g in first], X, sg)
                if b is None:
                    break
                way[sg][-1][1] = b
                val = [brief(d.subs(x, b)) for d in D.values()]
                X, i = b, i + 1
                if i > 4 or any(t.has(sp.nan, sp.zoo, sp.oo) for t in val):
                    ends[sg] = b
                    break
                try:
                    mode(sp.N(X, 25), [sp.N(t, 25) for t in val], sg)
                except Unclear:
                    ends[sg] = b
                    break
        L, R = way[-1], way[1]
        if L and R and sp.expand(L[0][0] - R[0][0]) != 0:       # the start lies on a place
            L.insert(0, [None, x0])
        elif not L or not R:
            raise Unclear('one side of the start')
        L = [[q[0], p[1]] for p, q in zip(L, L[1:])][::-1]       # [tree, its right end]
        Y = [*L, *R]
        if Y[-1][1] is not None:                        # ended on a place: the last tree has no piece after it
            Y[-1][1] = None
        w = (['%s > %s' % (x.name, lang.show(ends[-1]))] if -1 in ends else []) + (['%s < %s' % (x.name, lang.show(ends[1]))] if 1 in ends else [])
        if len(Y) == 1:
            return s.answer({f: lang.show(brief(Y[0][0]))}, w)
        t = 'piecewise(%s, %s)' % (', '.join('%s, %s < %s' % (lang.show(brief(e)), x.name, lang.show(b)) for e, b in Y[:-1]), lang.show(brief(Y[-1][0])))
        return s.answer({f: t}, w)

    def meet(s, G, X, sg, far=follow.REACH):
        """the first place after X where one of the functions of x changes its sign, exact"""
        from .nums import ERR, flam
        x, a, best = s.x, float(sp.N(X)), None
        for g in G:
            h = flam([x], g)

            def val(t):
                try:
                    v = h(t)
                    v = v if not isinstance(v, complex) else v.real if abs(v.imag) < 1e-9 * (1 + abs(v)) else None
                    return None if v is None or v - v != 0 else float(v)
                except ERR:
                    return None
            last = None
            for i in range(1, 1401):
                t = a + sg * far * (i / 1400) ** 1.5 + sg * 1e-6
                if best and sg * (t - best[0]) > 0:
                    break
                v = val(t)
                if v is None:
                    break
                if last is not None and (v > 0) != (last[1] > 0):
                    l, r = last[0], t
                    for _ in range(60):
                        m = (l + r) / 2
                        q = val(m)
                        if q is None:
                            break
                        if (q > 0) == (last[1] > 0):
                            l = m
                        else:
                            r = m
                    best = ((l + r) / 2, g)
                    break
                last = (t, v)
        if best is None:
            return None
        z, g = best
        r = []
        try:
            r = switch.zeros(g, x, {}, z - .01, z + .01)
        except Unclear:
            pass
        r = r or attempt(lambda: sp.solve(g, x), 3, [])
        for q in r:
            c = sp.N(q, 25)
            if c.is_number and abs(complex(c) - z) < 1e-7 * (1 + abs(z)):
                return sp.simplify(q)
        raise Unclear('the place has no exact name')


def real_logs(S, u, a=-50, b=50):
    """a primitive with real logarithms: log(g) and log(-g) differ by a constant (DLMF 4.2)"""
    def one(e, lo, hi):
        if not e.has(sp.log, sp.I):
            return e
        T = [lo + (hi - lo) * t for t in (1e-6, 1e-4, .002, .013, .03, .08, .21, .37, .49, .63, .77, .92, .97, .987, .998, .9999, .999999)]

        def f(t):
            g = t.args[0]
            try:
                v = [complex(sp.N(g.subs({u: q, **{c: 1.37 for c in g.free_symbols - {u}}}))).real for q in T]
            except (TypeError, ValueError):
                return t
            return t if min(v) > 0 else sp.log(sp.expand(-g)) if max(v) < 0 else sp.log(sp.Abs(g))
        e = sp.expand(e.replace(lambda t: isinstance(t, sp.log) and t.has(u), f))
        return sp.Add(*[t for t in sp.Add.make_args(e) if not (t.has(sp.I) and not t.has(u))])

    def pw(t):
        out, lo = [], None
        P = [sp.N(c.rhs) if c != True else None for _, c in t.args]                                      # noqa: E712
        for i, (e, c) in enumerate(t.args):
            a = P[i - 1] if i else P[0] - 50
            out.append((one(e, a, P[i] if P[i] is not None else a + 50), c))
        return sp.Piecewise(*out)
    if any(not (isinstance(c, sp.StrictLessThan) and c.lhs == u and c.rhs.is_number or c == True) for t in S.atoms(sp.Piecewise) for _, c in t.args):         # noqa: E712
        return None
    S = S.replace(lambda t: isinstance(t, sp.Piecewise), pw) if S.has(sp.Piecewise) else one(S, a, b)
    return None if S.has(sp.I) else S


def region(s):
    """general answer when a floor of y (atan(tan(y)), ..) chooses the piece: the piece with floor 0, and where that is"""
    E, names = s.E[0], s.names
    I = [g for k, g in switch.switches(E) if k == 'int']
    if s.sys or s.given or not I or len(I) != len(switch.switches(E)) or any(g.has(sp.Derivative) for g in I):
        return None
    q = E.xreplace({t: sp.S.Zero for t in E.atoms(sp.floor)})
    if q.atoms(*STEP):
        return None
    a = s.ask(s.text([q], None, None), s.left())
    if not a:
        return None
    w = []
    for g in I:                                         # 0 < g < 1 as bounds for the part that moves
        g = sp.expand(g)
        c = sp.Add(*[t for t in sp.Add.make_args(g) if not t.has(s.x)])
        r = g - c
        k = r.as_ordered_terms()[0].as_independent(s.x, *s.F, as_Add=False)[0]
        if not k.is_number or k == 0:
            return None
        lo, hi = sorted((-c / k, (1 - c) / k), key=lambda t: sp.N(t))
        r = sp.simplify(r / k)
        w.append('abs(%s) < %s' % (lang.show(r), lang.show(hi)) if sp.simplify(lo + hi) == 0 else '%s > %s and %s < %s' % (lang.show(r), lang.show(lo), lang.show(r), lang.show(hi)))
    return {'solutions': [{**t, 'valid_when': ' and '.join(dict.fromkeys(w)), 'note': 'On the other branches of the inverse function the same formula holds with a shifted argument.'} for t in a['solutions'] if not t.get('valid_when')]}


def brief(e):
    """the shortest of a few forms"""
    e = sp.sympify(e)
    if not e.args or sp.count_ops(e) > 400:
        return e
    L = [e]
    for g, t in ((sp.simplify, 1.5), (sp.expand, .5), (sp.factor_terms, .5)):
        q = attempt(lambda: quiet(g, e), t)
        if q is not None and not q.has(sp.nan, sp.zoo, sp.oo):
            L.append(q)
    return min(L, key=lambda q: (q.has(sp.I), sp.count_ops(q)))


def words(p):
    return re.search(r'\b(piecewise|abs|sign|floor|ceiling|sqrt|max|Max|min|Min|heaviside|Heaviside|unitstep|UnitStep|atan|asin|acos)\(|\^\(', ' '.join(p.get('equations') or [p.get('equation', '')]))


def here(p):
    """has the problem jumps or corners at all? (cheap)"""
    if not words(p) or p.get('functions'):
        return False
    names = p.get('functions_wanted') or [p['function']]
    return any(stepped(normal(lang.parse(t, names, heads='sympy'))) for t in p.get('equations') or [p['equation']])


def plain(p):
    """the problem without step functions that do nothing (piecewise(2, t < 3, 2)), or the same problem"""
    t = p.get('equations') or [p.get('equation', '')]
    if p.get('functions') or not re.search(r'\b(piecewise|sign|floor|ceiling|max|Max|min|Min|heaviside|Heaviside|unitstep|UnitStep)\(', ' '.join(t)):
        return p
    E = [lang.parse(e, p.get('functions_wanted') or [p['function']], heads='sympy') for e in t]
    if any(stepped(e) for e in E):
        return p
    s = [lang.show(e) + ' = 0' for e in E]
    return {**p, 'equations': s} if p.get('equations') else {**p, 'equation': s[0]}


def good(p, r, seconds, log):
    if 'equations' in p:
        q = follow.along_system(p, r, seconds, general=not p.get('conditions'))
    else:
        q = follow.along(p, r, seconds, general=not p.get('conditions'))
    log.append('followed: %s' % q)
    return q


def solve(p, ask, seconds, log=None):
    """ask(problem, seconds) -> answer for problems without jumps. {"solutions": [..]} or None; NoSolution when the conditions contradict each other"""
    log = log if log is not None else []
    try:
        s = Step(p, ask, seconds, log)
    except (Unclear, lang.ParseError, KeyError):
        return None
    if not any(stepped(e) for e in s.E):
        return None
    own = any(g.has(*s.F) for e in s.E for _, g in switch.switches(e))
    ways = []
    T = sp.Tuple(*s.E)
    if own and not p.get('conditions'):
        r = attempt(lambda: region(s), max(1.0, s.left()))
        if r is None:
            t = attempt(lambda: s.by_value(s.E), max(1.0, s.left()))
            r = t and {'solutions': [t]}
        return r if r and r['solutions'] and good(p, r['solutions'][0], 5.0, log).state != 'false' else None
    if own:
        ways = [lambda: s.crossing(s.E)]
    elif any(g.has(sp.Derivative) for e in s.E for _, g in switch.switches(e)):
        return None
    elif switch.endless(T, s.x):
        ways = [lambda: s.periodic(s.E), lambda: s.in_time(s.E), lambda: s.window(s.E)]
    else:
        P = attempt(lambda: places(T, s.x, s.at), 6)
        if P is None:
            return None
        if not P:
            at = {**s.at, s.x: sp.Float('.7213')}
            q = s.text([cell(e, at) for e in s.E], None, None)
            if p.get('conditions'):
                q['conditions'], q['type'] = p['conditions'], p.get('type')
            return ask(q, s.left())
        ways = [lambda: s.few(s.E, P), lambda: s.in_time(s.E)]
    for w in ways:
        s.when = []
        try:
            r = w()
        except Unclear as z:
            log.append('unclear: %s' % z)
            continue
        except lang.Unprintable as z:
            log.append('no text: %s' % z)
            continue
        except (ck.Timeout, NoSolution):
            raise
        except Exception as z:                          # a fault of one way is no answer, not the end
            log.append('fault: %s %s' % (type(z).__name__, str(z)[:80]))
            continue
        if not r:
            continue
        q = good(p, r, min(10.0, max(2.0, s.left())), log)
        if q.state == 'false' and s.at:                 # true for positive letters?
            t = ' and '.join([*([r['valid_when']] if r.get('valid_when') else []), *['%s > 0' % c for c in s.at if '%s > 0' % c not in r.get('valid_when', '')]])
            r2 = {**r, 'valid_when': t}
            if good(p, r2, min(8.0, max(2.0, s.left())), log).state == 'true':
                r, q = r2, None
        if q is None or q.state != 'false':
            if getattr(s, 'free', False):
                r['note'] = 'The given values leave a constant free; this is one solution of many.'
            return {'solutions': [r]}
    return None
