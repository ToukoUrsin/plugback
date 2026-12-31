"""Is an answer true along the whole solution? along(problem, solution, seconds) walks from the start to both sides, as far as the solution goes.

One step: from the state (y, y', ..) that the ANSWER has at X the equation is integrated to X + h and must meet the answer again. So errors do not
pile up, unstable equations cost nothing, and a jump of the answer, a jump of its slope, a foreign branch or a missing real value shows in the step
where it happens (multiple shooting: Stoer, Bulirsch, Introduction to Numerical Analysis, 7.3.5; one step: extrapolated midpoint rule, 7.2.14).
Behind the end of a solution (a pole, a root that turns complex, a sliding slope) an explicit answer may only go on where it still follows the equation.
Parameters are drawn with every combination of signs (signs.py). The tests are numbers, not proofs."""
import random
import re
import time

import mpmath as mp
import sympy as sp

from . import clock as ck
from . import lang
from . import switch
from .nums import ERR, Bad, flam, lam
from .signs import sign

REACH = 14.0            # so far everything must be followed,
FAR = 110.0             # and to here with long steps, as far as a little time allows


class Singular(Exception):
    """the equation cannot be followed past here"""


class Stiff(Singular):
    """the equation changes so fast that doubles would need too many steps"""


class Result:
    """state: 'true', 'false' or 'open' (no verdict); kind of a false one: start, value, undefined, beyond; at: (x left of the place, right of it), pars: name -> number"""
    def __init__(s, state, kind='', at=None, pars=None, why='', reach=0.0, starts=0):
        s.state, s.kind, s.at, s.pars, s.why, s.reach, s.starts = state, kind, at, pars or {}, why, reach, starts
        s.want = None

    def __repr__(s):
        return '%s %s %s %s %s' % (s.state, s.kind, s.at and ['%.6g' % t for t in s.at], {k: '%.4g' % v for k, v in s.pars.items()}, s.why)


class Way:
    """one walk: values of the letters, the start, the side, the last place with the state there, the right side, why it ended"""
    def __init__(s, names, pv, x0, sg, here, why, ans, system=False):
        s.ans, s.pv, s.system = ans, pv, system
        s.pars, s.x0, s.sg, s.why = {str(n): v for n, v in zip(names, pv)}, x0, sg, why
        s.X, s.u, s.f = here


def last_place(way, far=1.0):
    """the end of the solution just behind the place where a walk stopped, by the equation alone; None when there is none within far"""
    f, X, u, h, X0 = way.f, way.X, list(way.u), 1e-3 * (1 + abs(way.X)), way.X
    try:
        for _ in range(4000):
            if abs(X - X0) > far:
                return None
            try:
                w = step(f, X, u, way.sg * h, 1e-10)
            except (Singular, ArithmeticError, ValueError):
                w = None
            if w is not None and any(t - t != 0 or abs(t) > 1e200 for t in w):
                w = None
            if w is None:
                h /= 2.5
                if h < 1e-14 * (1 + abs(X)) or X + way.sg * h == X:
                    return X
                continue
            X, u = X + way.sg * h, w
            h *= 1.7
            if max(abs(t) for t in u) > 1e60:
                return X if h < 1e-5 * (1 + abs(X)) else None
    except (Singular, ArithmeticError, ValueError):
        pass
    return None


# ---------------------------------------------------------------- one step of the equation, in doubles
SEQ = (2, 4, 6, 8, 10, 12, 14)


def _real(v):
    if isinstance(v, complex):
        if abs(v.imag) > 1e-12 * (abs(v) + 1e-300):
            raise Singular('complex')
        v = v.real
    v = float(v)
    if v - v != 0:
        raise Singular('no number')
    return v


def step(f, X, u, H, tol):
    """state at X + H or None when H is too long"""
    n, T, f0 = len(u), [], f(X, u)
    size = [abs(a) + abs(H * b) + 1e-280 for a, b in zip(u, f0)]
    top = max(size)
    size = [s + 1e-6 * top for s in size]
    for j, m in enumerate(SEQ):
        h = H / m
        a, b = u, [p + h * q for p, q in zip(u, f0)]
        for i in range(1, m):
            g = f(X + i * h, b)
            a, b = b, [p + 2 * h * q for p, q in zip(a, g)]
        g = f(X + H, b)
        row = [[(p + q + h * r) / 2 for p, q, r in zip(a, b, g)]]
        for k in range(1, j + 1):
            c = (m / SEQ[j - k]) ** 2 - 1
            row.append([p + (p - q) / c for p, q in zip(row[-1], T[-1][k - 1])])
        if j >= 2:
            noise = [9e-16 * (1 + abs(X)) * abs(p - q) for p, q in zip(g, f0)]     # x itself is rounded
            most = abs(H) * max(noise)
            e = max(max(0.0, abs(p - q) - z - most) / s for p, q, s, z in zip(row[-1], T[-1][-1], size, noise))
            if e < tol:
                return row[-1]
            if j >= 4 and e > 1e-3:
                return None
        T.append(row)
    return None


def shoot(f, X, u, H, tol=2e-12, least=1e-8):
    """(state at X + H); Singular when the steps get too small"""
    left, h, tries = H, H, 0
    while True:
        tries += 1
        if tries > (500 if abs(H) > .05 else 150) and abs(left) > .1 * abs(H) or tries > 900:
            e = (Stiff if abs(h) > 1e-6 * (1 + abs(X)) else Singular)('at %.6g' % X)
            e.at = X
            raise e
        if abs(h) >= abs(left) * (1 - 1e-9):
            h = left
        try:
            w = step(f, X, u, h, tol)
        except (Singular, ArithmeticError, ValueError):
            w = None
        if w is None:
            h /= 2.7
            if abs(h) < least * (1 + abs(X)) * .1:
                e = Singular('at %.6g' % X)
                e.at = X
                raise e
            continue
        if max(abs(t) for t in w) > 1e13:
            raise Singular('large')
        X, u, left = X + h, w, left - h
        if left == 0 or abs(left) < 1e-15 * (1 + abs(X)):
            return u
        h *= 2


# ---------------------------------------------------------------- the equation
class Equation:
    """E(x, y, y_1 .. y_n) = 0, solved for y_n by division or by Newton's method from the last slope"""
    def __init__(s, E, n, x, Y, params):
        s.n, s.last = n, None
        num, lin = sp.expand(E), None
        c1 = sp.diff(E, Y[n])
        if not c1.has(Y[n]):
            lin = (E.subs(Y[n], 0), c1)
        else:
            try:
                q = sp.numer(sp.together(num))
                d = sp.diff(q, Y[n])
                if not sp.expand(d).has(Y[n]) and q.is_polynomial(Y[n]):
                    lin = (sp.expand(q).subs(Y[n], 0), sp.expand(d))
            except (sp.PolynomialError, TypeError, AttributeError):
                pass
        a = [x] + Y[:n]
        s.lin = flam(a + params, list(lin)) if lin else None
        s.full = lam(a + [Y[n]] + params, [E] + [t for t in sp.Add.make_args(E)])
        s.quad, s.seen, s.side = None, None, 0
        if not lin:
            s.newt = flam(a + [Y[n]] + params, [E, c1])
            try:
                q = sp.Poly(sp.expand(sp.numer(sp.together(E))), Y[n])
                if q.degree() == 2 and not any(c.has(Y[n]) for c in q.all_coeffs()):
                    s.quad = flam(a + params, q.all_coeffs())
            except (sp.PolynomialError, TypeError, AttributeError):
                pass

    def rhs(s, pv):
        """f(X, u) -> derivatives of the state"""
        fp = [float(v) for v in pv]
        if s.lin:
            def f(X, u):
                a, b = s.lin(X, *u, *fp)
                a, b = _real(a), _real(b)
                if b == 0:
                    raise Singular('division')
                return [*u[1:], -a / b]
            return f

        def f(X, u):
            p = s.last
            if s.quad:                                  # two slopes: the one next to the last
                a, b, c = [_real(t) for t in s.quad(X, *u, *fp)]
                d = b * b - 4 * a * c
                if a == 0 or d < 0:
                    raise Singular('fold')
                r = (-b - d ** .5) / (2 * a), (-b + d ** .5) / (2 * a)
                if s.seen != s.last:                    # the first call of a step, at its start: which of the two?
                    s.seen, s.side = s.last, int(abs(r[1] - p) < abs(r[0] - p))
                return [*u[1:], r[s.side]]
            for _ in range(16):
                a, b = s.newt(X, *u, p, *fp)
                a, b = _real(a), _real(b)
                if b == 0:
                    raise Singular('fold')
                d = a / b
                p -= d
                if abs(d) < 1e-13 * (1 + abs(p)):
                    if abs(p - s.last) > .5 * (1 + abs(s.last)):
                        raise Singular('other slope')
                    return [*u[1:], p]
            raise Singular('no slope')
        return f

    def rest(s, X, u, p, pv):
        """does the state follow the equation? None: the equation has no real value there"""
        try:
            v = [mp.mpmathify(t) for t in s.full(X, *u, p, *pv)]
        except ERR:
            return None
        if any(not mp.isfinite(t) or abs(mp.im(t)) > mp.mpf(10) ** -12 * (1 + abs(t)) for t in v[:1]):
            return False if all(mp.isfinite(t) for t in v) else None
        return abs(v[0]) < mp.mpf(10) ** -7 * sum(abs(t) for t in v[1:]) + mp.mpf(10) ** -12 * (1 + max(abs(t) for t in u))


# ---------------------------------------------------------------- the answer
def real(v, eps=mp.mpf(10) ** -11):
    v = mp.mpmathify(v)
    if not mp.isfinite(v) or abs(mp.im(v)) > eps * abs(v) + mp.mpf(10) ** -25:
        return None
    return mp.re(v)


class Explicit:
    implicit = False
    d = 40                                              # digits; more when large terms cancel

    def shaky(s, X, pv, guess):
        """does the value change when it is computed with many more digits?"""
        with mp.workdps(s.d):
            a = s.one(mp.mpf(X), pv, guess)
            s.d, keep = 4 * s.d, s.d
        try:
            with mp.workdps(s.d):
                b = s.one(mp.mpf(X), pv, guess)
        finally:
            s.d = keep
        return b is not None and (a is None or abs(a - b) > mp.mpf(10) ** -13 * (abs(a) + abs(b)))

    def __init__(s, e, x, args, n):
        s.f, s.n, s.heavy = lam([x] + args, [e]), n, heavy(e)

    def one(s, X, pv, guess=None):
        for d in (s.d, s.d * 5 // 2):
            with mp.workdps(d):
                try:
                    v = real(s.f(X, *pv)[0])
                    if v is not None:
                        return v
                except Bad:
                    pass
                except ERR:
                    pass
            if s.heavy:
                break
        return None

    def state(s, X, pv, n, guess=None):
        """[y, y', .., y^(n)] as mp numbers by central differences in 40 digits, or None"""
        with mp.workdps(s.d):
            X = mp.mpf(X)
            if n == 0:
                v = s.one(X, pv, guess)
                return None if v is None else [v]
            h = mp.mpf(10) ** {1: -14, 2: -10, 3: -7, 4: -6}[n]
            m = (n + 1) // 2
            v = [s.one(X + j * h, pv, guess) for j in range(-m, m + 1)]
            if any(t is None for t in v):
                return None
            o = [v[m], (v[m + 1] - v[m - 1]) / (2 * h)]
            if n > 1:
                o.append((v[m + 1] - 2 * v[m] + v[m - 1]) / h ** 2)
            if n > 2:
                o.append((v[m + 2] - 2 * v[m + 1] + 2 * v[m - 1] - v[m - 2]) / (2 * h ** 3))
            if n > 3:
                o.append((v[m + 2] - 4 * v[m + 1] + 6 * v[m] - 4 * v[m - 1] + v[m - 2]) / h ** 4)
            return o


class Implicit(Explicit):
    """R(x, y) = 0: the root next to the expected value"""
    implicit = True

    def one(s, X, pv, guess=None):
        v = s.newton(X, pv, guess)
        return v if v is not None else s.beside(X, pv, mp.mpf(guess))

    def beside(s, X, pv, y):
        """a root much closer to a zero of a logarithm than doubles can say (the solution runs into a constant one): the zero is found as the zero of 1/R_y,
        then a change of sign of R next to it"""
        top = 1 + abs(y)

        def val(z):
            try:
                a, b = [mp.mpmathify(t) for t in s.f(X, z, *pv)]
            except ERR:
                return None
            return None if not mp.isfinite(a) or not mp.isfinite(b) or b == 0 else (a, b)
        with mp.extraprec(200):
            z, e = y, top * mp.mpf(10) ** -13
            for _ in range(12):
                p, q = val(z), val(z + e)
                if p is None or q is None or 1 / q[1] == 1 / p[1]:
                    break
                d = (1 / p[1]) * e / (1 / q[1] - 1 / p[1])
                z -= mp.re(d)
                if abs(z - y) > top * mp.mpf(10) ** -7:
                    return None
                e = max(abs(d), mp.mpf(10) ** (-mp.mp.dps + 8)) / 1000
                if abs(d) < mp.mpf(10) ** (-mp.mp.dps + 12):
                    break
            for sg in (1, -1):
                last = None
                for k in range(8, 80, 3):
                    v = val(z + sg * top * mp.mpf(10) ** -k)
                    if v is None or abs(mp.im(v[0])) > mp.mpf(10) ** -12 * (1 + abs(v[0])):
                        last = None
                        continue
                    t = mp.sign(mp.re(v[0]))
                    if last is not None and t != last and k > 9:
                        return z + sg * top * mp.mpf(10) ** -(k - 1)
                    last = t
        return None

    def __init__(s, R, x, y, args, n):
        s.f, s.n, s.heavy = lam([x, y] + args, [R, sp.diff(smooth(R), y)]), n, heavy(R)

    def newton(s, X, pv, guess=None):
        y, w = mp.mpf(guess), None
        for i in range(25):
            try:
                a, b = s.f(X, y, *pv)
            except ERR:
                return None
            a, b = mp.mpmathify(a), mp.mpmathify(b)
            if not mp.isfinite(a) or not mp.isfinite(b) or b == 0:
                return None
            d = a / b
            if abs(mp.im(d)) > mp.mpf(10) ** -9 * (abs(d) + mp.mpf(10) ** -9 * (1 + abs(y))):
                return None
            d = mp.re(d)
            y -= d
            if abs(y - guess) > 1 + abs(guess):
                return None
            if abs(d) < mp.mpf(10) ** (-mp.mp.dps + 6) * (1 + abs(y)) or w is not None and w <= abs(d) < mp.mpf(10) ** -22 * (1 + abs(y)):
                return y
            w = abs(d)
        return None


class whole_part(sp.Function):
    """floor and ceiling, constant between their jumps: the derivative is 0"""
    nargs = 2

    def _eval_derivative(self, s):
        return sp.S.Zero

    def _mpmathcode(self, printer):
        return '%s(%s)' % ('floor' if self.args[1] == 0 else 'ceiling', printer._print(self.args[0]))
    _pythoncode = _mpmathcode

    def _eval_evalf(self, prec):
        return (sp.floor if self.args[1] == 0 else sp.ceiling)(self.args[0])._eval_evalf(prec)


def smooth(e):
    """|u|, sign(u), floor(u) for real u in a form that can be differentiated"""
    e = e.replace(lambda t: isinstance(t, (sp.floor, sp.ceiling)), lambda t: whole_part(t.args[0], 0 if isinstance(t, sp.floor) else 1))
    e = e.replace(lambda t: isinstance(t, sp.Abs), lambda t: sp.sqrt(t.args[0] ** 2))
    return e.replace(lambda t: isinstance(t, sp.sign), lambda t: t.args[0] / sp.sqrt(t.args[0] ** 2))


def heavy(e):
    from .check import heavy as h
    return h(e)


# ---------------------------------------------------------------- the walk
def walk(eq, ans, pv, x0, sg, reach, until, first):
    """one direction; returns (distance walked, Result or None, reason of the end)"""
    n, X, h, dist = eq.n, x0, .11, 0.0
    f, u = eq.rhs(pv), first
    fails, hops, slow, stiff = 0, 0, 0, 0

    def state(X1, w):
        v = ans.state(X1, pv, n - 1 if eq.lin else n, w[0])
        if v is None:                                   # one odd point does not count
            v = ans.state(X1 + sg * 1.7e-7 * (1 + abs(X1)), pv, n - 1 if eq.lin else n, w[0])
        return v
    if not eq.lin:
        v = ans.state(X, pv, n, u[0]) or ans.state(X + sg * 1e-9, pv, n, u[0])
        if v is None:
            return 0.0, Result('false', 'undefined', (X, X)), ''
        eq.last = float(v[n])
    extra, marks, when = None, sorted((getattr(eq, 'marks', None) or []), key=lambda m: sg * m), getattr(eq, 'when', None)
    on = [m for m in marks if abs(m - X) <= 1e-10 * (1 + abs(m))]
    marks = [m for m in marks if sg * (m - X) > 1e-10 * (1 + abs(m))]
    if on and eq.lin:                                   # the start lies on a jump: begin just beside it
        X1 = X + sg * (1e-9 if n < 4 else 1e-6) * (1 + abs(X))
        a = ans.state(X1, pv, n - 1, u[0])
        if a is None or any(abs(float(p) - q) > 1e-5 * (1 + max(abs(t) for t in u)) for p, q in zip(a, u)):
            return 0.0, Result('false', 'value' if a is not None else 'undefined', (X, X1)), ''
        X, u = X1, [float(t) for t in a[:n]]
    if when and not when(X + sg * 2e-9 * (1 + abs(X)), u[0], pv):
        return 0.0, None, 'edge'
    while dist < max(reach, getattr(eq, 'far', FAR)):
        eq.here = X, u, f
        now = time.time()
        if dist >= reach:
            extra = extra or min(until, now + .7)
            if now > extra:
                return reach, None, 'reach'
        elif now > until:
            return dist, None, 'time'
        elif dist + h > reach:
            h = reach - dist + 1e-9
        X1, cross = X + sg * h, False
        if marks:                                       # never over a jump of the equation: to it, over it by a tiny step, and on from there
            m, gap = marks[0], (1e-9 if n < 4 else 1e-6) * (1 + abs(marks[0]))
            if sg * (m - X) <= 1.5 * gap:
                cross, X1 = True, m + sg * gap
            elif sg * (X1 - m) > -gap:
                X1 = m - sg * gap
            h = abs(X1 - X)
        if when and not when(X1, u[0], pv):             # the claim ends here
            if h < 1e-6 * (1 + abs(X)):
                return dist, None, 'edge'
            h /= 3
            continue
        try:
            if cross:
                w = [p + sg * h * q for p, q in zip(u, f(X, u))]
                if max(abs(p - q) for p, q in zip(u, w)) > 1e-5 * (1 + max(abs(p) for p in u)):
                    raise Singular('steep')
            else:
                w = shoot(f, X, u, sg * h)
        except Stiff as e:
            got = abs(getattr(e, 'at', X) - X)
            if got > 1e-3 * (1 + abs(X)) and stiff < 25:
                h, slow, stiff = min(h / 1.5, .75 * got), 3, stiff + 1
                continue
            return dist, None, 'large' if dist > 1.5 or stiff > 2 or got < .02 * dist else 'time'
        except (Singular, ArithmeticError, ValueError) as e:
            if cross:
                eq.stop = slopes(f, X, u)
                return dist, None, 'end'
            if max(abs(t) for t in u) > 1e12:
                return dist, None, 'large'
            got = abs(getattr(e, 'at', X) - X)
            if h > 2e-4 * (1 + abs(X)) and (got > 1e-4 * (1 + abs(X)) or not hasattr(e, 'at')):
                h = min(h / 3.3, .75 * got) if got > 0 else h / 3.3       # so far the equation itself goes
                slow = 3                                # an end is near: no longer steps for a while
                continue
            w = hop(f, X, u, sg) or over(f, X, u, sg)
            if w is None or hops > 60:
                eq.stop = slopes(f, X, u)
                return dist, None, 'end'
            hops += 1
            X1, w = w
            h = abs(X1 - X)
            loose = 1e-5
        else:
            loose = 1e-6 if cross else 0
        try:
            f0 = f(X, u)
        except (Singular, ArithmeticError, ValueError):
            f0 = [0.0] * n
        if when and not cross and not when(X1, w[0], pv):
            if h < 1e-6 * (1 + abs(X)):
                return dist, None, 'edge'
            h /= 3
            continue
        t0 = time.time()
        a = state(X1, w)
        if when and not cross and a is not None and not when(X1, float(a[0]), pv):
            if h < 1e-6 * (1 + abs(X)):
                return dist, None, 'edge'
            h /= 3
            continue
        wide = 1 if time.time() - t0 < .015 else 2.5 if time.time() - t0 < .08 else 5       # functions that take long are asked less often
        good = a is not None
        if good:
            top = max(abs(t) + abs(h * q) for t, q in zip(u, f0))
            rough = 0.0
            if n > 3 and not cross:                     # differences of order three and more have this error near a jump of the next derivative
                try:
                    rough = {4: 1e-14}.get(n, 1e-12) * abs(f(X1, w)[n - 1] - f0[n - 1]) / h
                except (Singular, ArithmeticError, ValueError):
                    pass
            for k in range(n):
                s = abs(u[k]) + abs(w[k]) + abs(h * f0[k]) + 1e-3 * top
                if abs(float(a[k]) - w[k]) > s * (1e-6 * min(1, 10 * h) + 3e-10 + loose) + 1e-280 + 2e-15 * (1 + abs(X1)) * abs(f0[k]) + (step_size(f, X1, w, h) + 3 * h * abs(f0[k]) if cross else rough * max(h, 1e-6) ** (n - 1 - k)):
                    good = False
            if good and not eq.lin:
                eq.last = float(a[n])
        if not good:
            fails += 1
            if cross or h < 3e-6 * (1 + abs(X)) or fails > 60:
                if not cross and ends(f, X, u, sg):
                    eq.stop = slopes(f, X, u)
                    return dist, None, 'end'
                if a is None and ans.implicit and still(f, X, u, sg):
                    return dist, None, 'large'          # so close to a constant solution that doubles cannot tell them apart
                r = Result('false', 'value' if a is not None else 'undefined', (X, X1), why='true %.8g answer %s' % (w[0], None if a is None else mp.nstr(a[0], 8)))
                r.want = w[0]
                return dist, r, ''
            h /= 3.3
            continue
        fails = 0
        if cross:
            marks.pop(0)
            try:                                        # is there a way behind it?
                shoot(f, X1, w, sg * 1e-5 * (1 + abs(X1)))
            except Stiff:
                pass
            except Singular:
                eq.stop = slopes(f, X, u)
                return dist, None, 'end'
        dist += abs(X1 - X)
        X, u = X1, [float(t) for t in a[:n]]
        slow -= slow > 0
        h = min(h * (1.0 if slow else 1.8), .07 * dist if dist >= reach else (.23 if dist < 7 else .41) * wide)
    return reach, None, 'reach'


def step_size(f, X, u, h):
    """how much the state can change over a tiny step when the right side has its new value"""
    try:
        return min(max(1e-5, 30 * h) * (1 + max(abs(t) for t in u)), 3 * h * max(abs(q) for q in f(X, u)))
    except (Singular, ArithmeticError, ValueError):
        return 0.0


def still(f, X, u, sg):
    """is the solution constant from here on, as far as doubles can tell?"""
    try:
        return all(max(abs(q) for q in f(X + sg * t, u)) < 1e-7 * max(abs(t) for t in u) for t in (0, .01, .1, .4))
    except (Singular, ArithmeticError, ValueError):
        return False


def slopes(f, X, u):
    try:
        return [*u, f(X, u)[-1]]
    except (Singular, ArithmeticError, ValueError):
        return list(u)


def ends(f, X, u, sg):
    """is the end of the solution next to X?"""
    try:
        g = f(X, u)
        for k in range(len(u)):                         # next to a singular point the slope answers wildly to small changes
            d = 1e-7 * (abs(u[k]) + 1e-3 * max(abs(t) for t in u) + 1e-12)
            for e in (d, -d):
                w = list(u)
                w[k] += e
                if max(abs(a - b) for a, b in zip(f(X, w), g)) > 2e5 * d / (1 + abs(X)):
                    return True
    except (Singular, ArithmeticError, ValueError):
        return True
    try:
        shoot(f, X, u, sg * 1e-3 * (1 + abs(X)))
        return False
    except Singular:
        return hop(f, X, u, sg) is None and all(hop(f, X + sg * j * 1e-6, u, sg) is None for j in (1, 2)) and not passes(f, X, u, sg)


def passes(f, X, u, sg):
    """does the solution go on behind a jump or a corner of the right side that lies just ahead?"""
    return over(f, X, u, sg) is not None


def over(f, X, u, sg):
    """tiny steps over it, then a real one: (place, state) behind it, or None"""
    s0 = None
    try:
        for d, m in ((sg * 3e-7 * (1 + abs(X)), 24), (sg * 4e-6 * (1 + abs(X)), 60)):
            for i in range(m):
                g = f(X, u)
                if max(abs(t) for t in g) > 200 * (1 + max(abs(t) for t in u)):
                    return None
                s0 = g[0] if s0 is None else s0
                X, u = X + d, [a + d * b for a, b in zip(u, f(X + d / 2, [a + d / 2 * b for a, b in zip(u, g)]))]
                if i % 6 == 5:
                    try:
                        shoot(f, X, u, sg * 3e-4 * (1 + abs(X)))
                        return None if len(u) == 1 and s0 * f(X, u)[0] < 0 else (X, u)
                    except Singular:
                        pass
    except (Singular, ArithmeticError, ValueError):
        pass
    return None


def hop(f, X, u, sg):
    """over a jump of the right side: (length, state) or None at a real singularity"""
    d = sg * 2e-7 * (1 + abs(X))
    far = lambda a, b: max(abs(s - t) for s, t in zip(a, b)) / (1e-6 + max(abs(t) for t in list(a) + list(b)))
    try:
        for _ in range(8):                              # up to the jump
            f0 = f(X, u)
            v = [a + d * b for a, b in zip(u, f0)]
            f1 = f(X + d, v)
            if max(abs(t) for t in f0 + f1) > 200 * (1 + max(abs(t) for t in u)):
                return None
            back = f(X - d, [a - d * b for a, b in zip(u, f0)])
            if far(f0, f1) > 1e-4 and far(f0, back) < 2e-5:
                break
            w = shoot(f, X, u, d, least=1e-10)
            X, u = X + d, w
        else:
            return None
        if len(u) == 1 and f0[0] * f1[0] < 0 and far(f0, f(X, v)) > 1e-4:
            return None                                 # the jump sends the solution back: it ends here
        shoot(f, X + d, v, d * 50)                      # the way must be free behind it
    except (Singular, ArithmeticError, ValueError):
        return None
    return X + d, v


PAR = sp.Symbol('_par')


class Curve(Explicit):
    """x = X(p), y = Y(p): the parameter is found from x by Newton's method, beginning with the last one"""
    def __init__(s, Xe, Ye, args, n):
        s.f, s.n, s.heavy, s.p = lam([PAR] + args, [Xe, sp.diff(Xe, PAR), Ye]), n, heavy(Xe) or heavy(Ye), None

    def shaky(s, X, pv, guess):
        return False

    def at(s, p, pv):
        try:
            v = [mp.mpmathify(t) for t in s.f(p, *pv)]
        except ERR:
            return None
        return None if any(not mp.isfinite(t) or abs(mp.im(t)) > mp.mpf(10) ** -12 * (1 + abs(t)) for t in v) else [mp.re(t) for t in v]

    def root(s, X, pv, p):
        for _ in range(60):
            v = s.at(p, pv)
            if v is None or v[1] == 0:
                return None
            d = (v[0] - X) / v[1]
            d = mp.sign(d) * min(abs(d), .3 * (1 + abs(p)))
            p -= d
            if abs(d) < mp.mpf(10) ** (-mp.mp.dps + 5) * (1 + abs(p)):
                return p
        return None

    def begin(s, X, y, pv):
        """the parameter of the start"""
        s.p, best = None, None
        for i in range(-60, 61):
            p = s.root(X, pv, mp.mpf(i) / 6 + mp.mpf('.0171'))
            v = s.at(p, pv) if p is not None else None
            if v is not None and abs(v[2] - y) < mp.mpf(10) ** -9 * (1 + abs(y)) and (best is None or abs(p) < abs(best)):
                best = p
        s.p = s.start = best

    def one(s, X, pv, guess=None):
        if s.p is None:
            return None
        p = s.root(X, pv, s.p)
        v = s.at(p, pv) if p is not None else None
        if v is None:
            return None
        s.p = p
        return v[2]


def condition(text, fn, names, args):
    """a "valid_when" as fn(x, y, values of the letters) -> bool"""
    P = lang.Parser(text, (fn,), (), lang.NATIVE)
    c = P.condition()
    c = c.subs(names, simultaneous=True) if hasattr(c, 'subs') else c
    if c in (True, sp.S.true):
        return lambda X, u, pv: True
    f = lam(args, [sp.Piecewise((1, c), (0, True))])

    def g(X, u, pv):
        try:
            return bool(f(X, u, *pv)[0])
        except ERR:
            return False
    return g


class Several(Explicit):
    """a system: one value for each function and each derivative below the highest"""
    def __init__(s, es, x, args):
        s.f, s.n, s.heavy = lam([x] + args, list(es)), len(es), any(heavy(e) for e in es)

    def shaky(s, X, pv, guess):
        return False

    def state(s, X, pv, n, guess=None):
        for d in (40, 110):
            with mp.workdps(d):
                try:
                    v = [real(t) for t in s.f(mp.mpf(X), *pv)]
                except ERR:
                    continue
                if None not in v:
                    return v
        return None


class First:
    """the first-order form z' = f(t, z) of a system"""
    lin = True

    def __init__(s, rhs, t, Z, params):
        s.n, s.f, s.stop, s.last = len(Z), flam([t] + Z + params, rhs), None, None

    def rhs(s, pv):
        fp = [float(v) for v in pv]
        return lambda X, u: [_real(v) for v in s.f(X, *u, *fp)]


def along_system(problem, solution, seconds=8.0, reach=REACH, general=False, ways=None):
    """explicit answers to a system with start values at one point; general: constants are drawn, the start is a random point"""
    from .check import Untestable
    from .order2 import systems as S2
    until, ass = time.time() + seconds, problem.get('assume') or {}
    if solution.get('kind') != 'explicit' or problem.get('functions') or not problem.get('conditions') and not general:
        return Result('open', why='form')
    try:
        with ck.limit(seconds + 4, ck.Timeout), mp.workdps(40):
            st = S2.first_order_form(problem)
            if st is None or len(st[0]) != 1:
                return Result('open', why='highest derivatives')
            rhs, Z, params, own, order, V = st
            vals, place, at = [], {}, {**own, V: S2.t}
            for f in problem['functions_wanted']:
                e = lang.parse(solution['values'][f], heads='sympy').subs(at, simultaneous=True)
                if e.has(sp.Integral):
                    return Result('open', why='unfinished')
                for k in range(order[f]):
                    place[f, k] = len(vals)
                    vals.append(e if not k else sp.diff(smooth(e), S2.t, k))
            T = []
            for c in problem.get('conditions') or []:
                m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', c)
                k, f = (int(m.group(1) or 1), m.group(2)) if m.group(2) else (0, m.group(3))
                T.append((place[f, k], *[lang.parse(m.group(i), heads='sympy').subs(at, simultaneous=True) for i in (4, 5)]))
            P = sorted((set(params) | set().union(*[a.free_symbols | b.free_symbols for _, a, b in T], *[e.free_symbols for e in vals])) - {S2.t}, key=str)
            if any(re.fullmatch(r'C\d+', s.name) for s in P) and not general:
                return Result('open', why='constants left')
            eq, ans = First([switch.quotients(q) for q in rhs[0]], S2.t, Z, P), Several(vals, S2.t, P)
            places = switch.marks(sp.Tuple(*rhs[0]), S2.t, P)
            if solution.get('valid_when'):
                eq.when = condition(solution['valid_when'], '_none', at, [S2.t, sp.Symbol('_none')] + P)
            W = lam(P, [q for _, a, b in T for q in (a, b)])
            good, least, rng = 0, reach, random.Random(11)
            for i in range(6 if P else 1):
                if time.time() > until:
                    break
                pv = []
                for j, s in enumerate(P):
                    v, a = mp.mpf(rng.randint(30, 260)) / 97, ass.get(str(s), '')
                    pv.append(v if a in ('positive', 'nonnegative') else -v if a == 'negative' else v * sign(i, j))
                try:
                    w = [real(q) for q in W(*pv)]
                except ERR:
                    continue
                if None in w or any(q != w[0] for q in w[::2]):
                    continue
                x0, u = w[0] if w else mp.mpf(rng.randint(-300, 300)) / 101, [None] * len(Z)
                near = ans.state(x0 + mp.mpf('1e-28'), pv, 0) or ans.state(x0 - mp.mpf('1e-28'), pv, 0)
                if near is None:
                    continue
                for (k, _, _), v in zip(T, w[1::2]):
                    if abs(near[k] - v) > mp.mpf(10) ** -7 * (1 + abs(v)):
                        return Result('false', 'start', (float(x0), float(x0)), dict(zip(map(str, P), pv)))
                u = [float(q) for q in near]
                if getattr(eq, 'when', None) and not any(eq.when(float(x0) + d, 0.0, pv) for d in (3e-9 * (1 + abs(float(x0))), -3e-9 * (1 + abs(float(x0))))):
                    continue
                if places:
                    eq.far, eq.marks = reach, places(pv, float(x0) - reach - .5, float(x0) + reach + .5)
                try:
                    eq.rhs(pv)(float(x0), u)
                except (Singular, ArithmeticError, ValueError):
                    continue
                for sg in (1, -1):
                    eq.here = None
                    d, r, why = walk(eq, ans, pv, float(x0), sg, reach, until, u)
                    if ways is not None and not r and eq.here:
                        ways.append(Way(P, pv, float(x0), sg, eq.here, why, ans, True))
                    if r:
                        r.pars = dict(zip(map(str, P), pv))
                        return r
                    if why == 'time':
                        least = min(least, d)
                good += 1
            return Result('open', why='no numbers') if not good else Result('open', why='no time', reach=least) if least < 6 else Result('true', reach=least, starts=good)
    except ck.Timeout:
        return Result('open', why='no time')
    except (SyntaxError, TypeError, ValueError, KeyError, NameError, AttributeError, IndexError, NotImplementedError, RecursionError, ArithmeticError, sp.PolynomialError, lang.ParseError, Untestable) as q:
        return Result('open', why='%s %s' % (type(q).__name__, str(q)[:80]))


def along(problem, solution, seconds=8.0, reach=REACH, general=False, draws=None, cut=None, ways=None):
    """problem: SPEC section 2, order >= 1, one equation; solution: one entry of "solutions"; general: constants C1.. are drawn like parameters;
    cut: a dict that gets {1: x, -1: x}, the places to the right and to the left where the answer leaves the solution (no letters in the problem); then the
    piece between them counts; ways: a list that gets where every walk ended (Way)"""
    from .check import Untestable, _equation, x, y, Y
    until = time.time() + seconds
    try:
        with ck.limit(seconds + 4, ck.Timeout), mp.workdps(40):
            kind = solution.get('kind')
            if kind not in ('explicit', 'implicit', 'parametric'):
                return Result('open', why='kind')
            text = solution['relation' if kind == 'implicit' else 'y']
            cs = [re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t) for t in problem.get('conditions') or []]
            if not all(cs) or not cs and not general:
                return Result('open', why='conditions')
            curve = kind == 'parametric'
            if curve and (general or not cs):
                return Result('open', why='kind')
            E, n, T, params, names = _equation(problem, [text] + [m.group(i) for m in cs for i in (4, 5)] + ([solution['x']] if curve else []))
            Xp = T.pop() if curve else None
            e, at, val = T[0], T[1::2], T[2::2]
            if curve:
                e = sp.Tuple(e, Xp).subs(sp.Symbol('_p'), PAR)
            if e.has(sp.Integral, sp.Derivative, sp.Subs):
                return Result('open', why='unfinished')
            more = set().union(*[t.free_symbols for t in at + val])
            rest = e.free_symbols - {x, y, PAR} - set(params) - more
            if rest and not general:
                return Result('false', 'constants', why='constants left')
            if kind == 'explicit' and e.has(y):
                return Result('open', why='y in an explicit answer')
            P = sorted((set(params) | more) - {x, y}, key=str)
            C = sorted(rest, key=str)
            if general and kind == 'implicit':              # R = I(x, y) - c C1: the curve through a random point
                if n != 1 or len(C) != 1 or cs:
                    return Result('open', why='form of the relation')
                k = sp.diff(e, C[0])
                if k.has(x, y, C[0]) or k == 0:
                    return Result('open', why='form of the relation')
                X0, Y0 = sp.Symbol('_x0'), sp.Symbol('_y0')
                e = e.subs(C[0], 0)
                e = e - e.subs({x: X0, y: Y0}, simultaneous=True)
                P, C, at, val, general = P + [X0, Y0], [], [X0], [Y0], False
            E = switch.quotients(E)
            eq = Equation(E, n, x, Y, P + C)
            eq.places, eq.tree, eq.x = switch.marks(E, x, P + C), E, x
            if n == 1 and eq.lin and kind == 'implicit' and any(t.is_Pow and t.exp.is_Rational and not t.exp.is_Integer and t.has(y) for t in sp.preorder_traversal(E)):
                g = sp.numer(sp.together(E.subs(Y[1], 0)))
                cs_ = [] if g.has(x) else [t for t in sp.solve(g, y) if not t.has(y)]
                eq.still = flam(P + C, cs_) if cs_ else None
            if solution.get('valid_when'):
                eq.when = condition(solution['valid_when'], problem['function'], names, [x, y] + P + C)
            if cut is not None and (P or C):
                return Result('open', why='letters')
            ans = Curve(e[1], e[0], P + C, n) if curve else Explicit(e, x, P + C, n) if kind == 'explicit' else Implicit(e, x, y, P + C, n)
            W = lam(P + C, at + val) if at else None
            ks = [int(m.group(1) or 1) if m.group(2) else 0 for m in cs] or [0]*len(at)
            return _along(problem, eq, ans, W, ks, P, C, until, reach, draws, kind, cut, ways)
    except ck.Timeout:
        return Result('open', why='no time')
    except Untestable as q:
        return Result('open', why=str(q))
    except (SyntaxError, TypeError, ValueError, KeyError, NameError, AttributeError, IndexError, NotImplementedError, RecursionError, ArithmeticError, sp.PolynomialError, lang.ParseError) as q:
        return Result('open', why='%s %s' % (type(q).__name__, str(q)[:80]))


def _along(problem, eq, ans, W, ks, P, C, until, reach, draws, kind, cut=None, ways=None):
    rng, n, ass = random.Random(11), eq.n, problem.get('assume') or {}
    N, K = len(P), len(P) + len(C)
    count = draws or (1 if not K else 8 if K < 3 else 10)
    sizes = random.Random(7)
    good, least, t0, when = 0, reach, time.time(), getattr(eq, 'when', None)
    for i in range(count + (4 if K else 0) + (40 if C or when or any(s.name == '_x0' for s in P) else 0)):
        if good >= count or time.time() > until:
            break
        pv = []
        for j, s in enumerate(P + C):
            v = mp.mpf(rng.randint(35, 270)) / 97
            if (i + j) % 4 > 1:                         # small ones too: sqrt(a^2 - 1) is real for some and imaginary for others
                v = mp.mpf(sizes.randint(12, 95)) / 97
            a = ass.get(str(s), '')
            if s.name == '_x0' and i % 3 == 2:
                v /= 5
            pv.append(v if a in ('positive', 'nonnegative') else -v if a == 'negative' else mp.mpf(rng.randint(1, 4)) if a == 'integer' else v * sign(i, j))
        pars = {str(s): v for s, v in zip(P + C, pv)}
        part = time.time() + (until - time.time()) / max(1, count - good)

        def bad(r):
            r.pars = pars
            r.starts = good
            return r
        ans.d = 40
        if W:                                           # enough digits at the start?
            try:
                w = [real(t) for t in W(*pv)]
                for _ in range(2):
                    if None not in w and (kind == 'explicit' or ks[0] == 0) and ans.shaky(w[0] + mp.mpf('1e-28'), pv, w[len(ks)] if kind == 'implicit' else None):
                        ans.d *= 4
            except ERR:
                pass
        if W:
            try:
                w = [real(t) for t in W(*pv)]
            except ERR:
                continue
            if any(t is None for t in w):
                continue
            pts, vals = w[:len(ks)], w[len(ks):]
            x0 = pts[0]
            known = {k: v for k, t, v in zip(ks, pts, vals) if t == x0}
        else:
            x0, known, pts, vals = mp.mpf(rng.randint(-300, 300)) / (101 if i % 3 < 2 else 505), {}, [], []
        # the state at the start: given values, the others from the answer
        g = known.get(0)
        if when and g is not None and not any(when(float(x0) + d, float(g), pv) for d in (3e-9 * (1 + abs(float(x0))), -3e-9 * (1 + abs(float(x0))))):
            continue                                    # outside of what the answer claims
        if eq.places:
            eq.far = FAR if switch.frequency(eq.tree, eq.x) < 4 else reach
            eq.marks = eq.places(pv, float(x0) - eq.far - .5, float(x0) + eq.far + .5)
        if kind == 'implicit' and g is None:
            return Result('open', why='no value for a relation')
        if kind == 'parametric':
            with mp.workdps(40):
                ans.begin(x0, g, pv) if g is not None else None
        near = [ans.state(x0 + d, pv, n - 1, g) for d in (mp.mpf('1e-28'), -mp.mpf('1e-28'))]
        near = [t for t in near if t is not None]
        u = [known.get(k, near[0][k] if near else None) for k in range(n)]
        if any(t is None for t in u):
            if not W:
                continue
            return bad(Result('false', 'undefined', (float(x0), float(x0)), why='start'))
        u = [float(t) for t in u]
        if when and g is None and not when(float(x0), u[0], pv):
            continue
        try:
            if not eq.lin:
                q = ans.state(x0 + mp.mpf('1e-12'), pv, n, g) or ans.state(x0 - mp.mpf('1e-12'), pv, n, g)
                if q is None:
                    if not W:
                        continue
                    return bad(Result('false', 'undefined', (float(x0), float(x0)), why='start'))
                eq.last = float(q[n])
            regular = max(abs(t) for t in eq.rhs(pv)(float(x0), u)) < 1e10 * (1 + max(abs(t) for t in u))
        except (Singular, ArithmeticError, ValueError, TypeError):
            regular = False
        if regular and near:
            for t in near:
                for k in known:
                    if k < n and abs(t[k] - known[k]) > mp.mpf(10) ** -7 * (1 + abs(known[k])) or not eq.lin and False:
                        return bad(Result('false', 'start', (float(x0), float(x0)), why='y^(%d) is %s' % (k, mp.nstr(t[k], 8))))
        if regular and not near:
            return bad(Result('false', 'undefined', (float(x0), float(x0)), why='start'))
        for k, t, v in zip(ks, pts, vals):               # values at other points
            if t != x0 and kind == 'parametric':
                return Result('open', why='two points')
            if t != x0 and kind == 'explicit':
                q = ans.state(t + mp.mpf('1e-16'), pv, max(k, 1)) or ans.state(t - mp.mpf('1e-16'), pv, max(k, 1))
                if q is None or abs(q[k] - v) > mp.mpf(10) ** -7 * (1 + abs(v)):
                    return bad(Result('false', 'start', (float(t), float(t)), why='value at another point'))
        if not regular and W and not _meets(ans, kind, x0, g, pv):
            return bad(Result('false', 'start', (float(x0), float(x0)), why='the value at the start'))
        went = 0
        for m, sg in enumerate((1, -1)):
            X, v = float(x0), u
            if kind == 'parametric':
                ans.p = ans.start
            if not regular:                             # a singular start: begin beside it, with the answer
                X = float(x0) + sg * 1.3e-3
                v = ans.state(X, pv, n - 1, g)
                if v is None:
                    continue
                if known.get(0) is not None and abs(v[0] - known[0]) > .2 * (1 + abs(known[0])):
                    return bad(Result('false', 'start', (float(x0), X), why='singular start'))
                v = [float(t) for t in v]
                try:
                    eq.rhs(pv)(X, v)
                except (Singular, ArithmeticError, ValueError):
                    continue
            for _ in range(3):
                eq.here = None
                d, r, why = walk(eq, ans, pv, X, sg, reach, time.time() + (part - time.time()) / (2 - m), v)
                if r and ans.d < 600 and r.at and ans.shaky(r.at[1], pv, r.want):
                    ans.d *= 4
                    continue
                break
            if ways is not None and not r and eq.here:
                ways.append(Way(P + C, pv, float(x0), sg, eq.here, why, ans))
            if r and cut is not None and r.kind in ('value', 'undefined'):
                cut[sg] = r.at[0]
                went += 1
                continue
            if r:
                if r.at:
                    r.at = (*r.at, X)
                return bad(r)
            went += d > 0
            if why == 'time':
                least = min(least, d)
            if why == 'end' and ans.implicit and kind == 'implicit' and resting(eq, ans, pv, X + sg * d, sg):
                r = Result('false', 'undefined', (X + sg * d, X + sg * d), why='the solution stays at a constant value, the relation does not')
                if cut is not None:
                    cut[sg] = X + sg * d
                else:
                    r.at = (*r.at, X)
                    return bad(r)
            if why == 'end' and not when:
                r = beyond(eq, ans, pv, X + sg * d, sg, eq.stop)
                if r and cut is not None:
                    cut[sg] = X + sg * d
                elif r:
                    return bad(r)
        if went:
            good += 1
    if not good:
        return Result('open', why='no numbers')
    if least < 8 or good < min(3, count):
        return Result('open', why='no time', reach=least, starts=good)
    return Result('true', reach=least, starts=good)


def resting(eq, ans, pv, X, sg):
    """does the solution go on as a constant where it ended (y' = sqrt(q - y) at y = q), while the relation is not true there?"""
    if eq.n != 1 or not eq.lin or not getattr(eq, 'still', None):
        return False
    try:
        cs = [_real(c) for c in eq.still(*[float(v) for v in pv])]
    except (Singular, ArithmeticError, ValueError, TypeError):
        return False
    y = eq.stop[0]
    for c in cs:
        if abs(c - y) < 2e-2 * (1 + abs(c)):
            for t in (.05, .3):
                try:
                    r = ans.f(X + sg * t, mp.mpf(c) + mp.mpf(10) ** -25, *pv)[0]
                except ERR:
                    return True
                if abs(r) > 1e-6:
                    return True
    return False


def _meets(ans, kind, x0, y0, pv):
    """where the equation has no real slope at the start: does the answer at least take the value there, complex numbers allowed?"""
    if y0 is None:
        return True
    seen = []
    with mp.workdps(60):
        for d in (0, mp.mpf('1e-22'), -mp.mpf('1e-22')):
            try:
                v = mp.mpmathify((ans.f(x0 + d, *pv) if kind == 'explicit' else ans.f(x0 + d, y0, *pv))[0])
            except ERR:
                continue
            if mp.isfinite(v):
                seen.append(abs(v - (y0 if kind == 'explicit' else 0)) < 1e-4 * (1 + abs(y0)))
    return not seen or any(seen)


def beyond(eq, ans, pv, X, sg, last):
    """last: the last state on the solution, from where a relation is followed on"""
    wrong, g, z = 0, last[0], X
    for t in (.013, .041, .11, .23, .47, .9, 1.7, 3.1, 5.3) if not ans.implicit else (.004, .008, .013, .02, .03, .045, .07, .1):
        Z = X + sg * t
        u = ans.state(Z, pv, eq.n, g + (Z - z) * last[1] if ans.implicit and len(last) > 1 else g)
        if ans.implicit:
            if u is None or abs(float(u[0]) - g) > .3 * (1 + abs(g)):
                return None                             # the curve ends here too
            last, g, z = [float(q) for q in u], float(u[0]), Z
        if u is None or max(abs(q) for q in u) > 1e9:
            continue
        r = eq.rest(mp.mpf(Z), u[:-1], u[-1], pv)
        if r is False:
            wrong += 1
            if wrong > 1:
                return Result('false', 'beyond', (X, Z), why='not a solution behind the end')
    return None
