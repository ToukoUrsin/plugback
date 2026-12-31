"""Numerical integration that knows no rule of the integrator: only values of the integrand.
Double exponential quadrature (Takahasi and Mori 1974) in ball arithmetic (Arb through python-flint; Johansson 2017) on finite pieces and
half-lines; oscillating tails by turning the path into the complex plane (Huybrechs and Vandewalle 2006), or period by period with
Levin's transformation (Levin 1973, as in mpmath). How fast the integrand grows at an end tells whether the integral converges.

    number(f, x, a, b, env, points) -> (value, error) as mpmath numbers, or raises NoNumber or Diverges
        a, b, points    trees without x (or +-oo); points = where the integrand has corners or singularities
        env             numbers for all other names: {symbol: fmpq}"""
import random
import time
import mpmath as mp
import sympy as sp
from ._order import srt
from sympy import S
import flint
from flint import acb, arb, fmpq
from ._num import NoValue, ONE, TWO, TAME, BIG, Ev, _ipow, _pow, _name


class NoNumber(Exception):
    """no reliable number"""


class Diverges(Exception):
    """the integral has no finite value; the text says where"""


# ---------------------------------------------------------------- values
FAR = arb(2) ** 150


def _exp(w):
    if w.real < -BIG:
        return acb(0)
    if not abs(w) < BIG:
        raise NoValue
    return w.exp()


def _whole(up):
    def f(z):
        r = z.real.ceil() if up else z.real.floor()
        if not z.imag.contains(0) or not r.is_exact():
            raise NoValue
        return acb(r)
    return f


class Tape:
    """the integrand as a list of single operations; every subtree once"""

    def __init__(self, e, x, env):
        self.x, self.env, self.ops, self.at, self.const = x, env, [], {}, {}
        self.out = self.put(e)

    def new(self, op, args):
        self.ops.append((op, args))
        return len(self.ops) - 1

    def put(self, e):
        i = self.at.get(e)
        if i is None:
            i = self.at[e] = self._put(e)
        return i

    def _put(self, e):
        if e == self.x:
            return self.new('x', None)
        if not e.has(self.x):
            return self.new('c', e)
        if e.is_Add or e.is_Mul:
            return self.new('+' if e.is_Add else '*', [self.put(a) for a in e.args])
        if e.is_Pow or isinstance(e, sp.exp):
            if e.base is S.Exp1:
                return self.new('exp', self.put(e.exp))
            if e.exp.is_Integer:
                return self.new('^', (self.put(e.base), int(e.exp)))
            if e.exp.is_Rational and e.exp.q == 2:
                return self.new('r', (self.put(e.base), int(e.exp.p)))
            return self.new('p', (self.put(e.base), self.put(e.exp)))
        if isinstance(e, sp.Piecewise):
            return self.new('if', [(self.put(b), None if c in (True, S.true) else (type(c), self.put(c.lhs - c.rhs))) for b, c in e.args])
        n, a = _name(e), e.args
        if n in ('Abs', 'abs', 'sign') and len(a) == 1:
            return self.new('abs' if n != 'sign' else 'sign', self.put(a[0]))
        if n in ('floor', 'ceiling'):
            return self.new('f', (_whole(n == 'ceiling'), self.put(a[0]), True))
        if n in ONE and len(a) == 1:
            return self.new('f', (ONE[n][0], self.put(a[0]), 2 if n in ('sin', 'cos', 'tan', 'cot', 'sec', 'csc') else n in TAME))
        if n in TWO and not any(b.has(self.x) for b in a[:-1]):
            return self.new('g', (TWO[n][0], [self.put(b) for b in a]))
        return self.new('ev', e)

    def __call__(self, z):
        v = []
        for op, a in self.ops:
            if op == 'x':
                r = z
            elif op == 'c':
                k = (a, flint.ctx.prec)
                r = self.const.get(k)
                if r is None:
                    r = self.const[k] = Ev(self.env, self.x).val(a)
            elif op == '+':
                r = v[a[0]]
                for i in a[1:]:
                    r = r + v[i]
            elif op == '*':
                r = v[a[0]]
                for i in a[1:]:
                    r = r * v[i]
            elif op == 'exp':
                r = _exp(v[a])
            elif op == '^':
                r = _ipow(v[a[0]], a[1])
            elif op == 'r':
                b = v[a[0]]
                if b.contains(0) and not b.is_zero():
                    raise NoValue
                r = _ipow(b.sqrt(), a[1])
            elif op == 'p':
                r = _pow(v[a[0]], v[a[1]])
            elif op == 'f':
                f, i, tame = a
                if tame is not True and not abs(v[i] if not tame else v[i].imag) < BIG or tame == 2 and not abs(v[i]) < FAR:
                    raise NoValue
                r = f(v[i])
            elif op == 'g':
                if not abs(v[a[1][-1]]) < BIG:
                    raise NoValue
                r = a[0](*[v[i] for i in a[1]])
            elif op in ('abs', 'sign'):
                b = v[a]
                if b.contains(0) or not b.imag.contains(0):
                    raise NoValue
                s = 1 if b.real > 0 else -1
                r = acb(s) if op == 'sign' else b * s
            elif op == 'if':
                r = None
                for i, c in a:
                    if c is None or self.holds(c[0], v[c[1]].real):
                        r = v[i]
                        break
                if r is None:
                    raise NoValue
            else:
                r = Ev({**self.env, self.x: z}, self.x).val(a)
            v.append(r)
        return v[self.out]

    @staticmethod
    def holds(kind, w):
        if w.contains(0):
            raise NoValue
        return bool(w > 0) if issubclass(kind, (sp.StrictGreaterThan, sp.GreaterThan)) else bool(w < 0) if issubclass(kind, (sp.StrictLessThan, sp.LessThan)) else issubclass(kind, sp.Ne)


ERR = (NoValue, ZeroDivisionError, ValueError, OverflowError, TypeError, AttributeError)


def ok(v, bits=45):
    return v is not None and v.is_finite() and (v.rel_accuracy_bits() > bits or abs(v) < arb(2) ** -400 or v.contains(0) and v.rad() < arb(2) ** -90)


def value(f, z):
    """number at z, or None; more precision where digits cancel"""
    old = flint.ctx.prec
    try:
        for p in (old, 3 * old):
            flint.ctx.prec = p
            try:
                v = f(z)
            except ERR:
                v = None
            if ok(v):
                return v
        return None
    finally:
        flint.ctx.prec = old


# ---------------------------------------------------------------- double exponential rules
_nodes = {}


def nodes(kind, k):
    """the new nodes of level k (step 2^-k): list of (sign, offset or stretch, weight), from the middle outwards; per side"""
    key = (kind, k, flint.ctx.prec)
    if key not in _nodes:
        h, o = arb(1) / 2 ** k, ([], [])
        half = arb.pi() / 2
        for j in range(0 if k == 0 else 1, 10 * 2 ** k, 1 if k == 0 else 2):
            t = h * j
            u = half * t.sinh()
            if kind == 'finite':                        # x = a + (b - a) d,  d = 1/(1 + e^(2u))
                d = 1 / (1 + (2 * u).exp())
                w = 2 * half * t.cosh() * d * (1 - d)
                if d < arb(10) ** -160:
                    break
                o[0].append((d, w))
                if j:
                    o[1].append((d, w))
            else:                                       # x = a + e^u
                if u > 300:
                    break
                c = half * t.cosh()
                o[0].append((u.exp(), c * u.exp()))
                if j:
                    o[1].append(((-u).exp(), c * (-u).exp()))
        _nodes[key] = o
    return _nodes[key]


def rule(kind, get, digits, left, top=7):
    """sum over the levels; get(side, d) -> value at the node; (value, error)"""
    tot, size, last, eps = acb(0), arb(0), None, arb(10) ** -(digits + 6)
    stop = [None, None]                                 # where the terms have died out, as node offset
    errs = []
    for k in range(top + 1):
        if left() < 0:
            raise NoNumber('time')
        for side in (0, 1):
            small = 0
            for d, w in nodes(kind, k)[side]:
                if stop[side] is not None and (d < stop[side] if kind == 'finite' or side == 1 else d > stop[side]):
                    break
                v = get(side, d)
                if v is None:
                    if kind == 'finite' and d < arb(10) ** -12 or kind != 'finite' and (d > 1000 or d < arb(10) ** -12):
                        if stop[side] is None:
                            stop[side] = d
                        errs.append(size * arb(10) ** -8)
                        break
                    raise NoNumber('no value inside')
                z = v * w
                tot += z
                size += abs(z)
                if abs(z) < eps * size:
                    small += 1
                    if small > 3 and (kind == 'finite' and d < arb(10) ** -6 or kind != 'finite'):
                        if stop[side] is None:
                            stop[side] = d
                        break
                else:
                    small = 0
            else:
                errs.append(abs(z))
        now = tot / 2 ** k
        if last is not None and k >= 3:
            e = abs(now - last)
            scale = size / 2 ** k
            if e < scale * arb(10) ** -digits or e < arb(10) ** -(digits + 20):
                lost = mp.mpf(0)
                for z in errs:
                    lost = max(lost, _mpf(z.mid()) if z.is_finite() else mp.inf)
                return _mpc(now), max(_mpf(e.mid()), _mpf(now.rad().mid()), _mpf(scale.mid()) * mp.mpf(10) ** -digits) if not errs else max(_mpf(e.mid()), min(lost, mp.mpf(1) * _mpf(scale.mid()) * mp.mpf(10) ** -8))
        last = now
    raise NoNumber('no convergence')


def _mpf(a):
    return mp.mpf(a.str(40, radius=False)) if a.is_finite() else mp.inf


def _mpc(z):
    return mp.mpc(_mpf(z.real.mid()), _mpf(z.imag.mid()))


def finite(f, a, b, digits, left, top=7):
    """a, b exact balls"""
    L = b - a

    def get(side, d):
        old = flint.ctx.prec
        if d < arb(10) ** -20 and not (a if side == 0 else b).is_zero():
            flint.ctx.prec = 200 + 700 if d < arb(10) ** -100 else 550
        try:
            z = a + L * d if side == 0 else b - L * d
            v = value(f, acb(z.mid() if z.is_finite() else z))
        finally:
            flint.ctx.prec = old
        return None if v is None else v * L
    return rule('finite', get, digits, left, top)


def half_line(f, a, sign, digits, left, scale=1):
    """from a to sign*oo"""
    def get(side, d):
        old = flint.ctx.prec
        if d < arb(10) ** -20 and not a.is_zero():
            flint.ctx.prec = 200 + 700 if d < arb(10) ** -100 else 550
        elif d > arb(10) ** 12:                                 # 1 + 1/x^2 and the like: far out the small part must not drown
            flint.ctx.prec = 200 + 6 * int(float(d.log()))
        try:
            v = value(f, acb((a + sign * scale * d).mid()))
        finally:
            flint.ctx.prec = old
        return None if v is None else v * scale
    return rule('half', get, digits, left)


# ---------------------------------------------------------------- growth at an end
def growth(f, at, far=False):
    """at(d): the point at distance d, or at 1/d for infinity (far). 'diverges' | 'fine' | None"""
    o = []
    old = flint.ctx.prec
    try:
        for k in (8, 16, 24, 32):
            flint.ctx.prec = 200 + 8 * k
            v = value(f, acb(at(arb(10) ** -k)))
            if v is None:
                break
            o.append(v * arb(10) ** (2 * k) if far else v)              # dx = du/u^2 for x = 1/u
    finally:
        flint.ctx.prec = old
    if len(o) < 3 and far:                                                 # too large to write down?
        flint.ctx.prec = 200
        try:
            w = [value(f, acb(at(arb(1) / k))) for k in (40, 90, 200, 900)]
        finally:
            flint.ctx.prec = old
        w = [v for v in w if v is not None]
        flint.ctx.prec = 200
        try:                                                                # faster than every power: log|f| grows by more each time x is doubled
            l = []
            for j in range(16):
                v = value(f, acb(at(arb(1) / (40 * 2 ** j))))
                if v is None or not v.imag.contains(0) or v.real.contains(0):
                    break
                l.append(float(abs(v).log().mid()))
        finally:
            flint.ctx.prec = old
        if len(l) > 3 and l[-1] - l[-2] > 15 and l[-1] - l[-2] > 1.6 * (l[-2] - l[-3]) > 0:
            return 'diverges'
        if len(l) > 5 and all(v - u > -0.6 for u, v in zip(l[-4:], l[-3:])):     # x^(-0.87) or more each time x is doubled
            return 'diverges'
        if len(w) > 2 and all(v.imag.contains(0) and not v.real.contains(0) for v in w) and abs(w[2]) > 10 ** 9 * abs(w[1]) and abs(w[1]) > 1000 * abs(w[0]) and len({bool(v.real > 0) for v in w}) == 1:
            return 'diverges'
    if len(o) < 3:
        return None
    if all(v.contains(0) or abs(v) < arb(2) ** -300 for v in o[1:]):
        return 'fine'
    if any(v.contains(0) for v in o):
        return None
    g = [_mpc(v) for v in o]
    s = [mp.log(abs(b / a), 10) / 8 for a, b in zip(g, g[1:])]             # |f| ~ d^(-s)
    if any(abs(mp.arg(b / a)) > 0.1 for a, b in zip(g, g[1:])):
        return None                                                         # it oscillates
    if len(s) > 1 and abs(s[-1] - s[-2]) < 1e-7:                            # a clean power d^(-s)
        return 'diverges' if s[-1] > 1 - mp.mpf(10) ** -9 else 'fine'
    if max(s) - min(s) > 0.2:
        return 'diverges' if min(s) > 1.5 else 'fine' if max(s) < 0.8 else None
    if s[-1] > 1.02:
        return 'diverges'
    if s[-1] < 0.97:
        return 'fine'
    h = [abs(v) * mp.mpf(10) ** (-8 * (i + 1)) for i, v in enumerate(g)]    # f = h/d: is h constant, or a power of the logarithm?
    p = mp.log(h[-1] / h[-2]) / mp.log(mp.mpf(len(h)) / (len(h) - 1))
    return 'diverges' if p > -1.05 else None


# ---------------------------------------------------------------- oscillating tails
def waves(f, x):
    """f = sum of g_j(x) exp(I w_j x): list of (g, w) with trees w, or None"""
    ts = [t for t in srt(f.atoms(sp.sin, sp.cos)) if t.has(x)]
    if not ts:
        return None
    new, D = {}, {}
    for t in ts:
        u = sp.expand(t.args[0])
        k = u.coeff(x, 1)
        r = u - k * x
        if k == 0 or k.has(x) or r.has(x):
            return None
        z = D.setdefault((k, r), sp.Dummy('z%d' % len(D)))
        new[t] = (z - 1 / z) / (2 * S.ImaginaryUnit) if isinstance(t, sp.sin) else (z + 1 / z) / 2
    zs = list(D.values())
    names = {}

    def hide(e):                                        # everything without z becomes one name: expanding leaves it alone
        if e in zs:
            return e
        if not e.has(*zs):
            return e if e.is_number else names.setdefault(e, sp.Dummy('n%d' % len(names)))
        if e.is_Add or e.is_Mul:
            free, rest = [a for a in e.args if not a.has(*zs)], [a for a in e.args if a.has(*zs)]
            return e.func(*([hide(e.func(*free))] if free else []), *[hide(a) for a in rest])
        return e.func(*[hide(a) for a in e.args])
    g = sp.expand(hide(f.xreplace(new)))
    back = {v: k for k, v in names.items()}
    o = {}
    for t in sp.Add.make_args(g):
        c, rest = t.as_independent(*zs, as_Add=False)
        w, ph = S.Zero, S.Zero
        for p in sp.Mul.make_args(rest):
            if p == 1:
                continue
            b, e = p.as_base_exp()
            if b not in zs or not e.is_Integer:
                return None
            k, r = next(q for q, z in D.items() if z == b)
            w, ph = w + e * k, ph + e * r
        w = sp.expand(w)
        o[w] = o.get(w, 0) + c.xreplace(back) * sp.exp(S.ImaginaryUnit * ph)
        if len(o) > 60:
            return None
    return [(c, w) for w, c in o.items()]


def one_power(f, x):
    """(p, f with x = t^(1/p)) when every sine and cosine has the argument c x^p + d, p not 1"""
    ps = set()
    for t in srt(f.atoms(sp.sin, sp.cos)):
        if not t.has(x):
            continue
        u = [a for a in sp.Add.make_args(sp.expand(t.args[0])) if a.has(x)]
        if len(u) != 1:
            return None
        c, r = u[0].as_independent(x, as_Add=False)
        b, e = r.as_base_exp()
        if b != x or e.has(x):
            return None
        ps.add(e)
    if len(ps) != 1:
        return None
    p = ps.pop()
    if p == 1:
        return None
    t = sp.Dummy('t', positive=True)
    return p, sp.powdenest(f.subs(x, t ** (1 / p)), force=True) * t ** (1 / p - 1) / abs(p), t


def tail(ws, x, env, A, digits, left):
    """sum over the waves of the integral from A to oo, each on the path A + I s/w"""
    tot, err = mp.mpc(0), mp.mpf(0)
    old = [e for e in ws if e[1] == 0]
    for g, w in ws:
        if w == 0:
            continue
        W = Ev(env, x).val(w)
        G = Tape(g, x, env)
        near, far = value(G, acb(A + arb(10) ** 12)), value(G, acb(A + arb(10) ** 24))
        if near is None or far is None:
            raise NoNumber('no value far out')
        if abs(far) > abs(near) * arb(fmpq(9, 10)) and abs(near) > arb(10) ** -300:
            raise Diverges('at infinity: it oscillates and does not die out')
        rot = acb(0, 1) / W
        c = (acb(0, 1) * W * A).exp() * rot
        F = lambda s: G(A + rot * s) * _exp(-s)
        v, e = half_line(F, arb(0), 1, digits, left)
        cc = _mpc(c)
        tot += cc * v
        err += abs(cc) * e
    for g, _ in old:
        if g != 0:
            G = Tape(g, x, env)
            if growth(G, lambda d: A + 1 / d, True) == 'diverges':
                raise Diverges('at infinity')
            v, e = half_line(G, A, 1, digits, left, max(1, 1))
            tot, err = tot + v, err + e
    return tot, err


def by_periods(f, A, T, digits, left):
    """partial sums over periods, accelerated"""
    with mp.workdps(40):
        L = mp.levin(method='levin', variant='u')
        s, last, o = mp.mpf(0), None, []
        for k in range(26):
            v, e = finite(f, A + k * T, A + (k + 1) * T, digits, left)
            o.append(mp.re(v))
            s += mp.re(v)
            if k > 3 and o[-1] == 0:
                return s, mp.mpf(10) ** -12
        r1, _ = L.update(o[:-2])
        L = mp.levin(method='levin', variant='u')
        r2, _ = L.update(o)
        e = abs(r1 - r2)
        if e > 1e-7 * max(1, abs(r2)):
            raise NoNumber('tail')
        return r2, e * 10


# ---------------------------------------------------------------- the whole
def ball(q):
    return arb(q) if not isinstance(q, arb) else q


def number(f, x, a, b, env, points=(), digits=16, seconds=6.0, again=True):
    with mp.workdps(40):
        try:
            return _number(f, x, a, b, env, points, digits, seconds, again)
        except NoNumber:
            if b != S.Infinity or not f.has(sp.log) or a == S.NegativeInfinity or not a.is_positive or a == 1 and f.subs(x, 1).has(S.NaN):
                raise
            g = sp.powsimp(sp.expand_log(f.subs(x, sp.exp(x)), force=True) * sp.exp(x))            # slow decay: x = e^u
            return _number(g, x, sp.log(a), b, env, [sp.log(p) for p in points], digits, seconds, again)


def _number(f, x, a, b, env, points, digits, seconds, again):
    end = time.monotonic() + seconds
    left = lambda: end - time.monotonic()
    old = flint.ctx.prec
    flint.ctx.prec = 200
    try:
        flint.ctx.prec = 900
        env = {s: q if isinstance(q, acb) else acb(arb(q)) for s, q in env.items()}
        flint.ctx.prec = 200
        ev = lambda t: Ev(env, x).val(t).real
        flint.ctx.prec = 900                                    # places are sharp: growth looks at them from 10^-32 away
        fin = [ev(t) for t in points]
        A = None if a in (S.Infinity, S.NegativeInfinity) else ev(a)
        B = None if b in (S.Infinity, S.NegativeInfinity) else ev(b)
        flint.ctx.prec = 200
        F = Tape(f, x, env)
        cut = sorted([p for p in fin if (A is None or p > A) and (B is None or p < B)], key=lambda p: float(p))
        rnd = random.Random(3)
        if A is None or B is None:
            cut = middle(F, A, B, cut)
        cs = [c for i, c in enumerate(cut) if i == 0 or c > cut[i - 1] + arb(10) ** -30]
        ends = [A] + cs + [B]
        for i, p in enumerate(ends):
            if p is not None:
                for s in (1, -1):
                    if (i, s) in ((0, -1), (len(ends) - 1, 1)):
                        continue
                    if growth(F, lambda d: p + s * d) == 'diverges':
                        raise Diverges('at %s' % p.str(8, radius=False))
        tot, err = mp.mpc(0), mp.mpf(0)
        for p, q in zip(ends, ends[1:]):
            if p is not None and q is not None:
                w = quick(f, x, env, p, q, digits, left)
                v, e = w if w is not None else piece(F, p, q, digits, left, rnd if again else None)
            else:
                v, e = endless(f, F, x, env, p if p is not None else q, 1 if q is None else -1, digits, left, again)
            tot, err = tot + v, err + e
        return tot, err
    finally:
        flint.ctx.prec = old


def piece(F, p, q, digits, left, rnd, deep=0):
    """one piece; cut in two where the nodes do not settle or where a second cut gives another value (a pole nobody named)"""
    try:
        v, e = finite(F, p, q, digits, left, 7 if deep < 2 else 6)
        if rnd is None:
            return v, e
        m = p + (q - p) * arb(fmpq(rnd.randrange(300, 700), 1009))
        v1, e1 = finite(F, p, m, 9, left)
        v2, e2 = finite(F, m, q, 9, left)
        if abs(v - v1 - v2) <= 1e-7 * (abs(v1) + abs(v2)) + 10 * (e + e1 + e2):
            return v, e
        why = 'two cuts, two values'
    except NoNumber as z:
        why = str(z)
    if deep > 11 or why == 'no value inside':
        raise NoNumber(why)
    m = p + (q - p) * arb(fmpq(rnd.randrange(400, 600) if rnd else 487, 1009))
    v1, e1 = piece(F, p, m, digits, left, rnd, deep + 1)
    v2, e2 = piece(F, m, q, digits, left, rnd, deep + 1)
    return v1 + v2, e1 + e2


def quick(f, x, env, p, q, digits, left):
    """many waves with polynomial factors on a finite piece: from both ends into the complex plane, where they die out (Huybrechs and Vandewalle)"""
    ts = [t for t in srt(f.atoms(sp.sin, sp.cos)) if t.has(x)]
    if not ts:
        return None
    try:
        k = max(abs(Ev(env, x).val(sp.expand(t.args[0]).coeff(x, 1)).real) for t in ts)
        if not k * (q - p) > 300:
            return None
        ws = waves(f, x)
    except ERR:
        return None
    if ws is None or not all(g.is_polynomial(x) for g, _ in ws):
        return None
    tot, err = mp.mpc(0), mp.mpf(0)
    for g, w in ws:
        G = Tape(g, x, env)
        if w == 0:
            v, e = finite(G, p, q, digits, left)
            tot, err = tot + v, err + e
            continue
        W = Ev(env, x).val(w)
        rot = acb(0, 1) / W
        for A, s in ((p, 1), (q, -1)):
            v, e = half_line(lambda t: G(A + rot * t) * _exp(-t), arb(0), 1, digits, left)
            c = _mpc((acb(0, 1) * W * A).exp() * rot)
            tot, err = tot + s * c * v, err + abs(c) * e
    return tot, err


def middle(F, A, B, cut):
    """a cut where the integrand is large: the nodes of half-lines are dense near their start"""
    o = []
    for k in range(-8, 24):
        for s in (1, -1):
            for m in (1, 1.5):
                q = arb(fmpq(int(1000 * m), 1009)) * s * arb(2) ** (k // 2) if k % 2 == 0 else arb(fmpq(int(1300 * m), 1009)) * s * arb(2) ** (k // 2)
                if A is not None and not q > A or B is not None and not q < B:
                    continue
                v = value(F, acb(q))
                if v is not None:
                    o.append((_mpf(abs(v).mid()), q))
    if not o:
        return cut or ([arb(fmpq(37, 1009))] if A is None and B is None else cut)
    p = max(o, key=lambda t: t[0])[1]
    far = [max((q for _, q in o if (q > 0) == s), key=lambda q: abs(float(q)), default=None) for s in (True, False)]
    if any(q is p for q in far) and abs(p) > 30:                # it grows as far as one can see: no peak
        p = arb(fmpq(37, 1009)) if (A is None or A < 0) and (B is None or B > 1) else A + 1 if A is not None else B - 1
    keep = list(cut)
    if A is None and B is None and not keep:
        keep = [p]
    elif abs(p) > 6:
        keep.append(p)
    return sorted(keep, key=lambda p: float(p))


def endless(f, F, x, env, A, sign, digits, left, again):
    if sign < 0:
        g = f.subs(x, -x)
        return endless(g, Tape(g, x, env), x, env, -A, 1, digits, left, again)
    trig = any(t.has(x) for t in f.atoms(sp.sin, sp.cos))
    at = lambda d: A + 1 / d
    if not trig:
        if growth(F, at, True) == 'diverges':
            raise Diverges('at infinity')
        try:
            v, e = half_line(F, A, 1, digits, left)
        except NoNumber as z:
            if str(z) == 'time':
                raise
            rnd = random.Random(4)                              # the middle part by itself
            m = A + arb(fmpq(9091, 1009))
            v, e = piece(F, A, m, digits, left, rnd)
            w, e2 = half_line(F, m, 1, digits, left)
            return v + w, e + e2
        if again:
            m = A + arb(fmpq(1471, 1009))
            v1, e1 = finite(F, A, m, 9, left)
            v2, e2 = half_line(F, m, 1, 9, left)
            if abs(v - v1 - v2) > 1e-7 * (abs(v1) + abs(v2)) + 10 * (e + e1 + e2):
                raise NoNumber('two cuts, two values')
        return v, e
    big = [max([abs(v) for v in (value(F, acb(A + arb(fmpq(k * j, 1009)))) for j in (1009, 1171, 1303, 1511)) if v is not None] or [arb(0)], key=lambda v: float(v.log()) if v > 0 else -1e9) for k in (15, 30, 60)]
    if big[0] > 0 and big[1] > 1000 * big[0] and big[2] > 1000 * big[1]:        # waves with an exponential that grows
        raise Diverges('at infinity')
    dies = value(F, acb(A + arb(fmpq(40013, 1009)))), value(F, acb(A + arb(fmpq(80147, 1009))))
    if all(v is not None and abs(v) < arb(10) ** -12 for v in dies):        # an exponential wins over the waves
        try:
            L = arb(4)
            while True:
                w = [value(F, acb(A + L * arb(fmpq(k, 1009)))) for k in (1010, 1097, 1201, 1507, 2003)]
                if None in w or L > 100:
                    break
                if all(abs(v) < arb(10) ** -24 for v in w):
                    rnd = random.Random(4)
                    n = max(1, int(float(L) / 8))
                    o = [piece(F, A + L * k / n, A + L * (k + 1) / n, digits, left, rnd if again else None) for k in range(n)]
                    return sum(v for v, _ in o), sum(e for _, e in o) + mp.mpf(10) ** -20
                L = L * arb(fmpq(3, 2))
            return half_line(F, A, 1, digits, left)
        except NoNumber as z:
            if str(z) == 'time':
                raise
    q = one_power(f, x) if not A.is_zero() or True else None
    if q is not None and (A > 0 or A.is_zero()):
        p, g, t = q
        G = Tape(g, t, env)
        P = Ev(env, x).val(p).real
        T = arb(0) if A.is_zero() else (P * A.log()).exp()
        if P > 0:
            return endless(g, G, t, env, T, 1, digits, left, again)
        return finite(G, arb(0), T, digits, left)
    try:
        ws = waves(f, x)
    except ERR:
        ws = None
    got = []
    if ws is not None:
        for far in (fmpq(9013, 1009), fmpq(17041, 1009)):
            m = A + arb(far)
            v, e = finite(F, A, m, digits, left)
            w, e2 = tail(ws, x, env, m, digits, left)
            got.append((v + w, e + e2))
        if abs(got[0][0] - got[1][0]) < 1e-9 * (1 + abs(got[0][0])):
            return got[0]
        raise NoNumber('tail')
    ks = {abs(sp.expand(t.args[0]).coeff(x, 1)) for t in srt(f.atoms(sp.sin, sp.cos)) if t.has(x)}
    if len(ks) == 1:
        T = 2 * arb.pi() / Ev(env, x).val(ks.pop()).real
        v, e = by_periods(F, A, T, digits, left)
        m = A + T * arb(fmpq(371, 1009))
        v1, e1 = finite(F, A, m, digits, left)
        v2, e2 = by_periods(F, m, T, digits, left)
        if abs(v - v1 - v2) > 1e-10 * (1 + abs(v)):
            raise NoNumber('tail')
        return v, abs(v - v1 - v2) * 100 + e1
    raise NoNumber('tail')
