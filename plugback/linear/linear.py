"""Linear equations of any order and linear systems.
Sources: reduction of order, variation of constants, adjoint: Ince, Ordinary Differential Equations, ch. V;
symmetric square test: Singer, Amer. J. Math. 103 (1981), Ulmer-Weil 1996; two-term equations and pFq: DLMF 16.8;
cyclic vectors: Barkatou 1993 / Cope 1936; constant matrices times functions: Kamke I, 8.3."""
import itertools
import os
import sympy as sp
from sympy import S, Rational
from .. import check as CK
from ..field import Builder, El, NoField, common, degs
from ..lang import SF
from . import rcase as RC      # systems.py reaches it through here
from .rcase import Ctx
from . import tower as TW
from . import constant, fric

HYP = SF['hyper']
DEBUG = bool(os.environ.get('ODE2_DEBUG'))


# ---------- FriCAS on whole equations ----------
def fricas_solve(csx, rhs, x, timeout=12):
    """(particular, basis) from FriCAS's solve"""
    names = {x: 'x'}
    try:
        cs = [fric.to_fricas(c, names) for c in csx]
        r = fric.to_fricas(rhs, names)
    except fric.ParseError:
        return None
    t = '+'.join('%s*%s' % (c, 'D(y x,x,%d)' % i if i else 'y x') for i, c in enumerate(cs) if csx[i] != 0)
    out = fric.run(["y := operator 'y;", 'r := solve(%s = %s, y, x);' % (t, r), 'unparse((r.particular)::INFORM)',
                    '[unparse(b::INFORM) for b in r.basis]'], timeout)
    st = [s for s in fric.strings(out) if not s.startswith('/')]
    if not st:
        return None
    back = {v: k for k, v in names.items()}
    res = []
    for s in st:
        try:
            res.append(fric.FP(s, back).equation())
        except (fric.ParseError, KeyError):
            res.append(None)
    return res[0], res[1:]


# ---------- pFq ----------
def pfq(F, cs, x, zi=0):
    """x^k0 P0(th) + x^k1 P1(th): hypergeometric series pFq (DLMF 16.8)"""
    n = len(cs) - 1
    den = F.one_p
    for c in cs:
        den = common(den, c.d)
    th = sp.Symbol('th')
    parts = {}
    for i, c in enumerate(cs):
        num = c * El(F, den)
        if not num:
            continue
        l = F.coef_list(num.n, zi)
        if num.d.degrees()[zi] > 0:
            return None
        for k, a in enumerate(l):
            if not a.is_zero():
                parts.setdefault(k - i, []).append((i, El(F, a) / El(F, num.d)))
    if len(parts) != 2:
        return None
    (k0, A), (k1, B) = sorted(parts.items())
    mk = lambda P: sp.expand(sum(c.expr() * sp.expand(sp.expand_func(sp.ff(th, i))) for i, c in P))
    P0, P1 = sp.Poly(mk(A), th), sp.Poly(mk(B), th)
    m = k1 - k0
    if P1.degree() > P0.degree():
        P0, P1, m = P1, P0, -m
    if P0.degree() != n:
        return None
    r0, r1 = sp.roots(P0), sp.roots(P1)
    if sum(r0.values()) != n or sum(r1.values()) != P1.degree() or len(r0) != n:
        return None
    r0 = list(r0)
    r1 = [r for r, k in r1.items() for _ in range(k)]
    z = -P1.LC() / P0.LC() * sp.Integer(m) ** (P1.degree() - P0.degree()) * x ** m
    out = []
    for r in r0:
        a = [sp.expand((r - s) / m) for s in r1]
        b = [sp.expand(1 + (r - s) / m) for s in r0 if s != r]
        # cancel equal parameters
        for t in list(a):
            if t in b:
                a.remove(t)
                b.remove(t)
        if any(t.is_integer and t <= 0 for t in b):
            return None
        a, b = [t + 1 - 1 for t in a], b
        out.append(x ** r * named_pfq(a, b, z))
    return out


def named_pfq(a, b, z):
    if len(a) == 0 and len(b) == 0:
        return sp.exp(z)
    if len(a) == 1 and len(b) == 0:
        return (1 - z) ** (-a[0])
    if len(a) == 0 and len(b) == 1:
        return SF['hyp0f1'](b[0], z)
    if len(a) == 1 and len(b) == 1:
        return SF['hyp1f1'](a[0], b[0], z)
    if len(a) == 2 and len(b) == 1:
        return SF['hyp2f1'](a[0], a[1], b[0], z)
    return HYP(sp.Tuple(*a), sp.Tuple(*b), z)


# ---------- order n ----------
class Problem:
    """cs: coefficients (SymPy) of y^(i), rhs; everything about one equation"""

    def __init__(self, cs, rhs, x, funcs=(), ctx=None, refine=1):
        self.csx = [sp.sympify(c) for c in cs]
        self.rhsx = sp.sympify(rhs)
        self.x = x
        self.funcs = funcs
        self.n = len(cs) - 1
        self.ctx = ctx or Ctx()
        self.B = Builder(x, self.csx + [self.rhsx], funcs, refine=refine)
        self.F = self.B.F
        self.cs = self.B.out[:-1]
        self.rhs = self.B.out[-1]
        F = self.F
        F.hints = []
        if any(i in F.rel for i in F.vidx):
            pol = [self.cs[-1].n]
            for c in self.csx:
                d = sp.fraction(sp.together(c))[1]
                if d.has(x):
                    try:
                        pol.append(self.B.conv(self.B.pre(d)).n)
                    except (NoField, KeyError):
                        pass
            for q in pol:
                for f, m in TW.factors(F, q):
                    if any(degs(f)[i] for i in F.rel if i in F.vidx) and not any(El(F, f) == h for h in F.hints):
                        F.hints.append(El(F, f))
            F.hints = F.hints[:6]

    def field_rational(self):
        F = self.F
        return all(not any(degs(c.n)[i] or degs(c.d)[i] for i in F.vidx if i) for c in self.cs)


def check(P, basis, part=S.Zero, rhs=None, **k):
    if any(b.has(sp.nan, sp.zoo, sp.oo) for b in basis if b is not None):
        return False
    r = P.rhsx if rhs is None else rhs
    return CK.linear(P.csx, r, basis, part, P.x, clock=P.ctx.clock, **k)


def check_arb(P, basis, part=None):
    return CK.linear_arbitrary(P.csx, P.rhsx, list(P.B.arb), basis, part, P.x, P.ctx.clock)


def derivative(e, x):
    """of named functions too; NoField when a rule is missing"""
    r = sp.diff(e, x)
    if r.has(sp.Subs) or any(d.expr.func.__name__.startswith(('sf_', 'hyperpfq')) for d in r.atoms(sp.Derivative)):
        raise NoField('derivative')
    return r


def hom(F, cs, ctx, x, test, depth=0):
    """yields candidate fundamental systems (lists of expressions); test(basis) decides"""
    n = len(cs) - 1
    lead = cs[n]
    if n == 1:
        e, _ = TW.expint(F, cs[0] / lead, -1, ctx)
        if e is not None:
            yield [e]
        return
    try:
        ce = TW.common_exponentials(F, cs)
    except Exception:
        ce = []
    if len(ce) >= n:
        yield ce[:n]
    if n == 2 and not cs[0]:
        yield from reduce_order(F, cs, [(S.One, F.zero)], ctx, x, test, depth)
    if n == 2:
        k = 0
        for w in TW.hom2(F, cs[1] / lead, cs[0] / lead, ctx):
            k += 1
            yield list(w)
            if k > 14 or ctx.clock():
                return
    if ctx.clock():
        return
    if n == 2 and any(F.names[i][0] == 'f' for i in F.vidx):
        p, q = cs[1] / lead, cs[0] / lead
        for r in TW.riccati_small(F, p, q)[:3]:
            e = sum((c * m.expr() for c, m in r), S.Zero)
            y1 = S.One
            rest = S.Zero
            for c, m in r:
                g = TW.logint(F, m)
                if g is not None and len(g) == 2:
                    y1 *= TW.exp_of(F, g[0], g[1], c)
                else:
                    rest += c * m.expr()
            if rest != 0:
                y1 *= sp.exp(sp.Integral(rest, x))
            ex_, _ = TW.expint(F, p, -1, ctx)
            yield [y1, y1 * sp.Integral(ex_ / y1 ** 2, x)]
    if n == 4:
        yield from square_split(F, cs, ctx, x, test, depth)
    pre3 = None
    if n >= 3 and cs[0]:
        pre3 = TW.hom_ansatz(F, cs, ctx)
        if len(pre3) == n:
            yield [s[0] for s in pre3]
            return
    if n >= 3:
        yield from order_n_change(F, cs, ctx, x)
        try:
            s = pfq(F, cs, x) if not any(degs(c.n)[i] or degs(c.d)[i] for c in cs for i in F.vidx if i) else None
            if s:
                yield s
        except Exception:
            pass
    if n == 3:
        yield from symsquare(F, cs, ctx, x)
    # an exponential solution of the adjoint equation
    if n >= 3:
        yield from integrating_factor(F, cs, ctx, x, depth)
    # first-order right factors
    if not cs[0]:
        one = (S.One, F.zero)
        sols = [one]
    else:
        sols = [(s[0], s[1]) for s in (pre3 if pre3 is not None else TW.hom_ansatz(F, cs, ctx))]
    if len(sols) == n:
        yield [s[0] for s in sols]
        return
    if sols:
        yield from reduce_order(F, cs, sols, ctx, x, test, depth)
    if cs[0] and not ctx.clock():
        more = TW.hom_ansatz(F, cs, ctx, sizes=(2,) if not sols else (2, 3), cap=170)
        if len(more) == n:
            yield [s[0] for s in more]
        elif len(more) > len(sols):
            yield from reduce_order(F, cs, [(s[0], s[1]) for s in more], ctx, x, test, depth)


def square_split(F, cs, ctx, x, test, depth):
    """L = c (M^2 + const) with M of order two: L = c (M - k)(M + k)"""
    if any(F.names[i][0] == 'f' for i in F.vidx):
        return
    lead = cs[4]
    X = F.gen(0)
    for f in (F.one, lead, cs[0] if cs[0] else F.one):
        L = [c / f for c in cs]
        m2 = TW.root_mod_const(F, L[4])
        if m2 is None or not (L[4] / (m2 * m2)).is_const():
            continue
        k = L[4] / (m2 * m2)
        L = [c / k for c in L]
        # M = m2 D^2 + m1 D + m0
        d1 = F.D(m2)
        d2 = F.D(d1)
        # D^3: 2 m2 m1 + 2 m2 m2'
        m1 = (L[3] - 2 * m2 * d1) / (2 * m2)
        e1 = F.D(m1)
        # D^2: 2 m2 m0 + m2 m2'' + 2 m2 m1' + m1 m2' + m1^2
        m0 = (L[2] - m2 * d2 - 2 * m2 * e1 - m1 * d1 - m1 * m1) / (2 * m2)
        f1 = F.D(m0)
        c1 = m2 * F.D(e1) + 2 * m2 * f1 + m1 * e1 + 2 * m1 * m0
        c0 = m2 * F.D(f1) + m1 * f1 + m0 * m0
        if L[1] - c1:
            continue
        c = c0 - L[0]
        if not c.is_const():
            continue
        s = F.sqrt(c)
        if s is None or not s:
            continue
        two = []
        for sg in (s, -s):
            for w in TW.hom2(F, m1 / m2, (m0 + sg) / m2, ctx):
                two.append(list(w))
                break
        if len(two) == 2:
            yield two[0] + two[1]
        return


def order_n_change(F, cs, ctx, x):
    """new variable g for order n: coefficients rational in g, then pFq (Faa di Bruno by recursion)"""
    n = len(cs) - 1
    if any(F.names[i][0] == 'f' for i in F.vidx):
        return
    J = cs[0] / cs[n] if cs[0] else cs[1] / cs[n]
    zi = F.zidx[0]
    X = F.gen(0)
    c2 = [J * X ** n if cs[0] else J * X ** (n - 1)]
    cand = []
    for q in c2:
        try:
            cand += [g for g in TW.candidates(F, q, ctx)[:4]]
        except NoField:
            pass
    for g in cand:
        if ctx.clock():
            return
        try:
            g1 = F.D(g)
            A = [[F.one]]
            for i in range(n):
                a = A[-1]
                b = [F.zero] * (len(a) + 1)
                for k, v in enumerate(a):
                    b[k] = b[k] + F.D(v)
                    b[k + 1] = b[k + 1] + g1 * v
                A.append(b)
            new = [sum((cs[i] * A[i][k] for i in range(k, n + 1)), F.zero) for k in range(n + 1)]
            out = []
            for k in range(n):
                r = TW.express(F, new[k] / new[n], g, zi, ctx)
                if r is None:
                    break
                out.append(r)
            else:
                s = pfq(F, out + [F.one], F.exprs[zi], zi)
                if s:
                    yield [u.subs(F.exprs[zi], g.expr()) for u in s]
                    return
        except (NoField, ZeroDivisionError):
            continue


def symsquare(F, cs, ctx, x):
    a2, a1, a0 = cs[2] / cs[3], cs[1] / cs[3], cs[0] / cs[3]
    # y = exp(-int a2/3) u : u''' + b1 u' + b0 u
    r = -a2 / 3
    d1 = F.D(r)
    b1 = 3 * d1 + 3 * r * r + 2 * a2 * r + a1
    b0 = F.D(d1) + 3 * r * d1 + r * r * r + a2 * (d1 + r * r) + a1 * r + a0
    if b0 * 2 - F.D(b1):
        return
    M, _ = TW.expint(F, a2, Rational(-1, 3), ctx)
    if M is None:
        return
    for v1, v2 in TW.normal_solutions(F, b1 / 4, ctx):
        yield [M * v1 ** 2, M * v1 * v2, M * v2 ** 2]


def integrating_factors(F, cs, ctx):
    """z with z L = d/dx M (adjoint equation: Lagrange; Ince, ch. V). For z = E with z'/z = r in the field, M = z N and N has coefficients in the
    field: n_(k-1) = c_k - n_k' - r n_k. Yields z and N"""
    n = len(cs) - 1
    adj = [F.zero] * (n + 1)
    for i in range(n + 1):                  # (-1)^i (c_i z)^(i)
        q = cs[i]
        for k in range(i, -1, -1):
            adj[k] = adj[k] + q * int((-1) ** i * sp.binomial(i, k))
            q = F.D(q) if k else q
    for z in TW.hom_ansatz(F, adj, ctx)[:2]:
        if ctx.clock():
            return
        r, N = z[1], [F.zero] * n
        N[n - 1] = cs[n]
        for k in range(n - 1, 0, -1):
            N[k - 1] = cs[k] - F.D(N[k]) - r * N[k]
        if not cs[0] - F.D(N[0]) - r * N[0]:
            yield z[0], [c.expr() for c in N]


def integrating_factor(F, cs, ctx, x, depth):
    """solutions of N y = 0 and of N y = 1/z"""
    if depth < 2:
        for z, N in integrating_factors(F, cs, ctx):
            s = solve_linear(N, 1 / z, x, (), ctx.clock, depth=depth + 1)
            if s is not None:
                yield list(s[0]) + [s[1]]


def by_adjoint(P, clock, depth):
    """L y = f as N y = (int z f dx + C)/z: (basis, particular) candidates"""
    if depth > 1:
        return
    for z, N in integrating_factors(P.F, P.cs, P.ctx):
        for I in P.ctx.integrate(sp.powsimp(sp.expand(z * P.rhsx)), P.x)[:2]:
            s = solve_linear(N, I / z, P.x, (), clock, depth=depth + 1)
            t = solve_linear(N, 1 / z, P.x, (), clock, depth=depth + 1) if s else None
            if t is not None:
                yield list(t[0]) + [t[1]], s[1]
                break


def reduce_order(F, cs, sols, ctx, x, test, depth):
    """y = y1 int u, order n-1 for u"""
    n = len(cs) - 1
    y1, r = sols[0]
    # L(y1 v)/y1 = sum_j v^(j) * sum_i C(i,j) c_i y1^(i-j)/y1
    d = [F.one]
    for i in range(n):
        d.append(F.D(d[-1]) + r * d[-1])
    new = []
    for j in range(1, n + 1):
        t = F.zero
        for i in range(j, n + 1):
            t = t + int(sp.binomial(i, j)) * cs[i] * d[i - j]
        new.append(t)
    known = []
    for (y, l) in sols[1:]:
        known.append(y)
    if n == 2:
        e, _ = TW.expint(F, new[0] / new[1], -1, ctx)
        if e is None:
            return
        for g in ctx.integrate(sp.powsimp(sp.powdenest(e, force=True)), x, 14):
            yield [y1, y1 * g]
        for g in arb_integral(F, e, x):
            yield [y1, y1 * g]
        return
    for us in hom(F, new, ctx, x, None, depth + 1):
        out = [y1]
        good = True
        for u in us:
            gs = ctx.integrate(sp.powsimp(sp.expand(u)), x, 10) or arb_integral(F, u, x)
            if not gs:
                good = False
                break
            out.append(y1 * gs[0])
        if good:
            yield out


def arb_integral(F, e, x):
    """an integral may stay when its integrand holds an arbitrary function"""
    if any(F.names[i][0] == 'f' for i in F.vidx) and any(isinstance(u, sp.core.function.AppliedUndef) and not u.func.__name__.startswith('sf_') for u in e.atoms(sp.Function)):
        return [sp.Integral(e, x)]
    return []


def particular(P, basis, clock):
    """a particular solution: linear ansatz, then variation of constants"""
    F, x = P.F, P.x
    if not P.rhs:
        yield S.Zero
        return
    try:
        y = constant.exponentials(P.csx, P.rhsx, x) if not P.B.arb else None
        if y is not None:
            yield y
    except (sp.PolynomialError, NotImplementedError, ArithmeticError, ValueError, TypeError, StopIteration):
        pass
    try:
        y = TW.particular_ansatz(F, P.cs, P.rhs, P.ctx)
        if y is not None:
            yield sp.expand(y.expr(False)) if len(y.n.to_dict()) < 12 and y.d.is_constant() else y.expr()
    except NoField:
        pass
    if clock():
        return
    n = P.n
    f = P.rhsx / P.csx[n]
    try:
        y = (constant.particular(P.csx, P.rhsx, x, lambda g: P.ctx.integrate(g, x, 8)) or constant.euler(P.csx, P.rhsx, x, lambda g: P.ctx.integrate(g, x, 8))) if not P.B.arb else None
    except (sp.PolynomialError, NotImplementedError, ZeroDivisionError, ValueError):
        y = None
    if y is not None:
        yield y
    if n == 1:
        for g in P.ctx.integrate(sp.powsimp(sp.expand(f / basis[0])), x, 14):
            yield basis[0] * g
        for g in arb_integral(F, f / basis[0], x):
            yield basis[0] * g
        return
    if any(b.atoms(*[SF[k] for k in ('heung', 'heunc', 'mathieuc', 'mathieus', 'hyp2f1', 'whittakerm', 'whittakerw', 'besselj', 'bessely', 'besseli', 'besselk', 'airyai', 'legendrep')]) or b.atoms(HYP) for b in basis):
        return
    M = sp.Matrix(n, n, lambda i, j: sp.diff(basis[j], x, i))
    W = sp.simplify(M.det())
    if W == 0:
        return
    tot = []
    for j in range(n):
        Mj = M.copy()
        for i in range(n):
            Mj[i, j] = f if i == n - 1 else 0
        w = sp.simplify(Mj.det() / W)
        w = sp.powsimp(sp.expand(w))
        gs = P.ctx.integrate(w, x, 14)
        if not gs:
            # term by term
            parts = []
            for t in sp.Add.make_args(w):
                g = P.ctx.integrate(t, x, 6)
                if not g:
                    parts = None
                    break
                parts.append(g[0])
            gs = [sp.Add(*parts)] if parts else arb_integral(F, w, x)
        if not gs or clock():
            return
        tot.append(gs)
    for combo in itertools.islice(itertools.product(*tot), 6):
        yield sp.Add(*[b * g for b, g in zip(basis, combo)])


def nice(b, x):
    """shorter form up to constant factors; tested again afterwards"""
    try:
        if b.has(sp.sin):
            b = b.replace(lambda u: u.is_Pow and u.base.is_Add and not u.exp.is_Integer, lambda u: TW.tidy_base(u.base) ** u.exp)
        c = sp.powsimp(sp.powdenest(sp.expand_power_base(b, force=True), force=True), force=True)
        return sp.Mul(*[a for a in sp.Mul.make_args(c) if a.has(x)]) if not c.is_Add else c
    except Exception:
        return b


def solve_linear(cs, rhs, x, funcs, clock, assume=None, depth=0):
    """(basis, particular, problem) or None; functions that end at an ordinary point are replaced by others (entire.py)"""
    r = _solve_linear(cs, rhs, x, funcs, clock, assume, depth)
    if r is None or depth or clock():
        return r
    from .entire import gammas, regular
    basis, part, P = r
    try:
        b = regular(basis, P.csx, x)
        if b and check(P, b, S.Zero, S.Zero, assume=assume):
            basis = b
        G = (SF['uppergamma'], SF['lowergamma'])
        if any(q.has(*G) for q in [part, *basis]):
            q = [gammas(t, x) if t.has(*G) else t for t in [part, *basis]]
            if None not in q and check(P, q[1:], q[0], P.rhsx, assume=assume):
                part, basis = q[0], q[1:]
        return basis, part, P
    except (ArithmeticError, ValueError, TypeError, NotImplementedError, AttributeError, sp.PolynomialError):
        pass
    return r


def _solve_linear(cs, rhs, x, funcs, clock, assume=None, depth=0):
    """(basis, particular) or None"""
    ctx = Ctx(clock)
    P = Problem(cs, rhs, x, funcs, ctx)
    F = P.F
    basis = None
    arb = bool(P.B.arb)

    def test(b):
        if arb:
            return check_arb(P, b)
        return check(P, b, S.Zero, S.Zero, assume=assume)
    fr = None
    if P.n >= 2 and not arb and P.n <= 6:
        pass
    gen = hom(F, P.cs, ctx, x, test, depth)
    tried = 0
    try:
        for b in gen:
            if len(b) != P.n:
                continue
            b2 = [nice(u, x) for u in b]
            got = b2 if b2 != b and test(b2) else (b if test(b) else None)
            if got is not None:
                basis = got if basis is None else basis
                if not P.rhs:
                    break
                for y in particular(P, got, clock):
                    if (check_arb(P, got, y) if arb else check(P, got, y, assume=assume)):
                        return got, y, P
                    if clock():
                        return None
                tried += 1
                if tried >= 3:
                    break
            if clock():
                break
    except (NoField, ZeroDivisionError) as e:
        if DEBUG:
            import traceback
            traceback.print_exc()
    if basis is None and not clock() and (P.B.trig or P.B.expb or P.B.powb):
        # half arguments: sin 2x in the equation, sin x in the solution
        try:
            P2 = Problem(cs, rhs, x, funcs, ctx, refine=2)
            s = TW.hom_ansatz(P2.F, P2.cs, ctx)
            gens = [[t[0] for t in s]] if len(s) == P.n else (reduce_order(P2.F, P2.cs, [(t[0], t[1]) for t in s], ctx, x, test, 0) if s else [])
            for b in gens:
                b = [nice(u, x) for u in b]
                if test(b):
                    basis = b
                    P = P2
                    F = P.F
                    break
        except (NoField, ZeroDivisionError):
            pass
    if basis is None and not arb and not clock():
        fr = fricas_solve(P.csx, P.rhsx, x, 14)
        if fr:
            b = [t for t in fr[1] if t is not None]
            if len(b) == P.n and test(b):
                basis = b
            elif b and len(b) < P.n and P.n == 2:
                pass
    if P.rhs and P.n > 1 and not arb and not clock():
        for b, y in by_adjoint(P, clock, depth):
            if test(b) and check(P, b, y, assume=assume):
                return b, y, P
    if basis is None:
        return None
    if not P.rhs:
        return basis, S.Zero, P
    zero = [S.Zero]
    cands = particular(P, basis, clock)
    for y in cands:
        if (check_arb(P, basis, y) if arb else check(P, basis, y, assume=assume)):
            return basis, y, P
        if clock():
            return None
    if fr is None and not arb and not clock():
        fr = fricas_solve(P.csx, P.rhsx, x, 14)
    if fr and fr[0] is not None and check(P, basis, fr[0]):
        return basis, fr[0], P
    return None
