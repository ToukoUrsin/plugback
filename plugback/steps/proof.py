"""The check that the reader sees: the finished answer, as text, is put into the problem. prove(problem, answer, clock) -> {"state", "say", "points"}

    state "checked"      the test passed at all points that could be used, and there were enough of them
          "not checked"  no such test, or not enough points, or it failed; say tells which
Equations: plugback/check.py (constants fitted to random starting data, 60 digits); where that gives no verdict, the answer is put in directly here.
Integrals: derivative of the answer against the integrand. Definite: against numerical integration. Numbers, not a proof; the sentence says so."""
import random
import re

import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

from .. import check
from .. import clock as ck
from .. import follow
from .. import lang
from ..nums import ERR, lam
from . import jumps, where
from .base import concrete, number, quadrature, real
from .read import texname

NEED, DIGITS = 8, 20


def state(ok, say, points=0, failed=False):
    """failed: a test was made and contradicts the answer; without it a "not checked" means that no test came to a result"""
    return {'state': 'checked' if ok else 'not checked', 'say': say, 'points': points, **({'failed': True} if failed else {})}


def agree(e, free, assume, keep_real=True, tries=60, digits=DIGITS):
    """e = 0 at random points of its letters, relative to the size of its terms: (good, bad)"""
    e = concrete(sp.sympify(e))
    if e.has(sp.DiracDelta):
        e = e.replace(sp.DiracDelta, lambda *a: sp.S.Zero)
    if e == 0:
        return 99, 0
    free = sorted(set(free) | e.free_symbols, key=str)
    f = lam(free, list(sp.Add.make_args(e)))
    good = bad = 0
    rng = random.Random(2026)
    for _ in range(tries):
        ck.check()
        env = [number(rng, rng.randrange(9)) + mp.mpf(rng.randrange(1, 10 ** 6)) / 10 ** 9 for _ in free]
        env = [abs(v) if assume.get(s.name) == 'positive' else v for s, v in zip(free, env)]
        try:
            with mp.workdps(45):
                v = [mp.mpmathify(t) for t in f(*env)]
                if any(not mp.isfinite(t) for t in v):
                    continue
                if keep_real and any(abs(mp.im(t)) > mp.mpf(10) ** -30 * (1 + abs(t)) for t in v):
                    continue
                ok = abs(sum(v)) <= mp.mpf(10) ** -digits * (sum(abs(t) for t in v) + mp.mpf(10) ** -20)
        except ERR:
            continue
        good, bad = good + bool(ok), bad + (not ok)
        if good >= 14:
            break
    return good, bad


def read(t, names=(), funcs=()):
    return real(lang.parse(t, tuple(names), tuple(funcs), heads='sympy'))


class Left:
    """integrals that are left in an answer: each becomes a function of which only the derivative is known"""
    def __init__(self, x):
        self.x, self.of, self.start, self.numbers = x, {}, {}, {}

    def out(self, e):
        def swap(t):
            if len(t.limits) != 1 or len(t.limits[0]) not in (1, 3):
                raise NotImplementedError
            s, *ab = t.limits[0]
            if ab and not (ab[1] == self.x and not ab[0].has(self.x) and s != self.x and not t.function.has(self.x)):
                if any(q.has(self.x) for q in ab) or t.function.has(self.x) and s != self.x:
                    raise NotImplementedError
                k = sp.Symbol('N_%d' % len(self.numbers), real=True)            # a fixed number
                self.numbers.setdefault(t, k)
                return self.numbers[t]
            if not ab and s != self.x:
                raise NotImplementedError
            h = self.out(t.function.xreplace({s: self.x}))
            for f, g in self.of.items():
                if g == h and self.start[f] == (ab[0] if ab else None):
                    return f(self.x)
            f = sp.Function('J_%d' % len(self.of), real=True)
            self.of[f], self.start[f] = h, ab[0] if ab else None
            return f(self.x)
        while e.has(sp.Integral):
            inner = [t for t in e.atoms(sp.Integral) if not t.function.has(sp.Integral)][0]
            e = e.xreplace({inner: swap(inner)})
        return e

    def back(self, e, keep=False):
        """derivatives by their integrands, the rest a letter"""
        for _ in range(6):
            ds = [d for d in e.atoms(sp.Derivative) if d.expr.func in self.of]
            if not ds:
                break
            for d in sorted(ds, key=lambda d: -d.derivative_count):
                e = e.xreplace({d: sp.diff(self.of[d.expr.func], self.x, int(d.derivative_count) - 1)})
            e = e.doit()
        return e if keep else e.xreplace({f(self.x): sp.Symbol(f.__name__ + '_', real=True) for f in self.of})


def direct(p, answer):
    """every solution is put into every equation; free constants get random values"""
    names = p.get('functions_wanted') or [p['function']]
    F, x = p.get('functions') or (), sp.Symbol(p['variable'], real=True)
    x0 = sp.Symbol(p['variable'])
    eqs = p.get('equations') or [p['equation']]
    total, forms = 0, []
    for s in answer['solutions']:
        if s['kind'] in ('implicit', 'parametric') and len(names) == 1 and not F and ('relation' in s or 'x' in s):
            r = curve(p, s, x)
            if r['state'] != 'checked':
                return r
            total += r['points']
            continue
        v = {names[0]: s['y']} if 'y' in s and s['kind'] == 'explicit' else s.get('values')
        if s['kind'] != 'explicit' or not v:
            return state(False, 'There is no direct test for an answer of this form.')
        sub = {n: read(v[n], names, F) for n in names}
        left = Left(x)
        forms.append(left)
        sub = {n: left.out(e) for n, e in sub.items()}
        for e in eqs:
            e = lang.parse(e, tuple(names), tuple(F), heads='sympy').xreplace({x0: x})
            e = real(e.xreplace({sp.Function(n)(x): sp.Function(n, real=True)(x) for n in names}))
            for n in names:
                e = e.subs(sp.Function(n, real=True)(x), sub[n])
            e = left.back(e.doit())
            if e.has(sp.Derivative) and any(d.expr.func.__name__ in names for d in e.atoms(sp.Derivative) if isinstance(d.expr, AppliedUndef)):
                return state(False, 'The derivative of the answer could not be formed.')
            good, bad = agree(e, [x], p.get('assume') or {})
            if good + bad < NEED and not bad:
                g2, b2 = agree(e, [x], p.get('assume') or {}, keep_real=False)
                good, bad = max(good, g2), b2
            if bad and good >= NEED and good > 2 * bad:
                return state(False, 'Put into the equation, the answer fits at %d random points and not at %d others: it holds only in part.' % (good, bad), good, True)
            if bad:
                return state(False, 'Put into the equation at random points, the two sides do not agree.', good, True)
            if good < NEED:
                return state(False, 'Too few points (%d) could be tested.' % good, good)
            total += good
    return state(True, 'The answer was put into the equation at %s random points with random constants: both sides agree to %d digits.%s' %
                 ('more than 50' if total > 50 else total, DIGITS, ' An integral that is left in the answer was not worked out; the test used only its derivative.' if any(t.of for t in forms) else ''), total)


def curve(p, s, x):
    """first order: a curve F(x, y) = C, or x and y as functions of a parameter; its slope goes into the equation"""
    n, y, P, q = p['function'], sp.Symbol('_y', real=True), sp.Symbol('_slope', real=True), sp.Symbol('_p', real=True)
    F = sp.Function(n, real=True)(x)
    e = real(lang.parse(p['equation'], (n,), heads='sympy').xreplace({sp.Symbol(x.name): x})).xreplace({sp.Function(n)(x): F})
    if (p.get('order') or 1) != 1 or s['kind'] == 'implicit' and len(re.findall(r'\bC\d+\b', s['relation'])) != 1:
        return on_curve(p, s, x, n) if s['kind'] == 'implicit' else state(False, 'There is no direct test for an answer of this form.')
    e = e.xreplace({sp.Derivative(F, x): P}).xreplace({F: y})
    if s['kind'] == 'implicit':
        r = read(s['relation'], (n,)).xreplace({sp.Function(n, real=True)(x): y}).xreplace({sp.Function(n)(x): y})
        C = [c for c in r.free_symbols if c.name.startswith('C') and c.name[1:].isdigit()]
        if len(C) > 1 or C and sp.diff(r, C[0]).free_symbols & {x, y, C[0]}:
            return on_curve(p, s, x, n)
        e = e.subs(P, -sp.diff(r, x) / sp.diff(r, y))
        free = [x, y]
    else:
        X, Y = read(s['x'], (n,)), read(s['y'], (n,))
        e = e.subs({P: sp.diff(Y, q) / sp.diff(X, q), x: X, y: Y}, simultaneous=True)
        free = [q]
    good, bad = agree(e, free, p.get('assume') or {})
    if bad:
        return state(False, 'Put into the equation at random points, the answer does not fit everywhere.', good, True)
    if good < NEED:
        return state(False, 'Too few points (%d) could be tested.' % good, good)
    return state(True, '', good)


def on_curve(p, s, x, n):
    """F(x, y, C1, ..) = 0 in general: x and the constants at random, y from F = 0 by Newton's method, its derivatives by implicit differentiation"""
    y, F, k = sp.Symbol('_y', real=True), sp.Function(n, real=True)(x), p.get('order') or 1
    D = [sp.Symbol('_d%d' % i, real=True) for i in range(k + 1)]
    e = real(lang.parse(p['equation'], (n,), heads='sympy').xreplace({sp.Symbol(x.name): x})).xreplace({sp.Function(n)(x): F})
    for i in range(k, 0, -1):
        e = e.xreplace({sp.Derivative(F, (x, i)) if i > 1 else sp.Derivative(F, x): D[i]})
    e = e.xreplace({F: y})
    r = read(s['relation'], (n,)).xreplace({F: y}).xreplace({sp.Function(n)(x): y})
    if e.atoms(AppliedUndef) or r.atoms(AppliedUndef) or r.has(sp.Integral) or r.count_ops() > 400:
        return state(False, 'There is no direct test for an answer of this form.')
    ds, d = [], -sp.diff(r, x) / sp.diff(r, y)
    for i in range(k):
        ds.append(d)
        d = sp.diff(d, x) + sp.diff(d, y) * ds[0]
    free = sorted((r.free_symbols | e.free_symbols) - {y} - set(D), key=str)
    R, dR, E = lam([y] + free, r), lam([y] + free, sp.diff(r, y)), lam([y] + free, list(sp.Add.make_args(sp.expand(e.subs({D[i + 1]: t for i, t in enumerate(ds)})))))
    rng, good, bad = random.Random(4), 0, 0
    for _ in range(120):
        ck.check()
        env = [number(rng, rng.randrange(9)) for _ in free]
        env = [abs(v) if (p.get('assume') or {}).get(q.name) == 'positive' else v for q, v in zip(free, env)]
        try:
            with mp.workdps(40):
                z = number(rng, rng.randrange(9))
                for _ in range(60):
                    h = R(z, *env) / dR(z, *env)
                    z -= h
                    if abs(mp.im(z)) > 1e-25 or abs(z) > 1e6:
                        raise ValueError
                    if abs(h) < mp.mpf(10) ** -34 * (1 + abs(z)):
                        break
                else:
                    continue
                v = [mp.mpmathify(t) for t in E(mp.re(z), *env)]
                if any(not mp.isfinite(t) or abs(mp.im(t)) > 1e-20 * (1 + abs(t)) for t in v):
                    continue
                ok = abs(sum(v)) <= mp.mpf(10) ** -DIGITS * sum(abs(t) for t in v)
        except ERR:
            continue
        good, bad = good + bool(ok), bad + (not ok)
        if good >= 14:
            break
    if bad:
        return state(False, 'Put into the equation at random points, the answer fits at %d and not at %d.' % (good, bad), good, True)
    if good < NEED:
        return state(False, 'Too few points (%d) could be tested.' % good, good)
    return state(True, '', good)


def several(p, answer, clock):
    """more than one solution for the same start values: each is tested by itself"""
    n, r, some = len(answer['solutions']), None, []
    for i, s in enumerate(answer['solutions']):
        r = equation(p, {**answer, 'solutions': [s]}, ck.Clock(max(1.5, clock.left() / (n - i))))
        r.pop('ends', None)
        some.append(r)
        if r['state'] != 'checked':
            return {**r, 'say': 'Solution %d of %d: ' % (i + 1, n) + r['say']}
    return {**r, 'points': sum(q['points'] for q in some), 'say': 'Each of the %d solutions was tested by itself. ' % n + r['say'], 'several': n}


def lettered(p, answer, part, clock):
    """an answer that holds for some values of the letters: tested with numbers that fit the condition"""
    if p.get('conditions') and len(answer['solutions']) == 1:
        q = over_jumps(p, part[0], clock)
        if q:
            return q if q['state'] != 'checked' else {**q, 'say': q['say'].replace('random values of the letters', 'values of the letters that fit the condition')}
    m = [re.fullmatch(r'(\w+) ([<>]) 0', c) for s in part for c in s['valid_when'].split(' and ')]
    if not all(m):
        return state(False, 'For the letters in this range the answer could not be tested.')
    ass = {**(p.get('assume') or {}), **{t.group(1): 'positive' if t.group(2) == '>' else 'negative' for t in m}}
    return equation({**p, 'assume': ass}, {**answer, 'solutions': [{k: v for k, v in s.items() if k != 'valid_when'} for s in answer['solutions']]}, clock)


def everywhere(p, answer):
    """a general answer of an equation with jumps, with random constants, against numerical solutions that start again behind every jump; None: no such case or no result"""
    s = answer['solutions'][0]
    if p.get('conditions') or p['type'] == 'system' or len(answer['solutions']) != 1 or len(set(re.findall(r'\bC\d+\b', str(s.get('y'))))) != (p.get('order') or 1):
        return None
    try:
        r = jumps.follow_all(p, s, ck.Clock(5), general=True)
    except (*ERR, NotImplementedError, AttributeError, KeyError, NameError, check.Untestable, lang.ParseError):
        return None
    if r and r['state'] == 'true' and r['whole']:
        return state(True, 'With random constants the answer was compared with numerical solutions that stop at every jump of the equation and start again behind it, up to %d away on both sides%s: it follows them all the way.' % (follow.REACH, ' or until their numbers get too large to compare' if r.get('large') else ''), NEED)
    return None


def equation(p, answer, clock):
    if p.get('conditions') and p['type'] != 'system' and len(answer['solutions']) > 1:
        return several(p, answer, clock)
    part = [s for s in answer['solutions'] if s.get('valid_when')]
    if part and p['type'] != 'system' and all(where.of_letters(p, s['valid_when']) for s in part):
        return lettered(p, answer, part, clock)
    if part and p['type'] != 'system':
        r = None
        for s in part:                                      # the stated piece or range is tested as such
            r = where.piece(p, s, clock) if p.get('conditions') and where.bounds(s['valid_when'], p['variable']) else where.region(p, s, clock)
            if r is None or r['state'] != 'checked':
                return r or state(False, 'Where exactly the answer holds could not be tested.')
            b = where.bounds(s['valid_when'], p['variable'])
            if p.get('conditions') and b:
                q = over_jumps(p, s, clock, *(None if v is None else float(sp.N(v)) for v in b))
                if q and q['state'] != 'checked':
                    return q
        if p.get('conditions') and not where.bounds(part[0]['valid_when'], p['variable']) and start(p, answer) is not True:
            return state(False, 'The equation holds in this range, but the start values could not be tested.')
        return r
    ends = {}
    q = over_jumps(p, answer['solutions'][0], clock) if p.get('conditions') and len(answer['solutions']) == 1 else None
    if q and q.get('failed'):
        return q
    with where.watched(ends):
        j = check.judge(p, answer, ck.Clock(min(9, max(1, clock.left() * .6))))
    if j.startswith('wrong') and re.search(r': -?\d[\d.]*e\+(1[2-9]|[2-9]\d|\d{3,}) not', j):
        j = 'untested: numbers too large'                       # e^(x^2/2) erf(x) far from 0: more digits are lost than were carried
    if q:                                                       # the equation jumps in reach: only the test that starts again there counts
        return q if not j.startswith('wrong') or q['state'] != 'checked' else state(False, 'Two tests disagree about this answer.')
    q = None if j.startswith('wrong') else everywhere(p, answer)
    if q:
        return q
    if j == 'right':
        if p.get('conditions'):
            return {**state(True, 'The answer was compared with a numerical solution, step by step from the start to both sides, up to %d away or to where the solution ends: it follows it all the way.' % follow.REACH, NEED), 'ends': ends}
        return state(True, 'The answer was put into the equation at random points, with its constants fitted to random starting values: everything agrees to more than %d digits.' % DIGITS + jump(p, answer), NEED)
    r = direct(p, answer)
    if r['state'] == 'checked':
        if j.startswith('wrong'):
            return state(False, 'Two tests disagree about this answer.', r['points'])
        r['say'] += ' Whether these are all solutions was not tested.' if not p.get('conditions') else ''
        if p.get('conditions'):
            s = start(p, answer)
            if s is not True:
                return state(False, 'The equation holds, but the start values could not be tested.' if s is None else 'The equation holds, but the start values do not fit.', failed=s is False)
            if may_jump(p, answer):
                return state(False, 'The equation and the start values hold, but it could not be tested whether the answer stays on one solution all the way.', r['points'])
            r['say'] += ' The start values hold too.'
        return r
    if j.startswith('wrong'):
        return state(False, 'Put into the equation at random points, the answer does not fit everywhere.', failed=True)
    if j.startswith('incomplete'):
        return state(False, 'The test found no error, but it did not reach a clear result.')
    return r


def over_jumps(p, s, clock, lo=None, hi=None):
    """the verdict of jumps.py in words; None when the equation has no jump in reach"""
    v = p['variable']
    try:
        r = jumps.follow_all(p, s, ck.Clock(min(6, max(1.5, clock.left() * .5))), lo=lo, hi=hi)
    except (*ERR, NotImplementedError, AttributeError, KeyError, NameError, check.Untestable, lang.ParseError):
        r = {'state': 'open'} if re.search(r'\b(sign|floor|ceiling|piecewise|heaviside)\(', p['equation']) else None
    if r is None:
        return None
    place = lambda t: '$%s = %s$' % (texname(v), where.short(where.exact(None, t, sp.Symbol(v, real=True)))[1])
    if r['state'] == 'open':
        return state(False, 'The equation jumps at some places, and following the answer over them did not come to a result.')
    if r['state'] == 'false':
        if r['kind'] == 'start':
            return state(False, 'The start values do not fit.', failed=True)
        return state(False, ('The equation jumps at %s. The solution goes on there, but behind it the answer is another one.' if r.get('after') else 'Compared with a numerical solution, the answer leaves it near %s.') % place(r['at']), failed=True)
    J = [t for t in r['jumps'] if r['lo'] < t < r['hi']]
    some = ' at ' + ' and '.join(place(t) for t in J) if 0 < len(J) < 3 and not r['letters'] else ' at %d places' % len(J) if J and not r['letters'] else ''
    how = 'The equation jumps%s. The answer was compared with a numerical solution that stops at every jump and starts again behind it' % some if J or r['letters'] else 'The answer was compared with a numerical solution, step by step'
    if r['whole']:
        far = ', up to %d away on both sides' % follow.REACH if lo is None and hi is None else ' on the whole piece'
        far += ' or until its numbers get too large or too small to compare' if r.get('large') else ''
        return state(True, how + far + ': it follows it all the way.' + (' Tested with random values of the letters.' if r['letters'] else '') + (' Near %s the equation does not fix how the solution goes on; the answer is one way that solves it.' % ' and '.join(r'$%s \approx %.3g$' % (texname(v), t) for t in r['crossed'][:3]) if r.get('crossed') else ''), NEED)
    return {**state(True, '%s. This could be done from %s to %s; beyond these places nothing was tested.' % (how, place(r['lo']), place(r['hi'])), NEED), 'upto': [r['lo'], r['hi']]}


def may_jump(p, answer):
    """a function of the variable that can jump or end at a point where the equation goes on"""
    names, x = p.get('functions_wanted') or [p['function']], sp.Symbol(p['variable'])
    s = answer['solutions'][0]
    for t in list((s.get('values') or {}).values()) + [s[k] for k in ('y', 'relation') if k in s]:
        e = lang.parse(t, tuple(names), tuple(p.get('functions') or ()), heads='sympy')
        for f in sp.preorder_traversal(e):
            if f.has(x) and (f.is_Pow and not isinstance(f, sp.exp) and not f.exp.is_Integer or f.is_Function and not isinstance(f, (sp.exp, sp.sin, sp.cos, sp.sinh, sp.cosh, sp.tanh, sp.erf, sp.tan, sp.cot, sp.sec, sp.csc, AppliedUndef))):
                return True
    return False


def jump(p, answer):
    """a sentence when a part of a general answer jumps at a point where the equation is regular"""
    if p.get('type') == 'system' or p.get('functions'):
        return ''
    for s in answer['solutions']:
        try:
            r = jumps.follow_all(p, s, ck.Clock(3), general=True)
        except (*ERR, NotImplementedError, AttributeError, KeyError, NameError, check.Untestable, lang.ParseError):
            r = None
        if r and r['state'] == 'false' and r.get('after'):
            return ' The equation jumps at some places, and the answer jumps there although the solution goes on: on the other side the constant has another value.'
        t = str(s.get('y') or s.get('relation') or '')
        if re.search(r'\b(atan|atan2|acot|floor|sign|abs|piecewise|asin|acos)\(', t):
            r = follow.along(p, s, 1.5, general=True, draws=2)
            if r.state == 'false' and r.kind == 'value' and r.at:
                return ' The answer jumps%s although the solution goes on there: on the other side the constant has another value.' % (' near %s = %.4g' % (p['variable'], r.at[0]) if s['kind'] == 'explicit' else ' at some points')
    return ''


def start(p, answer):
    names = p.get('functions_wanted') or [p['function']]
    s, x = answer['solutions'][0], sp.Symbol(p['variable'], real=True)
    if s['kind'] == 'implicit' and 'relation' in s and len(p['conditions']) == 1:
        m = re.match(r'\s*\w+\((.*)\)\s*=\s*(.*)$', p['conditions'][0])
        r = read(s['relation'], names).subs(sp.Function(names[0], real=True)(x), read(m.group(2))).subs(sp.Function(names[0])(x), read(m.group(2))).subs(x, read(m.group(1)))
        good, bad = agree(r, [], p.get('assume') or {}, keep_real=False)
        return False if bad else True if good else None
    v = {names[0]: s['y']} if s['kind'] == 'explicit' and 'y' in s else s.get('values')
    if not v:
        return None
    for t in p['conditions']:
        m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t)
        n, k = (m.group(2), int(m.group(1) or 1)) if m.group(2) else (m.group(3), 0)
        left, x0 = Left(x), read(m.group(4))
        e = left.out(read(v[n], names, p.get('functions') or ()))
        e = left.back(sp.diff(e, x, k), keep=True)
        for f, a in left.start.items():                         # an integral from the start is 0 there; others are not known
            if a is not None and sp.simplify(a - x0) == 0:
                e = e.xreplace({f(x): sp.S.Zero})
        if any(e.has(f) for f in left.of):
            return None
        e = e.subs(x, x0) - read(m.group(5))
        if e.has(sp.S.NaN, sp.S.ComplexInfinity):
            return None
        good, bad = agree(e, [], p.get('assume') or {}, keep_real=False)
        if bad:
            return False
        if good < 1:
            return None
    return True


def integral(p, answer):
    x = sp.Symbol(p['variable'], real=True)
    F, f = read(answer['F'], (), p.get('functions') or ()), read(p['integrand'], (), p.get('functions') or ())
    left = Left(x)
    e = left.back(sp.diff(left.out(F), x).doit()) - f
    good, bad = agree(e, [x], p.get('assume') or {})
    kind = ''
    if good < NEED and not bad:
        good, bad = agree(e, [x], p.get('assume') or {}, keep_real=False)
        kind = ' (with complex values)'
    if bad:
        return state(False, 'The derivative of the answer agrees with the integrand at %d random points and not at %d.' % (good, bad), good, True)
    if good < NEED:
        return state(False, 'Too few points (%d) could be tested.' % good, good)
    return state(True, 'The derivative of the answer was compared with the integrand at %s random points%s: equal to %d digits.' % (good if good < 99 else 'many', kind, DIGITS) if good < 99 else
                 'The derivative of the answer is exactly the integrand.', good)


def definite(p, answer):
    x = sp.Symbol(p['variable'], real=True)
    f, a, b, v = read(p['integrand']), read(p['lower']), read(p['upper']), read(answer['value'])
    letters = sorted(s.name for s in (f.free_symbols | a.free_symbols | b.free_symbols) - {x})
    big = bool((a.free_symbols | b.free_symbols) - {x})
    ds = answer.get('draws') or (where.draws(letters, p.get('assume'), answer.get('valid_when'), big=big, count=6 if big else 5) if letters else None)
    if letters and not ds:
        return state(False, 'No values of the letters were found that fit the condition, so nothing could be tested.')
    try:
        used = []
        ok = quadrature(f, x, a, b, v, 12, ds, used)
        if ok and ds and used:
            ds = used                                       # only numbers with a result are named
    except (*ERR, NotImplementedError):
        ok = None
    if ok is None:                                          # hard ones: the engine's quadrature, which knows none of its rules, cuts at corners and follows waves
        from ..integ import _quad as Q
        from ..integ import definite as D
        y = sp.Symbol(p['variable'])
        g, l, h, w = (lang.parse(str(t), heads='sympy') for t in (p['integrand'], p['lower'], p['upper'], answer['value']))
        N = D.Names((g.free_symbols | l.free_symbols | h.free_symbols) - {y}, p.get('assume') or {})
        J, seen = D.Job(y, N, ck.Clock(8), p.get('assume') or {}), []
        from flint import fmpq
        for env in [{sp.Symbol(n): fmpq(q.numerator, q.denominator) for n, q in e.items()} for e in ds] if ds else N.pos:
            try:
                seen.append(J.agrees(w, g, l, h, env))
            except (Q.NoNumber, Q.Diverges, *ERR, NotImplementedError, AttributeError, KeyError):
                seen.append(None)
        ok = False if False in seen else True if seen and True in seen and seen.count(None) <= len(seen) // 2 else None
    n = ' Tested with %s.' % where.tried(ds, ' that fit the condition' if answer.get('valid_when') or answer.get('draws') else '') if letters else ''
    if ok and len(letters) > 1 and v.has(sp.Piecewise):        # borders between the cases have no width and are easily forgotten
        from fractions import Fraction as Fr
        odd = []
        for i, q in enumerate(letters):
            for r in letters[i + 1:] + [t for t in (a, b) if t.is_number and t.is_finite]:
                e = {n: Fr(173 + 60 * j, 101) for j, n in enumerate(letters)}
                e[q] = e[r] if isinstance(r, str) else Fr(str(sp.nsimplify(r).limit_denominator(1000)) if r.is_Rational else str(round(float(r), 9)))
                try:
                    if quadrature(f, x, a, b, v, 12, [e]) is False:
                        odd.append('$%s = %s$' % (q, r))
                except (*ERR, NotImplementedError):
                    pass
        n += ' But not for %s: there the formula gives another value.' % ' and '.join(odd) if odd else ''
    if ok:
        return state(True, 'The value was compared with a numerical integration that knows nothing of the way it was found: equal to at least 8 digits.' + n, 1)
    if ok is False:
        return state(False, 'A numerical integration gives another value.', failed=True)
    return state(False, 'A numerical integration for comparison did not settle.')


def prove(problem, answer, clock):
    try:
        with ck.limit(max(1, clock.left()), ck.Timeout):
            k = problem.get('type')
            return integral(problem, answer) if k == 'integral' else definite(problem, answer) if k == 'definite' else equation(problem, answer, clock)
    except ck.Timeout:
        return state(False, 'The time was over before the test came to an end.')
    except (SyntaxError, TypeError, ValueError, KeyError, NameError, AttributeError, IndexError, NotImplementedError, RecursionError, ArithmeticError, sp.PolynomialError) as e:
        return state(False, 'The test could not be made (%s).' % type(e).__name__)
