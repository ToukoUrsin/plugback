"""The one function behind the page and the agent tool:

    ask(text, start=None, seconds=30, steps=True, tell=None) -> dict that json can write

    status    "answer" | "none" | "refused" | "stopped" | "diverges" (an integral without a finite value) | "no solution" (values that nothing fits);
              the last two have "say" and "check" like an answer: they were tested, or they say that they were not
    input     {"tex", "notes", "problem", "doubt", "choices"}  how the text was understood; doubt: a likely reading, not a sure one; choices: [(meaning, text)] for the others
    choices   with "refused": the texts to choose from, [(meaning, text)]
    answer    {"form", "tex": [..], "text": [..]}               form: explicit, implicit, parametric, antiderivative, value
              valid_when: {"text", "tex", "kind", "say"} when it holds only on a piece, in a range, or for some values of the letters
              exists: {"lo", "hi", "tex", "say"} when the solution of a start-value problem ends somewhere (measured, up to 14 away)
              unfinished: true when an integral is left
              each: [{tex, text, valid_when}] when several solutions fit the same start values; hint: what the engine adds, untested
    solved    the same solved for the unknown, when the steps got that far (tested like the answer)
    check     {"state": "checked" | "not checked", "say", "failed", "upto"}      failed: a test contradicts the answer; else no test came to a result; upto: [from, to] when only that far
    method    {"name", "say"}
    steps     {"full": bool, "list": [{"say", "lines"}], "why"}
    tried     [..] when there is no answer
    seconds   {"solve", "check", "steps"}
    engine    the form the engine itself gave, when the end of the steps is shown instead because it is simpler (tested the same way)
tell(part, dict) is called as soon as a part is ready (a page shows the answer before the steps)."""
import re
import time

import mpmath as mp
import sympy as sp

from .. import clock as ck
from .. import follow, integ, lang
from . import read as reader
from . import where
from .base import real, tidy
from .first import sides
from .explain import explain
from ..nums import ERR, lam
from .proof import prove, state
from .tex import tex

FAULTS = (*ERR, AttributeError, KeyError, IndexError, NameError, NotImplementedError, RecursionError, AssertionError, sp.PolynomialError, lang.ParseError, lang.Unprintable)
# What a part of the engine can do, not a story of what it did here: that is not known in detail.
PARTS = {
    'linear': ('linear equations', 'Found by the part of the program for linear equations. It knows the formula for first order, changes of variables that lead to equations with known solutions, and ways to one solution for the right side.'),
    'order2': ('symmetries and first integrals', 'Found by the part for nonlinear equations of higher order. It looks for quantities that stay constant along the solutions and for changes of variables that leave the equation as it is, and lowers the order with them.'),
    'symmetry': ('symmetry', 'Found by the part that looks for changes of the variables that leave the equation as it is, and for curves that no solution crosses. In fitting coordinates such an equation becomes a plain integral.'),
    'classes': ('known classes', 'Found by the part that compares the equation with classes that can be solved: separable after a change of variables, Riccati, Abel, Chini, exact.')}
PARTS.update({
    'pieces': ('piece by piece', 'The equation has jumps or corners. It was solved on each piece between them, and the pieces were joined so that the solution goes on without a jump.'),
    'constant': ('a constant solution', 'The start value belongs to a solution that never changes; this was seen by putting it in.'),
    'square': ('lower order', 'The equation was brought to a lower order, in which the start values already fix the constant.'),
    'lower': ('lower order', 'The equation was brought to a lower order, in which the start values already fix the constant.'),
    'piece': ('on a piece', 'The answer found holds only on a piece around the start value.')})
STAGES = {'darboux': ('invariant curves', 'Found from curves that no solution crosses; they give an integrating factor (method of Darboux).'),
          'affine': ('symmetry', 'Found from a change of variables, linear in both, that leaves the equation as it is. In fitting coordinates the equation becomes a plain integral.'),
          'linear2': ('second-order linear equation', 'The equation is of Riccati type. It was turned into a linear equation of second order.'),
          'swapped': ('exchange of the variables', 'Found by solving for the inverse function: the variable as a function of the unknown.')}
INTEG = {'field': ('algebraic reduction', 'Found by the rules for fractions in x and a few functions of x: repeated factors are divided off, logarithms come from the residues (methods of Hermite, Rothstein and Trager).'),
         'exponentials': ('exponentials', 'Found by the rules for sums of exponentials times simpler factors: the unknown factors come from comparing coefficients.'),
         'substitution': ('substitution', 'Found after a substitution that made the integrand simpler.'),
         'terms': ('term by term', 'The integrand was split into terms and each was integrated by itself.'),
         'constant': ('constant integrand', 'The integrand does not hold the variable.'),
         'algebraic': ('roots', 'Found by the rules for integrands with roots: a substitution that removes them, or an answer built from the root and logarithms.')}
SPECIAL = ('special functions', 'The answer needs a function that is itself defined by an integral or a series.')


# ---------------------------------------------------------------- the answer as it is shown
def tree(t, p):
    names = tuple(p.get('functions_wanted') or ([p['function']] if 'function' in p else []))
    e = lang.parse(t, names, tuple(p.get('functions') or ()), heads='sympy')
    x, m = sp.Symbol(p['variable']), {}
    r = sp.Symbol(p['variable'], real=True)
    for n in names:
        e = e.xreplace({sp.Function(n)(x): sp.Function(n, real=True)(r)})
    return real(e.xreplace(m))


def put(p, e):
    h = {n: p['variable'] for n in (p.get('functions_wanted') or ([p['function']] if 'function' in p else []))}
    return tex(e, h)


def shown(p, answer):
    """{"form", "tex", "text"} of an answer"""
    k = p['type']
    if k == 'integral':
        return {'form': 'antiderivative', 'tex': [put(p, tree(answer['F'], p)) + ' + C'], 'text': [answer['F']]}
    if k == 'definite':
        e = tree(answer['value'], p)
        t = put(p, e)
        o = {'form': 'value', 'tex': [t], 'text': [answer['value']]}
        if e.is_number and not e.is_Integer:
            o['number'] = str(sp.N(e, 12))
        return o
    T, X, form = [], [], None
    for s in answer['solutions']:
        form = form or s['kind']
        if s['kind'] == 'explicit' and 'values' in s:
            for n in p['functions_wanted']:
                T.append('%s = %s' % (reader.texname(n), put(p, tree(s['values'][n], p))))
                X.append('%s(%s) = %s' % (n, p['variable'], s['values'][n]))
        elif s['kind'] == 'explicit':
            T.append('%s = %s' % (reader.texname(p['function']), put(p, tree(s['y'], p))))
            X.append('%s(%s) = %s' % (p['function'], p['variable'], s['y']))
        elif s['kind'] == 'implicit':
            for r in [s['relation']] if 'relation' in s else s['relations']:
                e = tree(r, p)
                C = [c for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)]
                a = e.coeff(C[0], 1) if len(C) == 1 and e.is_Add else None
                if a is not None and a.is_number and a != 0 and not (e - a * C[0]).has(C[0]):
                    y = sp.Function(p['function'], real=True)(sp.Symbol(p['variable'], real=True)) if 'function' in p else None
                    g = -(e - a * C[0]) / a
                    u, v = sides(g, y) if y is not None else (g, 0)
                    T.append('%s = %s' % (put(p, u), put(p, v + C[0])))
                else:
                    T.append('%s = 0' % put(p, e))
                X.append('%s = 0' % r)
        else:
            q = [tree(s[c], p) for c in ('x', 'y')]
            T.append(r'%s = %s,\quad %s = %s' % (reader.texname(p['variable']), put(p, q[0]), reader.texname(p['function']), put(p, q[1])))
            X.append('%s = %s, %s = %s' % (p['variable'], s['x'], p['function'], s['y']))
    return {'form': form, 'tex': T, 'text': X}


def real_form(p, answer):
    """C1*exp(I*t) + C2*exp(-I*t) -> C1*cos(t) + C2*sin(t), for a real equation; None when it does not apply"""
    s = answer['solutions'][0]
    raw = s.get('values') or ({p['function']: s['y']} if 'y' in s else None)
    if len(answer['solutions']) != 1 or s['kind'] != 'explicit' or not raw or not any(re.search(r'\bI\b', t) for t in raw.values()):
        return None
    if any(re.search(r'\bI\b', t) for t in p.get('equations') or [p['equation']]):
        return None
    x = sp.Symbol(p['variable'], real=True)
    pos = sp.Symbol('_x', positive=True)
    E = {n: sp.expand(tree(t, p)).subs(x, pos) for n, t in raw.items()}
    C = sorted({c for e in E.values() for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)}, key=lambda c: int(c.name[1:]))
    if any(e.diff(c).has(*C) for e in E.values() for c in C):
        return None

    def cut(e):
        e = e.replace(lambda t: t.is_Pow and t.exp.has(sp.I), lambda t: sp.exp(sp.expand(t.exp * sp.log(t.base))))
        a, b = sp.expand(e, complex=True).as_real_imag()
        return sp.simplify(a), sp.simplify(b)
    names = list(E)
    B = []
    for c in C:
        r = [cut(sp.simplify(E[n].diff(c))) for n in names]
        B += [[a for a, _ in r], [b for _, b in r]]
    P = [cut(E[n].subs({c: 0 for c in C}))[0] for n in names]
    if any(t.has(sp.re, sp.im, sp.I, sp.arg) for v in B + [P] for t in v):
        return None
    keep, rows = [], []
    letters = sorted(set().union(*[t.free_symbols for v in B for t in v]) - {pos}, key=str)
    env = {q: sp.Rational(37 + 11 * i, 29) for i, q in enumerate(letters)}
    for v in B:
        row = [sp.N(t.subs(env).subs(pos, z), 30) for t in v for z in (sp.Rational(3, 7), sp.Rational(11, 10), sp.Rational(9, 5), sp.Rational(5, 2), sp.Rational(23, 7))]
        if sp.Matrix(rows + [row]).rank(iszerofunc=lambda t: abs(t) < 1e-15) > len(rows):
            rows.append(row)
            keep.append([-t for t in v] if all(t.could_extract_minus_sign() or t == 0 for t in v) else v)
    if len(keep) != len(C):
        return None
    V = {n: sum((c * v[i] for c, v in zip(C, keep)), sp.S.Zero) + P[i] for i, n in enumerate(names)}
    V = {n: lang.show(e.subs(pos, x)) for n, e in V.items()}
    return {'solutions': [{'kind': 'explicit', 'values': V} if 'values' in s else {'kind': 'explicit', 'y': V[names[0]]}]}


# ---------------------------------------------------------------- solving
def equation(p, seconds, trace):
    from ..solve import solve
    q, extra = p, None
    n = sum_order(p)
    if p.get('conditions') and p['type'] != 'system' and len(p['conditions']) < n:
        q = {k: v for k, v in p.items() if k != 'conditions'}
        q['type'], extra = 'ode', p['conditions']
    a = solve(q, seconds, {'fricas': False, 'trace': trace})
    if not a and not any(t.get('result') == 'no solution' for t in trace):
        try:
            a = open_integral(q)
        except NoValue as e:
            trace.append({'part': 'linear', 'result': 'no solution', 'seconds': 0.0, 'note': '', 'integral': e.args})
            return q, None, extra
        if a:
            trace.append({'part': 'linear', 'result': 'answer', 'seconds': 0.0, 'note': 'an integral is left'})
    return q, a, extra


class NoValue(Exception):
    """the integral from the start value has no finite value: args are the integrand, its letter and the place"""


def open_integral(p):
    """a linear equation of order one down to its integral, when that integral is not found: y = exp(P) (C1 + int f exp(-P)); not a finished solution"""
    from ..linear import solve as LS
    if p['type'] == 'system' or sum_order(p) != 1 or p.get('functions'):
        return None
    try:
        q = LS.get_linear(p)
        if q is None:
            return None
        (a, b), f, x, _ = q
        a, b, f = [lang.translate(t, 'sympy') for t in (a, b, f)]
        with ck.limit(4, ck.Timeout):
            P = sp.integrate(sp.cancel(sp.together(-a / b)), x)
            if P.has(sp.Integral, sp.I, sp.Piecewise) or f == 0:
                return None
            s = sp.Symbol('s' if x.name != 's' else 't')
            g = sp.simplify(f / b * sp.exp(-P))
            if g.has(sp.Piecewise, sp.Abs) and not f.has(sp.Piecewise, sp.Abs):
                g = f / b * sp.exp(-P)                              # sign(t - 2) stays what it is
            cs = p.get('conditions') or []
            if cs:
                m = re.fullmatch(r'\s*\w+\((.*)\)\s*=\s*(.*)', cs[0])
                if len(cs) != 1 or not m:
                    return None
                x0, y0 = [lang.parse(m.group(i), heads='sympy') for i in (1, 2)]
                P0 = P.subs(x, x0)
                if P0.has(sp.nan, sp.zoo, sp.oo):
                    return None
                ok, _ = where.from_start(p, [lang.show(sp.Integral(g.subs(x, s), (s, x0, x)))])
                if ok is False and not g.free_symbols - {x} and x0.is_number and not (y0 * sp.exp(-P0)).has(sp.nan, sp.zoo, sp.oo):
                    f1, at = lam([x], g), mp.mpf(sp.N(x0, 30))
                    if where.tail(f1, at, 1) is not True and where.tail(f1, at, -1) is not True:
                        raise NoValue(lang.show(g), x.name, lang.show(x0))
                if ok is not True:
                    return None
                y = sp.exp(P) * (sp.simplify(y0 * sp.exp(-P.subs(x, x0))) + sp.Integral(g.subs(x, s), (s, x0, x)))
            else:
                y = sp.exp(P) * (sp.Symbol('C1') + sp.Integral(g, x))
        return {'solutions': [{'kind': 'explicit', 'y': lang.show(y)}]}
    except (ck.Timeout, TypeError, ValueError, AttributeError, NotImplementedError, sp.PolynomialError, ArithmeticError, lang.Untranslatable):
        return None


def sum_order(p):
    return p.get('order') or 0


def integral(p, seconds, trace):
    from ..integ import front
    f, x = lang.parse(p['integrand'], (), tuple(p.get('functions') or ()), heads='sympy'), sp.Symbol(p['variable'])
    t, by, info = time.time(), None, {}
    ans = values(p, seconds * .7, info)
    if ans and info.get('diverges_when'):
        ans = {**ans, 'diverges_when': info['diverges_when']}
    if ans or info.get('why') == 'diverges':
        w = info.get('where')
        trace.append({'part': 'integral', 'result': 'answer' if ans else 'diverges', 'seconds': round(time.time() - t, 3), 'note': str(info.get('by') or ''), **({'where': str(w)} if w is not None else {})})
        return ans
    with ck.limit(max(1.0, seconds - (time.time() - t)), ck.Timeout):
        r = front.antiderivative(f, x, ck.Clock(seconds), p.get('assume') or {}, want=3 if p['type'] == 'definite' else 1)
        whole = [a for a in r if not a.expr.has(sp.Integral)]
        ans = None
        if p['type'] == 'integral':
            if whole:
                ans, by = {'F': lang.show(whole[0].expr)}, whole[0].by
        else:
            a, b = (lang.parse(p[k], heads='sympy') for k in ('lower', 'upper'))
            for c in whole:
                v = between(c.expr, x, a, b, real(f), p.get('assume') or {})
                if v is not None:
                    ans, by = {'value': lang.show(v)}, c.by
                    break
    trace.append({'part': 'integral', 'result': 'answer' if ans else 'none', 'seconds': round(time.time() - t, 3), 'note': by or ('a value could not be confirmed' if r and p['type'] == 'definite' and whole else '')})
    return ans


def values(p, seconds, info):
    """integ.solve; when it stops because the integral diverges for some values of the letters, it is asked again for positive letters only"""
    from ..integ._quad import Diverges
    try:
        return integ.solve(p, seconds, info)
    except Diverges:
        pass
    except (TypeError, ValueError, AttributeError, NotImplementedError, KeyError, IndexError, ArithmeticError, RecursionError, sp.PolynomialError):
        return None
    letters = sorted(set().union(*[lang.parse(str(p[k]), heads='sympy').free_symbols for k in ('integrand', 'lower', 'upper')]) - {sp.Symbol(p['variable'])}, key=str)
    try:
        info.clear()
        r = integ.solve({**p, 'assume': {**(p.get('assume') or {}), **{s.name: 'positive' for s in letters if s.name not in (p.get('assume') or {})}}}, seconds, info)
        return {**r, 'valid_when': ' and '.join('%s > 0' % s for s in letters)} if r else None
    except (Diverges, TypeError, ValueError, AttributeError, NotImplementedError, KeyError, IndexError, ArithmeticError, RecursionError, sp.PolynomialError):
        return None


def between(F, x, a, b, f, assume):
    """F(b) - F(a) with limits; also with real logarithms; only a value that numbers confirm"""
    from .base import quadrature
    v = sp.Symbol(x.name, real=True)
    G = real(F)
    for H in dict.fromkeys((G, tidy(G))):
        try:
            A, B = (sp.limit(H, v, p, s) if not H.subs(v, p).is_finite or p.is_infinite else H.subs(v, p) for p, s in ((real(a), '+'), (real(b), '-')))
        except (NotImplementedError, ValueError, TypeError, AttributeError, RecursionError):
            continue
        r = sp.simplify(B - A)
        if r.has(sp.S.NaN, sp.S.Infinity, sp.S.NegativeInfinity, sp.S.ComplexInfinity, sp.Limit, sp.I, sp.AccumBounds):
            continue
        if quadrature(f, v, real(a), real(b), r):
            return r
    return None


def method_of(p, trace, answer):
    win = [t for t in trace if t.get('result') == 'answer']
    if not win:
        return None
    t = win[-1]
    if t['part'] == 'integral':
        b = t['note'].split(',')[0]
        text = str(answer.get('F') or answer.get('value') or '')
        special = re.search(r'\b(erf\w*|Ei|Si|Ci|li|Shi|Chi|expint|polylog|fresnel\w|uppergamma|ellip\w+|hyp\w+|lambertw|zeta)\(', text)
        n, s = SPECIAL if special else INTEG.get(b, ('integration rules', 'The program found the answer with its integration rules.'))
        return {'name': n, 'say': s}
    n, s = PARTS.get(t['part'], ('', ''))
    m = re.findall(r'(\w+) [\d.]+\+', t.get('note') or '')
    for k in reversed(m):
        if k in STAGES:
            n, s = STAGES[k]
            break
    return {'name': n, 'say': s}


NAMES = {'linear': 'methods for linear equations', 'order2': 'symmetries and first integrals for order two and more', 'symmetry': 'symmetries, invariant curves and implicit equations of first order',
         'classes': 'known classes of first order (separable, Riccati, Abel, Chini, exact)', 'integral': 'the integration rules'}


def tried(trace):
    o = []
    for t in trace:
        r = 'no result' if t['result'] == 'none' else t['result']
        if 'time over' in str(t.get('note')) or t['result'] == 'not asked':
            r = 'the time was over' if t['result'] != 'not asked' else 'not tried, no time left'
        elif str(t.get('note')).startswith('error'):
            r = 'stopped with an error'
        elif 'could not be confirmed' in str(t.get('note')):
            r = 'a result that numbers did not confirm, so it is not shown'
        o.append('%s: %s (%.1f s)' % (NAMES.get(t['part'], t['part']), r, t['seconds']))
    return o


def ask(text, start=None, seconds=30.0, steps=True, tell=None):
    """text: ordinary notation, or a problem in the form of SPEC section 2 (dict)"""
    tell = tell or (lambda *a: None)
    c, out = ck.Clock(seconds), {'status': 'refused', 'seconds': {}}
    if isinstance(text, dict):
        return solved(text, c, seconds, steps, tell, out)
    whole = text + (', ' + ', '.join([start] if isinstance(start, str) else start) if start else '')
    try:
        r = reader.read(whole)
    except reader.Refused as e:
        out['why'], out['choices'] = str(e), e.choices
        tell('done', out)
        return out
    except RecursionError:
        out['why'] = 'This is nested too deeply.'
        tell('done', out)
        return out
    p = r.problem
    out['input'] = {'tex': r.tex, 'notes': r.notes, 'problem': p, 'doubt': r.doubt, 'choices': r.choices}
    tell('input', out['input'])
    return solved(p, c, seconds, steps, tell, out)


def for_unknown(p, E, c):
    """{"solved": ..} : the solutions solved for the unknown, tested like the answer; with a start value also when they hold only on a piece"""
    b = {'solutions': [{'kind': 'explicit', 'y': lang.show(e)} for e in E]}
    q = prove(p, b, ck.Clock(max(1, min(6, c.left()))))
    if q['state'] != 'checked' and p.get('conditions') and len(E) == 1 and c.left() > 3:
        from .. import repair
        r = repair.piece(p, b['solutions'][0], min(4, c.left() / 2))
        if r:
            b = {'solutions': [where.nicer(p, r[1])]}
            q = prove(p, b, ck.Clock(max(1, min(6, c.left()))))
    if q['state'] != 'checked':
        return {}
    o, s = shown(p, b), b['solutions'][0]
    free = [t for t in b['solutions'] if re.search(r'\bC\d+\b', str(t.get('y')))]
    z = where.apart(p, {'solutions': free})
    if z:
        o['hint2'] = z
    if s.get('valid_when'):
        o['valid_when'] = where.described(p, s['valid_when'])
    elif q.get('ends'):
        e = where.life(p, s, q['ends'])
        if e:
            o['exists'] = e
    return {'solved': o}


class Told(list):
    """the engine's list of what was tried; each finished part is told at once, so that a page can show that work goes on"""
    def __init__(self, tell):
        list.__init__(self)
        self.tell = tell

    def append(self, t):
        list.append(self, t)
        if t.get('result') in ('none', 'false', 'not asked'):
            self.tell('tried', {'part': NAMES.get(t['part'], t['part']), 'seconds': t.get('seconds')})


def settled(p, kind, trace, c, steps, tell, out):
    """no answer, but a result: the integral diverges, or nothing fits the values. Tested here (where.py)"""
    t1 = time.time()
    if kind == 'diverges':
        r = where.diverges(p, next((t['where'] for t in trace if t.get('where')), 'at infinity'), ck.Clock(max(2, min(10, c.left()))))
    elif any(t.get('integral') for t in trace):
        g, v, x0 = next(t['integral'] for t in trace if t.get('integral'))
        q = lang.parse(x0, heads='sympy')
        r = where.diverges({'type': 'definite', 'integrand': g, 'variable': v, 'lower': x0, 'upper': lang.show(q + 1)}, 'at %.12g' % float(sp.N(q)), ck.Clock(max(2, min(10, c.left()))))
        s = sp.Symbol('s' if v != 's' else 'u', real=True)
        I = tex(real(lang.parse(g, heads='sympy')).subs(sp.Symbol(v, real=True), s))
        r = {'state': r['state'], 'say': 'No solution has this start value. It would need the integral $\\int_{%s}^{%s} %s\\,d%s$ from the start on, and this has no finite value: %s' % (tex(real(q)), v, I, s, r['say'].split(', because ', 1)[-1])}
    else:
        r = where.impossible(p, ck.Clock(max(3, min(12, c.left()))))
    a = r.pop('general', None)
    out.update(status=kind, say=r['say'], tried=[], check={'state': r['state'], 'say': r['say']}, **({'where': r['where']} if 'where' in r else {}))
    out['seconds']['check'] = round(time.time() - t1, 3)
    tell('result', {'status': kind, 'check': out['check']})
    if steps and r['state'] == 'checked' and (a or kind == 'diverges'):
        t2 = time.time()
        d, w = explain({**p, 'nothing': kind}, a, max(1.5, min(8, c.left())))
        out['steps'] = {'full': d['full'], 'list': d.get('steps', []), **({} if d['full'] else {'why': d['why']})}
        if d['full']:
            out['method'] = {'name': d['method'], 'say': None}
        out['seconds']['steps'] = round(time.time() - t2, 3)
        ask.last = (p, a, w)
    tell('done', out)
    return out


def solved(p, c, seconds, steps, tell, out):
    """_solved, and nothing of what is known gets lost when a part of the program fails: an answer without a finished test stays an unchecked answer"""
    try:
        return _solved(p, c, seconds, steps, tell, out)
    except (ck.Timeout, *FAULTS) as e:
        out.pop('claims', None)
        why = 'the time was over' if isinstance(e, ck.Timeout) else 'the program stopped with a fault of its own (%s)' % type(e).__name__
        if 'answer' in out:
            out['status'] = 'answer'
            out.setdefault('method', {'name': 'not known', 'say': ''})
            out.setdefault('check', state(False, 'The test could not be made: %s.' % why))
            out.setdefault('steps', {'full': False, 'list': [], 'why': why})
        elif out.get('status') not in ('diverges', 'no solution') or 'check' not in out:
            out.update(status='none', tried=[], why='No answer: %s.' % why)
        ask.last = (p, None, None)
        tell('done', out)
        return out


def _solved(p, c, seconds, steps, tell, out):
    trace, a, t0, extra = Told(tell), None, time.time(), None
    ask.last = (p, None, None)
    integ.begin(p.get('assume'))
    share = max(1.0, seconds * (.72 if steps else .8))
    try:
        if p['type'] in ('integral', 'definite'):
            a = integral(p, share, trace)
        else:
            p, a, extra = equation(p, share, trace)
    except ck.Timeout:
        out['stopped'] = True
    except Exception as e:                                      # a fault of the program must never look like an answer, nor hide what else is known
        out['fault'] = type(e).__name__
    out['seconds']['solve'] = round(time.time() - t0, 3)
    for kind in ('diverges', 'no solution'):
        if not a and any(t.get('result') == kind for t in trace):
            return settled(p, kind, trace, c, steps, tell, out)
    if not a and out.get('fault'):
        out.update(status='none', tried=tried(trace), why='No answer: the program stopped with a fault of its own (%s). Your input was understood; another form of it may work.' % out.pop('fault'))
        tell('done', out)
        return out
    if not a:
        out.update(status='none', tried=tried(trace) or ['the time was over'], why='No answer was found. That does not mean that none exists.' if not out.pop('stopped', False) and not any('time' in q for q in tried(trace)) else 'No answer was found in the time given.')
        tell('done', out)
        return out
    if p.get('conditions') and p['type'] != 'system':
        a = {**a, 'solutions': [where.beyond(p, where.nicer(p, s)) for s in a['solutions']]}
    only, never = a.get('valid_when'), a.get('diverges_when')
    notes = list(dict.fromkeys(str(t).strip() for t in [a.get('note')] + [s.get('note') for s in a.get('solutions') or []] if t))
    a = {k: v for k, v in a.items() if k in ('solutions', 'F', 'value')}
    t1 = time.time()
    left = None                                                 # an integral from the start value to the variable: has it a value, and how far?
    if p.get('conditions') and 'Integral(' in str(a):
        try:
            with ck.limit(min(5, max(1, c.left() - 1)), ck.Timeout):
                ok, left = where.from_start(p, [t for s in a['solutions'] for t in [s.get('y'), s.get('relation'), *(s.get('values') or {}).values()] if t])
        except (ck.Timeout, *FAULTS):
            ok = None
        if not ok:
            out.update(status='none', tried=tried(trace), why='No answer: a formula with an integral from the start value on was found, but %s.' % ('this integral has no finite value' if ok is False else 'it could not be shown that this integral has a finite value'))
            tell('done', out)
            return out
    if p['type'] == 'definite':
        try:
            with ck.limit(min(8, max(1, c.left() - 2)), ck.Timeout):
                z = where.limit_letters(p, only)
        except (ck.Timeout, *FAULTS):
            z = None
        if z and z.get('valid'):
            only, never = z['valid'], z['never'] if not never else never
        elif z:
            a['draws'] = z['draws']
    if 'solutions' in a:
        try:
            with ck.limit(min(3, max(.5, c.left())), ck.Timeout):
                b = real_form(p, a)
                if b and prove(p, b, ck.Clock(max(1, c.left())))['state'] == 'checked':
                    a = b
        except (ck.Timeout, TypeError, ValueError, AttributeError, NotImplementedError, KeyError, IndexError, sp.PolynomialError, lang.Unprintable, ZeroDivisionError):
            pass
        try:
            with ck.limit(min(3, max(.5, c.left() / 3)), ck.Timeout):
                b = where.mirrored(p, a)
                if b:
                    a = {**a, 'solutions': a['solutions'] + [b]}
                b = where.smooth(p, a['solutions'][0]) if p['type'] == 'ivp' and len(a['solutions']) == 1 else None
                if b:
                    a = {**a, 'solutions': b}
        except (ck.Timeout, *FAULTS):
            pass
    out['status'], out['answer'] = 'answer', shown(p, a)
    out['method'] = method_of(p, trace, a)
    many = p.get('conditions') and p['type'] != 'system' and len(a.get('solutions') or []) > 1
    if many:                                                    # several solutions through the same start values, each with its own piece
        out['answer']['each'] = []
        for s in a['solutions']:
            z = shown(p, {'solutions': [s]})
            out['answer']['each'].append({'tex': z['tex'], 'text': z['text'], **({'valid_when': where.described(p, s['valid_when'])} if s.get('valid_when') else {})})
    if notes:
        out['answer']['hint'] = 'The solver adds, without a second test: ' + ' '.join(t[0].upper() + t[1:] + ('' if t.endswith('.') else '.') for t in notes)
    w = [s['valid_when'] for s in a.get('solutions', []) if s.get('valid_when')] or ([only] if only else [])
    if w and not many:
        out['answer']['valid_when'] = where.described(p, w[0])
    if a.get('draws') is not None:
        out['answer']['note'] = 'Holds only when the integrand has no pole between the limits. Otherwise the integral has no finite value, whatever the formula gives.'
    if left:
        out['answer']['exists'] = left
    if 'Integral(' in str(a):
        if p.get('functions'):
            out['answer']['note'] = 'The integral has to stay, because %s can be any function.' % ' and '.join(p['functions'])
        else:
            out['answer']['unfinished'] = True
            out['answer']['note'] = 'Not finished: an integral is left that the program could not work out. This is a reduction of the problem, not a solution in known functions.'
    if extra:
        out['answer']['note'] = 'Only %d start value%s given for an equation of order %d. This is the general solution; put the start value in yourself: %s.' % (len(extra), ' is' if len(extra) == 1 else 's are', p['order'], ', '.join(plain_condition(e) for e in extra))
    tell('answer', {'answer': out['answer'], 'method': out['method']})
    out['check'] = prove(p, a if 'solutions' in a or not only else {**a, 'valid_when': only}, ck.Clock(max(2, min(12, c.left()))))
    ends = out['check'].pop('ends', None)
    if out['check']['state'] == 'checked' and p['type'] in ('ode', 'ivp') and 'solutions' in a:
        try:
            with ck.limit(max(.5, min(4, c.left())), ck.Timeout):
                if len(a['solutions']) == 1:
                    e = where.life(p, a['solutions'][0], ends)
                    if e:
                        out['answer']['exists'] = out['check']['exists'] = e
                        u = out['check'].get('upto')
                        if u and all(v is not None and abs(float(sp.N(sp.sympify(v))) - t) < 2e-2 * (1 + abs(t)) or abs(t - x0_of(p)) > follow.REACH - 1e-3 for v, t in zip((e['lo'], e['hi']), u)):
                            del out['check']['upto']
                            out['check']['say'] = re.sub(r' This could be done from .*$', ' It follows it up to where the solution ends.', out['check']['say'])
                    z = where.apart(p, a)
                    if z:
                        out['answer']['hint2'] = out['check']['hint2'] = z
                else:
                    for s, z in zip(a['solutions'], out['answer'].get('each') or []):
                        e = where.life(p, s, None)
                        if e:
                            z['exists'] = e
        except (ck.Timeout, *FAULTS):
            pass
    if never and out['check']['state'] == 'checked' and c.left() > 3:
        try:
            with ck.limit(min(5, c.left() - 1), ck.Timeout):
                ds = where.diverges_for(p, never, ck.Clock(min(5, c.left() - 1)))
            if ds:
                t = where.condition(never, p)
                out['answer']['diverges_when'] = {'text': never, 'tex': t, 'say': 'For $%s$ the integral has no finite value (tested with %s).' % (t, where.tried(ds) if len(ds) > 1 else 'this value')}
                out['check']['diverges_when'] = out['answer']['diverges_when']
        except (ck.Timeout, *FAULTS):
            pass
    n = out['check'].pop('several', None)
    if n:
        h = out['answer'].get('hint', '')
        if 'nfinitely many' in h:
            out['answer']['note'] = 'These start values do not fix one solution. The %s given here were tested. There are infinitely many more%s' % ('two' if n == 2 else n, '. ' + where.others(p, a) if where.others(p, a) else ', as the solver adds without a second test.')
            del out['answer']['hint']
        else:
            out['answer']['note'] = 'These start values do not fix one solution: all %d fit.' % n if n > 2 else 'These start values do not fix one solution: both of these fit.'
        out['check']['note'] = out['answer']['note']
        if 'only solution' in out['answer'].get('hint', ''):          # that has just been tested
            del out['answer']['hint']
    if 'solutions' in a:
        try:
            z = where.complex_only(p, a)
            if z:
                out['answer']['note'] = out['check']['note'] = z
                out['answer']['complex'] = True
            elif p.get('conditions') and out['check']['state'] == 'checked' and re.search(r'\bI\b', str(out['answer']['text'])) and where.real_there(p, a):
                out['answer']['hint2'] = out['check']['hint2'] = 'The formula is written with the imaginary unit i, but near the start its values are real (tested).'
        except FAULTS:
            pass
    out['seconds']['check'] = round(time.time() - t1, 3)
    tell('check', out['check'])
    out['check'].pop('exists', None)
    out['check'].pop('note', None)
    out['check'].pop('hint2', None)
    out['check'].pop('diverges_when', None)
    if steps:
        t2 = time.time()
        d, w = explain(p, a, max(1.5, min(10, c.left()))) if out['check']['state'] == 'checked' or p['type'] in ('ode', 'ivp', 'system') and not out['check'].get('failed') else ({'full': False, 'why': 'the answer is not checked'}, None)
        out['steps'] = {'full': d['full'], 'list': d.get('steps', []), **({} if d['full'] else {'why': d['why']})}
        more = 'more solutions' in str(d.get('why'))
        if more:
            out['answer']['note'] = 'This is one solution of many: the given values leave a constant free.'
        if d['full']:
            out['method'] = {'name': d['method'], 'say': None}
            E = getattr(w, 'explicit', None)
            if E and out['answer']['form'] == 'implicit' and not getattr(w, 'better', None):
                try:
                    out.update(for_unknown(p, E, c))
                    if out.get('solved', {}).get('tex') == out['answer']['tex']:
                        del out['solved']
                except (ck.Timeout, TypeError, ValueError, AttributeError, NotImplementedError, KeyError, IndexError, ArithmeticError, lang.ParseError, lang.Unprintable):
                    pass
            b = getattr(w, 'better', None)
            if b is not None:
                b = b if isinstance(b, dict) else {'F': lang.show(b)}
                q = prove(p, b, ck.Clock(max(1, min(6, c.left()))))
                q.pop('ends', None)
                if q['state'] == 'checked':
                    try:                                        # the steps divide by y or take a root: the half with the other sign must not get lost
                        m = where.mirrored(p, b) if 'solutions' in b and p['type'] == 'ode' else None
                        b = {**b, 'solutions': b['solutions'] + [m]} if m else b
                    except FAULTS:
                        pass
                    out['engine'] = shown(p, a)['text']                # the form the engine itself gave
                    kept = {k: out['answer'][k] for k in ('note', 'valid_when', 'exists', 'hint', 'hint2', 'diverges_when') if k in out['answer']}
                    a, out['answer'], out['check'] = b, {**shown(p, b), **kept}, q
                else:
                    out['steps'] = {'full': False, 'list': [], 'why': 'the steps end in another form that could not be tested'}
                    out['method'] = method_of(p, trace, a)
                    w = None
        out['claims'] = w
        out['seconds']['steps'] = round(time.time() - t2, 3)
    w = out.pop('claims', None)
    tell('done', out)
    ask.last = (p, a, w)
    return out


def x0_of(p):
    return float(sp.N(lang.parse(re.match(r'[^()]*(?:\(\w+\))?\((.*)\)\s*=', p['conditions'][0]).group(1), heads='sympy')))


def plain_condition(e):
    m = re.match(r'D(\d*)\((\w+)\)(.*)$', e)
    return e if not m else m.group(2) + "'" * int(m.group(1) or 1) + m.group(3)
