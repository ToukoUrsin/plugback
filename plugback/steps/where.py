"""Where an answer holds, where a solution ends, and the two results that are no answer: an integral without a finite value, start values that nothing fits.

Every sentence made here rests on a test made here; without one the result says "not checked". Each function returns {"state", "say", ..} as proof.py does.
    piece      an answer that is the solution only on a piece around its start (valid_when with bounds for the variable)
    region     an answer that fits only where the unknown lies in some range (equations with inverse functions and roots)
    life       how far the solution through a start value reaches: poles, and places where it stops being real
    diverges   what the integral does when the bad place is cut off closer and closer
    impossible linear equation, values that contradict each other: the relation that all its solutions obey
Plain numerical experiments: mpmath's Gauss-Legendre rule over pieces that shrink or grow by powers of ten; linear algebra in 50 digits."""
import random
import re

import mpmath as mp
import sympy as sp

from .. import clock as ck
from .. import follow
from .. import lang
from ..nums import ERR, lam
from .base import concrete, number, real
from .read import slim
from .tex import tex

NEED = 8


def state(ok, say, **more):
    return {'state': 'checked' if ok else 'not checked', 'say': say, **more}


# ---------------------------------------------------------------- numbers and conditions in words
def short(v, up=None):
    """(text, TeX) of a place: a multiple of pi or a small fraction as such, else four digits, rounded to the inside (up: the bound lies above)"""
    v = sp.sympify(v)
    if v in (sp.oo, -sp.oo):
        return ('infinity', r'\infty') if v > 0 else ('minus infinity', r'-\infty')
    q = sp.nsimplify(v / sp.pi) if v.has(sp.pi) else None
    if q is not None and q.is_Rational and q.q < 13 or v.is_Rational and v.q < 13 and abs(v.p) < 10 ** 6 or not v.is_number:
        return str(v), tex(v)
    f = mp.mpf(sp.N(v, 20))
    d = max(0, 3 - int(mp.floor(mp.log10(abs(f))))) if f else 0
    s = mp.mpf(10) ** d
    f = f if up is None else (mp.floor(f * s + mp.mpf('1e-9')) if up else mp.ceil(f * s - mp.mpf('1e-9'))) / s
    t = mp.nstr(f, 12)
    t = t[:-2] if t.endswith('.0') else t
    return t, t


def bounds(text, var):
    """'x > a and x < b' -> (a, b) with None for a missing side; None for conditions of another kind"""
    lo = hi = None
    for c in text.split(' and '):
        m = re.fullmatch(r'\s*(\w+) (<=|>=|<|>) ([^<>]*)', c)
        if not m or m.group(1) != var:
            return None
        v = lang.parse(m.group(3), heads='sympy')
        if m.group(2)[0] == '<':
            hi = v
        else:
            lo = v
    return lo, hi


def between(lo, hi, var):
    """TeX of lo < x < hi"""
    v = tex(sp.Symbol(var))
    a, b = (None if lo is None else short(lo, False)[1]), (None if hi is None else short(hi, True)[1])
    return '%s < %s < %s' % (a, v, b) if a and b else '%s > %s' % (v, a) if a else '%s < %s' % (v, b)


def about(lo, hi, var):
    """the same in decimals, when a bound is a multiple of pi or another number that is not a plain decimal"""
    if all(v is None or v.is_Integer or v.is_Float or v.is_Rational and 1000 % v.q == 0 for v in (lo, hi)):
        return ''
    t = between(*[None if v is None else sp.Float(sp.N(v, 12), 10) for v in (lo, hi)], var)
    return ' (about $%s$)' % t if t != between(lo, hi, var) else ''


def logic(text):
    """a < -1 or (a > 0 and b != 2) -> ('or', [..]), ('and', [..]) and (left, sign, right)"""
    text = text.strip()

    def split(word):
        o, k, a, i = [], 0, 0, 0
        while i < len(text):
            k += (text[i] == '(') - (text[i] == ')')
            if k == 0 and text.startswith(word, i):
                o.append(text[a:i])
                a = i = i + len(word)
                continue
            i += 1
        return o + [text[a:]]
    for word in (' or ', ' and '):
        o = split(word)
        if len(o) > 1:
            return word.strip(), [logic(t) for t in o]
    if text.startswith('(') and text.endswith(')'):
        k = 0
        for i, c in enumerate(text):
            k += (c == '(') - (c == ')')
            if k == 0:
                break
        if i == len(text) - 1:
            return logic(text[1:-1])
    m = re.fullmatch(r'(.*?) (<=|>=|<|>|!=|=) (.*)', text)
    if not m:
        raise ValueError('condition ' + text)
    return m.groups()


def fulfilled(c, env):
    """a condition (from logic) for numbers of the letters: {name: Fraction}"""
    if c[0] in ('or', 'and') and isinstance(c[1], list):
        r = [fulfilled(t, env) for t in c[1]]
        return any(r) if c[0] == 'or' else all(r)
    put = lambda t: mp.mpmathify(sp.N(lang.parse(t, heads='sympy').subs({sp.Symbol(n): sp.Rational(v.numerator, v.denominator) for n, v in env.items()}), 30))
    d = put(c[0]) - put(c[2])
    z = abs(d) < mp.mpf(10) ** -25
    return {'<': d < 0 and not z, '>': d > 0 and not z, '<=': d < 0 or z, '>=': d > 0 or z, '=': z, '!=': not z}[c[1]]


def draws(names, assume, text, count=5, seed=8, big=False):
    """numbers for the letters that fit a condition: close to its borders, far from them, of both signs"""
    c = logic(text) if text else None
    from fractions import Fraction as Fr
    rng, marks = random.Random(seed), {Fr(0)}
    for t in re.findall(r'(?<![\w/.])-?\d+(?:/\d+)?', text or ''):
        marks.add(Fr(t))
    M = sorted(marks)
    pool = [m + d for m in M for d in (Fr(0), Fr(37, 101), Fr(-37, 101), Fr(83, 59), Fr(-83, 59), Fr(271, 97), Fr(-271, 97))] + [(a + b) / 2 + Fr(3, 89) * (b - a) for a, b in zip(M, M[1:])] + ([d * s for d in (Fr(463, 97), Fr(809, 101)) for s in (1, -1)] if big else [])
    o, seen = [], set()
    for i in range(400):
        env = {}
        for n in names:
            v = rng.choice(pool)
            a = str((assume or {}).get(n, ''))
            if 'integer' in a:
                v = Fr(rng.randrange(1, 6)) * (1 if 'positive' in a or rng.random() < .5 else -1)
            elif a in ('positive', 'nonnegative'):
                v = abs(v)
            elif a == 'negative':
                v = -abs(v)
            env[n] = v
        k = tuple(env.values())
        signs = tuple(v > 0 for v in k)
        if k in seen or len(set(k)) < len(k) and i < 300 or not all(k) and not (text and '=' in text) or len(o) >= count - 1 and signs in {tuple(v > 0 for v in e.values()) for e in o} and i < 200:
            continue
        seen.add(k)
        try:
            if c is None or fulfilled(c, env):
                o.append(env)
        except (*ERR, lang.ParseError):
            continue
        if len(o) >= count:
            break
    return o


def tried(ds, fit=''):
    """'5 values of a, positive and negative ones'"""
    names = sorted(ds[0])
    both = len(names) == 1 and len({v > 0 for e in ds for v in e.values()}) > 1
    size = ' between %.3g and %.3g' % (min(float(v) for e in ds for v in e.values()), max(float(v) for e in ds for v in e.values())) if len(names) == 1 and len(ds) > 1 else ''
    return '%d %s of %s%s%s%s' % (len(ds), 'values' if len(names) == 1 else 'choices', ' and '.join(names), size, fit, ', positive and negative ones' if both else '')


def words(c, T):
    """TeX of logic(text)"""
    if c[0] in ('or', 'and') and isinstance(c[1], list):
        l = c[1]
        if c[0] == 'and' and len(l) == 2 and all(not isinstance(t[1], list) for t in l) and l[0][0] == l[1][0] and l[0][1][0] == '>' and l[1][1][0] == '<':
            s = {'<': '<', '<=': r'\le', '>': '<', '>=': r'\le'}
            return '%s %s %s %s %s' % (T(l[0][2]), s[l[0][1]], T(l[0][0]), s[l[1][1]], T(l[1][2]))
        return (r'\ \text{or}\ ' if c[0] == 'or' else r'\ \text{and}\ ' if any(isinstance(t[1], list) for t in l) else r',\quad ').join(r'\left(%s\right)' % words(t, T) if isinstance(t[1], list) and c[0] == 'and' else words(t, T) for t in l)
    return '%s %s %s' % (T(c[0]), {'<=': r'\le', '>=': r'\ge', '!=': r'\ne'}.get(c[1], c[1]), T(c[2]))


def condition(text, p):
    """TeX of a condition of any kind"""
    names = p.get('functions_wanted') or ([p['function']] if 'function' in p else [])
    b = bounds(text, p['variable'])
    if b:
        return between(*b, p['variable'])
    try:
        return slim(words(logic(text), lambda t: tex(real(lang.parse(t, tuple(names), tuple(p.get('functions') or ()), heads='sympy')), {n: p['variable'] for n in names})))
    except (ValueError, lang.ParseError, AttributeError, TypeError, KeyError):
        return r'\text{%s}' % re.sub(r'[\\{}$^_]', ' ', text)


def beyond(p, s):
    """bounds behind which the formula still solves the equation and joins without a jump are no bounds: 'holds for x < 2 only' would be wrong there"""
    b = bounds(s['valid_when'], p['variable']) if s.get('valid_when') else None
    if not b or s.get('kind') != 'explicit' or p.get('functions') or p['type'] == 'system' or not p.get('conditions'):
        return s
    X = sp.Symbol(p['variable'])
    y = lang.parse(s['y'], (p['function'],), heads='sympy')
    if y.free_symbols - {X}:
        return s
    f, out = lam([X], y), []
    n = p.get('order') or 1
    for v, d in zip(b, (-1, 1)):
        keep = v
        if v is not None:
            t = mp.mpf(sp.N(v, 30))
            try:
                with mp.workdps(30):
                    join = all(abs(mp.diff(f, t - mp.mpf('1e-7'), k) - mp.diff(f, t + mp.mpf('1e-7'), k)) < 1e-5 * (1 + abs(mp.diff(f, t - mp.mpf('1e-7'), k))) for k in range(n))
                if join and all(fits(p, s, t + d * a, t + d * c) for a, c in ((mp.mpf('1e-6'), mp.mpf('.3')), (mp.mpf('.3'), 3), (3, 14))):
                    keep = None
            except (*ERR, NotImplementedError, AttributeError):
                pass
        out.append(keep)
    if out == list(b):
        return s
    t = ' and '.join(['%s %s %s' % (p['variable'], o, lang.show(v)) for v, o in zip(out, '><') if v is not None])
    return {**{k: q for k, q in s.items() if k != 'valid_when'}, **({'valid_when': t} if t else {})}


def complex_only(p, a):
    """a real equation whose answers take complex values: a sentence, tested at the start value; None when they are real"""
    names = p.get('functions_wanted') or [p['function']]
    eqs = p.get('equations') or [p['equation']]
    T = [t for s in a['solutions'] for t in [s.get('y')] if t]
    if len(T) != len(a['solutions']) or not all(re.search(r'\bI\b|\(-', t) for t in T) or any(re.search(r'\bI\b', t) for t in eqs + (p.get('conditions') or [])) or p.get('functions') or p['type'] == 'system':
        return None
    x, n = sp.Symbol(p['variable']), names[0]
    cs = [re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t) for t in p.get('conditions') or []]
    x0 = lang.parse(cs[0].group(4), heads='sympy') if cs else sp.Rational(3, 7)
    for t in T:
        e = lang.parse(t, (n,), heads='sympy')
        ps = sorted((e.free_symbols | x0.free_symbols) - {x}, key=str)
        pv = [mp.mpf(41 + 17 * i) / 29 for i in range(len(ps))]
        f, at = lam([x] + ps, e), mp.mpmathify(sp.N(x0.subs(dict(zip(ps, pv))), 30))
        seen = []
        for d in ('.013', '-.017', '.11', '-.13', '.37', '-.41'):
            try:
                v = mp.mpmathify(f(at + mp.mpf(d), *pv))
            except ERR:
                continue
            if mp.isfinite(v):
                seen.append(abs(mp.im(v)) > mp.mpf(10) ** -9 * (1 + abs(v)))
        if not seen or not all(seen):
            return None
    many = 'These solutions are' if len(T) > 1 else 'This solution is'
    if not cs:
        return 'For real constants this formula takes complex values, although the equation is real. A real form was not found.'
    if (p.get('order') or 1) == 1 and len(cs) == 1:             # which slopes does the equation allow at the start?
        F, q = sp.Function(n)(x), sp.Symbol('_q')
        E = lang.parse(p['equation'], (n,), heads='sympy').subs(sp.Derivative(F, x), q).subs(F, lang.parse(cs[0].group(5), heads='sympy')).subs(x, x0)
        N = sp.numer(sp.together(E))
        if N.free_symbols == {q} and N.is_polynomial(q):
            r = sp.Poly(N, q).nroots(n=20)
            if r and all(abs(sp.im(t)) > 1e-9 for t in r):
                w = ' or '.join('$%s$' % tex(sp.nsimplify(t, rational=False, tolerance=1e-12)) for t in r[:4])
                return "No real solution has this start value: there the equation asks for $%s'(%s)$ = %s. %s complex." % (tex(sp.Symbol(n)), tex(x0), w, many)
    return '%s complex. Whether a real solution with these start values exists was not tested.' % many


def real_there(p, a):
    """are the values of explicit answers real numbers beside the start?"""
    x = sp.Symbol(p['variable'])
    try:
        x0 = mp.mpf(sp.N(lang.parse(re.match(r'[^()]*(?:\(\w+\))?\((.*)\)\s*=', p['conditions'][0]).group(1), heads='sympy'), 30))
        for s in a['solutions']:
            for t in [s['y']] if 'y' in s else list(s['values'].values()):
                e = lang.parse(t, heads='sympy')
                if e.free_symbols - {x} or s.get('kind') != 'explicit':
                    return False
                f = lam([x], e)
                v = [mp.mpmathify(f(x0 + mp.mpf(d))) for d in ('.013', '-.017', '.07', '-.09')]
                if any(abs(mp.im(q)) > mp.mpf(10) ** -10 * (1 + abs(q)) for q in v):
                    return False
        return True
    except (*ERR, KeyError):
        return False


def others(p, a):
    """a solution that rests at 0 and leaves it at x0 leaves it at any later place too: tested for one shift. A sentence or ''"""
    x = sp.Symbol(p['variable'])
    if re.search(r'\b%s\b' % re.escape(p['variable']), re.sub(r'\b\w+\(%s\)|,%s\b' % ((re.escape(p['variable']),) * 2), '', p['equation'])):
        return ''                                               # only equations without the variable itself
    for s in a['solutions']:
        e = lang.parse(s.get('y') or '0', (p['function'],), heads='sympy')
        if isinstance(e, sp.Piecewise) and any(v == 0 for v, _ in e.args):
            t = {**s, 'y': lang.show(e.subs(x, x - 1))}
            if follow.along(p, t, 1.5).state == 'true':
                return 'They stay at 0 and leave it later (tested: this one, moved by 1).'
    return ''


def smooth(p, s):
    """|x| as the answer of y y' = x, y(0) = 0 has a corner at the start that the equation does not ask for: the two smooth formulas instead, when both pass"""
    from .proof import prove
    if s.get('kind') != 'explicit' or 'y' not in s or not re.search(r'\b(abs|sign)\(', s['y']) or p.get('functions') or p['type'] == 'system':
        return None
    x = sp.Symbol(p['variable'])
    e, x0 = lang.parse(s['y'], heads='sympy'), lang.parse(re.match(r'[^()]*(?:\(\w+\))?\((.*)\)\s*=', p['conditions'][0]).group(1), heads='sympy')
    if e.free_symbols - {x} or not x0.is_number:
        return None
    f, t = lam([x], e), mp.mpf(sp.N(x0, 30))
    with mp.workdps(30):
        h = mp.mpf('1e-8')
        try:
            l, r = (f(t) - f(t - h)) / h, (f(t + h) - f(t)) / h
        except ERR:
            return None
    if abs(l - r) < 1e-4 * (1 + abs(l) + abs(r)):
        return None
    o = []
    for d in (1, -1):
        g = e.replace(lambda q: isinstance(q, sp.Abs), lambda q: d * q.args[0]).replace(lambda q: isinstance(q, sp.sign), lambda q: sp.Integer(d))
        c = {**s, 'y': lang.show(sp.simplify(g))}
        if prove(p, {'solutions': [c]}, ck.Clock(3))['state'] != 'checked':
            return None
        o.append(c)
    return o


def mirrored(p, a):
    """a general answer that takes one sign only, for an equation that does not change when y becomes -y: the other half of the solutions. The new entry or None"""
    from .proof import direct
    if p.get('conditions') or p.get('functions') or p['type'] == 'system' or len(a['solutions']) != 1:
        return None
    s = a['solutions'][0]
    if s.get('kind') != 'explicit' or 'y' not in s or s.get('valid_when') or 'Integral(' in s['y'] or not re.search(r'\bC\d+\b', s['y']):
        return None
    x = sp.Symbol(p['variable'])
    e = lang.parse(s['y'], (p['function'],), heads='sympy')
    ps = sorted(e.free_symbols - {x}, key=str)
    f, rng, signs = lam([x] + ps, e), random.Random(9), []
    for _ in range(80):
        try:
            v = mp.mpmathify(f(*[mp.mpf(rng.randint(-300, 300)) / 101 for _ in range(len(ps) + 1)]))
        except ERR:
            continue
        if mp.isfinite(v) and abs(mp.im(v)) < 1e-9 * (1 + abs(v)) and abs(v) > 1e-9:
            signs.append(mp.re(v) > 0)
    if len(signs) < 12 or len(set(signs)) != 1:
        return None
    t = {**s, 'y': lang.show(-e)}
    return t if direct(p, {'solutions': [t]})['state'] == 'checked' else None


def of_letters(p, text):
    """is this a condition for the letters alone, not for the variable or the unknown?"""
    names = {p['variable'], *(p.get('functions_wanted') or ([p['function']] if 'function' in p else []))}
    return not names & set(re.findall(r'[A-Za-z_]\w*', text))


def described(p, text):
    """what the page says next to an answer that carries valid_when; the test comes from prove()"""
    t = condition(text, p)
    if p['type'] in ('definite', 'integral') or of_letters(p, text):
        return {'text': text, 'tex': t, 'kind': 'letters', 'say': 'Holds for $%s$. For other values of the letters it was not confirmed.' % t}
    if bounds(text, p['variable']):
        return {'text': text, 'tex': t, 'kind': 'piece', 'say': 'Holds for $%s$ only%s. Outside, this formula is not the solution.' % (t, about(*bounds(text, p['variable']), p['variable']))}
    return {'text': text, 'tex': t, 'kind': 'region', 'say': 'Holds only where $%s$.' % t}


# ---------------------------------------------------------------- answers that hold on a piece
def fits(p, s, l, r):
    """an explicit answer without letters put into the equation at 12 points between two places"""
    n, order = p['function'], p.get('order') or 1
    X = sp.Symbol(p['variable'])
    F, y = sp.Function(n)(X), lang.parse(s['y'], (n,), heads='sympy')
    e = lang.parse(p['equation'], (n,), heads='sympy')
    for i in range(order, 0, -1):
        e = e.xreplace({sp.Derivative(F, (X, i)) if i > 1 else sp.Derivative(F, X): sp.diff(y, X, i)})
    e = e.xreplace({F: y})
    if e.free_symbols - {X} or e.has(sp.Integral, sp.Derivative):
        return False
    f = lam([X], list(sp.Add.make_args(sp.expand(e))))
    try:
        with mp.workdps(40):
            for i in range(12):
                v = [mp.mpmathify(t) for t in f(l + (r - l) * (mp.mpf(i) + mp.mpf('.5')) / 12)]
                if abs(sum(v)) > mp.mpf(10) ** -20 * sum(abs(t) for t in v) or any(abs(mp.im(t)) > 1e-20 * (1 + abs(t)) for t in v):
                    return False
        return True
    except ERR:
        return False


def nicer(p, s):
    """bounds that the engine rounds inward to 1/1000: pi/2 for 1.57, -1 for -0.999, when the answer still solves the equation up to there"""
    b = bounds(s['valid_when'], p['variable']) if s.get('valid_when') else None
    if not b or s.get('kind') != 'explicit' or p.get('functions') or p['type'] == 'system':
        return s
    out = []
    for v, d in zip(b, (-1, 1)):
        if v is not None and v.is_Rational and v.q > 4:
            t = float(v)
            c = [sp.Rational(round(t * q), q) for q in (1, 2, 3, 4)] + [sp.pi * sp.Rational(round(t * q / 3.141592653589793), q) for q in (1, 2, 3, 4, 6)]
            c = [k for k in c if abs(float(k) - t) < 2.5e-3 and fits(p, s, mp.mpf(sp.N(k, 30)) - d * mp.mpf('4e-3'), mp.mpf(sp.N(k, 30)))]
            v = c[0] if c else v
        out.append(v)
    t = ' and '.join(['%s %s %s' % (p['variable'], o, lang.show(v)) for v, o in zip(out, '><') if v is not None])
    return {**s, 'valid_when': t}



def piece(p, s, clock):
    """the answer is walked along the solution; the places where it leaves it must lie outside the bounds, and at least one of them must exist"""
    b = bounds(s['valid_when'], p['variable'])
    cut, plain = {}, {k: v for k, v in s.items() if k != 'valid_when'}
    r = follow.along(p, plain, max(2.0, min(8.0, clock.left() * .7)), cut=cut)
    if r.state != 'true':
        return state(False, 'It could not be tested on this piece.' if r.state == 'open' else 'On this piece the answer does not follow the numerical solution.', failed=r.state == 'false')
    lo, hi = (None if v is None else float(sp.N(v)) for v in b)
    near = lambda d, v: abs(cut[d] - v) < 2e-2 and s['kind'] == 'explicit' and fits(p, plain, mp.mpf(cut[d]) - d * mp.mpf('1e-3'), mp.mpf(sp.N(b[d > 0], 30)))
    bad = [d for d, v in ((1, hi), (-1, lo)) if d in cut and (v is None or (cut[d] - v) * d < -1e-6 * (1 + abs(cut[d])) and not near(d, v))]
    if bad:
        return state(False, 'The answer leaves the numerical solution already at %s = %s, inside the stated piece.' % (p['variable'], mp.nstr(mp.mpf(cut[bad[0]]), 5)), failed=True)
    return state(True, 'The answer was compared with a numerical solution, step by step from the start: on this piece%s it follows it.' % ('' if lo is not None and hi is not None else ' (tested up to %d away from the start)' % follow.REACH), points=NEED)


def region(p, s, clock):
    """slopes of the answer put into the equation, inside and outside the range"""
    n, x = p['function'], sp.Symbol(p['variable'], real=True)
    order = p.get('order') or 1
    y, D = sp.Symbol('_y', real=True), [sp.Symbol('_d%d' % i, real=True) for i in range(order + 1)]
    F = sp.Function(n)(sp.Symbol(p['variable']))
    E = lang.parse(p['equation'], (n,), heads='sympy')
    for i in range(order, 0, -1):
        E = E.xreplace({sp.Derivative(F, (F.args[0], i)) if i > 1 else sp.Derivative(F, F.args[0]): D[i]})
    put = lambda e: real(e.xreplace({F: y})).xreplace({sp.Symbol(p['variable'], real=True): x})
    E = put(E)
    conds = []
    for c in s['valid_when'].split(' and '):
        m = re.fullmatch(r'(.*?) (<=|>=|<|>) (.*)', c.strip())
        a, b = (put(lang.parse(t, (n,), heads='sympy')) for t in (m.group(1), m.group(3)))
        conds.append(b - a if m.group(2)[0] == '<' else a - b)
    if s['kind'] == 'explicit':
        Y = put(lang.parse(s['y'], (n,), heads='sympy'))
        vals = [Y] + [sp.diff(Y, x, i) for i in range(1, order + 1)]
    elif s['kind'] == 'implicit' and order == 1:
        r = put(lang.parse(s['relation'], (n,), heads='sympy'))
        vals = [y, -sp.diff(r, x) / sp.diff(r, y)]
    else:
        return None
    sub = {y: vals[0], **{D[i]: vals[i] for i in range(1, order + 1)}}
    terms = [t.subs(sub, simultaneous=True) for t in sp.Add.make_args(sp.expand(E))]
    cs = [c.subs(sub, simultaneous=True) for c in conds]
    free = sorted(set().union(*[t.free_symbols for t in terms + cs]), key=str)
    f = lam(free, terms + cs)
    rng, count = random.Random(9), {(i, o): 0 for i in (0, 1) for o in (0, 1)}
    for _ in range(400):
        ck.check()
        env = [number(rng, rng.randrange(9)) * (1 if rng.random() < .7 else 3) for _ in free]
        try:
            with mp.workdps(40):
                v = [mp.mpmathify(t) for t in f(*env)]
                if any(not mp.isfinite(t) or abs(mp.im(t)) > 1e-20 * (1 + abs(t)) for t in v):
                    continue
                t, c = v[:len(terms)], v[len(terms):]
                inside = all(mp.re(q) > 1e-6 for q in c)
                if not inside and all(mp.re(q) > -1e-6 for q in c):
                    continue
                fits = abs(sum(t)) <= mp.mpf(10) ** -20 * sum(abs(q) for q in t)
        except ERR:
            continue
        count[int(inside), int(fits)] += 1
        if count[1, 1] >= 14 and count[0, 0] >= 6:
            break
    good, wrong, out, extra = count[1, 1], count[1, 0], count[0, 0], count[0, 1]
    if wrong:
        return state(False, 'Inside this range the answer fits the equation at %d random points and not at %d.' % (good, wrong), failed=True)
    if good < NEED:
        return state(False, 'Too few points (%d) could be tested inside this range.' % good)
    return state(True, 'Put into the equation at %d random points inside this range, the answer fits%s.' % (good, ', and at %d points outside it does not' % out if out and not extra else '; at points outside it sometimes fits too' if extra else ''), points=good)


# ---------------------------------------------------------------- how far the solution reaches
def exact(g, v, var):
    """a multiple of pi, a fraction or a simple logarithm or root next to v where 1/y or the radicand really vanishes; else the number"""
    for q in (1, 2, 3, 4):                                      # a small fraction: the places are found to about seven digits where a root or logarithm sets in
        if abs(round(v * q) / q - v) < 5e-7:
            return sp.Rational(round(v * q), q)
    for c in (sp.nsimplify(float(v) / 3.141592653589793, rational=True, tolerance=1e-11) * sp.pi, sp.nsimplify(float(v), rational=True, tolerance=1e-11)):
        r = c / sp.pi if c.has(sp.pi) else c
        if r.is_Rational and 0 < r.q < 60 and abs(r.p) < 1000 and abs(float(c) - v) < 1e-9 * (1 + abs(v)):
            return c
    return sp.Float(v, 12)


class watched:
    """while follow.py walks along a solution: notes where the numerical solution itself came to an end, {1: x to the right, -1: x to the left}"""
    def __init__(self, ends):
        self.ends = ends

    def __enter__(self):
        self.old = follow.walk

        def walk(eq, ans, pv, x0, sg, *a):
            d, r, why = self.old(eq, ans, pv, x0, sg, *a)
            if r is None and why in ('end', 'large') and not pv:
                self.ends[sg] = (x0 + sg * d, why)
            else:
                self.ends.pop(sg, None)
            return d, r, why
        follow.walk = walk
        return self

    def __exit__(self, *a):
        follow.walk = self.old
        return False


def grows(at, c, d):
    """does |y| grow without bound when c is approached from the side d? Poles and logarithms: every step of 10^-3 closer adds at least as much as the one before"""
    v = [at(c + d * mp.mpf(10) ** -k) for k in (3, 6, 9)]
    if v[0] is None:
        return False
    if None in v:                                               # too large to hold already before the place itself: exp(1/x)
        l, r = c + d * mp.mpf(10) ** -3, c + d * mp.mpf(10) ** -(6 if v[1] is None else 9)
        for _ in range(60):
            m = (l + r) / 2
            if at(m) is None:
                r = m
            else:
                l = m
        return abs(at(l)) > mp.mpf(10) ** 50
    a, b, e = (abs(q) for q in v)
    return b - a > 1e-3 * (1 + a) and e - b > mp.mpf('.8') * (b - a)


def behind(at, r, d, h):
    """r lies in a short stretch without numbers: its end on the side d, or r itself"""
    z = r + d * h / 10 ** 9
    if at(r) is not None and at(z) is not None:
        return r
    for k in range(1, 60):
        w = r + d * h * mp.mpf(k) / 60
        if at(w) is not None:
            break
    else:
        return r
    for _ in range(90):
        c = (z + w) / 2
        if at(c) is None:
            z = c
        else:
            w = c
    return w


def blowups(at, x0, d, far, n=700):
    """the first place on the side d of x0 where |y| grows without bound, or where y stops being a real number: (place, 'pole' or 'end'), or None"""
    h = mp.mpf(far) / n
    t = x0 + d * mp.mpf('1e-6')
    T, V = [t], [at(t)]
    if V[0] is None:                                            # the start lies on the border of the formula
        return (x0, 'end') if at(x0 - d * mp.mpf('1e-6')) is not None and all(at(x0 + d * mp.mpf(q)) is None for q in ('.01', '.1', '1')) else None
    for i in range(1, n + 2):
        u = t + d * h * i
        b = at(u)
        if b is None:                                           # not real any more, or exactly a pole
            l, r = T[-1], u
            for _ in range(90):
                c = (l + r) / 2
                if at(c) is None:
                    r = c
                else:
                    l = c
            if grows(at, r, -d):                                # numbers too large to hold, next to a place like that of exp(1/x): the place is the other end
                return behind(at, r, d, h), 'pole'
            w = at(r + d * h / 7)
            n = at(l - d * mp.mpf(10) ** -9)
            if w is not None and n is not None and abs(w - n) < 1e-3 * (1 + abs(w)):
                b, u = w, r + d * h / 7                         # a gap that can be filled
            else:
                return r, 'end'
        T.append(u)
        V.append(b)
        if len(V) > 2 and abs(V[-2]) >= abs(V[-3]) and abs(V[-2]) >= abs(V[-1]) or len(V) > 1 and V[-1] * V[-2] < 0 and min(abs(V[-1]), abs(V[-2])) > .5:
            tops = []
            for l, r in ((T[max(0, len(T) - 3)], T[-2]), (T[-2], T[-1])):       # the largest value between the three points
                for _ in range(150):
                    c1, c2 = l + (r - l) / 3, r - (r - l) / 3
                    v1, v2 = at(c1), at(c2)
                    if v1 is None or v2 is None:
                        l = r = c1 if v1 is None else c2
                        break
                    l, r = (c1, r) if abs(v1) < abs(v2) else (l, c2)
                c = (l + r) / 2
                tops.append((mp.inf if at(c) is None else abs(at(c)), c))
            c = max(tops)[1]
            if grows(at, c, -d):
                return behind(at, c, d, h), 'pole'
    return None


def life(p, s, ends):
    """explicit answer without letters that has passed the test along the solution: where the solution ends, up to 14 away. A place where the answer grows
    without bound is an end by itself; a place where the formula only stops being real must also be the end of the numerical solution (ends).
    {"lo", "hi": numbers or None, "tex", "say"} or None when no end was found"""
    ends = ends or {}
    if s.get('kind') != 'explicit' or 'y' not in s or s.get('valid_when') or p.get('functions') or not p.get('conditions') or p.get('type') == 'system':
        return None
    m = re.match(r'[^()]*(?:\(\w+\))?\((.*)\)\s*=', p['conditions'][0])
    x, x0 = sp.Symbol(p['variable'], real=True), lang.parse(m.group(1), heads='sympy')
    e = real(lang.parse(s['y'], heads='sympy'))
    if not x0.is_number or e.free_symbols - {x} or e.has(sp.Integral):
        return None
    f, x0 = lam([x], e), mp.mpf(sp.N(x0, 30))
    o = {}
    with mp.workdps(30):
        for d in (1, -1):
            r = blowups(real_at(f), x0, d, follow.REACH)
            if r and (r[1] == 'pole' or abs(r[0] - x0) < 1e-9 or d in ends and abs(r[0] - ends[d][0]) < 2e-2 * (1 + abs(ends[d][0]))):
                o[d] = r
    if not o:
        return None
    lo, hi = (exact(e, float(o[d][0]), x) if d in o else None for d in (-1, 1))
    t = between(lo, hi, p['variable'])
    kinds = {v[1] for v in o.values()}
    slope = 'the equation gives no definite slope any more'
    if kinds == {'pole'}:
        say, why = 'The solution through this start value exists for', 'At both ends it grows without bound.' if len(o) == 2 else 'There it grows without bound.'
    else:
        say = 'This answer reaches over'
        why = ('At one end it grows without bound; at the other ' if len(kinds) == 2 else 'At both ends ' if len(o) == 2 else 'At the end ') + slope + ', and beyond %s the formula has no real value.' % ('them' if len(o) == 2 and len(kinds) == 1 else 'it')
    if len(o) == 1 and not any(ends[d][1] == 'end' for d in ends if d not in o):
        why += ' On the other side no end was found up to %d away from the start.' % follow.REACH
    return {'lo': None if lo is None else str(lo), 'hi': None if hi is None else str(hi), 'kind': {'lo': o[-1][1] if -1 in o else None, 'hi': o[1][1] if 1 in o else None}, 'tex': t, 'say': '%s $%s$%s. %s' % (say, t, about(lo, hi, p['variable']), why)}


def real_at(f):
    """the formula as a function: a real number, or None where it is not real or not finite"""
    def at(t):
        try:
            v = mp.mpmathify(f(t))
        except ERR:
            return None
        return mp.re(v) if mp.isfinite(v) and abs(mp.im(v)) <= 1e-18 * (1 + abs(v)) else None
    return at


def apart(p, a):
    """a general answer: one sentence about the places where its solutions end. Tested with two sets of constants: places that stay are singular places of the
    equation, places that move belong to each solution"""
    if p.get('conditions') or p.get('functions') or p['type'] == 'system' or len(a['solutions']) != 1:
        return None
    s = a['solutions'][0]
    if s.get('kind') != 'explicit' or 'y' not in s or s.get('valid_when') or 'Integral(' in s['y']:
        return None
    x = sp.Symbol(p['variable'], real=True)
    e = real(lang.parse(s['y'], (p['function'],), heads='sympy'))
    ps = sorted(e.free_symbols - {x}, key=str)
    if not any(re.fullmatch(r'C\d+', q.name) for q in ps) or any(not re.fullmatch(r'C\d+', q.name) for q in ps) or e.count_ops() > 250:
        return None
    seen = []
    with mp.workdps(30):
        for pv in ([mp.mpf(131 + 58 * i) / 97 for i in range(len(ps))], [mp.mpf(83 + 171 * i) / 89 for i in range(len(ps))], [-mp.mpf(71 + 39 * i) / 61 for i in range(len(ps))]):
            f = lam([x] + ps, e)
            at = real_at(lambda t: f(t, *pv))
            P = []
            for d in (1, -1):
                z = mp.mpf('.0317') * d
                while abs(z) < 12 and len(P) < 8:
                    r = blowups(at, z, d, 12 - abs(z), 330)
                    if not r:
                        break
                    if r[1] == 'pole':
                        P.append(r[0])
                    z = r[0] + d * mp.mpf('1e-3')
                    if at(z + d * mp.mpf('1e-6')) is None:
                        break
                r = blowups(at, z if abs(z) < 1 else mp.mpf('.0317') * d, -d, .1)              # 0 itself
                if r and r[1] == 'pole':
                    P.append(r[0])
            seen.append(P)
            if not P:                                          # one set without such a place: nothing is said
                return None
    stay = [q for q in seen[0] if all(any(abs(q - r) < 1e-6 for r in P) for P in seen[1:])]
    fixed = []
    for q in sorted(float(t) for t in stay):
        if not fixed or q - fixed[-1] > 1e-6:
            fixed.append(q)
    moves = sum(any(all(abs(q - r) > 1e-4 for r in stay) for q in P) for P in seen) >= 2
    v = tex(x)
    if fixed:
        many = len(fixed) > 3
        at = ' and '.join('$%s = %s$' % (v, short(exact(None, t, x))[1]) for t in (sorted(fixed, key=lambda t: (abs(t), -t))[:2] if many else fixed)) + (' and further places' if many else '')
        return 'At %s the solutions grow without bound (seen with three sets of constants). So the formula gives solutions on each side of %s, not across; the constants may differ from side to side.' % (at, 'it' if len(fixed) == 1 else 'these places')
    if moves:
        return 'Each solution ends where this formula grows without bound; that place depends on the constant%s.' % ('' if len(ps) == 1 else 's')
    return None


# ---------------------------------------------------------------- integrals from the start, integrals with a letter in the limits
def poles(f, l, h):
    """places from l to h where f (a function of one number) grows like 1/r or faster, so that no integral over them has a finite value"""
    n = int(min(1600, max(160, (h - l) * 20)))

    def size(t):
        try:
            v = abs(mp.mpmathify(f(mp.mpf(t))))
            return float(1 / v) if v and mp.isfinite(v) else 0.0 if not mp.isfinite(v) else 1e300
        except (ZeroDivisionError, OverflowError):
            return 0.0
        except ERR:
            return 1e300
    with mp.workdps(20):
        P = [l + (h - l) * (i + .29) / n for i in range(n)]
        V, out = [size(t) for t in P], []
        for i in range(n):
            if i and V[i - 1] < V[i] or i < n - 1 and V[i + 1] < V[i] or V[i] > .5:
                continue
            u, v = (P[i - 1] if i else l), (P[i + 1] if i < n - 1 else h)
            for _ in range(80):
                s, t = u + (v - u) / 3, v - (v - u) / 3
                if size(s) < size(t):
                    v = t
                else:
                    u = s
            c = (u + v) / 2
            grow = []
            for d in (1, -1):
                a, b = size(c + d * 2e-4), size(c + d * 2e-7)
                if (c - l) * d > -1e-9 or (h - c) * d < 1e-9 or True:
                    grow.append(mp.log(a / b) / mp.log(1000) if a and b and a < 1e299 and b < 1e299 else 0)
            if size(c) < 1e-9 and max(grow) > .97 and not any(abs(c - q) < 1e-6 for q in out):
                out.append(c)
    return out


def tail(g, a, side):
    """has the integral of g (a function of one number) from a to the side a finite value beside a? True, False or None"""
    D = []
    with mp.workdps(30):
        try:
            for k in range(1, 9):
                l, h = mp.mpf(10) ** -(k + 1), mp.mpf(10) ** -k
                q = mp.quad(lambda t: g(a + side * mp.exp(t)) * mp.exp(t), mp.linspace(mp.log(l), mp.log(h), 5))
                if not mp.isfinite(q):
                    return None
                D.append(q)
            if all(abs(q) < 1e-25 or abs(q) <= mp.mpf('.9') * abs(r) for r, q in zip(D[2:], D[3:])):
                return True
            if any(abs(mp.im(q)) > 1e-12 * (1 + abs(q)) for q in D):
                return None
            D = [mp.re(q) for q in D]
            if _grows(D) or _slow(lambda t: g(a + side / t) / t ** 2, 10):
                return False
        except (*ERR, NotImplementedError):
            pass
    return None


def from_start(p, texts):
    """integrals from the start value to the variable that are left in an answer: (True, False or None: have they a finite value beside the start?, sentence about where they end or None)"""
    x = sp.Symbol(p['variable'])
    names, fs = tuple(p.get('functions_wanted') or [p['function']]), tuple(p.get('functions') or ())
    ok, lo, hi = True, None, None
    for t in texts:
        for I in lang.parse(t, names, fs, heads='sympy').atoms(sp.Integral):
            if len(I.limits) != 1 or len(I.limits[0]) != 3:
                continue
            s, a, b = I.limits[0]
            if b != x or a.has(x) or I.function.has(sp.Integral, x):
                continue
            g = concrete(I.function)
            ps = sorted((g.free_symbols | a.free_symbols) - {s}, key=str)
            rng = random.Random(4)
            env = {q: sp.Rational(rng.randint(40, 260), 97) for q in ps}
            f, a0 = lam([s], g.subs(env)), mp.mpf(sp.N(a.subs(env), 30))
            sides = [tail(f, a0, 1), tail(f, a0, -1)]
            if False in sides:
                ok = False
            elif True not in sides and ok:
                ok = None
            if ps or fs or ok is not True:
                continue
            c = float(a0)
            r = [q for q in poles(f, c, c + follow.REACH) if q > c + 1e-6]
            l = [q for q in poles(f, c - follow.REACH, c) if q < c - 1e-6]
            hi = min([q for q in (hi, min(r, default=None)) if q is not None], default=None)
            lo = max([q for q in (lo, max(l, default=None)) if q is not None], default=None)
    if lo is None and hi is None:
        return ok, None
    X = sp.Symbol(p['variable'], real=True)
    a, b = (None if v is None else exact(None, v, X) for v in (lo, hi))
    t = between(a, b, p['variable'])
    return ok, {'lo': None if a is None else str(a), 'hi': None if b is None else str(b), 'kind': {'lo': 'pole' if a is not None else None, 'hi': 'pole' if b is not None else None}, 'tex': t,
                'say': 'The integral has a finite value only for $%s$%s. There the integrand grows too fast, and the solution through this start value ends.' % (t, about(a, b, p['variable']))}


def limit_letters(p, given):
    """an integral with letters in its limits: for which of them does a pole of the integrand lie between the limits? None: for none that was tried.
    {"valid", "never"} as conditions when there is one letter; {"draws"} (numbers without a pole between the limits) when there are more"""
    from fractions import Fraction as Fr
    x = sp.Symbol(p['variable'])
    f, a, b = (lang.parse(str(p[k]), heads='sympy') for k in ('integrand', 'lower', 'upper'))
    L = sorted((f.free_symbols | a.free_symbols | b.free_symbols) - {x}, key=str)
    if not (a.free_symbols | b.free_symbols) or f.has(sp.Integral):
        return None
    F, E = lam([x] + L, f), lam(L, [a, b])
    ass = p.get('assume') or {}

    def good(v):
        """True, or 'pole' or 'complex'"""
        try:
            with mp.workdps(20):
                l, h = (mp.mpmathify(t) for t in E(*[mp.mpf(q) for q in v]))
                if mp.im(l) or mp.im(h):
                    return 'complex'
                l, h = sorted((float(max(-40, min(40, mp.re(t)))) for t in (l, h)))
                g = lambda t: F(t, *[mp.mpf(q) for q in v])
                for i in range(7):
                    try:
                        q = mp.mpmathify(g(l + (h - l) * (i + .41) / 7))
                    except ERR:
                        continue
                    if abs(mp.im(q)) > 1e-12 * (1 + abs(q)):
                        return 'complex'
                return 'pole' if h - l > 1e-9 and poles(g, l, h) else True
        except (*ERR, ck.Timeout):
            return 'complex'
    if len(L) > 1:
        rng, ds, bad = random.Random(12), [], 0
        c = logic(given) if given else None
        for i in range(60):
            e = {q.name: Fr(rng.randint(20, 420), 101) * (1 if ass.get(q.name) == 'positive' or rng.random() < .6 else -1) for q in L}
            if c and not fulfilled(c, e):
                continue
            r = good([e[q.name].numerator / e[q.name].denominator for q in L])
            bad += r != True                                    # noqa: E712
            if r is True and len(ds) < 5:
                ds.append(e)
            if len(ds) == 5 and i > 24:
                break
        return {'draws': ds} if bad else None
    s = L[0].name
    sg = ass.get(s, '')
    if 'integer' in sg:
        return None
    G = [-60.3, -41.1, -27.2, -20.4, -15.3] + [i * .173 + .0411 for i in range(-70, 70)] + [15.1, 20.2, 27.4, 41.3, 60.1]
    G = [t for t in G if not (sg.startswith(('positive', 'nonneg')) and t < 0 or sg == 'negative' and t > 0)]
    if given:
        c = logic(given)
        G = [t for t in G if fulfilled(c, {s: Fr(t).limit_denominator(10 ** 6)})]
    V = [good([t]) for t in G]
    if all(v is True for v in V) or not any(v is True for v in V):
        return None

    def border(u, v):
        up = good([u]) is True
        for _ in range(34):
            m = (u + v) / 2
            if (good([m]) is True) == up:
                u = m
            else:
                v = m
        t = (u + v) / 2
        for k in [sp.Rational(round(t * q), q) for q in range(1, 13)] + [sp.pi * sp.Rational(round(t * q / 3.141592653589793), q) for q in range(1, 13)]:
            if abs(float(k) - t) < 1e-4:                        # double poles are felt a little before the place itself
                return k
        return sp.Rational(str(round(t, 6)))
    comps, i = [], 0
    while i < len(G):
        if V[i] is not True:
            i += 1
            continue
        j = i
        while j + 1 < len(G) and V[j + 1] is True:
            j += 1
        if j > i or len(comps) < 1:
            comps.append((border(G[i], G[i - 1]) if i else None, border(G[j], G[j + 1]) if j + 1 < len(G) else None))
        i = j + 1
    if len(comps) > 3 or not comps:
        return {'draws': [{s: Fr(t).limit_denominator(1000)} for t, v in zip(G, V) if v is True][::max(1, sum(v is True for v in V) // 5)][:5]}
    word = lambda l, h, o: ' and '.join(q for q in (None if l is None else '%s %s %s' % (s, '>' + o, lang.show(l)), None if h is None else '%s %s %s' % (s, '<' + o, lang.show(h))) if q)
    valid = ' or '.join(('(%s)' if ' and ' in word(*c, '') and len(comps) > 1 else '%s') % word(*c, '') for c in comps)
    low = sorted(comps, key=lambda c: -1e9 if c[0] is None else float(c[0]))
    gaps = [(None, low[0][0])] if low[0][0] is not None else []
    gaps += [(u[1], v[0]) for u, v in zip(low, low[1:])] + ([(low[-1][1], None)] if low[-1][1] is not None else [])
    never = ' or '.join(('(%s)' if ' and ' in word(*g, '=') and len(gaps) > 1 else '%s') % word(*g, '=') for g in gaps) if all(v is True or v == 'pole' for v in V) else None
    if sg.startswith(('positive', 'nonneg')) and never:
        never = None if all(g[1] is not None and float(g[1]) <= 0 for g in gaps) else never
    return {'valid': '%s and %s' % (('(%s)' % given if ' or ' in given else given), ('(%s)' % valid if ' or ' in valid else valid)) if given else valid, 'never': never}


# ---------------------------------------------------------------- integrals without a finite value
def diverges(p, where, clock):
    """the integral up to the bad place, cut off at 10^-1, 10^-2, .. (or 10^1, 10^2, .. for infinity)"""
    x = sp.Symbol(p['variable'], real=True)
    f, a, b = (real(lang.parse(str(p[k]), (), tuple(p.get('functions') or ()), heads='sympy')) for k in ('integrand', 'lower', 'upper'))
    v = tex(x)
    if 'letters' in where or not re.match(r'at (?:infinity|-?[\d.]+(?:e-?\d+)?)', where):
        ds = diverges_for(p, None, clock)
        if ds:
            return state(True, 'The integral had no finite value for any of the numbers tried: %s.' % tried(ds), status='diverges', where=where)
        return state(False, 'The numerical integration of the program finds no finite value. A second test did not settle it.', status='diverges', where=where)
    far = 'infinity' in where
    out = {'status': 'diverges', 'where': where}
    head = 'The integral has no finite value'
    ps = sorted((f.free_symbols | a.free_symbols | b.free_symbols) - {x}, key=str)
    F = lam([x] + ps, f)
    rng = random.Random(3)
    pv = [abs(number(rng, 1)) for _ in ps]
    val = lambda t: mp.mpmathify(lam(ps, t)(*pv)) if ps else mp.mpmathify(sp.N(t, 30)) if t.is_finite else mp.inf * (1 if t > 0 else -1)
    note = ' (tested with %s)' % ', '.join('%s = %s' % (s, mp.nstr(q, 4)) for s, q in zip(ps, pv)) if ps else ''

    def part(l, r):
        q = mp.quad(lambda t: F(t, *pv), mp.linspace(l, r, 9))
        if abs(mp.im(q)) > 1e-12 * (1 + abs(q)):
            raise ValueError
        return mp.re(q)
    try:
        with mp.workdps(30):
            A, B = val(a), val(b)
            if A > B:
                A, B = B, A
            if far:
                sides = [d for d, t in ((1, B), (-1, A)) if mp.isinf(t)]
                for d in sides:
                    c = (A if d > 0 else -B)
                    c = mp.mpf(max(1, c + 1)) if mp.isfinite(c) else mp.mpf(1)
                    if 'oscillates' in where:
                        w = []
                        for X in (1000, 10000, 100000):
                            q, m, l = mp.mpf(0), mp.mpf(0), mp.mpf(0)
                            for i in range(40):
                                q += part(d * (X + mp.mpf(i) / 2), d * (X + mp.mpf(i + 1) / 2))
                                m, l = max(m, q), min(l, q)
                            w.append(m - l)
                        if min(w) > 1e-3 and w[2] > .7 * w[0]:
                            out.update(state(True, '%s: for large $%s$ the integrand keeps swinging and does not die out. Between %s = 100000 and 100020 the integral up to there still goes up and down by %s%s.' % (head, v, x.name, '$%s$' % _size(w[2]), note)))
                            return out
                        continue
                    D = []
                    for k in range(0, 9):
                        try:
                            D.append(part(d * c * 10 ** k, d * c * 10 ** (k + 1)) * d)
                        except OverflowError:                   # exp of a huge number
                            break
                    ks = (2, 5, 8) if len(D) == 9 else (1, 2, 3)
                    if len(D) < 3:
                        continue
                    slow = len(D) == 9 and not _grows(D) and _slow(lambda t: F(d * t, *pv) * d, mp.e ** mp.e if c < 15 else c)
                    if slow:
                        out.update(state(True, '%s, because the integrand does not get small fast enough for $%s %s$. The integral grows without bound, though very slowly%s.' % (head, v, r'\to \infty' if d > 0 else r'\to -\infty', note)))
                        return out
                    if _grows(D):
                        table = ', '.join('$%s$' % _size(sum(D[:k])) for k in ks)
                        goes = r'\to \infty' if d > 0 else r'\to -\infty'
                        u = lambda k: '$%s10^{%d}$' % ('-' if d < 0 else '', k) if c == 1 else r'$%s \cdot 10^{%d}$' % (_size(d * c), k)
                        out.update(state(True, '%s, because the integrand does not get small fast enough for $%s %s$. From $%s = %s$ to %s, %s, %s the integral is %s, and it keeps growing%s.' % (
                            head, v, goes, v, _size(d * c) if c != 1 else str(d), *[u(k) for k in ks], table, note)))
                        return out
            else:
                m = re.match(r'at (\S+)$', where)
                P = mp.mpf(m.group(1))
                s = exact(None, float(P), x)
                if s.is_Rational and s.q < 13:
                    P = mp.mpf(s.p) / s.q
                else:
                    try:                                        # the place comes with eight digits: there 1/f is 0
                        z = mp.findroot(lambda t: 1 / F(t, *pv), (P + mp.mpf('1e-7'), P - mp.mpf('2e-7')), tol=1e-40, maxsteps=60, verify=False)
                        P = mp.re(z) if abs(z - P) < 1e-6 * (1 + abs(P)) else P
                    except ERR:
                        pass
                q = exact(None, float(P), x)
                P = mp.mpf(sp.N(q, 30)) if abs(mp.mpf(sp.N(q, 30)) - P) < 1e-9 * (1 + abs(P)) else P
                name = short(q)[1]
                for d in (1, -1):
                    room = (B - P if d > 0 else P - A)
                    if room <= mp.mpf('1e-9'):
                        continue
                    r = min(mp.mpf('0.1'), room / 2)
                    D = []
                    for k in range(0, 9):
                        l, h = r * mp.mpf(10) ** -(k + 1), r * mp.mpf(10) ** -k
                        D.append(mp.re(mp.quad(lambda t: F(P + d * mp.exp(t), *pv) * mp.exp(t), mp.linspace(mp.log(l), mp.log(h), 5))))
                    if not _grows(D) and _slow(lambda t: F(P + d / t, *pv) / t ** 2, max(1 / r, mp.e ** mp.e)):
                        out.update(state(True, '%s, because the integrand grows too fast near $%s = %s$. The part beside it grows without bound, though very slowly%s.' % (head, v, name, note)))
                        return out
                    if _grows(D):
                        s = [mp.log(abs(F(P + d * r * mp.mpf(10) ** -k, *pv))) for k in (7, 8)]
                        n = (s[1] - s[0]) / mp.log(10)
                        out.update(state(True, '%s, because the integrand grows too fast near $%s = %s$. The part beside it, cut off at the distance %s, %s, %s, is %s, %s, %s: it grows without bound%s.' % (
                            head, v, name, *['$%s$' % _size(r * mp.mpf(10) ** -k) for k in (2, 5, 8)], *['$%s$' % _size(sum(D[:k])) for k in (2, 5, 8)], note), power=float(n)))
                        return out
    except (ck.Timeout, *ERR, NotImplementedError, AttributeError, TypeError, KeyError, NameError):
        pass
    w = 'at infinity' if far else 'at $%s = %s$' % (v, where.replace('at ', ''))
    out.update(state(False, 'The numerical integration of the program finds no finite value, because of what happens %s. A second test did not settle it.' % w))
    return out


def diverges_for(p, text, clock):
    """does the integral have no finite value for letters that fit the condition? Three draws, each with numbers put in; None when that was not settled for all"""
    x = p['variable']
    names = sorted({s.name for k in ('integrand', 'lower', 'upper') for s in lang.parse(str(p[k]), heads='sympy').free_symbols} - {x})
    ds = draws(names, p.get('assume'), text, 1 if text and re.fullmatch(r'\w+ = [-\d/()]+', text) else 3, seed=5)
    if not ds:
        return None
    if text and re.fullmatch(r'\w+ = [-\d/()]+', text):
        ds = ds[:1]
    for e in ds:
        put = {sp.Symbol(n): sp.Rational(v.numerator, v.denominator) for n, v in e.items()}
        q = {k: v for k, v in p.items() if k != 'assume'}
        f, a, b = (sp.simplify(lang.parse(str(p[k]), heads='sympy').subs(put)) if k == 'integrand' else lang.parse(str(p[k]), heads='sympy').subs(put) for k in ('integrand', 'lower', 'upper'))
        q.update(integrand=lang.show(f), lower=lang.show(a), upper=lang.show(b))
        A, B = sorted((float(sp.N(t)) if t.is_finite else float('inf') * (1 if t > 0 else -1)) for t in (a, b))
        w = ['at %.10g' % t for t in (A, B) if abs(t) < 1e300] + (['at infinity'] if abs(A) > 1e300 or abs(B) > 1e300 else [])
        l, h = max(A, min(B, 0) - 30), min(B, max(A, 0) + 30)
        g = lam([sp.Symbol(x)], f)

        def size(t):
            try:
                v = abs(mp.mpmathify(g(mp.mpf(t))))
                return float(1 / v) if v and mp.isfinite(v) else 0.0 if not mp.isfinite(v) else 1e300
            except ERR:
                return 0.0
        V = [(size(l + (h - l) * (i + .5) / 300), l + (h - l) * (i + .5) / 300) for i in range(300)]
        for i in range(1, 299):                                 # poles inside
            if V[i][0] <= V[i - 1][0] and V[i][0] <= V[i + 1][0] and V[i][0] < .2:
                u, v = V[i - 1][1], V[i + 1][1]
                for _ in range(70):
                    s, t = u + (v - u) / 3, v - (v - u) / 3
                    if size(s) < size(t):
                        v = t
                    else:
                        u = s
                if size((u + v) / 2) < 1e-6:
                    w.insert(0, 'at %.10g' % ((u + v) / 2))
        if clock.left() < .5 or not any(diverges(q, t, clock)['state'] == 'checked' for t in w[:6]):
            return None
    return ds


def _grows(D):
    """the pieces over each power of ten do not get smaller, and keep their sign"""
    t = D[-5:]
    return all(q * t[-1] > 0 for q in t) and all(abs(q) >= .97 * abs(r) for r, q in zip(t, t[1:])) and abs(t[-1]) > 1e-12


def _slow(g, start):
    """integrals like that of 1/(x ln x): equal pieces on the scale ln ln t; g(t) from t = start to infinity"""
    with mp.workdps(320):
        s0, D = mp.log(mp.log(start)), []
        for k in range(8):
            D.append(mp.re(mp.quad(lambda s: g(mp.exp(mp.exp(s))) * mp.exp(mp.exp(s)) * mp.exp(s), [s0 + mp.mpf(k) / 2, s0 + mp.mpf(k + 1) / 2], maxdegree=4)))
        return _grows(D)


def _size(q):
    """TeX of a number with about four digits"""
    if q == 0:
        return '0'
    e = int(mp.floor(mp.log10(abs(q)) + mp.mpf('1e-6')))
    if -4 < e < 6:
        t = mp.nstr(q, 4, min_fixed=-6, max_fixed=8)
        return t[:-2] if t.endswith('.0') else t
    m = mp.nstr(q / mp.mpf(10) ** e, 3)
    m = m[:-2] if m.endswith('.0') else m
    return '10^{%d}' % e if m == '1' else r'%s \cdot 10^{%d}' % (m, e)


# ---------------------------------------------------------------- values that contradict each other
def impossible(p, clock):
    """the general solution of the linear equation is found and checked; a combination of the given values that is 0 for every solution of the homogeneous
    equation, but not for the values asked for, is the proof (in numbers with 50 digits)"""
    from ..solve import solve
    from .proof import prove
    out = {'status': 'no solution'}
    no = 'No solution fits all the given values.'
    try:
        q = {k: v for k, v in p.items() if k != 'conditions'}
        q['type'] = 'ode'
        with ck.limit(max(1.0, clock.left() * .8), ck.Timeout):
            a = solve(q, max(1.0, clock.left() * .4), {'fricas': False})
            if not a or prove(q, a, ck.Clock(max(1.0, clock.left() * .5)))['state'] != 'checked':
                raise ValueError
            out['general'] = a
            x = sp.Symbol(p['variable'], real=True)
            e = real(lang.parse(a['solutions'][0]['y'], (p['function'],), heads='sympy'))
            C = sorted([c for c in e.free_symbols if re.fullmatch(r'C\d+', c.name)], key=lambda c: int(c.name[1:]))
            if len(C) != p['order'] or any(sp.diff(e, c).has(*C) for c in C):
                raise ValueError
            cd = []
            for t in p['conditions']:
                m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', t)
                k = int(m.group(1) or 1) if m.group(2) else 0
                x0, v = (real(lang.parse(m.group(i), heads='sympy')) for i in (4, 5))
                d = sp.diff(e, x, k).subs(x, x0)
                cd.append((k, x0, v, d))
            free = set().union(*[(d - v).free_symbols for _, _, v, d in cd]) - set(C)
            if free:
                raise ValueError
            with mp.workdps(50):
                M = mp.matrix([[mp.mpmathify(sp.N(sp.diff(d, c), 50)) for c in C] for _, _, _, d in cd])
                r = [mp.mpmathify(sp.N(v - d.subs({c: 0 for c in C}), 50)) for _, _, v, d in cd]
                U, S, _ = mp.svd_r(M)
                size = max(S) or 1
                null = [i for i in range(len(cd)) if i >= len(S) or S[i] < mp.mpf(10) ** -35 * size]
                w = next(([U[j, i] for j in range(len(cd))] for i in null if abs(sum(U[j, i] * r[j] for j in range(len(cd)))) > mp.mpf(10) ** -10 * (1 + max(abs(t) for t in r))), None)
            if w is None:
                raise ValueError
            big = max(w, key=abs)
            w = [sp.nsimplify(sp.Float(str(t / big), 40), [sp.sqrt(2), sp.sqrt(3)], tolerance=1e-25) if abs(t) > 1e-30 else sp.S.Zero for t in w]
            plain = all(t.count_ops() < 6 for t in w)
            out.update(state(True, no))
            if plain:
                y = p['function']
                L, given = [], sp.S.Zero
                for t, (k, x0, v, d) in zip(w, cd):
                    given += t * v
                    if t != 0:
                        L.append((t, "%s%s(%s)" % (tex(sp.Symbol(y)), "'" * k if k < 4 else '^{(%d)}' % k, tex(x0))))
                const = sp.nsimplify(sp.simplify(sum(t * d.subs({c: 0 for c in C}) for t, (_, _, _, d) in zip(w, cd))))
                s = ''
                for t, n in L:
                    c = '' if abs(t) == 1 else tex(abs(t)) + r'\,'
                    s += (' - ' if t < 0 else ' + ' if s else '') + c + n
                out['say'] = no + ' Every solution of this equation has $%s = %s$ (tested in 50 digits); the values asked for would give $%s$.' % (s.strip(), tex(const), tex(sp.nsimplify(sp.simplify(given))))
            else:
                out['say'] = no + ' The conditions for the constants contradict each other (tested in 50 digits).'
            return out
    except (ck.Timeout, *ERR, NotImplementedError, AttributeError, KeyError, IndexError, sp.PolynomialError, lang.ParseError):
        out.update(state(False, 'The program found that no choice of the constants of the general solution fits all the given values. This was not tested a second time.'))
        return out
