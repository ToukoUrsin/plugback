"""Steps for an equation whose right side jumps or has corners, with start values: piece by piece. On each piece the equation is an ordinary one and is
explained like any other (explain.py); at the end of a piece y, y', .. (all but the highest derivative) are the start values of the next one.
Every piece is tested by itself, and the pieces of the answer must meet the ends of the steps."""
import re

import mpmath as mp
import sympy as sp

from .. import lang
from ..nums import ERR, lam
from . import jumps, where
from .base import NoSteps, Work, real
from .tex import tex

SWITCH = (sp.sign, sp.Abs, sp.floor, sp.ceiling, sp.Piecewise)
MOST = 4


class Elsewhere(NoSteps):
    """no case for this file: the ordinary way is tried"""


class Parts:
    """what stands for Work here: the works of the pieces, in the order of the steps"""
    def __init__(self, parts):
        self.parts, self.steps, self.better, self.explicit = parts, [s for _, _, w in parts for s in w.steps], None, None


def spelled(e):
    """max and min of two functions with |..|, so that there is one kind of corner"""
    def two(t, s):
        a, b = t.args[0], t.func(*t.args[1:])
        return (a + b + s * sp.Abs(a - b)) / 2
    for _ in range(4):
        e = e.replace(lambda t: isinstance(t, sp.Max), lambda t: two(t, 1)).replace(lambda t: isinstance(t, sp.Min), lambda t: two(t, -1)) if hasattr(e, 'replace') else e
    return e


def on(e, x, at):
    """e without jumps, as it is around x = at"""
    def f(t):
        a = t.args[0]
        if isinstance(t, sp.Piecewise):
            for v, c in t.args:
                if c == True or bool(c.subs(x, at)):               # noqa: E712
                    return v
            raise NoSteps('pieces')
        v = sp.N(a.subs(x, at))
        if not v.is_number or v.is_real is False or abs(v) < 1e-9:
            raise NoSteps('pieces')
        return sp.Integer(1 if v > 0 else -1) if isinstance(t, sp.sign) else a * (1 if v > 0 else -1) if isinstance(t, sp.Abs) else sp.Integer(sp.floor(v) if isinstance(t, sp.floor) else sp.ceiling(v))
    for _ in range(6):
        q = [t for t in sp.preorder_traversal(e) if isinstance(t, SWITCH) and x in t.free_symbols]
        q = [t for t in q if not any(isinstance(s, SWITCH) and x in s.free_symbols for a in t.args for s in sp.preorder_traversal(a))]
        if not q:
            return e
        e = e.xreplace({t: f(t) for t in q})
    raise NoSteps('pieces')


def applies(p):
    return p.get('conditions') and p.get('type') != 'system' and not p.get('functions') and re.search(r'\b(sign|abs|floor|ceiling|piecewise|min|max)\(', p['equation'])


def explain(p, answer, c):
    from .explain import explain as one
    n, s = p['function'], answer['solutions'][0]
    x = sp.Symbol(p['variable'])
    F = sp.Function(n)(x)
    m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)\s*=\s*(.*)$', p['conditions'][0])
    E = spelled(lang.parse(p['equation'], (n,), heads='sympy'))
    S = [t for t in sp.preorder_traversal(E) if isinstance(t, SWITCH)]
    x0 = lang.parse(m.group(4), heads='sympy')
    if len(answer['solutions']) != 1 or s['kind'] != 'explicit' or s.get('valid_when') or any(t.free_symbols - {x} for t in S):
        raise NoSteps('pieces')
    if any(t.has(F) for t in S):
        return one_side(p, s, c, E, S, F, x, x0, one)
    Y = lang.parse(s['y'], (n,), heads='sympy')
    a, b = float(sp.N(x0)) - jumps.REACH, float(sp.N(x0)) + jumps.REACH
    J = set()
    for t in S:                                                  # corners count like jumps: where |g| or a condition changes over
        for g in [sp.sign(t.args[0])] if isinstance(t, sp.Abs) else [sp.sign(r.lhs - r.rhs) for r in t.atoms(sp.core.relational.Relational)] if isinstance(t, sp.Piecewise) else [t]:
            J |= set(jumps.places(g, x, a, b))
    J = sorted(where.exact(None, q, x) for q in J)
    if not J:
        raise Elsewhere('no jump')
    if len(J) >= MOST:
        raise NoSteps('more than %d pieces' % MOST)
    order = p['order']
    cells = list(zip([None] + J, J + [None]))
    mid = lambda l, h: l + 1 if h is None else h - 1 if l is None else (l + h) / 2
    first = next(i for i, (l, h) in enumerate(cells) if (l is None or l <= x0) and (h is None or x0 < h))
    texts = {first: list(p['conditions'])}
    out, v = [], tex(sp.Symbol(p['variable'], real=True))
    for i in list(range(first, len(cells))) + list(range(first - 1, -1, -1)):
        c.check() if hasattr(c, 'check') else None
        l, h = cells[i]
        at = mid(l, h)
        at = sp.Rational(str(round(float(at), 6)))
        eq, y = on(E, x, at), on(Y, x, at)
        if i != first:
            left = i > first
            z = l if left else h                                 # where this piece touches the one before it
            old = sp.nsimplify(z) if z.is_Float else z
            y0 = on(Y, x, sp.Rational(str(round(float(mid(*cells[i - 1 if left else i + 1])), 6))))
            vals = [sp.simplify(sp.diff(y0, x, k).subs(x, old)) for k in range(order)]
            mine = [sp.diff(y, x, k).subs(x, old) for k in range(order)]
            if any(abs(sp.N(q - r, 30)) > 1e-18 * (1 + abs(sp.N(q, 30))) for q, r in zip(vals, mine) if not (q - r).free_symbols):
                raise NoSteps('the pieces do not meet')
            texts[i] = ['%s(%s) = %s' % (n if not k else 'D(%s)' % n if k == 1 else 'D%d(%s)' % (k, n), lang.show(old), lang.show(q)) for k, q in enumerate(vals)]
        q = {k: r for k, r in p.items() if k not in ('equation', 'conditions')}
        lhs, rhs = halves(p['equation'], n, x, at)
        q.update(equation='%s = %s' % (lang.show(lhs), lang.show(rhs)), conditions=texts[i])
        d, w = one(q, {'solutions': [{'kind': 'explicit', 'y': lang.show(y)}]}, max(1.0, min(6, c.left() - .5)))
        if not d['full']:
            raise NoSteps('piece %s: %s' % (where.between(l, h, p['variable']), d['why']))
        last = w.text(w.better['solutions'][0]['y']) if getattr(w, 'better', None) else w.text(lang.show(y))
        same(last, y, l, h, x)
        D = {sp.Derivative(F, (x, k)) if k > 1 else sp.Derivative(F, x): sp.Symbol('_d%d' % k) for k in range(1, order + 1)}
        same(*(t.xreplace(D).xreplace({F: sp.Symbol('_d0')}) for t in (E, lhs - rhs)), l, h, x)          # the equation of the piece is the given one
        head = Work(q, c)
        say = 'The right side jumps or has a corner at %s. Solve piece by piece, beginning where the start values lie. For $%s$ the equation is' % (' and '.join('$%s = %s$' % (v, where.short(t)[1]) for t in J), where.between(l, h, p['variable']))
        if i != first:
            names = ' and '.join('$%s$' % (n + "'" * k if k < 4 else '%s^{(%d)}' % (n, k)) for k in range(order))
            w0 = Work(q, c)
            say = 'At $%s = %s$, %s without a jump. The values there are the start values for $%s$, where the equation is' % (v, where.short(z)[1], names + (' goes on' if order == 1 else ' go on'), where.between(l, h, p['variable']))
            del w0
        head.step(say, head.line(head.tree(lhs), head.tree(rhs)))
        if i != first:
            sym = [head.text(lang.show(t)) for t in vals]
            head.step('The start values here:', *[('%s(%s) = %s' % (n + "'" * k if k < 4 else '%s^{(%d)}' % (n, k), where.short(z)[1], head.T(t)), ('ident', t, head.text(lang.show(r)))) for k, (t, r) in enumerate(zip(sym, mine))])
        w.steps[:0] = head.steps
        out.append((q, {'solutions': [{'kind': 'explicit', 'y': lang.show(y)}]}, w))
    w = out[-1][2]
    t = w.T(w.text(s['y']))
    w.steps.append(type(w.steps[0])('All pieces together are the answer.', [('%s = %s' % (n, t), [])]))
    return Parts(out), 'piece by piece'


def one_side(p, s, c, E, S, F, x, x0, one):
    """|y| and the like: when the solution stays on one side of the corner, the equation without it is explained; else there are no steps"""
    n, Y = p['function'], lang.parse(s['y'], (p['function'],), heads='sympy')
    if any(isinstance(t, SWITCH) for t in sp.preorder_traversal(Y)) or not all(isinstance(t, (sp.sign, sp.Abs)) for t in S) or E.free_symbols - {x} or Y.free_symbols - {x}:
        raise NoSteps('the corner depends on the unknown')
    m, said, v = {}, [], sp.Symbol(p['variable'], real=True)
    for t in S:
        f, seen = lam([x], [t.args[0].subs(F, Y)]), set()
        for i in range(-28, 29):
            try:
                q = mp.mpmathify(f(mp.mpf(sp.N(x0, 20)) + mp.mpf(i) / 2 + mp.mpf('.013'))[0])
                if mp.isfinite(q) and abs(mp.im(q)) < 1e-9 * (1 + abs(q)):
                    seen.add(q.real > 0)
            except ERR:
                continue
        if len(seen) != 1:
            raise NoSteps('the corner depends on the unknown')
        up = seen.pop()
        m[t] = (t.args[0] if up else -t.args[0]) if isinstance(t, sp.Abs) else sp.Integer(1 if up else -1)
        said.append('$%s %s 0$' % (tex(real(t.args[0].subs(F, sp.Symbol(n, real=True)))), '>' if up else '<'))
    k = 0
    for i, ch in enumerate(p['equation']):
        k += (ch == '(') - (ch == ')')
        if ch == '=' and k == 0:
            a, b = (lang.parse('%s = 0' % t, (n,), heads='sympy').xreplace(m) for t in (p['equation'][:i], p['equation'][i + 1:]))
    q = {**p, 'equation': '%s = %s' % (lang.show(a), lang.show(b))}
    d, w = one(q, {'solutions': [s]}, max(1.0, min(8, c.left() - .3)))
    if not d['full']:
        raise NoSteps(d['why'])
    if getattr(w, 'better', None):
        raise NoSteps('the steps end in another function')
    h = Work(q, c)
    h.step('Along this solution %s (seen at up to 57 points of the answer), so the equation is' % ' and '.join(dict.fromkeys(said)), h.line(h.tree(a), h.tree(b)))
    w.steps[:0] = h.steps
    return Parts([(q, {'solutions': [s]}, w)]), d['method']


def halves(text, n, x, at):
    """both sides of the equation on the piece"""
    k = 0
    for i, ch in enumerate(text):
        k += (ch == '(') - (ch == ')')
        if ch == '=' and k == 0:
            a, b = (spelled(lang.parse('%s = 0' % t, (n,), heads='sympy')) for t in (text[:i], text[i + 1:]))
            return on(a, x, at), sp.expand(on(b, x, at)) if on(b, x, at).count_ops() < 30 else on(b, x, at)
    raise NoSteps('pieces')


def same(a, b, l, h, x):
    """is the end of the steps the answer on this piece? twelve points with 30 digits"""
    r = sp.Symbol(x.name, real=True)
    ps = sorted((a.free_symbols | b.free_symbols) - {x, r}, key=str)
    names = sorted({q.name for q in ps})
    m = {q: sp.Symbol(q.name) for q in ps}
    f = lam([x] + [sp.Symbol(t) for t in names], [a.xreplace({r: x, **m}), b.xreplace({r: x, **m})])
    lo, hi = (float(h) - 6 if l is None else float(l)), (float(l) + 6 if h is None else float(h))
    good = 0
    with mp.workdps(30):
        for i in range(12):
            try:
                p, q = f(mp.mpf(lo + (hi - lo) * (i + .37) / 12), *[mp.mpf('0.731') + j for j in range(len(names))])
                p, q = mp.mpmathify(p), mp.mpmathify(q)
            except ERR:
                continue
            if abs(p - q) > mp.mpf(10) ** -16 * (1 + abs(p) + abs(q)):
                raise NoSteps('the steps end in another function')
            good += 1
    if good < 5:
        raise NoSteps('no numbers')
