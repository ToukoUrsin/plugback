"""A small second check of answers, made only for these tests. It shares no code with the package: a reader of the answer text (Python's own parser),
values and numerical derivatives from mpmath, and nothing else.

    ode(answer, residual, x, order, ...)     puts an answer into the equation; the equation is given apart, as a residual in x, y, y1, y2, ..
    system(...)  antiderivative(...)  value(...)
Each returns the largest relative error it saw, or raises Wrong when it cannot test. An error below LIMIT counts as right. Numbers at a few points are
no proof: this finds wrong answers, it does not prove right ones."""
import ast
import random
import re

import mpmath as mp

LIMIT = 1e-9
DIGITS = 40


class Wrong(Exception):
    pass


def _piecewise(*a):
    for value, cond in zip(a[0::2], a[1::2]):
        if cond:
            return value
    if len(a) % 2 == 0:
        raise ValueError('no piece holds')
    return a[-1]


FUNCTIONS = {
    'exp': mp.exp, 'log': mp.log, 'sqrt': mp.sqrt, 'sin': mp.sin, 'cos': mp.cos, 'tan': mp.tan, 'cot': mp.cot, 'sec': mp.sec, 'csc': mp.csc, 'sinh': mp.sinh, 'cosh': mp.cosh, 'tanh': mp.tanh,
    'coth': mp.coth, 'sech': mp.sech, 'csch': mp.csch, 'asin': mp.asin, 'acos': mp.acos, 'atan': mp.atan, 'asinh': mp.asinh, 'acosh': mp.acosh, 'atanh': mp.atanh, 'acot': lambda z: mp.atan(1 / z),
    'atan2': lambda y, x: mp.atan2(mp.re(y), mp.re(x)), 'abs': abs, 'sign': lambda z: mp.sign(mp.re(z)), 'floor': lambda z: mp.floor(mp.re(z)), 'ceiling': lambda z: mp.ceil(mp.re(z)), 're': mp.re, 'im': mp.im,
    'gamma': mp.gamma, 'uppergamma': lambda a, z: mp.gammainc(a, z), 'lowergamma': lambda a, z: mp.gammainc(a, 0, z), 'beta': mp.beta, 'zeta': mp.zeta, 'polylog': mp.polylog,
    'erf': mp.erf, 'erfc': mp.erfc, 'erfi': mp.erfi, 'Ei': mp.ei, 'expint': mp.expint, 'li': mp.li, 'Si': mp.si, 'Ci': mp.ci, 'Shi': mp.shi, 'Chi': mp.chi, 'fresnels': mp.fresnels, 'fresnelc': mp.fresnelc,
    'lambertw': lambda *a: mp.lambertw(a[-1], int(mp.re(a[0])) if len(a) == 2 else 0), 'besselj': mp.besselj, 'bessely': mp.bessely, 'besseli': mp.besseli, 'besselk': mp.besselk, 'airyai': mp.airyai, 'airybi': mp.airybi,
    'airyaiprime': lambda z: mp.airyai(z, derivative=1), 'airybiprime': lambda z: mp.airybi(z, derivative=1), 'ellipk': mp.ellipk, 'ellipe': mp.ellipe, 'ellipf': mp.ellipf, 'ellipeinc': mp.ellipe,
    'legendrep': lambda n, z: mp.legenp(n, 0, z, type=2 if abs(z) < 1 else 3), 'legendreq': lambda n, z: mp.legenq(n, 0, z, type=2 if abs(z) < 1 else 3), 'hermite': mp.hermite, 'laguerre': mp.laguerre,
    'chebyshevt': mp.chebyt, 'chebyshevu': mp.chebyu, 'hyp0f1': mp.hyp0f1, 'hyp1f1': mp.hyp1f1, 'hyp2f1': mp.hyp2f1, 'hyperu': mp.hyperu, 'hyper': mp.hyper, 'whittakerm': mp.whitm, 'whittakerw': mp.whitw, 'pcfd': mp.pcfd,
    'piecewise': _piecewise}
CONSTANTS = {'pi': lambda: +mp.pi, 'E': lambda: +mp.e, 'I': lambda: mp.mpc(0, 1), 'EulerGamma': lambda: +mp.euler, 'Catalan': lambda: +mp.catalan, 'oo': lambda: mp.inf}
BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: mp.mpf(1) if b == 0 else mp.power(a, b)}
COMPARE = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b}


def read(text):
    """text of an expression -> function of a dict of values; y(x) and y both mean the entry "y" """
    tree = ast.parse(text.strip().replace('^', '**'), mode='eval').body
    return lambda env: _value(tree, env)


def _value(t, env):
    if isinstance(t, ast.Constant) and isinstance(t.value, int):
        return mp.mpf(t.value)
    if isinstance(t, ast.Name):
        if t.id in env:
            return env[t.id]
        if t.id in CONSTANTS:
            return CONSTANTS[t.id]()
        raise Wrong('a name that the problem does not have: ' + t.id)
    if isinstance(t, ast.BinOp):
        return BINARY[type(t.op)](_value(t.left, env), _value(t.right, env))
    if isinstance(t, ast.UnaryOp):
        v = _value(t.operand, env)
        return -v if isinstance(t.op, ast.USub) else (not v) if isinstance(t.op, ast.Not) else v
    if isinstance(t, ast.List):
        return [_value(q, env) for q in t.elts]
    if isinstance(t, ast.BoolOp):
        r = [_value(q, env) for q in t.values]
        return all(r) if isinstance(t.op, ast.And) else any(r)
    if isinstance(t, ast.Compare):
        v = [mp.re(_value(q, env)) for q in [t.left, *t.comparators]]
        return all(COMPARE[type(o)](a, b) for o, a, b in zip(t.ops, v, v[1:]))
    if isinstance(t, ast.Call) and isinstance(t.func, ast.Name):
        if t.func.id in env and len(t.args) == 1:
            return env[t.func.id]
        if t.func.id in FUNCTIONS:
            return FUNCTIONS[t.func.id](*[_value(q, env) for q in t.args])
        raise Wrong('a function this test does not know: ' + t.func.id)
    raise Wrong('cannot be read: ' + ast.dump(t)[:80])


def constants(texts):
    return sorted({c for s in texts for c in re.findall(r'\bC\d+\b', s)})


def _error(res, env):
    """the residual against the size of its largest term"""
    tree = ast.parse(res.replace('^', '**'), mode='eval').body
    terms = []

    def split(t):
        if isinstance(t, ast.BinOp) and isinstance(t.op, (ast.Add, ast.Sub)):
            split(t.left)
            split(t.right)
        else:
            terms.append(abs(_value(t, env)))
    split(tree)
    r = abs(_value(tree, env))
    if not mp.isfinite(r):
        raise ValueError('no number here')
    return r / max(1, *terms)


SKIP = (ValueError, ZeroDivisionError, OverflowError, ArithmeticError)


def _several(one, tries=24, want=4):
    """one() -> error at one random place, or an exception where there is no number; the largest of a few"""
    seen = []
    for _ in range(tries):
        try:
            seen.append(one())
        except SKIP:
            continue
        if len(seen) == want:
            break
    if len(seen) < 3:
        raise Wrong('no number at enough places')
    return float(max(seen))


def ode(texts, form, residual, order, x='x', y='y', where=(.35, 1.9), height=(.3, 1.7), start=(), letters=None, seed=1):
    """texts: the lines of the answer; where, height: ranges for x and, in implicit answers, for y; start: [(derivative, place, value)], values as text"""
    rng = random.Random(seed)
    fixed = {k: mp.mpf(v) for k, v in (letters or {}).items()}
    with mp.workdps(DIGITS):
        point = lambda: mp.mpf(rng.uniform(*where))
        free = constants(texts)
        if start and free:
            raise Wrong('free constants are left: ' + ' '.join(free))
        if form == 'explicit':
            if not start and len(free) != order:
                raise Wrong('%d free constants for order %d' % (len(free), order))
            (name, right), = [t.split(' = ', 1) for t in texts]
            if name != '%s(%s)' % (y, x):
                raise Wrong('not solved for the unknown: ' + name)
            f = read(right)

            def one():
                env = {**fixed, **{c: mp.mpf(rng.uniform(.3, 1.5)) for c in free}}
                p, g = point(), lambda t: f({**env, x: t})
                return _error(residual, {**fixed, x: p, y: g(p), **{y + str(k): mp.diff(g, p, k) for k in range(1, order + 1)}})
            worst = _several(one)
            for k, a, v in start:
                a, v = read(str(a))(fixed), read(str(v))(fixed)
                g = lambda t: f({**fixed, x: t})
                got = g(a) if k == 0 else mp.diff(g, a, k)
                worst = max(worst, float(abs(got - v) / max(1, abs(v))))
            return worst
        if form == 'implicit':
            if order > 2 or order == 2 and start:
                raise Wrong('implicit answers are tested up to order two, there without start values')
            worst = 0
            for t in texts:
                G = read(t.rsplit(' = 0', 1)[0])
                c = constants([t])
                if not start and len(c) != order:
                    raise Wrong('%d free constants for order %d' % (len(c), order))

                def one():
                    p, q = point(), mp.mpf(rng.uniform(*height))
                    env = dict(fixed)
                    if start:                                   # the curve through the start: look for its y at p
                        q = mp.findroot(lambda s: G({**env, x: p, y: s}), read(str(start[0][2]))(fixed))
                    else:                                       # the curve through (p, q)
                        env.update({k: mp.mpf(rng.uniform(.3, 1.5)) for k in c[:-1]})
                        env[c[-1]] = mp.findroot(lambda s: G({**env, c[-1]: s, x: p, y: q}), mp.mpf(rng.uniform(.3, 1.5)))
                    if order == 2:                              # y near p as a function: the root of the relation near q
                        Y = lambda s: mp.findroot(lambda u: G({**env, x: s, y: u}), q)
                        return _error(residual, {**fixed, x: p, y: q, y + '1': mp.diff(Y, p), y + '2': mp.diff(Y, p, 2)})
                    a, b = mp.diff(lambda s: G({**env, x: s, y: q}), p), mp.diff(lambda s: G({**env, x: p, y: s}), q)
                    return _error(residual, {**fixed, x: p, y: q, y + '1': -a / b})
                worst = max(worst, _several(one, 60))
                for k, a, v in start:
                    worst = max(worst, float(abs(G({**fixed, x: read(str(a))(fixed), y: read(str(v))(fixed)}))))
            return worst
        if form == 'parametric':
            X, Y = re.fullmatch(r'%s = (.*), %s = (.*)' % (x, y), texts[0]).groups()
            X, Y = read(X), read(Y)
            if order != 1 or len(free) != 1:
                raise Wrong('parametric answers are tested for order one only')

            def one():
                env, p = {**fixed, free[0]: mp.mpf(rng.uniform(.3, 1.5))}, mp.mpf(rng.uniform(.3, 1.5))
                a, b = lambda s: X({**env, '_p': s}), lambda s: Y({**env, '_p': s})
                return _error(residual, {**fixed, x: a(p), y: b(p), y + '1': mp.diff(b, p) / mp.diff(a, p)})
            return _several(one)
        raise Wrong('unknown form ' + form)


def system(texts, residuals, names, t='t', where=(.2, 1.3), start=(), seed=1):
    """residuals in t and x, x1 (the derivative), y, y1, ..; start: [(name, place, value)]"""
    rng = random.Random(seed)
    with mp.workdps(DIGITS):
        free = constants(texts)
        if len(free) != (0 if start else len(names)):
            raise Wrong('%d free constants' % len(free))
        F = {}
        for s in texts:
            n, right = s.split(' = ', 1)
            F[n.split('(')[0]] = read(right)
        if set(F) != set(names):
            raise Wrong('not every unknown has a formula')

        def one():
            env, p = {c: mp.mpf(rng.uniform(.3, 1.5)) for c in free}, mp.mpf(rng.uniform(*where))
            v = {t: p}
            for n in names:
                g = lambda s, n=n: F[n]({**env, t: s})
                v[n], v[n + '1'] = g(p), mp.diff(g, p)
            return max(_error(r, v) for r in residuals)
        worst = _several(one)
        for n, a, v in start:
            worst = max(worst, float(abs(F[n]({t: mp.mpf(a)}) - read(str(v))({}))))
        return worst


def antiderivative(text, integrand, x='x', where=(.35, 1.9), letters=None, seed=1):
    rng = random.Random(seed)
    with mp.workdps(DIGITS):
        fixed = {k: mp.mpf(v) for k, v in (letters or {}).items()}
        F, f = read(text), read(integrand)

        def one():
            p = mp.mpf(rng.uniform(*where))
            a, b = mp.diff(lambda s: F({**fixed, x: s}), p), f({**fixed, x: p})
            r = abs(a - b) / max(mp.mpf(10) ** -6, abs(b))
            if not mp.isfinite(r):
                raise ValueError('no number here')
            return r
        return _several(one)


def value(text, integrand, cuts, x='x', letters=None):
    """cuts: the bounds and the places between them where the numerical integration must be cut, as text"""
    with mp.workdps(25):
        fixed = {k: mp.mpf(v) for k, v in (letters or {}).items()}
        f = read(integrand)
        want = mp.quad(lambda s: f({**fixed, x: s}), [read(c)(fixed) for c in cuts])
        got = read(text)(fixed)
        return float(abs(got - want) / max(mp.mpf(10) ** -3, abs(want)))
