"""The language of SPEC section 1 <-> SymPy trees: one reader, one writer, one table of functions.

    parse(text, unknowns, funcs, heads)   an equation gives left minus right; unknowns, funcs: names of wanted and of arbitrary functions
    show(tree)                            text; raises Unprintable when there is no word for something
Two sets of heads for special functions, both made from the table RULES and NATIVE below:
    inert    SF[name], head sf_NAME: nothing evaluates by itself, diff() knows the rule (linear/)
    sympy    SymPy's own function where its meaning is the same, else a plain head of that name with the same rule (order2/, integ/)
translate(tree, to) carries a tree from one set to another, also to those of ode1/ ("symmetry", "classes"); symbols stay the same objects.
rename(tree, names) puts names back in ONE step, so that a name that comes in is never taken for one that goes out.
Derivatives: DLMF chapters 5-8, 10, 12-16, 18, 19, 22, 23, 25 (numbers beside the rules)."""
import importlib
import re

import sympy as sp
from sympy import Function, S, Symbol
from sympy.core.function import AppliedUndef, ArgumentIndexError, UndefinedFunction

H = S.Half
ELEM = {n: getattr(sp, n) for n in '''exp log sqrt sin cos tan cot sec csc sinh cosh tanh coth sech csch asin acos atan acot asec acsc asinh acosh atanh acoth
asech acsch sign'''.split()}
ELEM['abs'] = sp.Abs
CONST = {'pi': sp.pi, 'E': sp.E, 'I': sp.I, 'EulerGamma': sp.EulerGamma, 'Catalan': sp.Catalan, 'oo': sp.oo}


# ---------------------------------------------------------------- the special functions
def _rules():
    """name -> (number of arguments, rule); rule(f, args) = {position: derivative}, f: name -> head"""
    R = {}

    def z_only(names, g):
        for n in names.split():
            R[n] = lambda f, a, n=n: {len(a) - 1: g(lambda *b: f(n)(*b), *a) if g.__code__.co_varnames[:1] == ('F',) else g(*a)}
    z_only('gamma', lambda F, z: F(z) * sp.digamma(z))
    z_only('besselj bessely hankel1 hankel2 besseli', lambda F, n, z: F(n - 1, z) - n / z * F(n, z))                       # 10.6.2, 10.29.2
    z_only('besselk', lambda F, n, z: -F(n - 1, z) - n / z * F(n, z))
    R['airyai'] = lambda f, a: {0: f('airyaiprime')(*a)}
    R['airybi'] = lambda f, a: {0: f('airybiprime')(*a)}
    R['airyaiprime'] = lambda f, a: {0: a[0] * f('airyai')(*a)}
    R['airybiprime'] = lambda f, a: {0: a[0] * f('airybi')(*a)}
    z_only('hyp2f1', lambda F, a, b, c, z: a * b / c * F(a + 1, b + 1, c + 1, z))                                         # 15.5.1
    z_only('hyp1f1', lambda F, a, b, z: a / b * F(a + 1, b + 1, z))                                                       # 13.3.15
    z_only('hyp0f1', lambda F, b, z: F(b + 1, z) / b)
    z_only('hyperu', lambda F, a, b, z: -a * F(a + 1, b + 1, z))                                                          # 13.3.22
    z_only('whittakerm', lambda F, k, m, z: ((z / 2 - k) * F(k, m, z) + (H + m + k) * F(k + 1, m, z)) / z)                 # 13.15.20
    z_only('whittakerw', lambda F, k, m, z: ((z / 2 - k) * F(k, m, z) - F(k + 1, m, z)) / z)                               # 13.15.26
    z_only('pcfd', lambda F, n, z: z / 2 * F(n, z) - F(n + 1, z))                                                         # 12.8.3
    z_only('legendrep legendreq', lambda F, n, z: n * (z * F(n, z) - F(n - 1, z)) / (z ** 2 - 1))                          # 14.10.5
    z_only('assoclegendrep assoclegendreq', lambda F, n, m, z: (n * z * F(n, m, z) - (n + m) * F(n - 1, m, z)) / (z ** 2 - 1))
    z_only('hermite', lambda F, n, z: 2 * n * F(n - 1, z))                                                                # 18.9.25
    z_only('laguerre', lambda F, n, a, z: -F(n - 1, a + 1, z))                                                            # 18.9.23
    z_only('gegenbauer', lambda F, n, a, z: 2 * a * F(n - 1, a + 1, z))                                                   # 18.9.19
    z_only('jacobip', lambda F, n, a, b, z: (n + a + b + 1) / 2 * F(n - 1, a + 1, b + 1, z))                               # 18.9.15
    R['chebyshevt'] = lambda f, a: {1: a[0] * f('chebyshevu')(a[0] - 1, a[1])}                                             # 18.9.21
    R['chebyshevu'] = lambda f, a: {1: ((a[0] + 1) * f('chebyshevt')(a[0] + 1, a[1]) - a[1] * f('chebyshevu')(*a)) / (a[1] ** 2 - 1)}
    z_only('erf', lambda z: 2 / sp.sqrt(sp.pi) * sp.exp(-z ** 2))
    z_only('erfc', lambda z: -2 / sp.sqrt(sp.pi) * sp.exp(-z ** 2))
    z_only('erfi', lambda z: 2 / sp.sqrt(sp.pi) * sp.exp(z ** 2))
    z_only('Ei', lambda z: sp.exp(z) / z)
    z_only('li', lambda z: 1 / sp.log(z))
    z_only('Si', lambda z: sp.sin(z) / z)
    z_only('Ci', lambda z: sp.cos(z) / z)
    z_only('Shi', lambda z: sp.sinh(z) / z)
    z_only('Chi', lambda z: sp.cosh(z) / z)
    z_only('fresnels', lambda z: sp.sin(sp.pi * z ** 2 / 2))
    z_only('fresnelc', lambda z: sp.cos(sp.pi * z ** 2 / 2))
    z_only('uppergamma', lambda a, z: -z ** (a - 1) * sp.exp(-z))
    z_only('lowergamma', lambda a, z: z ** (a - 1) * sp.exp(-z))
    z_only('expint', lambda F, n, z: -F(n - 1, z))                                                                        # 8.19.13
    z_only('polylog', lambda F, s, z: -sp.log(1 - z) / z if s == 2 else 1 / (1 - z) if s == 1 else F(s - 1, z) / z)         # 25.12.2
    R['loggamma'] = lambda f, a: {0: f('digamma')(*a)}
    R['digamma'] = lambda f, a: {0: f('polygamma')(S.One, *a)}
    z_only('polygamma', lambda F, n, z: F(n + 1, z))
    R['lambertw'] = lambda f, a: (lambda w: {len(a) - 1: w / (a[-1] * (1 + w))})(f('lambertw')(*a))                        # 4.13.4
    R['ellipk'] = lambda f, a: {0: (f('ellipe')(a[0]) - (1 - a[0]) * f('ellipk')(a[0])) / (2 * a[0] * (1 - a[0]))}          # 19.4.1
    R['ellipe'] = lambda f, a: {0: (f('ellipe')(a[0]) - f('ellipk')(a[0])) / (2 * a[0])}                                    # 19.4.2
    R['ellipf'] = lambda f, a: {0: 1 / sp.sqrt(1 - a[1] * sp.sin(a[0]) ** 2)}
    R['ellipeinc'] = lambda f, a: {0: sp.sqrt(1 - a[1] * sp.sin(a[0]) ** 2)}
    R['ellippiinc'] = lambda f, a: {1: 1 / ((1 - a[0] * sp.sin(a[1]) ** 2) * sp.sqrt(1 - a[2] * sp.sin(a[1]) ** 2))}
    R['jacobisn'] = lambda f, a: {0: f('jacobicn')(*a) * f('jacobidn')(*a)}                                                # 22.13.1
    R['jacobicn'] = lambda f, a: {0: -f('jacobisn')(*a) * f('jacobidn')(*a)}
    R['jacobidn'] = lambda f, a: {0: -a[1] * f('jacobisn')(*a) * f('jacobicn')(*a)}
    R['weierstrassp'] = lambda f, a: {0: f('weierstrasspprime')(*a)}
    R['weierstrasspprime'] = lambda f, a: {0: 6 * f('weierstrassp')(*a) ** 2 - a[1] / 2}                                    # 23.3.12
    R['weierstrasszeta'] = lambda f, a: {0: -f('weierstrassp')(*a)}
    R['weierstrasssigma'] = lambda f, a: {0: f('weierstrasssigma')(*a) * f('weierstrasszeta')(*a)}
    R['struveh'] = lambda f, a: {1: f('struveh')(a[0] - 1, a[1]) - a[0] / a[1] * f('struveh')(*a)}                          # 11.4.27
    R['struvel'] = lambda f, a: {1: f('struvel')(a[0] - 1, a[1]) - a[0] / a[1] * f('struvel')(*a)}

    def pfq(f, a):
        up, dn, z = a
        return {2: sp.Mul(*up) / sp.Mul(*dn) * f('hyper')(sp.Tuple(*[t + 1 for t in up]), sp.Tuple(*[t + 1 for t in dn]), z)}     # 16.3.1
    R['hyper'] = pfq
    for n in 'zeta lerchphi beta appellf1 ellippi mathieuc mathieus heung heunc floor ceiling re im conj atan2'.split():     # no rule
        R[n] = lambda f, a: {}
    return R


RULES = _rules()


def _fdiff(name, heads):
    def fdiff(self, i=1):
        d = RULES[name](lambda n: heads[n], self.args)
        if i - 1 not in d:
            raise ArgumentIndexError(self, i)
        return d[i - 1]
    return fdiff


def _pfq_derivative(self, s):
    up, dn, z = self.args
    if up.has(s) or dn.has(s):
        return sp.Derivative(self, s, evaluate=False)
    return self.fdiff(3) * sp.diff(z, s) if z.has(s) else S.Zero


SF = {}
for _n in RULES:
    SF[_n] = UndefinedFunction('sf_' + _n, __dict__={'fdiff': _fdiff(_n, SF)}) if _n != 'hyper' else UndefinedFunction(
        'hyperpfq', __dict__={'fdiff': _fdiff(_n, SF), '_eval_derivative': _pfq_derivative})

# SymPy's own functions with the meaning of SPEC section 1
NATIVE = {n: getattr(sp, n) for n in '''floor ceiling re im gamma loggamma digamma polygamma uppergamma lowergamma beta zeta polylog erf erfc erfi fresnels
fresnelc Ei expint li Si Ci Shi Chi besselj bessely besseli besselk hankel1 hankel2 airyai airybi airyaiprime airybiprime hermite atan2 hyper'''.split()}
NATIVE.update({'conj': sp.conjugate, 'legendrep': sp.legendre, 'laguerre': sp.assoc_laguerre, 'ellipk': sp.elliptic_k, 'ellipe': sp.elliptic_e,
               'ellippi': sp.elliptic_pi, 'ellipf': sp.elliptic_f, 'ellipeinc': sp.elliptic_e, 'ellippiinc': sp.elliptic_pi,
               'lambertw': lambda *a: sp.LambertW(a[0]) if len(a) == 1 else sp.LambertW(a[1], a[0]),
               'hyp2f1': lambda a, b, c, z: sp.hyper([a, b], [c], z), 'hyp1f1': lambda a, b, z: sp.hyper([a], [b], z), 'hyp0f1': lambda b, z: sp.hyper([], [b], z)})
PLAIN = 'jacobisn jacobicn jacobidn weierstrassp weierstrasspprime whittakerm whittakerw hyperu pcfd'.split()        # SymPy has none
OWN = tuple(SF)         # words that are known at all
for _n in RULES:
    if _n not in NATIVE:
        NATIVE[_n] = type(_n, (Function,), {'fdiff': _fdiff(_n, NATIVE), '__module__': __name__})
jacobisn, jacobicn, jacobidn, weierstrassp, weierstrasspprime, whittakerm, whittakerw, hyperu, pcfd = [NATIVE[n] for n in PLAIN]


class rootsum(Function):
    """rootsum(p(t), t, g(t)): sum of g over the roots of p, a multiple root as often as it occurs; t is a bound name"""
    nargs = 3

    @classmethod
    def eval(cls, p, t, g):
        return None

    @property
    def free_symbols(self):
        return (self.args[0].free_symbols | self.args[2].free_symbols) - {self.args[1]}

    def _eval_derivative(self, s):
        p, t, g = self.args
        d = sp.diff(g, s)
        if p.has(s):                    # the roots move: t' = -p_s / p_t
            d = sp.cancel(d - sp.diff(g, t) * sp.diff(p, s) / sp.diff(p, t)) if g.is_rational_function(t) else d - sp.diff(g, t) * sp.diff(p, s) / sp.diff(p, t)
        return S.Zero if d == 0 else rootsum(p, t, d)


class rootof(Function):
    """rootof(p(t), t, k): the k-th root, order of SPEC section 1"""
    nargs = 3

    @property
    def free_symbols(self):
        return (self.args[0].free_symbols | self.args[2].free_symbols) - {self.args[1]}


# ---------------------------------------------------------------- reader
class ParseError(Exception):
    pass


TOK = re.compile(r'\s*(?:(\d+)|([A-Za-z_][A-Za-z_0-9]*)|(\*\*|<=|>=|!=|[-+*/^(),=\[\]<>]))')
STEPS = {'max': 2, 'Max': 2, 'min': 2, 'Min': 2, 'heaviside': 1, 'Heaviside': 1, 'unitstep': 1, 'UnitStep': 1}
RELATIONS = {'<': sp.StrictLessThan, '>': sp.StrictGreaterThan, '<=': sp.LessThan, '>=': sp.GreaterThan, '=': sp.Eq, '!=': sp.Ne}


class Parser:
    """recursive descent; heads: SF or NATIVE"""

    def __init__(self, text, unknowns=(), funcs=(), heads=SF):
        self.t, i, text = [], 0, text.rstrip()
        while i < len(text):
            m = TOK.match(text, i)
            if not m:
                raise ParseError(text[i:i + 20])
            self.t.append(int(m.group(1)) if m.group(1) else (m.group(2) or m.group(3)))
            i = m.end()
        self.i, self.unk, self.funcs, self.heads = 0, set(unknowns), set(funcs), heads

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def eat(self, w=None):
        c = self.peek()
        if w is not None and c != w:
            raise ParseError('expected %s got %s' % (w, c))
        self.i += 1
        return c

    def equation(self):
        a = self.expr()
        if self.peek() == '=':
            self.eat()
            a = a - self.expr()
        if self.peek() is not None:
            raise ParseError('rest')
        return a

    def expr(self):
        r = self.term()
        while self.peek() in ('+', '-'):
            r = r + self.term() if self.eat() == '+' else r - self.term()
        return r

    def term(self):
        r = self.unary()
        while self.peek() in ('*', '/'):
            r = r * self.unary() if self.eat() == '*' else r / self.unary()
        return r

    def unary(self):
        if self.peek() in ('-', '+'):
            return -self.unary() if self.eat() == '-' else self.unary()
        b = self.atom()
        if self.peek() in ('^', '**'):
            self.eat()
            return b ** self.unary()
        return b

    def condition(self):
        """of piecewise: relations joined by and, or, not"""
        def one():
            if self.peek() == 'not':
                self.eat()
                return sp.Not(one())
            i = self.i
            if self.peek() == '(':
                try:
                    self.eat()
                    c = self.condition()
                    self.eat(')')
                    if self.peek() in (',', ')', 'and', 'or'):
                        return c
                except ParseError:
                    pass
                self.i = i
            a, o = self.expr(), self.eat()
            if o not in RELATIONS:
                raise ParseError('condition')
            return RELATIONS[o](a, self.expr())
        r = one()
        while self.peek() in ('and', 'or'):
            r = (sp.And if self.eat() == 'and' else sp.Or)(r, one())
        return r

    def item(self):
        if self.peek() == '[':
            self.eat()
            l = []
            while self.peek() != ']':
                l.append(self.expr())
                if self.peek() == ',':
                    self.eat()
            self.eat()
            return sp.Tuple(*l)
        return self.expr()

    def args(self):
        self.eat('(')
        a = []
        while self.peek() != ')':
            a.append(self.item())
            if self.peek() == ',':
                self.eat()
            elif self.peek() != ')':
                raise ParseError('in a list')
        self.eat(')')
        return a

    def atom(self):
        c = self.eat()
        if isinstance(c, int):
            return sp.Integer(c)
        if c == '(':
            r = self.expr()
            if self.peek() == ',':          # the bounds of an integral
                l = [r]
                while self.peek() == ',':
                    self.eat()
                    l.append(self.expr())
                r = sp.Tuple(*l)
            self.eat(')')
            return r
        if c is None or not re.match(r'[A-Za-z_]', c):
            raise ParseError(str(c))
        if self.peek() != '(':
            return CONST[c] if c in CONST and c not in self.unk else Symbol(c)
        if c in self.unk or c in self.funcs:
            return Function(c)(*self.args())
        if c == 'piecewise':
            self.eat('(')
            o = []
            while True:
                v = self.expr()
                if self.peek() != ',':
                    o.append((v, True))
                    break
                self.eat()
                o.append((v, self.condition()))
                self.eat(',')
            self.eat(')')
            return sp.Piecewise(*o)
        a = self.args()
        if c in STEPS and len(a) == STEPS[c]:           # words beside SPEC section 1, read as pieces
            if len(a) == 1:
                return sp.Piecewise((S.Zero, a[0] < 0), (S.One, True))
            d = a[0] - a[1]
            return sp.Piecewise((a[0], d > 0), (a[1], True)) if c.lower() == 'max' else sp.Piecewise((a[1], d > 0), (a[0], True))
        if c == 'diff':
            return sp.diff(a[0], *a[1:])
        if c == 'Integral':
            return sp.Integral(*a)
        if c in ('rootsum', 'rootof'):
            t = sp.Dummy('t')
            return rootsum(a[0].subs(a[1], t), t, a[2].subs(a[1], t)) if c == 'rootsum' else rootof(a[0].subs(a[1], t), t, a[2])
        if c in ELEM:
            return ELEM[c](*a)
        if c in self.heads:
            return self.heads[c](*a)
        return Function(c)(*a)


def parse(text, unknowns=(), funcs=(), heads='inert'):
    return Parser(text, unknowns, funcs, SF if heads == 'inert' else NATIVE).equation()


# ---------------------------------------------------------------- writer
class Unprintable(ValueError):
    pass


_WORD = {'Abs': 'abs', 'conjugate': 'conj', 'legendre': 'legendrep', 'assoc_laguerre': 'laguerre', 'elliptic_k': 'ellipk', 'elliptic_f': 'ellipf', 'ln': 'log'}


def word(e):
    """(SPEC name, arguments) of a function in any set of heads"""
    n, a = e.func.__name__, list(e.args)
    if n.startswith('sf_'):
        return n[3:], a
    if n == 'LambertW':
        return 'lambertw', a if len(a) == 1 else [a[1], a[0]]
    if n == 'elliptic_e':
        return ('ellipe' if len(a) == 1 else 'ellipeinc'), a
    if n == 'elliptic_pi':
        return ('ellippi' if len(a) == 2 else 'ellippiinc'), a
    if n == 'hyper':
        p, q = list(a[0]), list(a[1])
        m = {(2, 1): 'hyp2f1', (1, 1): 'hyp1f1', (0, 1): 'hyp0f1'}.get((len(p), len(q)))
        return (m, p + q + [a[2]]) if m else ('hyper', a)
    if n == 'hyperpfq':
        return 'hyper', a
    return _WORD.get(n, n), a


def show(e, undone=True):
    """undone: integrals and derivatives may stand in the text"""
    return _show(sp.sympify(e), 0, undone)


_ATOMS = {S.Exp1: 'E', S.ImaginaryUnit: 'I', S.Pi: 'pi', S.EulerGamma: 'EulerGamma', S.Catalan: 'Catalan', S.Infinity: 'oo', S.NegativeInfinity: '-oo'}


def _bracket(s, need):
    return '(' + s + ')' if need else s


def _show(e, prec, u):
    """prec: 0 sum, 1 factor, 2 base or exponent"""
    go = lambda t: _show(t, 0, u)
    if e.is_Integer:
        return _bracket(str(int(e)), e < 0 and prec > 0)
    if e.is_Rational:
        return _bracket('%d/%d' % (e.p, e.q), prec > 0)
    if e in _ATOMS:
        return _ATOMS[e]
    if e.is_Symbol:
        return e.name
    if e.is_Add:
        out = ''
        for a in e.as_ordered_terms():
            c, _ = a.as_coeff_Mul()
            if c.is_number and c.is_real and c < 0:
                out += ('-' if not out else ' - ') + _show(-a, 1, u)
            else:
                out += (' + ' if out else '') + _show(a, 1 if a.is_Add else 0.5, u)
        return _bracket(out, prec > 0.6)
    if e.is_Mul:
        c, _ = e.as_coeff_Mul()
        if c.is_Rational and c < 0:
            return _bracket('-' + _show(-e, 1, u), prec > 0)
        num, den = [], []
        for a in e.args:
            if a.is_Rational and not a.is_Integer:
                if a.p != 1:
                    num.append(sp.Integer(a.p))
                den.append(sp.Integer(a.q))
            elif a.is_Pow and a.exp.is_Rational and a.exp < 0:
                den.append(sp.Pow(a.base, -a.exp, evaluate=False) if a.exp != -1 else a.base)
            else:
                num.append(a)
        n = '*'.join(_show(a, 1, u) for a in num) if num else '1'
        if den:
            n += '/' + _bracket('*'.join(_show(a, 1, u) for a in den), len(den) > 1)
        return _bracket(n, prec > 1)
    if e.is_Pow:
        b, x = e.args
        if b is S.Exp1:
            return 'exp(' + go(x) + ')'
        if x == H:
            return 'sqrt(' + go(b) + ')'
        if x.is_Rational and x < 0:
            return _bracket('1/' + _show(sp.Pow(b, -x, evaluate=False) if x != -1 else b, 1, u), prec > 0.6)
        return _bracket(_show(b, 2, u) + '^' + _show(x, 2, u), prec > 1)
    if isinstance(e, sp.exp):
        return 'exp(' + go(e.args[0]) + ')'
    if isinstance(e, sp.Tuple):
        return '[' + ', '.join(go(a) for a in e.args) + ']'
    if isinstance(e, sp.Piecewise):
        o = []
        for v, c in e.args:
            o.append(go(v))
            if c is not S.true:
                o.append(_condition(c, u))
        if e.args[-1][1] is not S.true:
            raise Unprintable('piecewise without an end')
        return 'piecewise(' + ', '.join(o) + ')'
    if isinstance(e, (rootsum, rootof)) or isinstance(e, sp.RootSum) or e.func.__name__ == 'rsum':
        if isinstance(e, sp.RootSum):
            t = e.fun.variables[0]
            p, g = e.poly.as_expr().subs(e.poly.gen, t), e.fun.expr
        else:
            p, t, g = e.args
        z = '_t'
        while z in {s.name for s in p.free_symbols | g.free_symbols if s != t}:
            z += '_'
        return '%s(%s, %s, %s)' % ('rootof' if isinstance(e, rootof) else 'rootsum', go(p.subs(t, Symbol(z))), z, go(g.subs(t, Symbol(z))))
    if isinstance(e, sp.Integral) and u and len(e.limits) == 1:
        l = e.limits[0]
        return 'Integral(%s, %s)' % (go(e.function), l[0] if len(l) == 1 else '(%s, %s, %s)' % (l[0], go(l[1]), go(l[2])) if len(l) == 3 else _none(e))
    if isinstance(e, sp.Derivative) and u and len(e.variable_count) == 1:
        v, n = e.variable_count[0]
        return 'diff(%s, %s%s)' % (go(e.expr), v, ', %d' % n if n > 1 else '')
    if e.is_Function:
        n, a = word(e)
        if n not in ELEM and n not in RULES and not isinstance(e, AppliedUndef):
            raise Unprintable(n)
        return n + '(' + ', '.join(go(t) for t in a) + ')'
    return _none(e)


def _none(e):
    raise Unprintable('no word for ' + type(e).__name__)


def _condition(c, u):
    if isinstance(c, (sp.And, sp.Or)):
        return (' and ' if isinstance(c, sp.And) else ' or ').join('(' + _condition(a, u) + ')' for a in c.args)
    if isinstance(c, sp.Not):
        return 'not (' + _condition(c.args[0], u) + ')'
    o = {v: k for k, v in RELATIONS.items()}.get(c.func)
    if o is None:
        raise Unprintable('condition')
    return _show(c.lhs, 0, u) + ' ' + o + ' ' + _show(c.rhs, 0, u)


def rename(tree, names):
    """all names at once: x -> a and par_y -> y never meet"""
    return sp.sympify(tree).subs(names, simultaneous=True)


# ---------------------------------------------------------------- the readers and writers of ode1/, until it uses these here
def late(module, name):
    """a function of another file, looked up when it is first called"""
    box = []

    def call(*a, **k):
        if not box:
            box.append(getattr(importlib.import_module(module), name))
        return box[0](*a, **k)
    call.__name__ = name
    return call


SYMMETRY, CLASSES = 'plugback.ode1.symmetry.core', 'plugback.ode1.classes.lang'
read_symmetry, show_symmetry = late(SYMMETRY, 'read_problem'), late(SYMMETRY, 'show')                 # (problem); (tree, names)
parse_classes, show_classes = late(CLASSES, 'parse'), late(CLASSES, 'show')                           # (text, function, variable, funcs)


def parser_symmetry(names, funcs):
    return importlib.import_module(SYMMETRY).Parser(names, funcs)


# ---------------------------------------------------------------- from one set of heads to another
class Untranslatable(Exception):
    pass


_MAPS = {}


def _heads(to):
    if to not in _MAPS:
        if to in ('linear', 'inert'):
            _MAPS[to] = {**ELEM, **SF}
        else:                       # only what the reader of such a tree can be expected to know
            m = {**ELEM, **{n: f for n, f in NATIVE.items() if n in PLAIN or getattr(f, '__module__', '') != __name__ or not isinstance(f, type)}}
            _MAPS[to] = {**m, **importlib.import_module(CLASSES)._map} if to == 'classes' else m
    return _MAPS[to]


def translate(e, to):
    """the same tree with the heads of "to": linear, order2 (also called sympy), symmetry, classes"""
    T, memo = _heads(to), {}

    def go(e):
        if e in memo:
            return memo[e]
        if not e.args or e.is_Symbol or e.is_number and not e.has(sp.Function):
            r = e
        elif e.func.__name__ in ('rsum', 'rootsum', 'RootSum'):
            r = _rootsum(e, to, go)
        elif isinstance(e, AppliedUndef) and not e.func.__name__.startswith('sf_') and e.func.__name__ != 'hyperpfq':
            r = e.func(*[go(a) for a in e.args])
        elif e.is_Function and not isinstance(e, sp.Piecewise):
            n, a = word(e)
            if n == 'LC' and to != 'symmetry':      # symmetry's mark for a factor that is constant on every interval
                memo[e] = go(a[0])
                return memo[e]
            if n not in T:
                raise Untranslatable(n)
            r = T[n](*[go(x) if isinstance(x, sp.Basic) else x for x in a])
        else:
            a = [go(x) for x in e.args]
            r = e if all(x is y for x, y in zip(a, e.args)) else e.func(*a)
        memo[e] = r
        return r
    return go(sp.sympify(e))


def _rootsum(e, to, go):
    if e.func.__name__ == 'RootSum':
        t = sp.Dummy('t')
        p, f = e.poly.as_expr().subs(e.poly.gen, t), e.fun.expr.subs(e.fun.variables[0], t)
    else:
        p, t, f = e.args
    f = go(f)
    if to == 'classes':
        return importlib.import_module('plugback.ode1.classes.evalnum').rsum(p, t, f)
    if to == 'symmetry':
        s = sp.Dummy('t', real=True)
        return importlib.import_module(SYMMETRY).rootsum(p.subs(t, s), s, f.subs(t, s))
    return rootsum(p, t, f)
