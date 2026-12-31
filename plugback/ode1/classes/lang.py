"""SPEC language <-> SymPy"""
import re
import sympy as sp
from sympy import S, Symbol, Function
from sympy.printing.str import StrPrinter
from .evalnum import hyp1f1, hyperu, hyp2f1, ellipf

_map = {'E': sp.E, 'I': sp.I, 'pi': sp.pi, 'EulerGamma': sp.EulerGamma, 'Catalan': sp.Catalan, 'abs': sp.Abs, 'sign': sp.sign,
        'uppergamma': sp.uppergamma, 'lowergamma': sp.lowergamma, 'gamma': sp.gamma, 'digamma': sp.digamma, 'acot': lambda z: sp.atan(1 / z),
        'acoth': lambda z: sp.atanh(1 / z), 'asec': lambda z: sp.acos(1 / z), 'acsc': lambda z: sp.asin(1 / z),
        'asech': lambda z: sp.acosh(1 / z), 'acsch': lambda z: sp.asinh(1 / z), 'hyp1f1': hyp1f1, 'hyperu': hyperu, 'hyp2f1': hyp2f1,
        'ellipf': ellipf}
for n in 'exp log sqrt sin cos tan cot sec csc sinh cosh tanh coth sech csch asin acos atan asinh acosh atanh erf erfc erfi Ei expint li Si Ci Shi Chi besselj bessely besseli besselk hankel1 hankel2 airyai airybi airyaiprime airybiprime polylog zeta beta atan2 fresnels fresnelc floor ceiling re im'.split():
    _map[n] = getattr(sp, n)

NAME = re.compile(r'[A-Za-z_][A-Za-z_0-9]*')

def parse(s, fun, var, functions=()):
    """returns expression in symbols var, Y, P1.. (derivatives)"""
    s = s.strip().replace('^', '**')
    loc = dict(_map)
    names = set(NAME.findall(s))
    und = set(functions or [])
    for m in re.finditer(r'([A-Za-z_][A-Za-z_0-9]*)\s*\(', s): 
        if m.group(1) not in _map and m.group(1) not in ('diff', 'D', 'Integral', 'Subs', fun): und.add(m.group(1))
    for n in names:
        if n in und: loc[n] = Function(n)
        elif n == fun: loc[n] = Function(fun)
        elif n in _map and n not in (var,): pass
        elif n in ('diff', 'Integral'): pass
        else: loc[n] = Symbol(n)
    if var in _map or fun in _map: loc[var] = Symbol(var); loc[fun] = Function(fun)
    loc['diff'] = lambda f, *a: sp.Derivative(f, *(a if len(a) < 2 or not getattr(a[1], 'is_Integer', False) else ((a[0], a[1]),)))
    loc['Integral'] = sp.Integral
    return eval(compile(_ints(s), 'eq', 'eval'), {'__builtins__': {}, '_i': sp.Integer}, loc)

def _ints(s):
    return re.sub(r'(?<![A-Za-z_0-9.])(\d+)(?![\d.]*[A-Za-z_])', r'_i(\1)', s)

class Pr(StrPrinter):
    def _print_Exp1(self, e): return 'E'
    def _print_Pow(self, e, rational=False):
        if e.base is sp.E: return 'exp(%s)' % self._print(e.exp)
        b, k = e.as_base_exp() if False else e.args
        return '(%s)^(%s)' % (self._print(b), self._print(k))
    def _print_ExpBase(self, e): return 'exp(%s)' % self._print(e.args[0])
    def _print_Rational(self, e): return '(%d/%d)' % (e.p, e.q) if e.q != 1 else str(e.p)
    def _print_Half(self, e): return '(1/2)'
    def _print_Mul(self, e):
        return '*'.join(('(%s)' % self._print(a)) if (a.is_Add or a.is_negative or a.is_Rational) else self._print(a) for a in e.args)
    def _print_Add(self, e, order=None):
        return '(' + ' + '.join(self._print(a) for a in e.args) + ')'
    def _print_Abs(self, e): return 'abs(%s)' % self._print(e.args[0])
    def _print_ImaginaryUnit(self, e): return 'I'
    def _print_rsum(self, e):
        return 'rootsum(%s, _t, %s)' % (self._print(e.args[0]), self._print(e.args[2]))
    def _print_RootSum(self, e):
        p = e.poly; t = sp.Symbol('_t'); l = e.fun
        return 'rootsum(%s, _t, %s)' % (self._print(p.as_expr().subs(p.gen, t)), self._print(l.expr.subs(l.variables[0], t)))
    def _print_Integral(self, e):
        f, lim = e.args[0], e.args[1]
        if len(lim) == 1: return 'Integral(%s, %s)' % (self._print(f), self._print(lim[0]))
        if len(lim) == 2: z = sp.Symbol('_s'); return 'Integral(%s, (_s, 1, %s))' % (self._print(f.subs(lim[0], z)), self._print(lim[1]))
        return 'Integral(%s, (%s, %s, %s))' % tuple(self._print(a) for a in (f,) + tuple(lim))
    def _print_Function(self, e):
        n = e.func.__name__
        return '%s(%s)' % (n, ', '.join(self._print(a) for a in e.args))
    def _print_Derivative(self, e):
        return 'diff(%s, %s)' % (self._print(e.args[0]), ', '.join('%s, %s' % (v, n) if n != 1 else str(v) for v, n in e.args[1:]))
    def _print_Piecewise(self, e):
        out = []
        for v, c in e.args:
            out.append(self._print(v))
            if c != True: out.append('%s > 0' % self._print(c.lhs if c.rhs == 0 else -c.rhs) if c.func in (sp.StrictGreaterThan,) else 'bad')
        if 'bad' in out: raise ValueError('piecewise')
        return 'piecewise(%s)' % ', '.join(out)
    def _print_Subs(self, e): raise ValueError('Subs')

def show(e): return Pr().doprint(e)
