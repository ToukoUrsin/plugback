"""SymPy trees -> TeX for people: y for y(x), y' for its derivative, ln, C with an index, the inert special functions by their usual names."""
import re

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.printing.latex import LatexPrinter
from sympy.printing.precedence import PRECEDENCE

from .. import lang
from .read import GREEK, slim, texname

SPECIAL = {'besselj': 'J', 'bessely': 'Y', 'besseli': 'I', 'besselk': 'K', 'hankel1': 'H^{(1)}', 'hankel2': 'H^{(2)}', 'legendrep': 'P', 'legendreq': 'Q', 'hermite': 'H', 'chebyshevt': 'T', 'chebyshevu': 'U',
           'struveh': r'\mathbf{H}', 'struvel': r'\mathbf{L}', 'pcfd': 'D'}
PLAIN = {'airyai': r'\operatorname{Ai}', 'airybi': r'\operatorname{Bi}', 'airyaiprime': r"\operatorname{Ai}'", 'airybiprime': r"\operatorname{Bi}'", 'lambertw': 'W', 'gamma': r'\Gamma', 'erf': r'\operatorname{erf}',
         'uppergamma': r'\Gamma', 'lowergamma': r'\gamma', 'ellipk': 'K', 'ellipe': 'E', 'ellipf': 'F', 'ellipeinc': 'E', 'jacobisn': r'\operatorname{sn}', 'jacobicn': r'\operatorname{cn}', 'jacobidn': r'\operatorname{dn}',
         'weierstrassp': r'\wp', 'zeta': r'\zeta', 'beta': r'\mathrm{B}'}


class Printer(LatexPrinter):
    def __init__(self, hidden=()):
        LatexPrinter.__init__(self, {'ln_notation': True, 'inv_trig_style': 'full', 'mul_symbol': None})
        self.hidden = dict(hidden)             # name of a function -> its variable: written without "(x)"

    def _print_Symbol(self, e, style=None):
        n = e.name.lstrip('_')
        if re.fullmatch(r'C\d+', n):
            return 'C_{%s}' % n[1:]
        return texname(n)

    _print_Dummy = _print_Symbol

    def _print_Function(self, e, exp=None):
        n, a = lang.word(e)
        A = lambda b: r'\left(%s\right)' % ', '.join(self._print(q) for q in b)
        if n in self.hidden and len(a) == 1 and str(a[0]) == self.hidden[n]:
            s = texname(n)
        elif n in SPECIAL and len(a) == 2:
            h = SPECIAL[n]
            h = h.replace('^', '_{%s}^' % self._print(a[0])) if '^' in h else '%s_{%s}' % (h, self._print(a[0]))
            s = h + A(a[1:])
        elif n in PLAIN:
            s = PLAIN[n] + A(a)
        elif n in ('hyp2f1', 'hyp1f1', 'hyp0f1'):
            p, q = int(n[3]), int(n[5])
            s = r'{}_{%d}F_{%d}\left(%s;%s;%s\right)' % (p, q, ', '.join(self._print(t) for t in a[:p]) or '-', ', '.join(self._print(t) for t in a[p:p + q]), self._print(a[-1]))
        elif isinstance(e, AppliedUndef) or n.startswith(('jacobi', 'weier', 'whitt', 'mathieu', 'heun')) or not hasattr(sp, e.func.__name__):
            s = (texname(n) if len(n) < 3 or n in GREEK else r'\operatorname{%s}' % n) + A(a)
        else:
            return LatexPrinter._print_Function(self, e, exp)
        return s if exp is None else (r'\left(%s\right)^{%s}' if '^' in s else '%s^{%s}') % (s, exp)

    def _print_Derivative(self, e):
        f = e.expr
        n = lang.word(f)[0] if f.is_Function else None
        if n in self.hidden and len(e.variable_count) == 1 and str(e.variable_count[0][0]) == self.hidden[n]:
            k = int(e.variable_count[0][1])
            return texname(n) + ("'" * k if k < 4 else '^{(%d)}' % k)
        return LatexPrinter._print_Derivative(self, e)

    def _print_Add(self, e, order=None):
        """a free constant that stands alone comes last"""
        c = [a for a in e.args if a.is_Symbol and (a.name in ('C', 'K', 'A', 'B') or a.name == 'C1' and not any(re.fullmatch(r'C\d+', s.name) for s in e.free_symbols - {a}))]
        if len(c) == 1 and len(e.args) > 1:
            return LatexPrinter._print_Add(self, e - c[0], order) + ' + ' + self._print(c[0]) if (e - c[0]).is_Add else self._print(e - c[0]) + ' + ' + self._print(c[0])
        return LatexPrinter._print_Add(self, e, order)

    def _print_log(self, e, exp=None):
        s = r'\ln %s' % (self._print(e.args[0]) if e.args[0].func is sp.Abs or e.args[0].is_Symbol or e.args[0].is_Integer else r'\left(%s\right)' % self._print(e.args[0]))
        return s if exp is None else r'\left(%s\right)^{%s}' % (s, exp)

    def _print_Pow(self, e):
        if e.exp.is_Rational and e.exp.q > 3 and e.exp.q % 2 == 0 or e.exp.is_Rational and e.exp.q > 2:
            if e.exp > 0:
                return self.parenthesize(e.base, PRECEDENCE['Pow']) + '^{%s/%s}' % (e.exp.p, e.exp.q) if not (e.base.is_Function or e.base.is_Pow) else r'\left(%s\right)^{%s/%s}' % (self._print(e.base), e.exp.p, e.exp.q)
        return LatexPrinter._print_Pow(self, e)


def tex(e, hidden=()):
    return slim(Printer(hidden).doprint(e))


def answer_tree(text, names=(), funcs=()):
    """text of an answer -> tree with SymPy's own functions, put in order as SymPy does it"""
    return lang.parse(text, names, funcs, heads='sympy')
