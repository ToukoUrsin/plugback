"""FriCAS (BSD) as a separate program: integrals and linear equations."""
import re
import subprocess
import tempfile
import sympy as sp
from .. import fricas
from ..lang import SF, ParseError, Parser


def run(lines, timeout=15):
    """lines of FriCAS input; returns the raw text"""
    src = ')set messages type off\n)set messages time off\n)set output length 245\n' + '\n'.join(lines) + '\n)quit\n'
    p = fricas.start(text=True, stderr=subprocess.DEVNULL, cwd=tempfile.gettempdir())
    if p is None:
        return ''
    try:
        return p.communicate(src, timeout=timeout)[0]
    except (subprocess.TimeoutExpired, OSError):
        return ''
    finally:
        fricas.stop(p)


def strings(out):
    """all quoted results, line breaks removed"""
    r = []
    for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', out, re.S):
        r.append(re.sub(r'\n\s*', '', m.group(1)))
    return r


FN = {'exp': 'exp', 'log': 'log', 'sqrt': 'sqrt', 'sin': 'sin', 'cos': 'cos', 'tan': 'tan', 'atan': 'atan', 'asin': 'asin',
      'acos': 'acos', 'sinh': 'sinh', 'cosh': 'cosh', 'tanh': 'tanh', 'atanh': 'atanh', 'asinh': 'asinh', 'acosh': 'acosh',
      'acot': 'acot', 'cot': 'cot', 'sec': 'sec', 'csc': 'csc'}


class FP(Parser):
    """FriCAS InputForm text"""

    def __init__(self, text, back):
        text = text.replace('pi()', 'pi').replace('%i', 'I').replace('%pi', 'pi').replace('%e', 'E')
        if '%' in text or 'rootOf' in text or 'integral' in text or '::' in text:
            raise ParseError('not closed')
        Parser.__init__(self, text)
        self.back = back

    def atom(self):
        c = self.peek()
        if isinstance(c, str) and c[0].isalpha():
            nxt = self.t[self.i + 1] if self.i + 1 < len(self.t) else None
            if nxt == '(':
                m = {'Gamma': 'uppergamma', 'erf': 'erf', 'erfi': 'erfi', 'Ei': 'Ei', 'li': 'li', 'Si': 'Si', 'Ci': 'Ci',
                     'fresnelS': 'fresnels', 'fresnelC': 'fresnelc', 'Shi': 'Shi', 'Chi': 'Chi', 'polylog': 'polylog'}
                if c == 'complex':
                    self.eat()
                    a, b = self.args()
                    return a + sp.I * b
                if c == 'dilog':
                    self.eat()
                    a = self.args()
                    return SF['polylog'](sp.Integer(2), 1 - a[0])
                if c == 'Gamma':
                    self.eat()
                    a = self.args()
                    return SF['uppergamma'](*a) if len(a) == 2 else SF['gamma'](*a)
                if c in m:
                    self.eat()
                    return SF[m[c]](*self.args())
                if c not in FN:
                    raise ParseError('function ' + c)
            else:
                if c in self.back:
                    self.eat()
                    return self.back[c]
        return Parser.atom(self)


def to_fricas(e, names):
    """SymPy -> FriCAS text, symbols renamed"""
    e = sp.sympify(e)
    if e.is_Integer:
        return '(%d)' % int(e)
    if e.is_Rational:
        return '(%d/%d)' % (e.p, e.q)
    if e is sp.S.ImaginaryUnit:
        return '%i'
    if e is sp.S.Pi:
        return '%pi'
    if e is sp.S.Exp1:
        return '%e'
    if e.is_Symbol:
        if e not in names:
            names[e] = 'v%d' % len(names)
        return names[e]
    if e.is_Add:
        return '(' + '+'.join(to_fricas(a, names) for a in e.args) + ')'
    if e.is_Mul:
        return '(' + '*'.join(to_fricas(a, names) for a in e.args) + ')'
    if e.is_Pow:
        if e.base is sp.S.Exp1:
            return 'exp(' + to_fricas(e.exp, names) + ')'
        return '(' + to_fricas(e.base, names) + '^' + to_fricas(e.exp, names) + ')'
    n = e.func.__name__
    n = {'Abs': 'abs', 'sf_erf': 'erf', 'sf_erfi': 'erfi', 'sf_Ei': 'Ei', 'sf_li': 'li', 'sf_Si': 'Si', 'sf_Ci': 'Ci'}.get(n, n)
    if n not in FN and n not in ('abs', 'erf', 'erfi', 'Ei', 'li', 'Si', 'Ci'):
        raise ParseError('no FriCAS form ' + n)
    return n + '(' + ', '.join(to_fricas(a, names) for a in e.args) + ')'


def integrate(f, x, timeout=12):
    """list of candidate closed forms of the antiderivative (Risch-Trager-Bronstein as built into FriCAS)"""
    names = {}
    try:
        s = to_fricas(f, names)
    except ParseError:
        return []
    if x not in names:
        return [f * x]
    back = {v: k for k, v in names.items()}
    out = run(['r := integrate(%s, %s);' % (s, names[x]), 'unparse(r::INFORM)'], timeout)
    res = []
    for t in strings(out):
        if t.startswith('/'):
            continue
        if t.startswith('['):
            depth = 0
            cur = ''
            parts = []
            for ch in t[1:-1]:
                if ch in '([':
                    depth += 1
                elif ch in ')]':
                    depth -= 1
                if ch == ',' and depth == 0:
                    parts.append(cur)
                    cur = ''
                else:
                    cur += ch
            parts.append(cur)
        else:
            parts = [t]
        for q in parts:
            try:
                p = FP(q, back)
                res.append(p.equation())
            except (ParseError, KeyError):
                pass
    return res
