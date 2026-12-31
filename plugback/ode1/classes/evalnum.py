"""numeric evaluation of SymPy expressions with mpmath, principal branches as in DLMF"""
import sympy as sp, mpmath as mp
from sympy.printing.pycode import MpmathPrinter

class hyp1f1(sp.Function):
    nargs = 3
    def fdiff(self, i=3):
        a, b, z = self.args
        if i == 3: return a / b * hyp1f1(a + 1, b + 1, z)
        raise sp.function.ArgumentIndexError(self, i)
class hyperu(sp.Function):
    nargs = 3
    def fdiff(self, i=3):
        a, b, z = self.args
        if i == 3: return -a * hyperu(a + 1, b + 1, z)
        raise sp.function.ArgumentIndexError(self, i)
class hyp2f1(sp.Function):
    nargs = 4
    def fdiff(self, i=4):
        a, b, c, z = self.args
        if i == 4: return a * b / c * hyp2f1(a + 1, b + 1, c + 1, z)
        raise sp.function.ArgumentIndexError(self, i)
class ellipf(sp.Function):
    nargs = 2
    def fdiff(self, i=1):
        p, m = self.args
        if i == 1: return 1 / sp.sqrt(1 - m * sp.sin(p) ** 2)
        raise sp.function.ArgumentIndexError(self, i)

class rsum(sp.Expr):
    """sum of e(t) over the roots t of p(t); inert, so that derivatives stay small"""
    def __new__(cls, p, t, e): return sp.Expr.__new__(cls, sp.sympify(p), t, sp.sympify(e))
    @property
    def free_symbols(self): return (self.args[0].free_symbols | self.args[2].free_symbols) - {self.args[1]}
    def _eval_derivative(self, v):
        p, t, e = self.args
        return rsum(p, t, sp.diff(e, v)) if e.has(v) else sp.S.Zero
    is_commutative = True

def _rootsum(poly, fun):
    cs = [mp.mpmathify(c) for c in poly]
    rs = mp.polyroots(cs, maxsteps=200, extraprec=200)
    return mp.fsum(fun(r) for r in rs)

class P(MpmathPrinter):
    def _print_hyp1f1(self, e): return 'mpmath.hyp1f1(%s)' % ', '.join(map(self._print, e.args))
    def _print_hyperu(self, e): return 'mpmath.hyperu(%s)' % ', '.join(map(self._print, e.args))
    def _print_hyp2f1(self, e): return 'mpmath.hyp2f1(%s)' % ', '.join(map(self._print, e.args))
    def _print_ellipf(self, e): return 'mpmath.ellipf(%s)' % ', '.join(map(self._print, e.args))
    def _print_Ei(self, e): return 'mpmath.ei(%s)' % self._print(e.args[0])
    def _print_airyai(self, e): return 'mpmath.airyai(%s)' % self._print(e.args[0])
    def _print_airybi(self, e): return 'mpmath.airybi(%s)' % self._print(e.args[0])
    def _print_airyaiprime(self, e): return 'mpmath.airyai(%s, derivative=1)' % self._print(e.args[0])
    def _print_airybiprime(self, e): return 'mpmath.airybi(%s, derivative=1)' % self._print(e.args[0])
    def _print_polylog(self, e): return 'mpmath.polylog(%s)' % ', '.join(map(self._print, e.args))
    def _print_hankel1(self, e): return 'mpmath.hankel1(%s)' % ', '.join(map(self._print, e.args))
    def _print_hankel2(self, e): return 'mpmath.hankel2(%s)' % ', '.join(map(self._print, e.args))
    def _print_Abs(self, e): return 'mpmath.fabs(%s)' % self._print(e.args[0])
    def _print_sign(self, e): return 'mpmath.sign(%s)' % self._print(e.args[0])
    def _print_acot(self, e): return 'mpmath.atan(1/(%s))' % self._print(e.args[0])
    def _print_rsum(self, e):
        p, t, f = e.args; r = sp.Symbol('rt_')
        return '_rootsum([%s], lambda rt_: %s)' % (', '.join(self._print(c) for c in sp.Poly(p, t).all_coeffs()), self._print(f.subs(t, r)))
    def _print_RootSum(self, e):
        p = e.poly; lam = e.fun
        lam = sp.Lambda(sp.Symbol('rt_'), lam.expr.subs(lam.variables[0], sp.Symbol('rt_')))
        return '_rootsum([%s], lambda %s: %s)' % (', '.join(self._print(c) for c in p.all_coeffs()), self._print(lam.variables[0]), self._print(lam.expr))

_table = []
def table():
    """special functions that the printer above leaves as plain names"""
    if not _table:
        from ... import nums
        _table.append(nums.table(mp.mp))
    return _table[0]

def lam(e, syms):
    ds = [sp.Symbol('q%d_' % i) for i in range(len(syms))]
    e = e.xreplace(dict(zip(syms, ds)))
    if e.has(sp.RootSum):
        e = e.replace(lambda t: isinstance(t, sp.RootSum), lambda t: t)
    pr = P({'fully_qualified_modules': True, 'inline': True, 'allow_unknown_functions': True, 'user_functions': {}})
    # common subexpressions keep big answers fast
    reps, red = sp.cse(e, symbols=sp.numbered_symbols('w_', cls=sp.Symbol)) if not e.has(sp.RootSum, rsum) else ([], [e])
    src = 'def _f(%s):\n' % ', '.join(map(str, ds))
    for s, v in reps: src += '    %s = %s\n' % (s, pr.doprint(v))
    src += '    return mpmath.mpmathify(%s)\n' % pr.doprint(red[0])
    ns = {**table(), 'mpmath': mp, '_rootsum': _rootsum}
    exec(src, ns)
    return ns['_f']
