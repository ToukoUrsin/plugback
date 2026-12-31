"""FriCAS (BSD) as a separate program: integrals and linear equations. One live process per solve, killed at its deadline."""
import os, re, select, time
import sympy as sp
from sympy.printing.str import StrPrinter
from .. import fricas

class FP(StrPrinter):
    def _print_Pow(self, e, rational=False):
        b, x = e.as_base_exp()
        if x == sp.S.Half: return 'sqrt(%s)' % self._print(b)
        if x == -sp.S.Half: return '(1/sqrt(%s))' % self._print(b)
        return '(%s)^(%s)' % (self._print(b), self._print(x))
    def _print_Exp1(self, e): return '%e'
    def _print_ImaginaryUnit(self, e): return '%i'
    def _print_Pi(self, e): return '%pi'
    def _print_Symbol(self, e): return e.name.replace('_', 'UU')
    def _print_Rational(self, e): return '(%d/%d)' % (e.p, e.q)
    def _print_LambertW(self, e): return 'lambertW(%s)' % self._print(e.args[0])
def out(e): return FP().doprint(e)

class Fri:
    def __init__(s):
        s.p = fricas.start()
        if not s.p: return
        os.set_blocking(s.p.stdout.fileno(), False); s.n = 0
        s.raw(')set messages autoload off\n)set output length 245\n)set messages type off\n)set messages prompt none', 20)
    def close(s):
        if s.p:
            fricas.stop(s.p); s.p = None
    def raw(s, cmd, sec):
        if not s.p: return None
        s.n += 1; mark = 'QQ%dQQ' % s.n
        try: s.p.stdin.write((cmd+'\nconcat("Q","Q%dQQ")\n' % s.n).encode()); s.p.stdin.flush()
        except OSError: s.close(); return None
        buf, t = '', time.time()+sec
        while time.time() < t:
            r, _, _ = select.select([s.p.stdout], [], [], max(0, t-time.time()))
            if not r: break
            d = os.read(s.p.stdout.fileno(), 65536)
            if not d: break
            buf += d.decode('utf8', 'replace')
            if mark in buf: return buf.split('"'+mark)[0]
        s.close(); return None
    def ask(s, expr, sec=10):
        """value of a FriCAS expression as text of InputForm, or None"""
        r = s.raw('zz:=(%s);\n"<<<"\nunparse(zz::InputForm)\n">>>"' % expr, sec)
        if not r or '"<<<"' not in r or 'error' in r.lower(): return None
        r = r.split('"<<<"')[1].split('">>>"')[0]
        r = re.sub(r'\(\d+\)\s', '', r); r = re.sub(r'\s*\n\s*', '', r)
        m = re.search(r'"(.*)"', r, re.S)
        return m.group(1).replace('_"', '"') if m else None

_ns = {'%e': 'E', '%i': 'I', '%pi': 'pi'}
def back(t, syms):
    """InputForm text -> SymPy"""
    if t is None or any(w in t for w in ('integral', 'rootOf', '%%', 'rootSum', 'failed')): return None
    for a, b in _ns.items(): t = t.replace(a, b)
    ns = {str(c).replace('_', 'UU'): c for c in syms}
    for n in ('exp log sqrt sin cos tan cot sec csc sinh cosh tanh coth sech csch asin acos atan acot asec acsc asinh acosh atanh acoth asech acsch erf erfi Ei li Si Ci '
              'pi E I fresnelC fresnelS').split():
        if hasattr(sp, n): ns.setdefault(n, getattr(sp, n))
    ns.update({'nthRoot': lambda a, n: a**sp.Rational(1, n), 'dilog': lambda z: sp.polylog(2, 1-z), 'fresnelC': sp.fresnelc, 'fresnelS': sp.fresnels,
               'Gamma': lambda *a: sp.gamma(a[0]) if len(a) == 1 else sp.uppergamma(a[0], a[1]), 'ellipticF': None, 'ellipticE': None, 'lambertW': sp.LambertW,
               'Shi': sp.Shi, 'Chi': sp.Chi, 'besselJ': sp.besselj, 'besselY': sp.bessely, 'besselI': sp.besseli, 'besselK': sp.besselk,
               'airyAi': sp.airyai, 'airyBi': sp.airybi, 'airyAiPrime': sp.airyaiprime, 'airyBiPrime': sp.airybiprime,
               'complex': lambda a, b: a+sp.I*b, 'kummerM': lambda a, b, z: sp.hyper([a], [b], z)})
    ns['_Int'] = sp.Integer
    t = re.sub(r'(?<![A-Za-z_0-9])(\d+)(?![A-Za-z_0-9])', r'_Int(\1)', t.replace('^', '**'))
    try: return eval(t, {'__builtins__': {}}, ns)
    except Exception: return None
