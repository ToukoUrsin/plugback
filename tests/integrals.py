"""python tests/integrals.py: own integrals (made up here), one line for each that is not found or not right; about 3 seconds"""
import sys, time
import sympy as sp
from sympy import sin, cos, tan, exp, log, sqrt, atan, asin, Abs, I, Rational as R
from plugback.integ import front, definite

x, a, b, c = sp.symbols('x a b c')
f = sp.Function('f')
YES = [7*x**3 + a, 1/(x - a)**2, 1/(3*x**2 + 7), 1/(x**2 - 7), 1/(x**2 + a*x + b), (x + 2)/(x**2*(x + 5)**2), 1/(x**4 + 16), 1/(x**5 + x + 3), x/(x**2 + sqrt(11)*x + 1),
       sqrt(x + 7), 1/(x + 3*sqrt(x)), 1/sqrt(4 - 9*x**2), 1/sqrt(a - b*x**2), x**2*sqrt(x**2 + 5), 1/(x*sqrt(x**2 + a)), 1/((x**2 + 4)*sqrt(x**2 + 9)), sqrt((x - 2)/(x + 3)),
       ((x - 2)/(x + 3))**R(1, 3), sqrt(x**2)*x, 1/(sqrt(x + 2) + sqrt(x + 5)), sqrt(x + sqrt(x)), x**5/sqrt(x**6 + 11), sqrt(1 + exp(3*x)),
       x**2*exp(5*x), x**a*(2*x + 1), exp(-a*x)*cos(b*x), x*sin(3*x)**2, sin(x)**3*cos(x)**4, exp(2/x)/x**2, (3*x**2 + 1)*exp(x**3 + x),
       1/(5 + 3*cos(x)), 1/(a + b*sin(x)), tan(x)**3, x/cos(x)**2, sqrt(tan(x)), exp(x)/(exp(2*x) + 4), sin(cos(x))*sin(x), exp(sin(x))*sin(2*x),
       log(x)**3, x*log(x + 4), log(x)*x**a, atan(x)*x**2, asin(x)**2, log(log(x))/x, log(x + sqrt(x**2 + 3)), (1 + log(x))*x**x, exp(x)*(log(x) + 1/x),
       Abs(x - 1), x*f(x) + cos(x), sp.diff(f(x), x)/f(x), 1/(x**a - x)]


def main():
    t0, bad = time.time(), 0
    for e in YES:
        r = front.antiderivative(e, x, None, None, 1, own=True)
        if not r or r[0].where != front.EVERY:
            bad += 1
            print('NOT FOUND' if not r else r[0].where, e)
    oo = sp.oo
    for g, lo, hi, v in ((Abs(x**2 - 2*x), -1, 3, 4), (sp.floor(x)*x, 0, 4, 17), (sin(5*x)/x, 0, oo, sp.pi/2), (exp(-3*x**2), -oo, oo, sqrt(sp.pi/3)), (1/(3 + cos(x)), 0, 4*sp.pi, sqrt(2)*sp.pi),
                         (x**R(3, 2)*exp(-2*x), 0, oo, 3*sqrt(2*sp.pi)/32), ((exp(-x) - exp(-7*x))/x, 0, oo, log(7)), (Abs(sin(300*x)), 0, 40*sp.pi, 80), (1/x**2, -1, 1, None), (sin(x), 0, oo, None)):
        info = {}
        r = definite.solve(g, x, sp.S(lo), sp.S(hi), None, {}, info)
        if (r is None and info.get('why') != 'diverges') if v is None else (r is None or abs(sp.N(r.value - v)) > 1e-12):
            bad += 1
            print('WRONG OR NOT FOUND', g, lo, hi, r, info)
    n, a = sp.symbols('n a')
    for g, lo, hi, v, when in ((x**n, 0, 1, 1/(n + 1), 'n > -1'), (x**(-n), 1, oo, 1/(n - 1), 'n > 1'), (1/(x - a)**2, 0, 5, 5/(a*(a - 5)), 'a < 0 or a > 5'), (exp(-a*x), 0, oo, 1/a, 'a > 0'), (1/(a + 2*cos(x)), 0, 2*sp.pi, 2*sp.pi*sp.sign(a)/sqrt(a**2 - 4), 'a < -2 or a > 2'),
                               (sin(a*x)/x, 0, oo, sp.pi*sp.sign(a)/2, None), (Abs(x - a), 0, 2, sp.Piecewise((2 - 2*a, a < 0), (2*a - 2, a > 2), (a**2 - 2*a + 2, True)), None), ((a**2 + 2)/x, 0, 1, None, None)):
        info = {}
        r = definite.solve(g, x, sp.S(lo), sp.S(hi), None, {}, info)
        s = n if g.has(n) else a
        if (r is not None or info.get('why') != 'diverges') if v is None else (r is None or r.when != when or any(abs(sp.N((r.value - v).subs(s, q))) > 1e-12 for q in (R(-31, 5), R(3, 7), R(5, 3), R(61, 7)) if when is None or sp.Or(*[eval(c, {'n': q, 'a': q}) for c in when.split(' or ')]))):
            bad += 1
            print('WRONG OR NOT FOUND', g, lo, hi, r, info)
    print('%d of %d, 10 with limits and 8 with limits and letters, %.1f s' % (len(YES) - bad, len(YES), time.time() - t0))
    return bad


if __name__ == '__main__':
    sys.exit(main())
