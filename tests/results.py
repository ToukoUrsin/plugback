"""python tests/results.py: cases written by hand, for the results that are no answer and for the places where an answer holds.
Each line: text, expected status, expected part of the sentence, of valid_when or of the ends ("" when nothing of the kind may be said)."""
import sys
import time

from plugback.steps.ask import ask

CASES = [
    ('int_0^1 1/x dx', 'diverges', 'x = 0'), ('int_-1^1 1/x dx', 'diverges', 'x = 0'), ('int_-2^3 1/x^2 dx', 'diverges', 'x = 0'), ('int_1^oo 1/x dx', 'diverges', 'infty'), ('int_1^oo 1/sqrt(x) dx', 'diverges', 'infty'),
    ('int_0^3 1/(x-2) dx', 'diverges', 'x = 2'), ('int_0^3 1/(x-1)^2 dx', 'diverges', 'x = 1'), ('int_0^pi tan(x) dx', 'diverges', 'pi'), ('int_0^(pi/2) sec(x) dx', 'diverges', 'pi'), ('int_0^oo sin(x) dx', 'diverges', 'swinging'),
    ('int_0^oo cos(2x) dx', 'diverges', 'swinging'), ('int_0^oo x dx', 'diverges', 'infty'), ('int_-oo^oo x^3 dx', 'diverges', 'infty'), ('int_-oo^0 e^(-x) dx', 'diverges', 'infty'), ('int_2^oo 1/(x ln(x)) dx', 'diverges', 'infty'),
    ('int_1^2 1/(x ln(x)) dx', 'diverges', 'x = 1'), ('int_0^1 ln(x)/x dx', 'diverges', 'x = 0'), ('int_0^oo 1/(1+x) dx', 'diverges', 'infty'), ('int_0^4 1/(x^2-x-2) dx', 'diverges', 'x = 2'), ('int_1^oo ln(x)/x dx', 'diverges', 'infty'),
    ('int_0^1 1/sqrt(x) dx', 'answer', ''), ('int_1^oo 1/x^2 dx', 'answer', ''), ('int_0^1 ln(x) dx', 'answer', ''), ('int_0^oo sin(x)/x dx', 'answer', ''), ('int_0^1 1/sqrt(1-x^2) dx', 'answer', ''), ('int_-oo^oo 1/(1+x^2) dx', 'answer', ''),
    ('int_-1^1 1/x^(2/3) dx', 'answer', ''), ('int_2^oo 1/(x ln(x)^2) dx', 'answer', ''), ('int_0^oo x e^(-x) dx', 'answer', ''), ('int_0^oo cos(x^2) dx', 'answer', ''), ('int_0^1 x ln(x)^2 dx', 'answer', ''), ('int_0^3 1/(x-1)^(1/3) dx', 'any', ''),
    ("y'' + y = 0, y(0) = 0, y(pi) = 1", 'no solution', r'y(0) + y(\pi) = 0'), ("y'' + 4y = 0, y(0) = 1, y(pi) = 2", 'no solution', r'y(0) - y(\pi) = 0'), ("y'' = 0, y'(0) = 1, y'(1) = 2", 'no solution', "y'(0) - y'(1) = 0"),
    ("y'' + y = x, y(0) = 0, y(pi) = 0", 'no solution', 'y'), ("y'' = 2, y'(0) = 0, y'(1) = 1", 'no solution', "y'"), ("y'' + y = 0, y(0) = 0, y(pi/2) = 1", 'answer', ''), ("y'' - y = 0, y(0) = 0, y(1) = 1", 'answer', ''), ("y'' + y = 0, y(0) = 1, y(pi) = -1", 'answer', ''),
    ("y' = y^2, y(0) = 1", 'answer', 'x < 1'), ("y' = 1 + y^2, y(0) = 0", 'answer', 'pi'), ("y' = -x/y, y(0) = 1", 'answer', '-1 < x < 1'), ("y' = y, y(0) = 1", 'answer', ''), ("y' = y^3, y(0) = 1", 'answer', 'x < '), ("y' = 1/x, y(1) = 0", 'answer', 'x > 0'),
    ("y' = -y^2, y(0) = 1", 'answer', 'x > -1'), ("y' = cos(x), y(0) = 0", 'answer', ''), ("y'' + y = 0, y(0) = 1, y'(0) = 0", 'answer', ''), ("y' = y(1-y), y(0) = 1/2", 'answer', ''), ("y' = y(1-y), y(0) = 2", 'answer', 'x > '), ("y' = 2 x y^2, y(0) = 1", 'answer', '-1 < x < 1'),
    ("y' = sqrt(1-y^2), y(0) = 0", 'answer', ''), ("y' = 2 sqrt(y), y(0) = 1", 'answer', ''), ("asin(y') = y", 'answer', 'pi'), ('int_0^1 x^a dx', 'answer', 'a > -1'), ('int_0^oo e^(-a x) dx', 'answer', 'a > 0'),
    # letters: where the integral has a value and where not
    ('int_0^1 1/(x+a) dx', 'answer', r'a < -1\ \text{or}\ a > 0'), ('int_0^1 1/(x+a) dx', 'answer', r'-1 \le a \le 0$ the integral has no finite value'), ('int_0^1 1/x^p dx', 'answer', r'p \ge 1$ the integral has no finite value'), ('int_1^oo 1/x^p dx', 'answer', 'p > 1'),
    ('int_-oo^oo 1/(x^2+a^2) dx', 'answer', r'a \ne 0'), ('int_0^oo 1/x^n dx', 'diverges', 'any of the numbers tried'), ('int_0^1 x^a (1-x)^b dx', 'answer', 'b > -1'), ('int_0^1 |x-a| dx', 'answer', ''),
    # several solutions through one point
    ("y' = 3 y^(2/3), y(0) = 0", 'answer', 'do not fix one solution'), ("y' = sqrt(y), y(0) = 0", 'answer', 'do not fix one solution'), ("y'^2 = 4 y, y(0) = 1", 'answer', 'do not fix one solution'),
    # starts where an integral has no value, poles between the limits, complex answers, ends of solutions, bounds that are none
    ("x' = 5/t, x(0) = 3", 'no solution', 'has no finite value'), ("y' = e^x/x, y(0) = 1", 'no solution', 'has no finite value'), ("y' = 1/x^2, y(0) = 1", 'no solution', 'has no finite value'), ("y' = x + tan(x)/x^2, y(0) = 0", 'no solution', 'has no finite value'),
    ('int_0^a tan(x) dx', 'answer', r'- \frac{\pi}{2} < a < \frac{\pi}{2}'), ('int_0^a tan(x) dx', 'answer', r'a \ge \frac{\pi}{2}$ the integral has no finite value'), ('int_0^a 1/(x-2) dx', 'answer', 'a < 2'), ('int_1^a 1/x dx', 'answer', 'a > 0'), ('int_0^a sec(x)^2 dx', 'answer', r'a < \frac{\pi}{2}'),
    ('int_0^a 1/(1+x^2) dx', 'answer', ''), ('int_0^a x^2 dx', 'answer', ''), ('int_a^3 1/(x-1) dx', 'answer', 'a > 1'),
    ("y'^2 + y^2 = 16, y(0) = 5", 'answer', 'No real solution'), ("y'^2 = -y, y(0) = 1", 'answer', 'No real solution'),
    ("(x+1)y' + y = x^2, y(1) = 3", 'answer', 'x > -1'), ("x^2 y' + 4 x y = 1, y(1) = -2", 'answer', 'x > 0'), ("t^2 y'' + 2 t y' - 12 y = 0", 'answer', 't = 0'), ("y' = piecewise(4, t<1, 2)*y^2, y(0) = 1/8", 'answer', 't < 3'), ("y' = e^x/(x-2), y(0) = 1", 'answer', 'x < 2'),
    ("y y' = x, y(0) = 0", 'answer', 'both of these fit'), ("y' = ln(x), y(0) = 0", 'answer', 'x > 0'), ("x^2 y' + (1-2x) y = x^2", 'answer', 'x = 0'), ("y' = -exp(1/x)/x^2, y(1) = exp(1)", 'answer', 'x > 0'), ("y' = y^2", 'answer', ''), ("y y'' = 4 y'^2", 'answer', ''),
    ("y' = -piecewise(3, x<2, 4)*sqrt(y), y(0) = 1", 'answer', ''), ("y'''' = u(t-1), y(1)=0, y'(1)=1, y''(1)=0, y'''(1)=2", 'answer', ''), ("y''' + y' = u(t-1), y(1)=0, y'(1)=0, y''(1)=0", 'answer', ''), ('int_0^3 |x-a| |x-b| dx', 'answer', ''),
    ("y'' + y = u(t-pi/2) - u(t-pi), y(0) = 0, y'(0) = 0", 'answer', ''), (r"y'' + y = \theta(t-\pi), y(0) = 1, y'(0) = 0", 'answer', ''),
    # switched right sides
    ("y' + y = u(t-2), y(0) = 0", 'answer', ''), ("y'' + y = u(t-2), y(0) = 0, y'(0) = 1", 'answer', ''), ("y'' + 4y = u_1(t) - u_2(t), y(0) = 0, y'(0) = 0", 'answer', ''), ("y' + y = f(t), f(t) = 0 for t < 2, 3 for t >= 2, y(0) = 1", 'answer', ''),
    ("y'' + 3y' + 2y = f(t), f(t) = {t, 0 <= t < 1; 1, t >= 1}, y(0) = 0, y'(0) = 0", 'answer', ''), ("y' + y = u(t-2)", 'answer', ''), ("y'' + y = u(t-2)", 'answer', ''), ("y' + y = u(t-a), y(0) = 0", 'answer', 'a > 0'), ("y' = floor(x), y(0) = 0", 'answer', ''),
    ("y' = sign(cos(2x)), y(1/2) = 0", 'answer', ''), ("y'+y = atan(tan(x)), y(1) = 2", 'answer', ''), ("y' = |x - 1| y, y(0) = 1", 'answer', ''), ("y' + 2y = 3 sign(sin(t))", 'answer', ''), ("y''' + y' = u(t-1), y(0) = 0, y'(0) = 0, y''(0) = 0", 'answer', ''),
]


# Answers given by hand, right and wrong ones, for equations with jumps: (equation, start value, variable, answer, assume, expected: right, wrong, part)
CLAIMS = [
    ('diff(y(x),x) = sign(cos(2*x))', 'y(1/2) = 0', 'x', 'x*sign(cos(2*x)) - 1/2', None, 'wrong'), ('diff(y(x),x) = sign(cos(2*x))', 'y(1/2) = 0', 'x', 'asin(sin(2*x))/2 - 1/2', None, 'right'),
    ('diff(y(x),x) + y(x) = atan(tan(x))', 'y(1) = 2', 'x', '2*exp(1 - x) + atan(tan(x)) - 1', None, 'wrong'), ('diff(y(x),x) + y(x) = atan(tan(x))', 'y(1) = 2', 'x', '2*exp(1 - atan(tan(x))) + atan(tan(x)) - 1', None, 'wrong'),
    ('diff(y(t),t) + y(t) = (1 + sign(t - 2))/2', 'y(0) = 0', 't', '0', None, 'wrong'), ('diff(y(t),t) + y(t) = (1 + sign(t - 2))/2', 'y(0) = 0', 't', 'piecewise(0, t < 2, 1 - exp(2 - t))', None, 'right'),
    ('diff(y(t),t) + y(t) = (1 + sign(t - 2))/2', 'y(0) = 0', 't', 'piecewise(0, t < 2, 1 - exp(2 - t) + exp(-t)/50)', None, 'wrong'), ('diff(y(t),t) + y(t) = (1 + sign(t - 2))/2', 'y(0) = 0', 't', 'piecewise(0, t < 2, 1)', None, 'wrong'),
    ('diff(y(t),t) + y(t) = piecewise(0, t < 2, 1)', 'y(0) = 0', 't', '(1 - exp(2 - t))*(1 + sign(t - 2))/2', None, 'right'), ('diff(y(t),t) + y(t) = (1 + sign(t - a))/2', 'y(0) = 0', 't', '(1 - exp(a - t))*(1 + sign(t - a))/2', {'a': 'positive'}, 'right'),
    ('diff(y(t),t) + y(t) = (1 + sign(t - a))/2', 'y(0) = 0', 't', '(1 + sign(t - a))/2', {'a': 'positive'}, 'wrong'),
    ('diff(y(x),x) = floor(x)', 'y(0) = 0', 'x', 'x*floor(x) - floor(x)*(floor(x) + 1)/2', None, 'right'), ('diff(y(x),x) = floor(x)', 'y(0) = 0', 'x', 'x*floor(x)', None, 'wrong'), ('diff(y(x),x) = sign(sin(x))', 'y(1) = 1', 'x', 'acos(cos(x))', None, 'right'),
    ('diff(y(x),x) = y(x)*sign(x - 1)', 'y(0) = 1', 'x', 'exp(abs(x - 1) - 1)', None, 'right'), ('diff(y(x),x) = y(x)*sign(x - 1)', 'y(0) = 1', 'x', 'exp(x*sign(x - 1))', None, 'wrong'), ('diff(y(x),x) = 1/x + sign(x - 3)', 'y(2) = 0', 'x', 'log(x/2) + abs(x - 3) - 1', None, 'part'),
    ('diff(y(t),t,2) + y(t) = (1 + sign(t - 2))/2', 'y(0) = 0 ; D(y)(0) = 1', 't', 'piecewise(sin(t), t < 2, sin(t) - cos(t - 2) + 1)', None, 'right'), ('diff(y(t),t,2) + y(t) = (1 + sign(t - 2))/2', 'y(0) = 0 ; D(y)(0) = 1', 't', 'piecewise(sin(t), t < 2, sin(t) - cos(t - 2) + 1 + sin(t - 2)/9)', None, 'wrong'),
    ('diff(y(t),t,3) + diff(y(t),t) = (1 + sign(t - 1))/2', 'y(0) = 0 ; D(y)(0) = 0 ; D2(y)(0) = 0', 't', 'piecewise(0, t < 1, t - sin(t - 1) - 1)', None, 'right'), ('diff(y(t),t,3) + diff(y(t),t) = (1 + sign(t - 1))/2', 'y(0) = 0 ; D(y)(0) = 0 ; D2(y)(0) = 0', 't', 'piecewise(0, t < 1, t - sin(t - 1) - cos(t - 1)/100 - 99/100)', None, 'wrong'),
    ('diff(y(t),t,4) = 24*(1 + sign(t - 1))/2', 'y(0) = 0 ; D(y)(0) = 1 ; D2(y)(0) = 0 ; D3(y)(0) = 0', 't', 't + (t - 1)^4*(1 + sign(t - 1))/2', None, 'right'), ('diff(y(t),t,4) = 24*(1 + sign(t - 1))/2', 'y(0) = 0 ; D(y)(0) = 1 ; D2(y)(0) = 0 ; D3(y)(0) = 0', 't', 't + ((t - 1)^4 + (t - 1)^3/50)*(1 + sign(t - 1))/2', None, 'wrong'),
    ('diff(y(t),t) = (1 + sign(t - 1))/2 - (1 + sign(t - 1001/1000))/2', 'y(0) = 0', 't', '0', None, 'wrong'), ('diff(y(x),x) = tanh(1/x)', 'y(1) = 1', 'x', 'x', None, 'wrong'), ('diff(y(x),x) = sqrt(x^2)/x', 'y(1) = 1', 'x', 'x', None, 'wrong'), ('diff(y(x),x) = sqrt(x^2)/x', 'y(1) = 1', 'x', 'abs(x)', None, 'right'),
]


def claims():
    from plugback import clock as ck
    from plugback.steps import proof
    bad = 0
    for eq, cs, v, y, ass, want in CLAIMS:
        cs = cs.split(' ; ')
        p = {'type': 'ivp', 'equation': eq, 'function': 'y', 'variable': v, 'order': len(cs), 'conditions': cs, **({'assume': ass} if ass else {})}
        t = time.time()
        r = proof.prove(p, {'solutions': [{'kind': 'explicit', 'y': y}]}, ck.Clock(12))
        got = 'wrong' if r.get('failed') else 'open' if r['state'] != 'checked' else 'part' if r.get('upto') else 'right'
        if got != want:
            bad += 1
            print('BAD ', eq, cs, y, '|', got, 'not', want, '|', r, round(time.time() - t, 1), flush=True)
    print('%d given answers over jumps: %d not judged as expected' % (len(CLAIMS), bad))
    return bad


def said(r):
    a = r.get('answer') or {}
    s = r.get('solved') or {}
    return ' '.join([r.get('say') or ''] + [q[k]['say'] for q in (a, s) for k in ('valid_when', 'exists', 'diverges_when') if k in q] + [(a.get('note') or '') if 'fix one' in (a.get('note') or '') or 'real solution' in (a.get('note') or '') else ''] + [a.get('hint2') or '']).strip()


def main(first=0, last=None):
    bad = n = unchecked = 0
    for text, status, part in CASES[first:last]:
        t = time.time()
        r = ask(text, seconds=30, steps=True)
        w, ok = said(r), status in ('any', r['status'])
        ok = ok and (part in w if part else status == 'any' or not w)
        c = (r.get('check') or {}).get('state')
        n, bad, unchecked = n + 1, bad + (not ok), unchecked + (c != 'checked')
        if not ok or c != 'checked':
            print('BAD ' if not ok else 'open', text, '|', r['status'], '|', w or r.get('why'), '|', (r.get('check') or {}).get('say'), round(time.time() - t, 1), flush=True)
    print('%d cases: %d not as expected, %d not checked' % (n, bad, unchecked))
    return bad


if __name__ == '__main__':
    sys.exit(bool(claims() if sys.argv[1:] == ['claims'] else main(*map(int, sys.argv[1:]))))
