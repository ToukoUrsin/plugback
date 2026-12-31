"""Ways of typing, written by hand, with what a person means by each. python tests/reading.py
Expected: 'equation ; condition ; ..' or 'I integrand | variable [| lower | upper]' in the language of SPEC section 1; '-' : more than one reading or not in scope,
a refusal is right; systems: several equations. Counts: right, refused as it should be, refused though clear, wrong."""
import sys

import sympy as sp

from plugback import lang
from plugback.steps import read as R

D1, D2 = 'diff(y(x),x)', 'diff(y(x),x,2)'
CASES = [
    # primes
    ("y' = y", D1 + ' = y(x)'), ("y'=y", D1 + ' = y(x)'), ("y' - 2y = 0", D1 + ' - 2*y(x) = 0'), ("y'' + y = 0", D2 + ' + y(x) = 0'), ("y''+4y'+4y=0", D2 + ' + 4*' + D1 + ' + 4*y(x) = 0'),
    ("y'' + y = sin(x), y(0) = 1, y'(0) = 0", D2 + ' + y(x) = sin(x) ; y(0) = 1 ; D(y)(0) = 0'), ("y″ + y = 0", D2 + ' + y(x) = 0'), ("y′ = 2x", D1 + ' = 2*x'), ("y’ + y = x", D1 + ' + y(x) = x'),
    ('y" + 9y = 0', D2 + ' + 9*y(x) = 0'), ("y''' - y = 0", 'diff(y(x),x,3) - y(x) = 0'), ("y'''' = x", 'diff(y(x),x,4) = x'), ("y^(4) - 16y = 0", 'diff(y(x),x,4) - 16*y(x) = 0'),
    ("y^(4) + 2y'' + y = 0", 'diff(y(x),x,4) + 2*' + D2 + ' + y(x) = 0'), ("y⁽⁴⁾ = y", 'diff(y(x),x,4) = y(x)'), ("y^(5) = 0", 'diff(y(x),x,5) = 0'), ("y' = y^(4)", '-'), ("y' = y^4", D1 + ' = y(x)^4'),
    ("y' = y^(2)", D1 + ' = y(x)^2'), ("y' = y^(1/3)", D1 + ' = y(x)^(1/3)'), ("y' = xy", D1 + ' = x*y(x)'), ("y' = 2xy", D1 + ' = 2*x*y(x)'), ("y'=ay+b", D1 + ' = a*y(x) + b'), ("xy' + y = x^2", 'x*' + D1 + ' + y(x) = x^2'),
    ("x^2y'' + xy' + y = 0", 'x^2*' + D2 + ' + x*' + D1 + ' + y(x) = 0'), ("x² y'' - 2y = 0", 'x^2*' + D2 + ' - 2*y(x) = 0'), ("(1-x^2)y'' - 2xy' + 6y = 0", '(1 - x^2)*' + D2 + ' - 2*x*' + D1 + ' + 6*y(x) = 0'),
    ("y'^2 = y", D1 + '^2 = y(x)'), ("(y')^2 + y^2 = 1", D1 + '^2 + y(x)^2 = 1'), ("y = xy' + (y')^2", 'y(x) = x*' + D1 + ' + ' + D1 + '^2'), ("yy' = x", 'y(x)*' + D1 + ' = x'), ("y y'' = (y')^2", 'y(x)*' + D2 + ' = ' + D1 + '^2'),
    ("y' = y(1-y)", D1 + ' = y(x)*(1 - y(x))'), ("y' = ky(1 - y/M)", D1 + ' = k*y(x)*(1 - y(x)/M)'), ("y' = y(1-x)", '-'), ("y'(1+x^2) = xy", D1 + '*(1 + x^2) = x*y(x)'), ("y'(x) = y(x)^2", D1 + ' = y(x)^2'),
    ("y''(x) + y(x) = cos(x)", D2 + ' + y(x) = cos(x)'), ("y(x)' = x", D1 + ' = x'), ("(xy')' + xy = 0", 'diff(x*' + D1 + ',x) + x*y(x) = 0'), ("y' = x^2 + y^2", D1 + ' = x^2 + y(x)^2'), ("-y' = y", '-' + D1 + ' = y(x)'),
    ("y' + 0.5y = 0", D1 + ' + y(x)/2 = 0'), ("y' = .25", D1 + ' = 1/4'), ("y' + 0,5y = 0", '-'), ("2y'+3y = 5", '2*' + D1 + ' + 3*y(x) = 5'), ("y' = 3", D1 + ' = 3'), ("y' = |x|", D1 + ' = abs(x)'), ("y' = |x|y", D1 + ' = abs(x)*y(x)'),
    ("y' = x|y|", D1 + ' = x*abs(y(x))'), ("y' = x2", '-'), ("y' = x^2 y3", '-'), ("y' = 1/2x", '-'), ("y' = (1/2)x", D1 + ' = x/2'), ("y' = 1/2 x", D1 + ' = x/2'), ("y' = x/2", D1 + ' = x/2'), ("y' = y/x + 1", D1 + ' = y(x)/x + 1'),
    ("y' = x/2y", '-'), ("y' = (x+y)/(x-y)", D1 + ' = (x + y(x))/(x - y(x))'), ("y' = x/y/2", D1 + ' = x/y(x)/2'), ("y' = 2*x/3*y", D1 + ' = 2*x/3*y(x)'), ("y' = -x^2", D1 + ' = -(x^2)'), ("y' = 2^x", D1 + ' = 2^x'),
    ("y' = x^-1", D1 + ' = 1/x'), ("y' = x^1/2", '-'), ("y' = x^(1/2)", D1 + ' = sqrt(x)'), ("y' = x^2/2", D1 + ' = x^2/2'), ("y'=x**2+1", D1 + ' = x^2 + 1'), ("y' = √x", D1 + ' = sqrt(x)'), ("y' = √(1-y²)", D1 + ' = sqrt(1 - y(x)^2)'),
    ("y' = √2x", '-'), ("y' = sqrt(xy)", D1 + ' = sqrt(x*y(x))'), ("y' = sqrt x", D1 + ' = sqrt(x)'), ("y' = πx", D1 + ' = pi*x'), ("y' = 2πx", D1 + ' = 2*pi*x'),
    # exponentials
    ("y' = e^x", D1 + ' = exp(x)'), ("y' = e^(2x)", D1 + ' = exp(2*x)'), ("y' = e^2x", '-'), ("y' = e^-x", D1 + ' = exp(-x)'), ("y' + y = e^(-x)", D1 + ' + y(x) = exp(-x)'), ("y' = xe^x", D1 + ' = x*exp(x)'), ("y' = e^{x+y}", D1 + ' = exp(x + y(x))'),
    ("y' = e^x y", D1 + ' = exp(x)*y(x)'), ("y' = e^xy", '-'), ("y' = e^x sin x", D1 + ' = exp(x)*sin(x)'), ("y' = e^x/2", D1 + ' = exp(x)/2'), ("y' = e^(x/2)", D1 + ' = exp(x/2)'), ("y' = e^x / 2", D1 + ' = exp(x)/2'), ("y'=exp(-x^2)", D1 + ' = exp(-(x^2))'),
    ("y' = e⁻ˣ", D1 + ' = exp(-x)'), ("y' = e^ax", '-'), ("y' = 3e^(kx)", D1 + ' = 3*exp(k*x)'), ("y' = 2e-3 y", '-'), ("y' = E^x", D1 + ' = exp(x)'), ("y' = E x", '-'), ("y'' = e^(ix)", D2 + ' = exp(I*x)'),
    # functions without brackets
    ("y' = sin x", D1 + ' = sin(x)'), ("y' = sin 2x", D1 + ' = sin(2*x)'), ("y' = sin2x", D1 + ' = sin(2*x)'), ("y' = sin x cos x", D1 + ' = sin(x)*cos(x)'), ("y' = sin(x)cos(y)", D1 + ' = sin(x)*cos(y(x))'), ("y' = cos^2 x", D1 + ' = cos(x)^2'),
    ("y' = cos^2(y)", D1 + ' = cos(y(x))^2'), ("y' = sin^-1 x", D1 + ' = asin(x)'), ("y' = tan(x)^2", D1 + ' = tan(x)^2'), ("y' = sin x^2", D1 + ' = sin(x^2)'), ("y' = sin x/2", '-'), ("y' = sin x y", '-'), ("y' = sin xy", D1 + ' = sin(x*y(x))'),
    ("y' = sin x + y", D1 + ' = sin(x) + y(x)'), ("y'' + 4y = sin ωx", D2 + ' + 4*y(x) = sin(omega*x)'), ("y'' + 4y = sin omega x", D2 + ' + 4*y(x) = sin(omega*x)'), ("y' + y tan x = sec x", D1 + ' + y(x)*tan(x) = sec(x)'),
    ("y' = ln x", D1 + ' = log(x)'), ("y' = ln|x|", D1 + ' = log(abs(x))'), ("y' = log(x)", D1 + ' = log(x)'), ("y' = xlnx", D1 + ' = x*log(x)'), ("y' = log_2(x)", D1 + ' = log(x)/log(2)'), ("y' = arctan(x)", D1 + ' = atan(x)'), ("y' = tg x", D1 + ' = tan(x)'),
    ("y' = foo(x)", '-'), ("y' = sinh x", D1 + ' = sinh(x)'), ("y' = sin", '-'), ("y' = 2sinx", D1 + ' = 2*sin(x)'), ("y' = J_0(x)", '-'), ("y' = besselj(0, x)", D1 + ' = besselj(0,x)'),
    # Leibniz
    ("dy/dx = x", D1 + ' = x'), ("dy/dx=2xy", D1 + ' = 2*x*y(x)'), ("dy/dt = -k y", 'diff(y(t),t) = -k*y(t)'), ("d^2y/dx^2 + y = 0", D2 + ' + y(x) = 0'), ("d2y/dx2 = -y", D2 + ' = -y(x)'), ("d²y/dx² + 4 dy/dx = 0", D2 + ' + 4*' + D1 + ' = 0'),
    ("(dy/dx)^2 = y", D1 + '^2 = y(x)'), ("x dy/dx + y = 0", 'x*' + D1 + ' + y(x) = 0'), ("xdy/dx = y", 'x*' + D1 + ' = y(x)'), ("dP/dt = rP(1 - P/K)", 'diff(P(t),t) = r*P(t)*(1 - P(t)/K)'), ("dx/dt = 3x", 'diff(x(t),t) = 3*x(t)'),
    ("d/dx(y) = y", D1 + ' = y(x)'), ("d/dx (x y') = x", 'diff(x*' + D1 + ',x) = x'), ("d^2x/dt^2 = -omega^2 x", 'diff(x(t),t,2) = -omega^2*x(t)'), ("dT/dt = -k(T - 20)", 'diff(T(t),t) = -k*(T(t) - 20)'), ("dy/dx (1+x) = y", D1 + '*(1 + x) = y(x)'),
    ("du/dθ = u", 'diff(u(theta),theta) = u(theta)'), ("dv/dt = g - k v^2", 'diff(v(t),t) = g - k*v(t)^2'), ("d^2y/dx^3 = 0", '-'), ("∂u/∂t = u", '-'),
    # differentials
    ("x dx + y dy = 0", 'x + y(x)*' + D1 + ' = 0'), ("(2xy+3)dx + (x^2-1)dy = 0", '2*x*y(x) + 3 + (x^2 - 1)*' + D1 + ' = 0'), ("xdy - ydx = 0", 'x*' + D1 + ' - y(x) = 0'), ("y dx = x dy", 'y(x) = x*' + D1), ("dy = 2x dx", D1 + ' = 2*x'), ("dy/y = dx/x", D1 + '/y(x) = 1/x'),
    ("(x^2+y^2) dx - 2xy dy = 0", 'x^2 + y(x)^2 - 2*x*y(x)*' + D1 + ' = 0'), ("y(1+x) dx + x(1+y) dy = 0", 'y(x)*(1 + x) + x*(1 + y(x))*' + D1 + ' = 0'), ("e^y dx + (xe^y + 2y) dy = 0", 'exp(y(x)) + (x*exp(y(x)) + 2*y(x))*' + D1 + ' = 0'), ("dx + dy + dz = 0", '-'),
    ("x dx + y = 0", '-'),
    # start values
    ("y' = y, y(0)=1", D1 + ' = y(x) ; y(0) = 1'), ("y' = y; y(0)=1", D1 + ' = y(x) ; y(0) = 1'), ("y' = y with y(0)=1", D1 + ' = y(x) ; y(0) = 1'), ("y'' = y, y(0) = y'(0) = 1", D2 + ' = y(x) ; y(0) = 1 ; D(y)(0) = 1'), ("y'=2x and y(1)=3", D1 + ' = 2*x ; y(1) = 3'),
    ("y' = x, y = 2 when x = 1", D1 + ' = x ; y(1) = 2'), ("y''+y=0, y(0)=0, y(π/2)=1", D2 + ' + y(x) = 0 ; y(0) = 0 ; y(pi/2) = 1'), ("y' = y\ny(0) = 2", D1 + ' = y(x) ; y(0) = 2'), ("Solve y' = 2y, given that y(0) = 5.", D1 + ' = 2*y(x) ; y(0) = 5'),
    ("dy/dx = y^2, y(0) = -1/2", D1 + ' = y(x)^2 ; y(0) = -1/2'), ("y' = y, y(0) = y_0", D1 + ' = y(x) ; y(0) = y_0'), ("x' = -x, x(0) = 1", 'diff(x(t),t) = -x(t) ; x(0) = 1'), ("y' = y, y'(0) = 1", '-'), ("y' = y, y(0) = 1, y(1) = 2", '-'), ("y' = x, y(0) = x", '-'),
    ("y' = y, y(0) = 0,5", '-'), ("solve the differential equation y' = x", D1 + ' = x'), ("Solve the initial value problem y' + y = 0, y(0) = 1", D1 + ' + y(x) = 0 ; y(0) = 1'), ("1) y' = x", D1 + ' = x'), ("y' = x for y", D1 + ' = x'),
    # letters
    ("u'' + u = 0", 'diff(u(x),x,2) + u(x) = 0'), ("x'' + x = cos t", 'diff(x(t),t,2) + x(t) = cos(t)'), ("y' = t y", 'diff(y(t),t) = t*y(t)'), ("y' = x + t", '-'), ("y' = y + s", '-'), ("L i' + R i = V", 'L*diff(i(t),t) + R*i(t) = V'), ("L I' + R I = V", 'L*diff(I_(t),t) + R*I_(t) = V'),
    ("θ'' + (g/L) sin θ = 0", 'diff(theta(t),t,2) + g/L*sin(theta(t)) = 0'), ("ẋ = x", 'diff(x(t),t) = x(t)'), ("ẍ + ω²x = 0", 'diff(x(t),t,2) + omega^2*x(t) = 0'), ("y' = λy", D1 + ' = lam*y(x)'), ("y' = x + C1", '-'), ("y' = a*y, a > 0", D1 + ' = a*y(x)'), ("y' + p(x) y = q(x)", D1 + ' + p(x)*y(x) = q(x)'),
    ("y' = f(y/x)", D1 + ' = f(y(x)/x)'), ("m x'' + c x' + k x = 0", 'm*diff(x(t),t,2) + c*diff(x(t),t) + k*x(t) = 0'), ("y' = g(1 - y)", '-'), ("y' = a(1 - y)", D1 + ' = a*(1 - y(x))'), ("y' = y(x-1)", '-'), ("(D^2+1)y = 0", '-'),
    # systems
    ("x' = y, y' = -x", 'diff(x(t),t) = y(t) ;; diff(y(t),t) = -x(t)'), ("dx/dt = x + y; dy/dt = 4x + y", 'diff(x(t),t) = x(t) + y(t) ;; diff(y(t),t) = 4*x(t) + y(t)'), ("x' = 2x - y\ny' = 3x - 2y", 'diff(x(t),t) = 2*x(t) - y(t) ;; diff(y(t),t) = 3*x(t) - 2*y(t)'),
    ("x'=y, y'=-x, x(0)=1, y(0)=0", 'diff(x(t),t) = y(t) ;; diff(y(t),t) = -x(t) ; x(0) = 1 ; y(0) = 0'), ("x1' = x2, x2' = -x1", 'diff(x1(t),t) = x2(t) ;; diff(x2(t),t) = -x1(t)'), ("y_1' = y_1 + e^t, y_2' = y_1", 'diff(y_1(t),t) = y_1(t) + exp(t) ;; diff(y_2(t),t) = y_1(t)'), ("x' = y", '-'),
    ("x' = y, y' = z", '-'),
    # pasted
    (r"\frac{dy}{dx} = \frac{x}{y}", D1 + ' = x/y(x)'), (r"$y'' + 4y = \cos(2x)$", D2 + ' + 4*y(x) = cos(2*x)'), (r"\frac{d^2 y}{dx^2} - 3\frac{dy}{dx} + 2y = e^{3x}", D2 + ' - 3*' + D1 + ' + 2*y(x) = exp(3*x)'), (r"y^{\prime\prime} + y = \tan x", D2 + ' + y(x) = tan(x)'),
    (r"\ddot{x} + 2\dot{x} + x = 0", 'diff(x(t),t,2) + 2*diff(x(t),t) + x(t) = 0'), (r"y' = \sqrt{x} + \sqrt[3]{y}", D1 + ' = sqrt(x) + y(x)^(1/3)'), (r"\begin{cases} x' = y \\ y' = -x \end{cases}", 'diff(x(t),t) = y(t) ;; diff(y(t),t) = -x(t)'), (r"\left(x^2+1\right) y' = 2xy", '(x^2 + 1)*' + D1 + ' = 2*x*y(x)'),
    (r"y^{(4)} = y", 'diff(y(x),x,4) = y(x)'), (r"\frac{\mathrm{d}y}{\mathrm{d}x} = y", D1 + ' = y(x)'), (r"y' = \sin^2 x \cos x", D1 + ' = sin(x)^2*cos(x)'), (r"y' = \mathbf{x}", D1 + ' = x'), (r"y' = \foo x", '-'),
    ("diff(y(x), x) = y(x)", D1 + ' = y(x)'), ("diff(y(x),x$2) + y(x) = 0", D2 + ' + y(x) = 0'), ("diff(y(x), x, 2) + y(x) = 0", D2 + ' + y(x) = 0'), ("diff(y(x),x,x) = x", D2 + ' = x'), ("diff(y, x) = x*y", D1 + ' = x*y(x)'), ("Eq(Derivative(y(x), x), y(x))", D1 + ' = y(x)'),
    ("Eq(Derivative(y(x), (x, 2)) + y(x), 0)", D2 + ' + y(x) = 0'), ("y(x).diff(x, 2) + y(x) = 0", D2 + ' + y(x) = 0'), ("Eq(y(x).diff(x), x)", D1 + ' = x'), ("y'[x] == y[x]", D1 + ' = y(x)'), ("y''[x] + y[x] == Sin[x]", D2 + ' + y(x) = sin(x)'), ("D[y[x], {x, 2}] == -y[x]", D2 + ' = -y(x)'),
    ("x<sup>2</sup>y' = 1", 'x^2*' + D1 + ' = 1'), ("y’’ + 3y’ + 2y = 0", D2 + ' + 3*' + D1 + ' + 2*y(x) = 0'), ("y' = 3·x × 2", D1 + ' = 3*x*2'), ("y' = x − 1", D1 + ' = x - 1'),
    # integrals
    ("int x dx", 'I x | x'), ("∫x dx", 'I x | x'), ("int x*exp(x) dx", 'I x*exp(x) | x'), ("∫ x^2 sin x dx", 'I x^2*sin(x) | x'), ("integral of x^2", 'I x^2 | x'), ("integrate x sin(x)", 'I x*sin(x) | x'), ("integrate x^2 dx", 'I x^2 | x'), ("int 1/(1+x^2) dx", 'I 1/(1 + x^2) | x'),
    ("int dx/(x^2-1)", 'I 1/(x^2 - 1) | x'), ("int 1/x dx", 'I 1/x | x'), ("int 2x dx", 'I 2*x | x'), ("int e^x cos x dx", 'I exp(x)*cos(x) | x'), ("int xe^xdx", 'I x*exp(x) | x'), ("int sin^3 x dx", 'I sin(x)^3 | x'), ("int lnx dx", 'I log(x) | x'), ("int sinx/x dx", 'I sin(x)/x | x'),
    ("int (x+1)/(x^2+1) dx", 'I (x + 1)/(x^2 + 1) | x'), ("int x+1 dx", 'I x + 1 | x'), ("int t e^(-t) dt", 'I t*exp(-t) | t'), ("int cos(θ) dθ", 'I cos(theta) | theta'), ("∫√x dx", 'I sqrt(x) | x'), ("int sqrt(1-x^2) dx", 'I sqrt(1 - x^2) | x'), ("int a x^n dx", 'I a*x^n | x'), ("int 1/2x dx", '-'),
    ("int x^2", 'I x^2 | x'), ("int a b", '-'), ("int x y dx dy", '-'), ("int", '-'), ("int dx", 'I 1 | x'), ("int x dx + 3", '-'), ("int x^2 dx = ?", 'I x^2 | x'), ("What is the integral of cos(x)^2 dx?", 'I cos(x)^2 | x'), ("int y' dx", '-'),
    ("int_0^1 x^2 dx", 'I x^2 | x | 0 | 1'), ("∫₀¹ x² dx", 'I x^2 | x | 0 | 1'), ("int_0^pi sin x dx", 'I sin(x) | x | 0 | pi'), ("int_0^oo e^(-x) dx", 'I exp(-x) | x | 0 | oo'), ("int_(-1)^1 x^4 dx", 'I x^4 | x | -1 | 1'), ("int_-1^1 x^4 dx", 'I x^4 | x | -1 | 1'), ("int_0^pi/2 cos x dx", 'I cos(x) | x | 0 | pi/2'),
    (r"\int_{0}^{\pi/2} \cos x \, dx", 'I cos(x) | x | 0 | pi/2'), (r"\int \frac{1}{x \ln x}\,dx", 'I 1/(x*log(x)) | x'), (r"$$\int_0^\infty e^{-x^2} dx$$", 'I exp(-(x^2)) | x | 0 | oo'), ("int from 0 to 1 x^2 dx", 'I x^2 | x | 0 | 1'), ("integral of x^2 from 0 to 2", 'I x^2 | x | 0 | 2'),
    ("integrate(x**2, x)", 'I x^2 | x'), ("integrate(x**2*exp(x), (x, 0, 1))", 'I x^2*exp(x) | x | 0 | 1'), ("int(x^2, x=0..1)", 'I x^2 | x | 0 | 1'), ("Integrate[x^2 Sin[x], x]", 'I x^2*sin(x) | x'), ("Integrate[x^2, {x, 0, 1}]", 'I x^2 | x | 0 | 1'), ("int(x*sin(x), x)", 'I x*sin(x) | x'), ("int(x^2, x, 0, 1)", 'I x^2 | x | 0 | 1'),
    ("int f(x) dx", 'I f(x) | x'), ("int x/(x+1)dx", 'I x/(x + 1) | x'), ("∫ dx / (x² + 4)", 'I 1/(x^2 + 4) | x'), ("int tan x sec^2 x dx", 'I tan(x)*sec(x)^2 | x'), ("int e^2x dx", '-'), ("int x^1/2 dx", '-'), ("int 3 dx", 'I 3 | x'),
    # not a problem of this kind
    ("", '-'), ("hello", '-'), ("x^2 = 4", '-'), ("y = x", '-'), ("2+2", '-'), ("y' = ", '-'), ("y' = (x", '-'), ("y' = x)", '-'), ("y' = x +", '-'), ("y' = 2 3", '-'), ("y' = x = 2", '-'), ("y'", '-'), ("y' = y,, ", D1 + ' = y(x)'), ("y' = x $ 2", '-'), ("y' = 1..2", '-'), ("y' + y", '-'),
]

# written after the reader was finished, to see how it does on new ones; the first result is in notes/build-page.md
LATER = [
    ("y' + 3y = 6", D1 + ' + 3*y(x) = 6'), ("y''-y'-6y=0", D2 + ' - ' + D1 + ' - 6*y(x) = 0'), ("2y'' + 5y' - 3y = 0", '2*' + D2 + ' + 5*' + D1 + ' - 3*y(x) = 0'), ("y'=x^3-2xy", D1 + ' = x^3 - 2*x*y(x)'), ("y' = (3x^2 + 4x + 2)/(2(y - 1))", D1 + ' = (3*x^2 + 4*x + 2)/(2*(y(x) - 1))'),
    ("t y' + 2y = 4t^2, y(1) = 2", 't*diff(y(t),t) + 2*y(t) = 4*t^2 ; y(1) = 2'), ("y'' + 9y = t^2 e^(3t) + 6", 'diff(y(t),t,2) + 9*y(t) = t^2*exp(3*t) + 6'), ("(cos x) y' + (sin x) y = 1", 'cos(x)*' + D1 + ' + sin(x)*y(x) = 1'), ("y'=1+x+y+xy", D1 + ' = 1 + x + y(x) + x*y(x)'),
    ("dy/dx = (1+y^2)/(1+x^2)", D1 + ' = (1 + y(x)^2)/(1 + x^2)'), ("dy/dx = y cos x", D1 + ' = y(x)*cos(x)'), ("dy/dx - y = e^(2x)", D1 + ' - y(x) = exp(2*x)'), ("dy/dx=y/x+y^2/x^2", D1 + ' = y(x)/x + y(x)^2/x^2'), ("3 dy/dx = y", '3*' + D1 + ' = y(x)'), ("x^2 dy/dx = y - xy", 'x^2*' + D1 + ' = y(x) - x*y(x)'),
    ("dy/dt + 2ty = t", 'diff(y(t),t) + 2*t*y(t) = t'), ("dN/dt = kN, N(0)=N_0", 'diff(N(t),t) = k*N(t) ; N(0) = N_0'), ("dQ/dt = 5 - Q/20, Q(0)=0", 'diff(Q(t),t) = 5 - Q(t)/20 ; Q(0) = 0'), ("dv/dt = 9.8 - v/5; v(0)=0", 'diff(v(t),t) = 49/5 - v(t)/5 ; v(0) = 0'), ("m dv/dt = mg - kv", 'm*diff(v(t),t) = m*g - k*v(t)'),
    ("d²x/dt² + 4x = 0, x(0)=1, x'(0)=0", 'diff(x(t),t,2) + 4*x(t) = 0 ; x(0) = 1 ; D(x)(0) = 0'), ("y'' = -4 y ; y(0) = 0 ; y'(0) = 2", D2 + ' = -4*y(x) ; y(0) = 0 ; D(y)(0) = 2'), ("y''+2y'+2y=0,y(π/4)=2,y'(π/4)=-2", D2 + ' + 2*' + D1 + ' + 2*y(x) = 0 ; y(pi/4) = 2 ; D(y)(pi/4) = -2'),
    ("y'=y^2, y(0)=1/3", D1 + ' = y(x)^2 ; y(0) = 1/3'), ("y' = 2 sqrt(y)", D1 + ' = 2*sqrt(y(x))'), ("y'=3y^(2/3)", D1 + ' = 3*y(x)^(2/3)'), ("y' = |y|", D1 + ' = abs(y(x))'), ("x^2 y'' - 3x y' + 4y = 0", 'x^2*' + D2 + ' - 3*x*' + D1 + ' + 4*y(x) = 0'), ("4x²y″ + y = 0", '4*x^2*' + D2 + ' + y(x) = 0'),
    ("x²y″ + xy′ + (x²−ν²)y = 0", 'x^2*' + D2 + ' + x*' + D1 + ' + (x^2 - nu^2)*y(x) = 0'), ("(1−x²)y″ − 2xy′ + n(n+1)y = 0", '(1 - x^2)*' + D2 + ' - 2*x*' + D1 + ' + n*(n + 1)*y(x) = 0'), ("y''-2xy'+2ny=0", D2 + ' - 2*x*' + D1 + ' + 2*n*y(x) = 0'), ("y''-xy=0", D2 + ' - x*y(x) = 0'), ("y'''+y'=sec x", 'diff(y(x),x,3) + ' + D1 + ' = sec(x)'),
    ("y⁗ − y = 0", 'diff(y(x),x,4) - y(x) = 0'), ("y^(6) + y = 0", 'diff(y(x),x,6) + y(x) = 0'), ("y^{(5)} - 32 y = 0", 'diff(y(x),x,5) - 32*y(x) = 0'), ("y^{'''} = 6", 'diff(y(x),x,3) = 6'), ("(y'')^2 = y'", D2 + '^2 = ' + D1), ("y'''y' = 2", 'diff(y(x),x,3)*' + D1 + ' = 2'), ("y = 2xy' - 3(y')^2", 'y(x) = 2*x*' + D1 + ' - 3*' + D1 + '^2'), ("1 + y'^2 = 1/y^2", '1 + ' + D1 + '^2 = 1/y(x)^2'),
    ("(3x²y + 2xy + y³)dx + (x² + y²)dy = 0", '3*x^2*y(x) + 2*x*y(x) + y(x)^3 + (x^2 + y(x)^2)*' + D1 + ' = 0'), ("(e^x sin y - 2y sin x) dx + (e^x cos y + 2cos x) dy = 0", 'exp(x)*sin(y(x)) - 2*y(x)*sin(x) + (exp(x)*cos(y(x)) + 2*cos(x))*' + D1 + ' = 0'), ("2x dx = 3y^2 dy", '2*x = 3*y(x)^2*' + D1), ("ydx+(2x-ye^y)dy=0", 'y(x) + (2*x - y(x)*exp(y(x)))*' + D1 + ' = 0'),
    ("dx/dt = x - 2xy", '-'), ("x' = 3x - 4y; y' = x - y; x(0) = 1; y(0) = 1", 'diff(x(t),t) = 3*x(t) - 4*y(t) ;; diff(y(t),t) = x(t) - y(t) ; x(0) = 1 ; y(0) = 1'), ("dx/dt = y - x, dy/dt = -2y", 'diff(x(t),t) = y(t) - x(t) ;; diff(y(t),t) = -2*y(t)'), ("x' = x + y + z, y' = 2y + z, z' = 3z", 'diff(x(t),t) = x(t) + y(t) + z(t) ;; diff(y(t),t) = 2*y(t) + z(t) ;; diff(z(t),t) = 3*z(t)'),
    ("u' = v, v' = -u", 'diff(u(t),t) = v(t) ;; diff(v(t),t) = -u(t)'), ("x₁' = 2x₁ + x₂, x₂' = x₁ + 2x₂", 'diff(x_1(t),t) = 2*x_1(t) + x_2(t) ;; diff(x_2(t),t) = x_1(t) + 2*x_2(t)'), ("S' = -b S I, I' = b S I - g I", 'diff(S(t),t) = -b*S(t)*I_(t) ;; diff(I_(t),t) = b*S(t)*I_(t) - g*I_(t)'), ("x'' = y, y'' = x", 'diff(x(t),t,2) = y(t) ;; diff(y(t),t,2) = x(t)'),
    ("y' = cos(x+y)", D1 + ' = cos(x + y(x))'), ("y' = tan^2(x+y)", D1 + ' = tan(x + y(x))^2'), ("y' = sin(x - y) + 1", D1 + ' = sin(x - y(x)) + 1'), ("y' = xe^(y-x^2)", D1 + ' = x*exp(y(x) - x^2)'), ("y'=e^{x-y}", D1 + ' = exp(x - y(x))'), ("y' = 2^(x) y", D1 + ' = 2^x*y(x)'), ("y' = x^x", D1 + ' = x^x'), ("y' = log10(x)", D1 + ' = log(x)/log(10)'), ("y' = ln(x)^2", D1 + ' = log(x)^2'),
    ("y' = ln x^2", D1 + ' = log(x^2)'), ("y' = sin x cos 2x", D1 + ' = sin(x)*cos(2*x)'), ("y' = 5 sin(3x) - 2 cos 3x", D1 + ' = 5*sin(3*x) - 2*cos(3*x)'), ("y'' + y = sec^3 x", D2 + ' + y(x) = sec(x)^3'), ("y'' + y = csc x cot x", D2 + ' + y(x) = csc(x)*cot(x)'), ("y' = arcsin x", D1 + ' = asin(x)'), ("y' = sin(2x)/x", D1 + ' = sin(2*x)/x'), ("y' = cos x/x", D1 + ' = cos(x)/x'), ("y' = sin 3x/4", '-'), ("y' = tan x y", '-'),
    ("y' = 3x/y^2", D1 + ' = 3*x/y(x)^2'), ("y' = 1/xy", '-'), ("y' = 1/(xy)", D1 + ' = 1/(x*y(x))'), ("y' = x/3 + y/4", D1 + ' = x/3 + y(x)/4'), ("y' = 3/4 y", D1 + ' = 3/4*y(x)'), ("y' = 1.5x - .5y", D1 + ' = 3*x/2 - y(x)/2'), ("y' = 1,5x", '-'), ("y' = (2x)(3y)", D1 + ' = 6*x*y(x)'), ("y' = 2(x+1)(y-1)", D1 + ' = 2*(x + 1)*(y(x) - 1)'), ("y' = x(y+1)", D1 + ' = x*(y(x) + 1)'), ("y' = [x + (y - 1)]", D1 + ' = x + y(x) - 1'),
    ("Solve: y' + y = 0", D1 + ' + y(x) = 0'), ("Find the general solution of y'' - 4y = 0", D2 + ' - 4*y(x) = 0'), ("find y if y' = 2x and y(0) = 5", '-'), ("y' = 2x where y(0) = 5", D1 + ' = 2*x ; y(0) = 5'), ("y' = 2x subject to y(0) = 5", D1 + ' = 2*x ; y(0) = 5'), ("y'' + y = 0 with initial conditions y(0)=0, y'(0)=1", D2 + ' + y(x) = 0 ; y(0) = 0 ; D(y)(0) = 1'), ("y' = y, y=3 at x=0", D1 + ' = y(x) ; y(0) = 3'), ("dy/dx = x/y, y = 1 when x = 0", D1 + ' = x/y(x) ; y(0) = 1'),
    ("a) y' = x^2", D1 + ' = x^2'), ("3. y'' = 0", D2 + ' = 0'), ("y' = x^2 + c", D1 + ' = x^2 + c'), ("ay'' + by' + cy = 0", 'a*' + D2 + ' + b*' + D1 + ' + c*y(x) = 0'), ("y' + ay = b", D1 + ' + a*y(x) = b'), ("i' + 2i = 0", 'diff(i(t),t) + 2*i(t) = 0'), ("L di/dt + Ri = E_0", 'L*diff(i(t),t) + R*i(t) = E_0'), ("θ'' = -ω² θ", 'diff(theta(t),t,2) = -omega^2*theta(t)'), ("r' = r(1 - r)", 'diff(r(t),t) = r(t)*(1 - r(t))'), ("dr/dθ = r tan θ", 'diff(r(theta),theta) = r(theta)*tan(theta)'),
    (r"y''+4y'+3y=e^{-t}\sin(t)", 'diff(y(t),t,2) + 4*diff(y(t),t) + 3*y(t) = exp(-t)*sin(t)'), (r"\dfrac{dy}{dx}+\dfrac{2}{x}y=x^{2}", D1 + ' + 2/x*y(x) = x^2'), (r"\[ x\frac{dy}{dx} = y + \sqrt{x^2+y^2} \]", 'x*' + D1 + ' = y(x) + sqrt(x^2 + y(x)^2)'), (r"\frac{dP}{dt}=kP\left(1-\frac{P}{M}\right)", 'diff(P(t),t) = k*P(t)*(1 - P(t)/M)'), (r"y' = \frac12 x", D1 + ' = x/2'), (r"\left(\frac{dy}{dx}\right)^2 = x", D1 + '^2 = x'),
    (r"\frac{d}{dx}\left(x^2 \frac{dy}{dx}\right) = 0", 'diff(x^2*' + D1 + ',x) = 0'), (r"y'' + \lambda y = 0", D2 + ' + lam*y(x) = 0'), (r"\begin{aligned} x' &= 2x \\ y' &= x + y \end{aligned}", 'diff(x(t),t) = 2*x(t) ;; diff(y(t),t) = x(t) + y(t)'), ("diff(y(t),t) = -2*y(t)", 'diff(y(t),t) = -2*y(t)'), ("Derivative(y(x), x) + y(x)", '-'), ("Eq(y(x).diff(x, x) + 4*y(x), sin(x))", D2 + ' + 4*y(x) = sin(x)'), ("y''[t] + 2 y'[t] + y[t] == Exp[-t]", 'diff(y(t),t,2) + 2*diff(y(t),t) + y(t) = exp(-t)'),
    ("int x^3 dx", 'I x^3 | x'), ("int (2x+3)^5 dx", 'I (2*x + 3)^5 | x'), ("int x sqrt(x+1) dx", 'I x*sqrt(x + 1) | x'), ("int cos^2(3x) dx", 'I cos(3*x)^2 | x'), ("int e^(3x) sin 2x dx", 'I exp(3*x)*sin(2*x) | x'), ("int ln(x)/x dx", 'I log(x)/x | x'), ("int ln x/x^2 dx", 'I log(x)/x^2 | x'), ("int arctan x dx", 'I atan(x) | x'), ("int x^2 e^-x dx", 'I x^2*exp(-x) | x'), ("int 1/(x(x+1)) dx", 'I 1/(x*(x + 1)) | x'), ("int 1/sqrt(4-x^2) dx", 'I 1/sqrt(4 - x^2) | x'),
    ("int 5/x dx", 'I 5/x | x'), ("int (x^2+1)/x dx", 'I (x^2 + 1)/x | x'), ("int sec x dx", 'I sec(x) | x'), ("int sin(5x)cos(3x)dx", 'I sin(5*x)*cos(3*x) | x'), ("int x/2 dx", 'I x/2 | x'), ("int u^2 du", 'I u^2 | u'), ("∫ e^{2x} dx", 'I exp(2*x) | x'), ("∫(3x²−4x+1)dx", 'I 3*x^2 - 4*x + 1 | x'), ("∫ sin²θ dθ", 'I sin(theta)^2 | theta'), ("∫ 1/x² dx", 'I 1/x^2 | x'), ("∫x·e^x dx", 'I x*exp(x) | x'), ("∫ dt/(1+t²)", 'I 1/(1 + t^2) | t'),
    ("int_1^2 1/x dx", 'I 1/x | x | 1 | 2'), ("int_0^2 (x^2+1) dx", 'I x^2 + 1 | x | 0 | 2'), ("∫₀^∞ e^{-x} dx", 'I exp(-x) | x | 0 | oo'), ("int_-oo^oo e^(-x^2) dx", 'I exp(-(x^2)) | x | -oo | oo'), ("integral from 0 to pi of sin(x) dx", 'I sin(x) | x | 0 | pi'), ("integrate cos x from 0 to pi/2", 'I cos(x) | x | 0 | pi/2'), (r"\int_1^e \ln x\,dx", 'I log(x) | x | 1 | E'), (r"\int x\sqrt{1-x^2}\,dx", 'I x*sqrt(1 - x^2) | x'), (r"\int_{-1}^{1}\sqrt{1-x^2}dx", 'I sqrt(1 - x^2) | x | -1 | 1'),
    ("Integrate[Exp[-x^2], {x, -Infinity, Infinity}]", 'I exp(-(x^2)) | x | -oo | oo'), ("int(sin(x)^2, x = 0 .. Pi)", 'I sin(x)^2 | x | 0 | pi'), ("integrate(exp(-a*x), (x, 0, oo))", 'I exp(-a*x) | x | 0 | oo'), ("antiderivative of 1/(1+x)", 'I 1/(1 + x) | x'), ("evaluate ∫ x cos x dx", 'I x*cos(x) | x'), ("int 1/3x^2 dx", '-'), ("int x sin x/2 dx", '-'), ("int e^x^2 dx", 'I exp(x^2) | x'), ("int x^2x dx", '-'), ("int |x| dx", 'I abs(x) | x'), ("int_a^b x dx", 'I x | x | a | b'),
    ("x'' + ep x^3 = 0", '-'), (r"\mathit{om}^{2} x + \ddot{x} = 0", 'om^2*x(t) + diff(x(t),t,2) = 0'), ("y'' + om^2*y = 0", D2 + ' + om^2*y(x) = 0'), ("y' = me^x", D1 + ' = m*exp(x)'),
    ("y'' + om_0^2 y = 0", '-'), ("m dv/dt = mg - kv^2", 'm*diff(v(t),t) = m*g - k*v(t)^2'), ("LC i'' + RC i' + i = 0", 'L*C*diff(i(t),t,2) + R*C*diff(i(t),t) + i(t) = 0'),
    ("y'' + y³ = 0", D2 + ' + y(x)^3 = 0'), ("y'' + y^(3) = 0", '-'), ("y^(3) + y^(4) = 0", 'diff(y(x),x,3) + diff(y(x),x,4) = 0'), ("y' = x²y³", D1 + ' = x^2*y(x)^3'), ("y' = log2(x)", D1 + ' = log(x)/log(2)'), ("y⁗ + y‴ = 0", 'diff(y(x),x,4) + diff(y(x),x,3) = 0'),   # added with the repairs
    ("y' = y'", '-'), ("y + 1 = 0", '-'), ("dy/dx", '-'), ("solve", '-'), ("int int x dx", '-'), ("y'' = y' = 2", '-'), ("y' = x y z(x)", D1 + ' = x*y(x)*z(x)'), ("y' = f(x) y", D1 + ' = f(x)*y(x)'), ("y'(t) = y(t-1)", '-'), ("u_t = u_xx", '-'), ("y' = ((x+1)", '-'), ("y' = x^^2", '-'), ("y' == 2 x", D1 + ' = 2*x'), ("y' = +x", D1 + ' = x'), ("y' = x % 2", '-'), ("y' = √(x)+√(y)", D1 + ' = sqrt(x) + sqrt(y(x))'), ("y' > 2", '-'),
]


T1, T2, U = 'diff(y(t),t)', 'diff(y(t),t,2)', lambda a: '(1 + sign(t - %s))/2' % a
STEPS = [                                                      # switched right sides
    ("y' + y = heaviside(t-2), y(0) = 0", T1 + ' + y(t) = ' + U(2) + ' ; y(0) = 0'), ("y' + y = Heaviside(t - 2)", T1 + ' + y(t) = ' + U(2)), ("y'' + y = u(t-2)", T2 + ' + y(t) = ' + U(2)), ("y'' + y = H(t-2)", T2 + ' + y(t) = ' + U(2)),
    ("y'' + y = UnitStep[t-2]", T2 + ' + y(t) = ' + U(2)), ("y'' + y = step(t-2)", T2 + ' + y(t) = ' + U(2)), ("y'' + y = u_2(t)", T2 + ' + y(t) = ' + U(2)), (r"y'' + y = u_{\pi}(t)", T2 + ' + y(t) = ' + U('pi')), (r"y'' + y = u_{2}(t)", T2 + ' + y(t) = ' + U(2)),
    ("y'' + 4y = u(t) - u(t-3)", T2 + ' + 4*y(t) = ' + U(0) + ' - ' + U(3)), ("y'' + y = 3 u(t-1)", T2 + ' + y(t) = 3*' + U(1)), ("y'' + y = e^(-(t-1)) u(t-1)", T2 + ' + y(t) = exp(-(t-1))*' + U(1)), ("y'' + y = H(t-pi) sin(t)", T2 + ' + y(t) = sin(t)*' + U('pi')),
    ("y' = u(t)", T1 + ' = u(t)'), ("y' + y = u*(t-2)", T1 + ' + y(t) = u*(t-2)'), ("y' + y = u (t-2)", '-'), ("u' = -u + H(t-1)", 'diff(u(t),t) = -u(t) + ' + U(1)), ("u' = u(t-1)", '-'),
    ("y' + y = delta(t-2)", '-'), ("y'' + y = δ(t - π)", '-'), ("y'' = delta*(t-2)", T2 + ' = delta*(t-2)'), ("y' + y = dirac(t-1)", '-'),
    ("y' + y = f(t), f(t) = 0 for t < 2, 3 for t >= 2", T1 + ' + y(t) = 3*' + U(2)), ("y' + y = f(t), f(t) = 0 for t < 2, 3 for t >= 2, y(0) = 1", T1 + ' + y(t) = 3*' + U(2) + ' ; y(0) = 1'), ("y' + y = f(t), y(0) = 1, f(t) = {0, t < 2; 3, t >= 2}", T1 + ' + y(t) = 3*' + U(2) + ' ; y(0) = 1'),
    ("y' + y = f(t), f(t) = 0 if t < 2, f(t) = 3 if t >= 2", T1 + ' + y(t) = 3*' + U(2)), ("y' + y = f(t), f(t) = 5 for 1 <= t < 2, 0 otherwise", T1 + ' + y(t) = 5*' + U(1) + ' - 5*' + U(2)), ("y' + y = 5 for 1 < t < 2, otherwise 0", T1 + ' + y(t) = 5*' + U(1) + ' - 5*' + U(2)),
    ("y' + y = 0 for t<1, 2 for 1<t<2, 3 for t>4", '-'), ("y' + y = f(t), f(t) = 3 for t > 2", '-'), ("y' + y = 0 for t < 1 and 2 for t > 1", T1 + ' + y(t) = 2*' + U(1)), ("y' + y = f(t)\nf(t) = t for t < 1, 1 for t > 1\ny(0) = 0", T1 + ' + y(t) = t + (1 - t)*' + U(1) + ' ; y(0) = 0'),
    ("y'' + y = piecewise(0, t<2, 3)", T2 + ' + y(t) = 3*' + U(2)), ("y'' + y = piecewise(t<2, 0, 3)", T2 + ' + y(t) = 3*' + U(2)), ("y'' + y = Piecewise((0, t<2), (3, True))", T2 + ' + y(t) = 3*' + U(2)), ("y'' + y = Piecewise[{{0, t<2}, {3, t>=2}}]", T2 + ' + y(t) = 3*' + U(2)),
    ("y' = piecewise(t, t<1, 1, 1<=t and t<3, 0) - y", T1 + ' = t + (1 - t)*' + U(1) + ' - ' + U(3) + ' - y(t)'), ("y'' + y = piecewise(0, t<2)", '-'), ("y'' + y = piecewise(1, 2)", '-'),
    (r"y'' + y = \begin{cases} 0 & t<2 \\ 3 & t \ge 2 \end{cases}", T2 + ' + y(t) = 3*' + U(2)), (r"y' + y = \begin{cases} t, & \text{if } 0 \le t<2 \\ 0, & \text{otherwise} \end{cases}, y(0)=1", T1 + ' + y(t) = t*' + U(0) + ' - t*' + U(2) + ' ; y(0) = 1'),
    (r"\begin{cases} x' = y \\ y' = -x \end{cases}", 'diff(x(t),t) = y(t) ;; diff(y(t),t) = -x(t)'), ("y'' + y = t for t < a, 0 for t > a", T2 + ' + y(t) = t - t*' + U('a')), ("y' = k y, k > 0, y(0) = 1", D1 + ' = k*y(x) ; y(0) = 1'), ("y' + k y = 1, k = 2, y(0) = 0", D1 + ' + 2*y(x) = 1 ; y(0) = 0'),
    ("y' = k*y + m, k > 0, m > 0", D1 + ' = k*y(x) + m'), ("y' = y + f(x), f(x) = x^2", D1 + ' = y(x) + x^2'), ("y' = f(x-1), f(x) = x^2", '-'), ("int_0^3 heaviside(x-1) dx", 'I (1 + sign(x - 1))/2 | x | 0 | 3'), ("y' = min(t, 2) + y", T1 + ' = min(t, 2) + y(t)'), ("y' + y = max(0, 1 - t)", T1 + ' + y(t) = max(0, 1 - t)'), ("y' = min(t)", '-'),
    ("y' = y for x > 0", D1 + ' = y(x)'), ("y' + y = u(t-2) u(5-t)", T1 + ' + y(t) = ' + U(2) + '*(1 + sign(5 - t))/2'),
]


# ---- switches in every spelling : a letter before a bracket is a step, a product or a question, never a silent guess
INNER = [('t-2', 't-2'), ('t-pi', 't-pi'), ('t-2pi', 't-2*pi'), ('t-2*pi', 't-2*pi'), ('t-pi/2', 't-pi/2'), ('t-3pi/2', 't-3*pi/2'), ('t-3*pi/2', 't-3*pi/2'), ('t-(pi/2)', 't-pi/2'), (r't-\frac{\pi}{2}', 't-pi/2'), (r't-\frac{3\pi}{2}', 't-3*pi/2'),
         (r't-\pi/4', 't-pi/4'), ('t-π/3', 't-pi/3'), ('t - 1.5', 't-3/2'), ('t-.5', 't-1/2'), ('t-0.25', 't-1/4'), ('t-1/2', 't-1/2'), ('t-5/3', 't-5/3'), ('t-sqrt(2)', 't-sqrt(2)'), (r't-\sqrt{3}', 't-sqrt(3)'), ('t-√2', 't-sqrt(2)'), ('t-√(5)', 't-sqrt(5)'),
         ('t-e', 't-E'), ('t-e/2', 't-E/2'), ('t-a', 't-a'), ('t-2a', 't-2*a'), ('t-a/2', 't-a/2'), ('t-(a+b)', 't-a-b'), ('t-a-b', 't-a-b'), ('t-t_0', 't-t_0'), ('t-t0', 't-t0'), ('t-T', 't-T'), ('t-T/2', 't-T/2'), (r't-\tau', 't-tau'), ('t+1', 't+1'),
         ('t+pi/2', 't+pi/2'), ('t+a', 't+a'), ('2t-3', '2*t-3'), ('2*t-pi', '2*t-pi'), ('3t-2π', '3*t-2*pi'), ('t/2-1', 't/2-1'), ('2-t', '2-t'), ('pi/2-t', 'pi/2-t'), (r'\frac{t}{2}-1', 't/2-1'), (r't-2\pi', 't-2*pi'), (r't-\tfrac12', 't-1/2'), ('t-ln(2)', 't-log(2)'), ('t-10', 't-10'),
         (r't-\dfrac{5\pi}{6}', 't-5*pi/6'), ('t−π', 't-pi'), ('t – 3', 't-3'), ('t-½', 't-1/2')]
NAME = ['u', 'H', 'U', 'heaviside', r'\theta', 'θ', 'Heaviside', 'step', r'\mathcal{U}', r'\operatorname{u}', r'\Theta', r'\mathcal{H}', '1', r'\mathbf{1}', 'UnitStep', r'\mathrm{u}', '𝒰', 'Θ', r'\operatorname{H}', r'\mathbb{1}']
ROUND = [("y'' + y = %s", T2 + ' + y(t) = %s'), ("y' + 2y = 3%s", T1 + ' + 2*y(t) = 3*%s'), ("y''+4y=sin(t)*%s", T2 + ' + 4*y(t) = sin(t)*%s'), ("y' + y = e^(-t) %s, y(0) = 0", T1 + ' + y(t) = exp(-t)*%s ; y(0) = 0'), ("y' = 5 - 2*%s", T1 + ' = 5 - 2*%s'), (r"\frac{dy}{dt} + y = %s", T1 + ' + y(t) = %s'),
         ("y'' + 3y' + 2y = 1 - %s", T2 + ' + 3*' + T1 + ' + 2*y(t) = 1 - %s')]


def spellings():
    """every inner text with several names, brackets and equations, 200 and more; then hand-made ones"""
    o = []
    for i, (a, b) in enumerate(INNER):
        for j in range(4):
            n = NAME[(i * 3 + j * 7) % len(NAME)]
            if n in ('1', r'\mathbf{1}', r'\mathbb{1}') and not b.startswith('t'):
                n = 'u'
            n = 'u' if n in ('1', r'\mathbf{1}', r'\mathbb{1}') and '/2-1' in b else n
            r, w = ROUND[(i + 2 * j) % len(ROUND)]
            if n == '1' and '3%s' in r:
                r, w = ROUND[0]
            z = [('(', ')'), (r'\left(', r'\right)'), ('(', ')'), ('[', ']')][(i + j) % 4]
            o.append((r % (n + z[0] + a + z[1]), w % ('((1 + sign(%s))/2)' % b)))
    return o


S_ = lambda a: '((1 + sign(%s))/2)' % a
NEAR = [
    # two in one text
    ("y'' + y = u(t-pi/2) - u(t-pi)", T2 + ' + y(t) = ' + S_('t-pi/2') + ' - ' + S_('t-pi')), ("y'' + y = u(t-pi) - u(t-2pi)", T2 + ' + y(t) = ' + S_('t-pi') + ' - ' + S_('t-2*pi')), ("y'' + y = u(t) - u(t-pi/2)", T2 + ' + y(t) = ' + S_('t') + ' - ' + S_('t-pi/2')),
    (r"y'' + y = \theta(t) - \theta(t-\frac{\pi}{2})", T2 + ' + y(t) = ' + S_('t') + ' - ' + S_('t-pi/2')), ("y' = H(t)", T1 + ' = ' + S_('t')), ("y'' + y = t u(t-1) - (t-2)u(t-2)", T2 + ' + y(t) = t*' + S_('t-1') + ' - (t-2)*' + S_('t-2')), ("y'+y = tu(t-pi/2)", T1 + ' + y(t) = t*' + S_('t-pi/2')),
    ("y' + y = u(t-1)u(3-t)", T1 + ' + y(t) = ' + S_('t-1') + '*' + S_('3-t')), ("y' + y = sin(t-pi/2)u(t-pi/2)", T1 + ' + y(t) = sin(t-pi/2)*' + S_('t-pi/2')), ("y' + u(t-pi/2) y = 0", T1 + ' + ' + S_('t-pi/2') + '*y(t) = 0'),
    # the place as an index
    (r"y'' + y = u_{2\pi}(t)", T2 + ' + y(t) = ' + S_('t-2*pi')), (r"y'' + y = u_{\pi/2}(t)", T2 + ' + y(t) = ' + S_('t-pi/2')), (r"y'' + y = u_{\frac{\pi}{2}}(t) - u_{\pi}(t)", T2 + ' + y(t) = ' + S_('t-pi/2') + ' - ' + S_('t-pi')), ("y'' + y = u_2pi(t)", T2 + ' + y(t) = ' + S_('t-2*pi')), ("y'' + y = u_1.5(t)", T2 + ' + y(t) = ' + S_('t-3/2')),
    ("y'' + y = u_π(t)", T2 + ' + y(t) = ' + S_('t-pi')), ("y'' + y = u_a(t)", T2 + ' + y(t) = ' + S_('t-a')), ("y'' + y = u_1(t) + u_2(t) - 2u_3(t)", T2 + ' + y(t) = ' + S_('t-1') + ' + ' + S_('t-2') + ' - 2*' + S_('t-3')), ("y'' + y = u_{1}(t) - u_{3\\pi}(t)", T2 + ' + y(t) = ' + S_('t-1') + ' - ' + S_('t-3*pi')),
    ("y' + y = u_c(t), c = 3", T1 + ' + y(t) = ' + S_('t-3')), (r"y'' + y = u\!\left(t - \pi / 2 \right)", T2 + ' + y(t) = ' + S_('t-pi/2')), ("y'' + y = u(t-π/2)·sin(t-π/2)", T2 + ' + y(t) = sin(t-pi/2)*' + S_('t-pi/2')), ("y' = u(t-1)^2", T1 + ' = ' + S_('t-1') + '^2'), (r"y'' + y = \Theta\!\left(t-\frac{\pi}{2}\right)", T2 + ' + y(t) = ' + S_('t-pi/2')),
    # products
    ("y' = u*(t-pi/2)", T1 + ' = u*(t-pi/2)'), (r"y' = u\cdot(t-\pi)", T1 + ' = u*(t-pi)'), ("y' = theta*(t-2pi)", T1 + ' = theta*(t-2*pi)'), ("y' = 3(t-pi/2)", T1 + ' = 3*(t-pi/2)'), ("y' = k(t-pi/2)", T1 + ' = k*(t-pi/2)'), ("y' = a(t-1)", T1 + ' = a*(t-1)'), ("y' = v(t-1)", T1 + ' = v*(t-1)'), ("y' = t(t-pi/2)", T1 + ' = t*(t-pi/2)'),
    ("y' = v(t - 1), v = 3", T1 + ' = 3*(t-1)'), ("y' = u(t - 1), u = 3", T1 + ' = 3*(t-1)'), ("y' = m(t+pi/2) y", T1 + ' = m*(t+pi/2)*y(t)'), ("y' = 1*(t-2)", T1 + ' = t-2'), ("y' = (1)(t-2)", T1 + ' = t-2'), ("y' = r(1-y)", '-'), ("y' = u(1-y)", '-'), ("dy/dx = r(1-y)", D1 + ' = r*(1-y(x))'), ("y' = 11(t-2)", T1 + ' = 11*(t-2)'), ("y' = 2.1(t-2)", T1 + ' = (21/10)*(t-2)'),
    ("y' = pi(t-1/2)", T1 + ' = pi*(t-1/2)'), ("y' = c(t-sqrt(2))", T1 + ' = c*(t-sqrt(2))'), ("y' = omega(t-1)", T1 + ' = omega*(t-1)'), (r"y' = \alpha(t-\pi/2)", T1 + ' = alpha*(t-pi/2)'), (r"y' = \lambda\left(t-\frac{1}{2}\right)", T1 + ' = lam*(t-1/2)'),
    # asked back or refused
    ("y' = u (t-pi/2)", '-'), ("y' = theta (t - 1)", '-'), ("y' = h(t-pi/2)", '-'), ("y' = sigma(t-1)", '-'), (r"y' = \eta(t-1)", '-'), (r"y' = \mu(t-\pi)", '-'), ("y' = u(t^2-1)", '-'), ("y' = u(sin(t))", '-'), ("y' = u + u(t-1)", '-'), ("y' = u*(t-1) + u(t-1)", '-'), ("y' + H y = H(t-pi/2)", '-'), ("y' = theta t + theta(t-1)", '-'),
    ("y' = H(y-1) + t", '-'), ("y' = delta(t-pi/2)", '-'), (r"y' = \delta(t-\frac{\pi}{2})", '-'), ("y' = δ(t-2pi)", '-'), ("y' = delta(t)", '-'), ("y' = 1(2t-1)", '-'), ("y' = 5 1(t-2)", T1 + ' = 5*' + S_('t-2')), ("y' = 5 2(t-2)", '-'), ("y' = u_1(t-2)", '-'), ("y' = f(t-pi/2), f(t) = t^2", '-'), ("y' = 1(y-2) + t", '-'),
    # with x: a step, but said as a doubt (tested below)
    ("y' = u(x-pi/2)", D1 + ' = (1 + sign(x-pi/2))/2'), ("y'''' = 1 - U(x-1/2)", 'diff(y(x),x,4) = 1 - (1 + sign(x-1/2))/2'), ("y' = H(x-pi/2)", D1 + ' = (1 + sign(x-pi/2))/2'), ("y' = 1(x-2)", '-'), ("y' = u(x+1)", D1 + ' = (1 + sign(x+1))/2'), ("int_0^3 u(x-pi/2) dx", 'I (1 + sign(x-pi/2))/2 | x | 0 | 3'),
    # names with 0, exponents, conditions behind an integral
    ("T' = -k(T - 20), T(0) = T0", 'diff(T(t),t) = -k*(T(t) - 20) ; T(0) = T0'), ("T' = -k(T - T0)", 'diff(T(t),t) = -k*(T(t) - T0)'), ("v' = g - k v, v(0) = v0", 'diff(v(t),t) = g - k*v(t) ; v(0) = v0'), ("y'' + y = 0, y(0) = y0, y'(0) = y1", D2 + ' + y(x) = 0 ; y(0) = y0 ; D(y)(0) = y1'), ("y' = y2", '-'), ("y' = x2", '-'),
    ("P' = r P (1 - P/K), P(0) = P0", 'diff(P(t),t) = r*P(t)*(1 - P(t)/K) ; P(0) = P0'), ("N' = rN(1-N/K)", 'diff(N(t),t) = r*N(t)*(1 - N(t)/K)'), ("T' = -k(T - Ta), T(0) = T0", 'diff(T(t),t) = -k*(T(t) - T_a) ; T(0) = T0'), ("T' = k(Ts - T)", 'diff(T(t),t) = k*(T_s - T(t))'),
    ("dT/dt = -k(T - Tenv)", 'diff(T(t),t) = -k*(T(t) - T_env)'), ("T' = -k(T - Tm), Tm = 20", 'diff(T(t),t) = -k*(T(t) - 20)'), ("P' = P(a - bP)", 'diff(P(t),t) = P(t)*(a - b*P(t))'), ("T' = T*a", 'diff(T(t),t) = T(t)*a'), ("T' = Tt", 'diff(T(t),t) = T(t)*t'), ("y' = r y (1 - y/K)", '-'), ("y' = yx", D1 + ' = y(x)*x'),
    ("y' + y = piecewise(0, t<a, 1, t<b, 0)", T1 + ' + y(t) = ' + S_('t-a') + ' - ' + S_('t-b')), ("P' = P ln(K/P)", 'diff(P(t),t) = P(t)*log(K/P(t))'),
    ("y' = e^x/2", D1 + ' = exp(x)/2'), ("y' = e^x/y", D1 + ' = exp(x)/y(x)'), ("y' = e^-x/3", D1 + ' = exp(-x)/3'), ("y' = e^1/2", '-'), ("y' = e^2x", '-'), ("y' = x^1/2", '-'), ("y' = ln x/y", '-'), ("y' = log x/2", '-'), ("int e^x/2 dx", 'I exp(x)/2 | x'),
    ("int_0^oo e^(-a x) dx, a > 0", 'I exp(-a*x) | x | 0 | oo'), ("int_0^oo e^(-a x) cos(b x) dx with a, b > 0", 'I exp(-a*x)*cos(b*x) | x | 0 | oo'), ("int 1/(x^2+a^2) dx, a>0", 'I 1/(x^2+a^2) | x'), (r"\int_0^\infty e^{-ax}\,dx,\quad a>0", 'I exp(-a*x) | x | 0 | oo'), ("int x^n dx, n < y^2", '-'), ("int_0^1 x^n dx where n > 0", 'I x^n | x | 0 | 1'),
]


def twice():
    """texts whose reading is a likely one: they must say so; the question must offer both spellings, readable, one step and one product"""
    bad = 0
    for t in ("y' = u(x-pi/2)", "y' = U(x-1/2)", "int_0^3 u(x-1) dx", "y' = u(x+1)", "T' = -k(T - Ta)"):
        r = R.read(t)
        ok = bool(r.doubt) and len(r.choices) == 1 and 'sign' not in str(R.read(r.choices[0][1]).problem)
        bad += not ok
        print('' if ok else 'BAD no doubt said: %s\n' % t, end='')
    for t in ("y' = u(t-pi/2)", "y' = H(x-1)", "y' = k(x+1)", "y' + y = heaviside(x-1)", "T' = -k(T - Tenv)", "P' = r P (1 - P/K)"):
        bad += bool(R.read(t).doubt)
    for t in ("y' = u (t-pi/2)", r"y' = \eta(t-1)", "y' = h(t-1)", "y' = u(t^2-1)", r"y' = \mathcal{U} (t^2-1)", "y' = r y (1 - y/K)", "y' = σ(t-1)", "y' = u_1(t-2)", "y' = log x/2"):
        try:
            R.read(t)
            ok = False
        except R.Refused as e:
            p = [R.read(c[1]).problem['equation'] for c in e.choices]
            ok = len(p) == 2 and p[0] != p[1] and ('sign' in p[0] and 'sign' not in p[1] or 'log' in p[0] or ',r)' in p[0])
        bad += not ok
        print('' if ok else 'BAD question: %s\n' % t, end='')
    print('20 texts with a doubt or a question: %d wrong' % bad)
    return bad


def same(a, b, names, funcs):
    P = lambda s: lang.parse(s, names, funcs, heads='sympy')
    if P(a) == P(b):
        return True
    d = P(a) - P(b)
    return d == 0 or sp.expand(d) == 0 or sp.simplify(d) == 0


def verdict(typed, want):
    try:
        r = R.read(typed)
    except R.Refused as e:
        return ('refused as it should be' if want == '-' else 'refused though clear'), str(e)
    except Exception as e:
        return 'crash', '%s %s' % (type(e).__name__, e)
    p = r.problem
    got = str({k: v for k, v in p.items()})
    if want == '-':
        return 'read though doubtful', got
    if want.startswith('I '):
        w = [q.strip() for q in want[2:].split('|')]
        if 'integrand' not in p:
            return 'wrong', got
        g = [p['integrand'], p['variable']] + ([p['lower'], p['upper']] if p['type'] == 'definite' else [])
        ok = len(g) == len(w) and g[1] == w[1] and all(same(a, b, (), ('f',)) for a, b in zip(g, w))
        return ('right' if ok else 'wrong'), got
    eqs = p.get('equations') or [p.get('equation', '0')]
    parts = want.split(' ;; ')
    conds = [q.strip() for q in parts[-1].split(' ; ')[1:]]
    parts[-1] = parts[-1].split(' ; ')[0]
    U = p.get('functions_wanted') or [p.get('function')]
    F = p.get('functions') or []
    have = p.get('conditions') or []
    ok = len(eqs) == len(parts) and all(same(a, b, U, F) for a, b in zip(eqs, parts)) and len(conds) == len(have)
    for a, b in zip(have, conds):
        (h1, v1), (h2, v2) = a.split(' = '), b.split(' = ')
        ok = ok and h1.split('(')[0:2] == h2.split('(')[0:2] and same(h1[h1.rindex('('):], h2[h2.rindex('('):], (), ()) and same(v1, v2, (), ())
    return ('right' if ok else 'wrong'), got


def main(show=True, cases=None):
    n = {}
    cases = CASES if cases is None else cases
    for typed, want in cases:
        v, why = verdict(typed, want)
        n[v] = n.get(v, 0) + 1
        if show and v not in ('right', 'refused as it should be'):
            print('%-22s %r\n      %s' % (v, typed, why))
    print(len(cases), 'ways of typing:', n)
    return n


if __name__ == '__main__':
    n, all_ = len(spellings()), [main(), main(cases=LATER), main(cases=STEPS), main(cases=spellings()), main(cases=NEAR)]
    bad = twice()
    sys.exit(bool(bad + sum(q.get(k, 0) for q in all_ for k in ('wrong', 'crash', 'read though doubtful'))))
