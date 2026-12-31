# The text format

This is the form in which the solver takes problems and gives answers inside. You do not need it for the command, the page or `plugback.ask`: they read
ordinary notation. In the comments of the source, SPEC means this file.

## 1. Expressions

Plain ASCII. Integers and exact fractions as 3/4, no decimals (0.5 becomes 1/2). `+ - * / ^`, unary minus, parentheses; `^` is right-associative and binds
tighter than unary minus (-x^2 = -(x^2)). Multiplication is always written. Constants `pi`, `E`, `I`, `EulerGamma`, `Catalan`; `oo` only as a bound.
Names: letters, digits, underscore. Any other name is a free parameter; a name in the list `functions` of a problem, followed by (...), is an arbitrary function.
Derivatives: `diff(y(x),x)`, `diff(y(x),x,2)`. Equations: `lhs = rhs`.

Powers and logarithms are principal: a^b = exp(b*log(a)), the imaginary part of log lies in (-pi, pi]. sqrt(z) = z^(1/2).

Functions, all with the principal branches of the Digital Library of Mathematical Functions (DLMF, https://dlmf.nist.gov):

- exp log sqrt sin cos tan cot sec csc sinh cosh tanh coth sech csch and the inverses asin acos atan acot asec acsc asinh acosh atanh acoth asech acsch;
  acot(z) = atan(1/z), acoth(z) = atanh(1/z), asec(z) = acos(1/z), acsc(z) = asin(1/z), asech(z) = acosh(1/z), acsch(z) = asinh(1/z); atan2(y,x)
- abs sign floor ceiling re im conj; piecewise(value1,cond1,value2,cond2,...,else) with conditions a<b a<=b a>b a>=b a=b a!=b, joined by "and", "or", "not"
- gamma loggamma digamma polygamma(n,z) uppergamma(a,z) lowergamma(a,z) beta(a,b) zeta(s) zeta(s,a) (Hurwitz) polylog(s,z) lerchphi(z,s,a)
- erf erfc erfi, fresnels fresnelc (integrand sin or cos of pi t^2/2), Ei expint(n,z) li Si Ci Shi Chi, lambertw(z) lambertw(k,z)
- besselj(n,z) bessely besseli besselk hankel1 hankel2 airyai airybi airyaiprime airybiprime struveh(n,z) struvel(n,z)
- legendrep(n,z) legendreq(n,z) assoclegendrep(n,m,z) assoclegendreq(n,m,z) (Ferrers functions on -1<z<1, DLMF 14.3(i); outside, 14.3(ii)),
  hermite(n,z) laguerre(n,a,z) chebyshevt(n,z) chebyshevu(n,z) gegenbauer(n,a,z) jacobip(n,a,b,z)
- hyp1f1(a,b,z) hyperu(a,b,z) whittakerm(k,m,z) whittakerw(k,m,z) hyp2f1(a,b,c,z) hyp0f1(b,z) hyper([a1,...],[b1,...],z) pcfd(n,z)
  meijerg([a..],[a..],[b..],[b..],z) appellf1(a,b1,b2,c,x,y)
- elliptic, always with the PARAMETER m = k^2: ellipk(m) ellipe(m) ellippi(n,m) ellipf(phi,m) ellipeinc(phi,m) ellippiinc(n,phi,m) jacobisn(u,m)
  jacobicn(u,m) jacobidn(u,m) weierstrassp(z,g2,g3) weierstrasspprime weierstrasszeta weierstrasssigma
- mathieuc(a,q,z) mathieus(a,q,z) (even and odd solution of w'' + (a - 2q cos 2z) w = 0 with w(0) = 1, w'(0) = 0 and w(0) = 0, w'(0) = 1);
  heung(a,q,al,be,ga,de,z) heunc(q,al,ga,de,ep,z) (analytic at 0 with value 1, DLMF 31.3 and 31.12.1)
- rootof(poly_in_t,t,k): the k-th root (from 0), real roots first in ascending order, then complex ones by real part, then by imaginary part.
  rootsum(poly_in_t,t,expr_in_t): the sum over all roots, a multiple root counted as often as it occurs
- Integral(f,x) and Integral(f,(t,a,b)): an integral that was not done

## 2. Problems

A JSON object (a dict in Python) with "type":

- **ode**, **ivp**: "equation": "... = ...", "function": "y", "variable": "x", "order": n; ivp also "conditions": ["y(0) = 1", "D(y)(0) = 0"], where D(y)(0)
  is y'(0), D2(y)(0) is y''(0) and so on
- **system**: "equations": [...], "functions_wanted": ["x", "y"], "variable": "t"; "conditions" are possible too
- **integral**: "integrand", "variable"; **definite**: also "lower", "upper"
- optional: "functions": ["f", "g"] for arbitrary functions; "assume": {"a": "positive"}

`plugback.solve` takes equations and systems, `plugback.integ.solve` integrals, `plugback.ask` takes any of them and adds the check and the steps:

    plugback.solve({"type": "ode", "equation": "diff(y(x),x) = 2*x*y(x)", "function": "y", "variable": "x", "order": 1})

## 3. Answers

- equations: {"solutions": [S, ...]}, each S one of {"kind": "explicit", "y": "expr"}, {"kind": "implicit", "relation": "expr in x and y(x)"} (it means = 0),
  {"kind": "parametric", "x": "expr in _p", "y": "expr in _p"}; free constants C1, C2, ...; optional "valid_when": "condition"
- systems: {"kind": "explicit", "values": {"x": "...", "y": "..."}} or {"kind": "implicit", "relations": ["...", "..."]}
- integrals: {"F": "expr"}; with limits: {"value": "expr"}, optional "valid_when"

## 4. When an answer counts as right

These are the rules that the solver tests its own answers by. All tests are numbers at points, not proofs.

- **Real x.** x is real. If an integrand is real on some interval, only such x count; if it is real nowhere, all real x where it is finite count.
- **On a branch cut** one side is enough: both sides of a comparison are taken from the same side of the cut.
- **An antiderivative may jump** between intervals. The solution of a start-value problem may not jump where the equation is regular.
- **A general solution** must fit random starting values, not only satisfy the equation.
- **An integral that is left** makes an answer unfinished, unless it holds an arbitrary function of the problem.
- **valid_when** says where an answer holds. Conditions that fail only at single values (a != 0) need not be written.
