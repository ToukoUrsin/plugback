"""Linear systems with constant coefficients, two or three functions: eigenvalues and eigenvectors, variation of constants.
Source: Boyce and DiPrima, chapter 7."""
import sympy as sp
from sympy import S

from .. import lang
from .base import NoSteps, Work, antiderivative, real
from .first import nice
from .linear import real_factors, roots_of


class SysWork(Work):
    def __init__(self, problem, clock=None):
        self.p, self.clock = problem, clock
        self.names, self.x = problem['functions_wanted'], sp.Symbol(problem['variable'], real=True)
        self.fs = [sp.Function(n, real=True)(self.x) for n in self.names]
        self.name, self.y, self.n = self.names[0], self.fs[0], 1
        self.eqs = [self.tree(lang.parse(e, tuple(self.names), tuple(problem.get('functions') or ()), heads='sympy')) for e in problem['equations']]
        self.defs, self.steps, self.pts = [], [], []
        self.Y = [sp.Symbol('_y%d' % i, real=True) for i in range(3)]
        self.hidden = {n: self.x.name for n in self.names}
        self.assume = problem.get('assume') or {}
        self.used = set(self.names) | {s.name for e in self.eqs for s in e.free_symbols}
        self.eq = self.eqs[0]

    def tree(self, e):
        x0 = sp.Symbol(self.x.name)
        for n, f in zip(self.names, self.fs):
            g = sp.Function(n)
            e = e.replace(lambda t, g=g: t.func == g and t.args[0] in (x0, self.x), lambda t, f=f: f)
        return real(e.xreplace({x0: self.x}))

    def solves(self, X, f=None):
        """X' = A X + f, line by line"""
        sub = list(zip(self.fs, X))
        out = []
        for i in range(len(self.fs)):
            e = sp.Derivative(self.fs[i], self.x) - sum(self.A[i, j] * self.fs[j] for j in range(len(self.fs))) - (f[i] if f is not None else 0)
            out.append(('solves', e, sub))
        return out


def column(w, v):
    return r'\begin{pmatrix} %s \end{pmatrix}' % r' \\ '.join(w.T(t) for t in v)


def matrix(w, M):
    return r'\begin{pmatrix} %s \end{pmatrix}' % r' \\ '.join(' & '.join(w.T(M[i, j]) for j in range(M.cols)) for i in range(M.rows))


def whole(v):
    """an eigenvector without fractions"""
    v = [sp.simplify(sp.radsimp(t)) for t in v]
    d = [sp.denom(sp.together(t)) for t in v]
    m = S.One
    for t in d:
        m = sp.lcm(m, t)
    v = [sp.simplify(sp.expand(t * m)) for t in v]
    n = [t for t in v if t != 0]
    if n and all(t.is_Integer for t in n):
        g = sp.igcd(0, *n)
        v = [t / g for t in v]
    if n and all(t.could_extract_minus_sign() for t in n):
        v = [-t for t in v]
    return sp.Matrix(v)


def explain(w):
    x, n = w.x, len(w.fs)
    if n > 3:
        raise NoSteps('size')
    D = [sp.Symbol('_d%d' % i, real=True) for i in range(n)]
    U = [sp.Symbol('_u%d' % i, real=True) for i in range(n)]
    E = [sp.expand(e.xreplace({sp.Derivative(f, x): d for f, d in zip(w.fs, D)}).xreplace(dict(zip(w.fs, U)))) for e in w.eqs]
    if any(e.has(sp.Derivative) for e in E):
        raise NoSteps('higher derivatives')
    sol = sp.solve(E, D, dict=True)
    if len(sol) != 1 or len(sol[0]) != n:
        raise NoSteps('not solved for the derivatives')
    R = [sp.expand(sol[0][d]) for d in D]
    if any(not r.is_polynomial(*U) or sp.Poly(r, *U).total_degree() > 1 for r in R):
        raise NoSteps('not linear')
    A = sp.Matrix(n, n, lambda i, j: sp.Poly(R[i], *U).coeff_monomial(U[j]))
    f = sp.Matrix([nice(sp.Poly(r, *U).coeff_monomial(1)) for r in R])
    if A.has(x):
        raise NoSteps('coefficients not constant')
    w.A = A
    hom = all(t == 0 for t in f)
    X = 'X'
    col = r'\begin{pmatrix} %s \end{pmatrix}' % r' \\ '.join(w.T(q) for q in w.fs)
    chk = [('ident', R[i], sum(A[i, j] * U[j] for j in range(n)) + f[i]) for i in range(n)]
    w.step('Write the system with a matrix.', (r"%s' = A\,%s%s,\quad %s = %s,\quad A = %s%s" % (X, X, '' if hom else ' + f(%s)' % x.name, X, col, matrix(w, A), '' if hom else r',\quad f = %s' % column(w, f)), *chk))
    l = sp.Symbol(w.fresh('lambda', 'mu', 'r'), real=True)
    P = sp.expand((-1) ** n * (A - l * sp.eye(n)).det())
    w.step('%sTry $%s = e^{%s %s} v$ with a fixed vector $v$. Then $%s$ must be an eigenvalue of $A$ and $v$ an eigenvector.' % ('' if hom else 'First the homogeneous system. ', X, w.T(l), x.name, w.T(l)),
           (r'\det(%s I - A) = %s = 0' % (w.T(l), w.T(P)), ('ident', P, sp.expand((l * sp.eye(n) - A).det()))))
    fac, lead, shown = real_factors(P, l, roots_of(P, l))
    lines = []
    basis = []
    for a, b, m in fac:
        if b == 0:
            M = A - a * sp.eye(n)
            N = [whole(v) for v in M.applyfunc(sp.simplify).nullspace(simplify=True)]
            if not N:
                raise NoSteps('eigenvector')
            for v in N:
                lines.append((r'%s = %s:\quad v = %s' % (w.T(l), w.T(a), column(w, v)), *[('ident', t, S.Zero) for t in M * v]))
                basis.append(sp.exp(a * x) * v)
            if len(N) < m:
                if len(N) != 1 or m > 3:
                    raise NoSteps('chains')
                chain = [N[0]]
                for k in range(m - 1):
                    syms = sp.symbols('_w0:%d' % n, real=True)
                    s = sp.linsolve((M, chain[-1]), *syms)
                    if not s:
                        raise NoSteps('chain')
                    u = sp.Matrix([sp.simplify(t.subs({q: 0 for q in syms})) for t in list(s)[0]])
                    lines.append((r'(A - %s I)\,w%s = %s:\quad w%s = %s' % (w.T(a) if not a.is_Add and not a.could_extract_minus_sign() else r'\left(%s\right)' % w.T(a), '' if m == 2 else '_%d' % (k + 1), 'v' if k == 0 else 'w_%d' % k, '' if m == 2 else '_%d' % (k + 1), column(w, u)),
                                  *[('ident', t, c) for t, c in zip(M * u, chain[-1])]))
                    chain.append(u)
                    basis.append(sp.exp(a * x) * sum((chain[k + 1 - j] * x ** j / sp.factorial(j) for j in range(k + 2)), sp.zeros(n, 1)))
        else:
            if m > 1:
                raise NoSteps('double complex eigenvalues')
            z = a + sp.I * b
            N = (A - z * sp.eye(n)).applyfunc(sp.expand).nullspace(simplify=True)
            if len(N) != 1:
                raise NoSteps('eigenvector')
            v = N[0]
            den = sp.simplify(sp.lcm([sp.denom(sp.together(t)) for t in v]))
            v = (v * den).applyfunc(lambda t: sp.expand(sp.simplify(t), complex=True))
            p, q = v.applyfunc(lambda t: sp.simplify(sp.re(t))), v.applyfunc(lambda t: sp.simplify(sp.im(t)))
            rp, rq = A * p - a * p + b * q, A * q - a * q - b * p
            lines.append((r'%s = %s%s i:\quad v = %s + i\,%s' % (w.T(l), w.T(a) + ' + ' if a != 0 else '', '' if b == 1 else w.T(b) + r'\,', column(w, p), column(w, q)), *[('ident', t, S.Zero) for t in list(rp) + list(rq)]))
            basis += [sp.exp(a * x) * (p * sp.cos(b * x) - q * sp.sin(b * x)), sp.exp(a * x) * (p * sp.sin(b * x) + q * sp.cos(b * x))]
    rts = []
    for a, b, m in fac:
        rts.append((w.T(a) if b == 0 else (w.T(a) + ' ' if a != 0 else '') + r'\pm ' + ('' if b == 1 else w.T(b) + r'\,') + 'i') + (r'\ (\text{%d times})' % m if m > 1 else ''))
    w.step('The eigenvalues:', (r'%s = %s' % (w.T(l), r',\quad '.join(rts)), ('ident', P, lead * sp.Mul(*shown))))
    say = 'An eigenvector for each of them, from $(A - %s I)\\,v = 0$.' % w.T(l)
    if any(b != 0 for a, b, m in fac):
        say += ' For a complex pair one of the two is enough; real and imaginary part of $e^{%s %s} v$ give two real solutions.' % (w.T(l), x.name)
    if len([1 for t in lines if 'w' in t[0].split(':')[0]]):
        say += ' There are fewer eigenvectors than the multiplicity, so a second vector $w$ is needed; it gives the solution $e^{%s %s}(%s v + w)$.' % (w.T(l), x.name, x.name)
    w.step(say, *lines)
    if len(basis) != n:
        raise NoSteps('basis')
    C = [sp.Symbol('C%d' % (i + 1), real=True) for i in range(n)]
    H = sum((c * b for c, b in zip(C, basis)), sp.zeros(n, 1))
    w.step('The general solution%s:' % ('' if hom else ' of the homogeneous system'),
           (r'%s = %s' % (X if hom else X + '_h', ' + '.join(w.T(c) + r'\,' + column(w, b) for c, b in zip(C, basis))), *w.solves(list(H))))
    if hom:
        return 'eigenvalues and eigenvectors', [sp.expand(t) for t in H]
    Phi = sp.Matrix.hstack(*basis)
    det = nice(sp.simplify(Phi.det()))
    du = (Phi.adjugate() * f).applyfunc(lambda t: nice(sp.simplify(t / det)))
    u = [antiderivative(t, x, w.clock, w.assume) if t != 0 else S.Zero for t in du]
    back = Phi * du
    w.step(r"One solution of the full system by variation of constants: $%s_p = \Phi\,u$, where the columns of $\Phi$ are the solutions just found and $\Phi\,u' = f$." % X,
           (r"u' = \Phi^{-1} f = %s" % column(w, du), *[('ident', a, b) for a, b in zip(back, f)]),
           (r'u = %s' % column(w, u), *[('anti', a, b, x) for a, b in zip(du, u)]))
    Xp = (Phi * sp.Matrix(u)).applyfunc(lambda t: nice(sp.simplify(sp.expand(t))))
    w.step('Multiply out.', (r'%s_p = \Phi\,u = %s' % (X, column(w, Xp)), *w.solves(list(Xp), f)))
    G = [sp.expand(a) + b for a, b in zip(H, Xp)]
    w.f = f
    w.step('The general solution is the sum of both parts.', *[('%s = %s' % (w.T(a), w.T(b)), *(w.solves(G, f) if i == 0 else [])) for i, (a, b) in enumerate(zip(w.fs, G))])
    return 'eigenvalues and eigenvectors, variation of constants', G
