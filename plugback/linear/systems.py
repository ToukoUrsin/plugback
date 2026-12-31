"""Linear systems with variable coefficients.
Sources: splitting along the dependency graph; constant left eigenvectors of A(t) = sum f_i(t) M_i (Kamke I, 8.3);
constant and diagonal changes of basis; elimination with a cyclic vector to one equation of order n (Cope 1936, Barkatou 1993), solved by linear.py."""
import itertools
import sympy as sp
from sympy import S
from ..check import joins, linear_system as linear_system_ok
from ..field import Builder, El, NoField, common
from ..lang import parse, rootof, show
from ..linalg import express_first, nullspace
from . import tower as TW
from . import linear as LN
from .rcase import Ctx


def read(p):
    """first-order form z' = A z + b: returns names, A, b, x, how the wanted functions sit in z"""
    fs, xn = p['functions_wanted'], p['variable']
    x = sp.Symbol(xn)
    eqs = [parse(e, fs, p.get('functions') or []) for e in p['equations']]
    Y = [sp.Function(f) for f in fs]
    order = {}
    for f in Y:
        k = 0
        for e in eqs:
            for d in e.atoms(sp.Derivative):
                if d.expr == f(x):
                    k = max(k, int(d.variable_count[0][1]))
        order[f] = k
    sym = {}
    rep = {}
    for f in Y:
        for k in range(order[f], -1, -1):
            s = sp.Symbol('%s_%d_' % (f.__name__, k))
            sym[(f, k)] = s
            rep[sp.Derivative(f(x), (x, k)) if k else f(x)] = s
    E = []
    for e in eqs:
        for d in sorted(rep, key=lambda t: -t.variable_count[0][1] if isinstance(t, sp.Derivative) else 0):
            e = e.subs(d, rep[d])
        E.append(e)
    top = [sym[(f, order[f])] for f in Y if order[f]]
    if len(top) != len(Y) or len(E) != len(Y):
        return None
    allv = list(sym.values())
    J = sp.Matrix([[sp.diff(e, t) for t in top] for e in E])
    if any(j.has(*allv) for j in J):
        return None
    r = sp.Matrix([-e.subs({t: 0 for t in top}) for e in E])
    d = sp.simplify(J.det())
    if d == 0:
        return None
    sol = J.LUsolve(r)
    st = [(f, k) for f in Y for k in range(order[f])]
    vs = [sym[s] for s in st]
    n = len(st)
    A = sp.zeros(n, n)
    b = sp.zeros(n, 1)
    for i, (f, k) in enumerate(st):
        if k + 1 < order[f]:
            A[i, st.index((f, k + 1))] = 1
            continue
        e = sol[top.index(sym[(f, order[f])])]
        for j, v in enumerate(vs):
            c = sp.diff(e, v)
            c = sp.simplify(c) if c.has(*vs) else c
            if c.has(*vs):
                return None
            A[i, j] = c
        b[i] = e.subs({v: 0 for v in vs})
    return st, A, b, x, fs


def solve_system(p, clock):
    try:
        r = read(p)
    except NoField:
        return None
    if r is None:
        return None
    st, A, b, x, fs = r
    n = len(st)
    if n > 6:
        return None
    X = None
    try:
        X = decoupled(st, A, b, x, p.get('functions') or [], clock)
        if X is not None and not linear_system_ok(A, b, X[0], X[1], x, clock):
            X = None
    except (NoField, ZeroDivisionError, ValueError, NotImplementedError):
        if LN.DEBUG:
            import traceback
            traceback.print_exc()
    if X is None:
        X = linear_system(A, b, x, p.get('functions') or [], clock)
        if X is None:
            return None
        if not linear_system_ok(A, b, X[0], X[1], x, clock):
            return None
    M, part = X
    Cs = [sp.Symbol('C%d' % (i + 1)) for i in range(n)]
    if any(c in (A.free_symbols | b.free_symbols) for c in Cs):
        return None
    if p.get('conditions'):
        return with_conditions(p, st, M, part, x, clock)
    vals = {}
    for i, (f, k) in enumerate(st):
        if k == 0:
            t = ' + '.join('C%d*(%s)' % (j + 1, show(M[i, j])) for j in range(n) if M[i, j] != 0)
            if part[i] != 0:
                t = (t + ' + ' if t else '') + '(' + show(part[i]) + ')'
            vals[f.__name__] = t or '0'
    return {'solutions': [{'kind': 'explicit', 'values': vals}]}


def decoupled(st, A, b, x, funcs, clock):
    """Y^(m) = sum_k A_k(t) Y^(k) + b with all A_k diagonal in one constant basis: scalar equations of order m"""
    fs = []
    for f, k in st:
        if f not in fs:
            fs.append(f)
    N = len(fs)
    if N < 2 or len(st) % N:
        return None
    m = len(st) // N
    if any((f, m - 1) not in st for f in fs):
        return None
    ix = lambda f, k: st.index((f, k))
    ent = [A[ix(f, m - 1), ix(g, k)] for k in range(m) for f in fs for g in fs]
    B = Builder(x, ent, funcs)
    F = B.F
    fl, Ms = [], []
    for q, a in enumerate(B.out):
        if not a:
            continue
        k, i, j = q // (N * N), q // N % N, q % N
        v = None
        if fl:
            for w in nullspace(F, fl + [a], 1):
                if w[-1]:
                    v = [-c / w[-1] for c in w[:-1]]
        if v is None:
            fl.append(a)
            Ms.append({(k, i, j): F.one})
        else:
            for l, c in enumerate(v):
                if c:
                    Ms[l][(k, i, j)] = c
    mats = []
    for M in Ms:
        for k in range(m):
            X = sp.Matrix(N, N, lambda i, j: M[(k, i, j)].expr(False) if (k, i, j) in M else S.Zero)
            if any(X):
                mats.append(X)
    P = None
    comb = sum((sp.Integer(3 * i * i + 2 * i + 1) * M for i, M in enumerate(mats)), sp.zeros(N, N))
    for C in ([comb] + mats)[:4]:
        if not simple_roots(C):
            continue
        ev = C.eigenvects()
        if sum(len(v[2]) for v in ev) != N:
            continue
        Q = sp.Matrix.hstack(*[v.applyfunc(sp.radsimp) for e in ev for v in e[2]])
        Qi = Q.inv().applyfunc(sp.simplify)
        ok = True
        for M in mats:
            D = (Qi * M * Q).applyfunc(sp.simplify)
            if not D.is_diagonal():
                ok = False
                break
        if ok:
            P = Q
            break
    if P is None:
        return None
    top = sp.Matrix([b[ix(f, m - 1)] for f in fs])
    rb = (Qi * top).applyfunc(lambda t: sp.expand(t))
    H = sp.zeros(len(st), len(st))
    part = sp.zeros(len(st), 1)
    for i in range(N):
        cs = []
        for k in range(m):
            Ak = sp.Matrix(N, N, lambda a, c: A[ix(fs[a], m - 1), ix(fs[c], k)])
            cs.append(-sp.simplify((Qi * Ak * P)[i, i]))
        r = LN.solve_linear(cs + [S.One], rb[i], x, funcs, clock)
        if r is None:
            return None
        for j, u in enumerate(list(r[0]) + [r[1]]):
            for k in range(m):
                for a, f in enumerate(fs):
                    if j < m:
                        H[ix(f, k), i * m + j] = P[a, i] * u
                    else:
                        part[ix(f, k)] += P[a, i] * u
                u = LN.derivative(u, x) if u != 0 else u
    return H, part


def with_conditions(p, st, M, part, x, clock):
    import re
    n = len(st)
    A = sp.zeros(n, n)
    b = sp.zeros(n, 1)
    if len(p['conditions']) != n:
        return None
    cd = []
    for i, c in enumerate(p['conditions']):
        l, r = c.split('=', 1)
        m = re.match(r'^(?:D(\d*)\((\w+)\)|(\w+))\((.*)\)$', l.strip())
        if not m:
            return None
        nm = m.group(2) or m.group(3)
        k = int(m.group(1) or 1) if m.group(2) else 0
        row = [j for j, (f, kk) in enumerate(st) if f.__name__ == nm and kk == k]
        if not row:
            return None
        pt = parse(m.group(4))
        for j in range(n):
            A[i, j] = sp.simplify(M[row[0], j].subs(x, pt))
        b[i] = sp.simplify(parse(r) - part[row[0]].subs(x, pt))
        cd.append((nm, k, pt, parse(r)))
    if sp.simplify(A.det()) == 0:
        return None
    c = A.LUsolve(b)
    v = {f.__name__: sum((sp.radsimp(sp.simplify(c[j])) * M[i, j] for j in range(n)), part[i]) for i, (f, k) in enumerate(st) if k == 0}
    if not joins([(v[nm], k, pt, val) for nm, k, pt, val in cd], x):
        return None
    return {'solutions': [{'kind': 'explicit', 'values': {nm: show(e) for nm, e in v.items()}}]}


def linear_system(A, b, x, funcs, clock, depth=0):
    """(fundamental matrix, particular vector) in SymPy form or None"""
    n = A.shape[0]
    # strongly connected parts, solved from the free ones on
    G = {i: [j for j in range(n) if A[i, j] != 0 and j != i] for i in range(n)}
    comps = scc(G, n)
    done = {}
    M = sp.zeros(n, n)
    part = sp.zeros(n, 1)
    col = 0
    for c in comps:
        if clock():
            return None
        k = len(c)
        sub = A.extract(c, c)
        # right-hand side: known functions with their constants, solved by superposition
        rhs = [b.extract(c, [0])]
        for j in range(col):
            v = sp.zeros(k, 1)
            for i, r in enumerate(c):
                v[i] = sum((A[r, s] * M[s, j] for s in done), S.Zero)
            rhs.append(v)
        v = sp.zeros(k, 1)
        for i, r in enumerate(c):
            v[i] = sum((A[r, s] * part[s] for s in done), S.Zero)
        rhs[0] = rhs[0] + v
        H = homogeneous(sub, x, funcs, clock, depth)
        if H is None:
            return None
        ps = []
        for v in rhs:
            v = v.applyfunc(lambda t: sp.powsimp(sp.expand(t)) if t != 0 else t)
            if all(t == 0 for t in v):
                ps.append(sp.zeros(k, 1))
                continue
            q = particular(sub, v, H, x, funcs, clock)
            if q is None:
                return None
            ps.append(q)
        for i, r in enumerate(c):
            part[r] = ps[0][i]
            for j in range(col):
                M[r, j] = ps[j + 1][i]
            for j in range(k):
                M[r, col + j] = H[i, j]
            done[r] = 1
        col += k
    return M, part


def scc(G, n):
    reach = {i: {i} for i in range(n)}
    ch = True
    while ch:
        ch = False
        for i in range(n):
            for j in list(reach[i]):
                for k in G[j]:
                    if k not in reach[i]:
                        reach[i].add(k)
                        ch = True
    comps = []
    seen = set()
    for i in range(n):
        if i not in seen:
            c = [j for j in range(n) if j in reach[i] and i in reach[j]]
            seen |= set(c)
            comps.append(c)
    comps.sort(key=lambda c: len(reach[c[0]]))
    out = []
    left = comps
    have = set()
    while left:
        for c in left:
            if all(set(reach[i]) - set(c) <= have for i in c):
                out.append(c)
                have |= set(c)
                left = [d for d in left if d is not c]
                break
    return out


def homogeneous(A, x, funcs, clock, depth=0):
    n = A.shape[0]
    ctx = Ctx(clock)
    if n == 1:
        r = LN.solve_linear([-A[0, 0], S.One], S.Zero, x, funcs, clock)
        return sp.Matrix([[r[0][0]]]) if r else None
    B = Builder(x, [a for a in A], funcs)
    F = B.F
    AF = [[B.out[i * n + j] for j in range(n)] for i in range(n)]
    zero = sp.zeros(n, 1)
    for f in (lambda: eigen(F, AF, ctx, x), lambda: triangular(F, AF, A, x, funcs, clock), lambda: balanced(F, AF, A, x, funcs, clock, depth),
              lambda: cyclic(F, AF, ctx, x, funcs, clock)):
        try:
            for H in f():
                if H is not None and linear_system_ok(A, zero, H, zero, x, clock):
                    return H
        except (NoField, ZeroDivisionError):
            if LN.DEBUG:
                import traceback
                traceback.print_exc()
        if clock():
            return None
    return None


def decompose(F, AF):
    """A = sum f_i M_i, f_i linearly independent over the constants"""
    n = len(AF)
    fs, Ms = [], []
    for i in range(n):
        for j in range(n):
            a = AF[i][j]
            if not a:
                continue
            v = None
            if fs:
                for w in nullspace(F, fs + [a], 1):
                    if w[-1]:
                        v = [-c / w[-1] for c in w[:-1]]
            if v is None:
                fs.append(a)
                Ms.append([[F.zero] * n for _ in range(n)])
                Ms[-1][i][j] = F.one
            else:
                for k, c in enumerate(v):
                    Ms[k][i][j] = c
    return fs, Ms


def eigen(F, AF, ctx, x):
    """constant change of basis that makes all M_i triangular (common eigenvectors, one after the other)"""
    n = len(AF)
    fs, Ms = decompose(F, AF)
    if len(fs) > 4:
        return
    Mx = [sp.Matrix(n, n, lambda i, j: M[i][j].expr(False)) for M in Ms]
    # diagonal case: all commute and one combination has simple eigenvalues
    # exp(sum M_i int f_i) for commuting matrices
    if all(sp.simplify(a * b - b * a) == sp.zeros(n, n) for a, b in itertools.combinations(Mx, 2)):
        ints = []
        for f in fs:
            g = TW.integral(F, f, ctx)
            if not g:
                return
            ints.append(g[0])
        comb = sum((sp.Integer(k * k + 1) * m for k, m in enumerate(Mx)), sp.zeros(n, n))
        H = by_characteristic(comb, Mx, ints)
        if H is not None:
            yield H
            return
        for cand in Mx + [comb]:
            try:
                ev = cand.eigenvects()
            except Exception:
                continue
            if sum(len(v[2]) for v in ev) == n and (len(ev) == n or len(Mx) == 1):
                cols = []
                for lam, m, vs in ev:
                    for v in vs:
                        ex = S.Zero
                        for mm, g in zip(Mx, ints):
                            w = mm * v
                            i = next(i for i in range(n) if v[i] != 0)
                            ex += sp.radsimp(sp.simplify(w[i] / v[i])) * g
                        e = LN.RC.expform(S.One, sp.expand_mul(ex))
                        cols.append([sp.simplify(t) * e for t in v])
                yield sp.Matrix(n, n, lambda i, j: cols[j][i])
        # multiples of the unit matrix only give a scalar factor
        fac = S.Zero
        keep = []
        for m, g in zip(Mx, ints):
            if m == m[0, 0] * sp.eye(n):
                fac += m[0, 0] * g
            else:
                keep.append((m, g))
        if len(keep) == 1:
            Mx, ints = [keep[0][0]], [keep[0][1]]
            J = sp.Matrix(Mx[0])
            try:
                P, D = J.jordan_form()
            except Exception:
                return
            g = ints[0]
            E = sp.zeros(n, n)
            i = 0
            while i < n:
                k = 1
                while i + k < n and D[i + k - 1, i + k] == 1:
                    k += 1
                for a in range(k):
                    for c in range(a, k):
                        E[i + a, i + c] = g ** (c - a) / sp.factorial(c - a) * LN.RC.expform(S.One, sp.expand_mul(D[i, i] * g))
                i += k
            yield P * E * LN.RC.expform(S.One, sp.expand_mul(fac))


def simple_roots(M):
    """no irreducible factor of degree 3 or more in the characteristic polynomial"""
    r = sp.Dummy('r')
    return all(f.degree() < 3 for f, _ in sp.Poly((M - r * sp.eye(M.shape[0])).det(method='berkowitz'), r).factor_list()[1])


def by_characteristic(M, Mx, ints):
    """columns v(r) exp(sum mu_i(r) g_i) for the roots r of the characteristic polynomial of M when a factor of degree 3 or more has no simple
    roots: v(r) is a column of the adjugate of M - r, mu_i the eigenvalue of M_i that belongs to it"""
    n, r = M.shape[0], sp.Dummy('r')
    P = sp.Poly((M - r * sp.eye(n)).det(method='berkowitz'), r)
    fs = P.factor_list()[1]
    if any(m > 1 for _, m in fs) or max(f.degree() for f, _ in fs) < 3:
        return None
    adj, cols = (M - r * sp.eye(n)).adjugate(), []
    for f, _ in fs:
        red = lambda e: sp.Poly(sp.expand(e), r, domain=f.domain).rem(f)
        v = next(([red(adj[i, j]) for i in range(n)] for j in range(n) if any(not red(adj[i, j]).is_zero for i in range(n))), None)
        if v is None:
            return None
        k = next(i for i in range(n) if not v[i].is_zero)
        w = sp.invert(v[k], f)                                  # v_k = 1
        v = [(q * w).rem(f).as_expr() for q in v]
        mu = [red((m * sp.Matrix(v))[k]).as_expr() for m in Mx]
        ex = sum((m * g for m, g in zip(mu, ints)), S.Zero)
        rs = sp.roots(f)
        rs = list(rs) if f.degree() < 3 or all(q.is_rational for q in rs) and len(rs) == f.degree() else [rootof(f.as_expr(), r, sp.Integer(i)) for i in range(f.degree())]
        for q in rs:
            cols.append([(c * sp.exp(ex)).subs(r, q) for c in v])
    return sp.Matrix(n, n, lambda i, j: cols[j][i])


def invariant(Ms, n):
    """a common left eigenvector of constant matrices, or None"""
    k = sp.Symbol('k_')

    def go(B, rest):
        """B: rows that span the space still allowed"""
        if not rest:
            return B[0, :]
        m, BM = B.shape[0], B * rest[0]
        piv = B.rref()[1]
        Q = B.extract(list(range(m)), list(piv))
        M0 = BM.extract(list(range(m)), list(piv)) * Q.inv()         # on that space, where it is mapped into itself
        try:
            ev = sp.roots(sp.Poly(sp.factor((M0 - k * sp.eye(m)).det(method='berkowitz')), k))
        except (sp.PolynomialError, NotImplementedError):
            return None
        for r in sorted(ev, key=lambda t: (sp.count_ops(t), str(t))):
            N = (BM - r * B).applyfunc(sp.simplify).T.nullspace(simplify=True)
            if N:
                v = go(sp.Matrix.hstack(*N).T * B, rest[1:])
                if v is not None:
                    return v
        return None
    return go(sp.eye(n), sorted(Ms, key=lambda M: -sum(1 for e in M if e != 0)))


def triangular(F, AF, A, x, funcs, clock):
    """a constant change of basis makes the system block triangular: a left or right eigenvector common to all M_i of A = sum f_i M_i
    (Kamke, Differentialgleichungen I, 8.3)"""
    n = A.shape[0]
    Ms = [sp.Matrix(n, n, lambda i, j: M[i][j].expr(False)) for M in decompose(F, AF)[1]]
    if not Ms or len(Ms) > 5 or n > 4:
        return
    for left in (True, False):
        v = invariant([M if left else M.T for M in Ms], n)
        if v is None or clock():
            continue
        k = next(i for i in range(n) if v[i] != 0)
        P = sp.Matrix.vstack(v / v[k], *[sp.eye(n)[i, :] for i in range(n) if i != k])
        P = P if left else P.T.inv()                    # u = P z
        A2 = (P * A * P.inv()).applyfunc(lambda e: sp.simplify(sp.expand(e)))
        if len(scc({i: [j for j in range(n) if A2[i, j] != 0 and j != i] for i in range(n)}, n)) < 2:
            continue
        r = linear_system(A2, sp.zeros(n, 1), x, funcs, clock, 1)
        if r is not None:
            yield (P.inv() * r[0]).applyfunc(lambda e: tidy(e, x))


def balanced(F, AF, A, x, funcs, clock, depth):
    """z_i = g_i u_i so that all entries off the diagonal become constants times one function f: A_ij g_j / g_i = c_ij f, f^2 ~ A_ij A_ji"""
    n = len(AF)
    if depth or n > 4:
        return
    pair = next(((i, j) for i in range(n) for j in range(i) if AF[i][j] and AF[j][i]), None)
    f = TW.root_mod_const(F, AF[pair[0]][pair[1]] * AF[pair[1]][pair[0]]) if pair else None
    if f is None:
        return
    g, todo = {0: F.one}, [0]
    while todo:
        j = todo.pop()
        for i in range(n):
            if i not in g and (AF[i][j] or AF[j][i]):
                g[i] = AF[i][j] * g[j] / f if AF[i][j] else f * g[j] / AF[j][i]
                todo.append(i)
    if len(g) < n or all(v.is_const() for v in g.values()):
        return
    B = [[AF[i][j] * g[j] / g[i] - (F.D(g[i]) / g[i] if i == j else F.zero) for j in range(n)] for i in range(n)]
    if len(decompose(F, B)[0]) > 2:
        return
    H = homogeneous(sp.Matrix(n, n, lambda i, j: B[i][j].expr()), x, funcs, clock, 1)
    if H is not None:
        yield sp.Matrix(n, n, lambda i, j: tidy(g[i].expr() * H[i, j], x))


def derive(F, AF, w):
    """row vector w: (w z)' = (w' + w A) z"""
    n = len(AF)
    return [F.D(w[j]) + sum((w[i] * AF[i][j] for i in range(n) if w[i] and AF[i][j]), F.zero) for j in range(n)]


def solve_rows(F, rows, target):
    """c with sum c_i rows_i = target over F"""
    n = len(rows)
    M = [[rows[i][j] for i in range(n)] + [target[j]] for j in range(n)]
    for c in range(n):
        pv = next((r for r in range(c, n) if M[r][c]), None)
        if pv is None:
            return None
        M[c], M[pv] = M[pv], M[c]
        iv = M[c][c].inv()
        M[c] = [v * iv for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def cyclic(F, AF, ctx, x, funcs, clock):
    n = len(AF)
    vecs = []
    for i in range(n):
        v = [F.zero] * n
        v[i] = F.one
        vecs.append(v)
    for i in range(n):
        for j in range(n):
            if i != j:
                for s in (1, -1):
                    v = [F.zero] * n
                    v[i], v[j] = F.one, F.el(s)
                    if s == 1 or i < j:
                        vecs.append(v)
    X = F.gen(0)
    for i in range(n - 1):
        v = [F.zero] * n
        v[i], v[i + 1] = F.one, X
        vecs.append(v)
    cand = []
    for w in vecs[:10]:
        rows = [w]
        for _ in range(n):
            rows.append(derive(F, AF, rows[-1]))
        c = solve_rows(F, rows[:n], rows[n])
        if c is None:
            continue
        cand.append((sum(len(str(t)) for t in c), w, rows, c))
    cand.sort(key=lambda t: t[0])
    for _, w, rows, c in cand[:3]:
        if clock():
            return
        cs = [(-t).expr() for t in c] + [S.One]
        r = LN.solve_linear(cs, S.Zero, x, funcs, clock)
        if r is None:
            continue
        us = r[0]
        inv = [solve_rows(F, [list(q) for q in rows[:n]], [F.one if k == i else F.zero for k in range(n)]) for i in range(n)]
        # z_i = sum_k inv[i][k] u^(k)
        H = sp.zeros(n, n)
        for j, u in enumerate(us):
            d = [u]
            for _ in range(n - 1):
                d.append(LN.derivative(d[-1], x))
            for i in range(n):
                H[i, j] = tidy(sum((inv[i][k].expr() * d[k] for k in range(n)), S.Zero), x)
        yield H


def tidy(e, x):
    if any(f.func.__name__.startswith('sf_') for f in e.atoms(sp.Function)):
        return e
    try:
        s = sp.powsimp(sp.simplify(e))
        return s if sp.count_ops(s) < sp.count_ops(e) else e
    except Exception:
        return e


def particular(A, b, H, x, funcs, clock):
    """linear ansatz over the field, then variation of constants"""
    n = A.shape[0]
    ctx = Ctx(clock)
    if n == 1:
        r = LN.solve_linear([-A[0, 0], S.One], b[0], x, funcs, clock)
        return sp.Matrix([r[1]]) if r else None
    try:
        v = ansatz(A, b, x, funcs, ctx)
        if v is not None and linear_system_ok(A, b, None, v, x, clock):
            return v
    except (NoField, ZeroDivisionError):
        pass
    if clock():
        return None
    try:
        W = H.LUsolve(b)
    except Exception:
        return None
    c = []
    for t in W:
        t = sp.powsimp(sp.expand(sp.simplify(t)))
        g = ctx.integrate(t, x, 12) or by_terms(sp.expand(t), x, ctx)
        if not g and t.has(sp.sin, sp.cos):
            g = by_terms(sp.expand(sp.powsimp(sp.expand(t.rewrite(sp.exp)))), x, ctx)
        if not g:
            return None
        c.append(g[0])
    v = H * sp.Matrix(c)
    v = v.applyfunc(lambda t: tidy(t, x))
    return v if linear_system_ok(A, b, None, v, x, clock) else None


def by_terms(t, x, ctx):
    parts = []
    for u in sp.Add.make_args(t):
        h = ctx.integrate(u, x, 6)
        if not h:
            return []
        parts.append(h[0])
    return [sp.Add(*parts)]


def ansatz(A, b, x, funcs, ctx):
    n = A.shape[0]
    B = Builder(x, list(A) + list(b), funcs)
    F = B.F
    AF = [[B.out[i * n + j] for j in range(n)] for i in range(n)]
    bF = B.out[n * n:]
    den = F.one_p
    for t in bF:
        den = common(den, t.d)
    for dd in ([F.one_p] if den.is_one() else [F.one_p, den]):
        iden = El(F, dd).inv()
        ms = set()
        for t in bF:
            if t:
                num = t * El(F, den)
                for m in TW.monomials_like(F, num.n, 2, 60):
                    ms.add(m)
        z = [0] * F.nv
        for k in range(4):
            z[0] = k
            ms.add(tuple(z))
        ms = sorted(ms, key=lambda m: (sum(m), m))[:60]
        good = [TW.mono(F, m) * iden for m in ms]
        # unknown vector: one column per (component, monomial); equations stacked with a marker variable
        mk = [F.gen(i) for i in F.zidx]
        mark = lambda i: mk[0] ** i
        cols = [sum((mark(i) * bF[i] for i in range(n)), F.zero)]
        for i in range(n):
            for g in good:
                t = -F.D(g) * mark(i)
                for r in range(n):
                    if AF[r][i]:
                        t = t + AF[r][i] * g * mark(r)
                cols.append(t)
        v = express_first(F, cols)
        if v is not None:
            if v[0]:
                k = 1
                out = []
                for i in range(n):
                    y = F.zero
                    for g in good:
                        if v[k]:
                            y = y + v[k] / v[0] * g
                        k += 1
                    out.append(y.expr())
                return sp.Matrix(out)
    return None
