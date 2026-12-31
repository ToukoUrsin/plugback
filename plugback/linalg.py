"""Linear algebra over the constants: relations between elements of a field, and between rows modulo a prime.

    nullspace(F, cols, limit)        all relations sum c_i cols[i] = 0 with constant c_i, as lists of El
    express_first(F, cols)           one relation that uses cols[0]
    const_nullspace(F, rows, n)      the same for a matrix of constants (rows: {column: polynomial})
    rref(rows)                       reduced echelon form of a matrix of SymPy expressions, rational in symbols: (rows, pivot columns)
    modular(rows, n), leftmost(rows, n)   null vectors of rows of residues modulo P; rational(a): back from a residue
Method: the support of a relation is found modulo a prime, the coefficients are solved exactly on it, and every row is tested. So a bad prime can
only lose a relation. Rational numbers from residues: Wang 1981."""
import sympy as sp
from flint import fmpq, fmpq_mat, nmod_mat

from .field import El, Field, common, mul, quo
from .zero import P


def express_first(F, cols):
    """one relation with coefficient 1 at cols[0], or None"""
    if not cols[0]:
        return [F.one] + [F.zero] * (len(cols) - 1)
    r = nullspace(F, cols[1:] + cols[:1], -1)
    return [r[0][-1]] + r[0][:-1] if r else None


def nullspace(F, cols, limit=6):
    """cols: list of El (elements of the big field). All K-linear relations sum c_i cols[i] = 0, as lists of El
    (support found modulo a prime, then solved exactly)."""
    n = len(cols)
    if n == 0:
        return []
    # common denominator
    den = F.one_p
    for c in cols:
        den = common(den, c.d)
    rows = {}
    non_const = [i for i in range(F.nv) if i not in set(F.cidx)]
    for j, c in enumerate(cols):
        num = F.red(mul(c.n, quo(den, c.d)))
        for m, k in num.to_dict().items():
            key = tuple(m[i] for i in non_const)
            rows.setdefault(key, {}).setdefault(j, {})[m] = k
    # split each row entry in a constant polynomial
    mat = []
    for key, r in rows.items():
        rr = {}
        for j, dd in r.items():
            d2 = {}
            for m, k in dd.items():
                mm = list(m)
                for i in non_const:
                    mm[i] = 0
                d2[tuple(mm)] = k
            rr[j] = F.ctx.from_dict(d2)
        mat.append(rr)
    return const_nullspace(F, mat, n, limit)


def const_nullspace(F, mat, n, limit=6):
    p, vals = F.modmap(7)
    if not mat:
        out = []
        for j in (range(min(n, limit)) if limit > 0 else [n - 1]):
            v = [F.zero] * n
            v[j] = F.one
            out.append(v)
        return out
    M = nmod_mat(len(mat), n, p)
    for i, r in enumerate(mat):
        for j, q in r.items():
            M[i, j] = F.evalp(q, vals, p)
    R, rank = M.rref()
    if rank == n:
        return []
    piv = []
    i = 0
    for r in range(rank):
        while int(R[r, i]) == 0:
            i += 1
        piv.append(i)
        i += 1
    free = [j for j in range(n) if j not in set(piv)]
    out = []
    if limit == -1:
        free = [n - 1] if free and free[-1] == n - 1 else []
        limit = 1
    for fr in free[:limit]:
        supp = [piv[r] for r in range(rank) if int(R[r, fr]) != 0] + [fr]
        v = solve_support(F, mat, supp, p, vals)
        if v is None:
            continue
        full = [F.zero] * n
        for j, c in zip(supp, v):
            full[j] = c
        out.append(full)
    return out


def solve_support(F, mat, supp, p, vals):
    """exact vector with last entry 1"""
    k = len(supp)
    rows = [[r.get(j, F.zero_p) for j in supp] for r in mat if any(j in r for j in supp)]
    if k == 1:
        return [F.one] if all(q[0].is_zero() for q in rows) else None
    # choose k-1 independent rows modulo p
    Mt = nmod_mat(k, len(rows), p)
    for i, r in enumerate(rows):
        for j in range(k):
            Mt[j, i] = F.evalp(r[j], vals, p)
    R, rank = Mt.rref()
    if rank != k - 1:
        return None
    pr = []
    i = 0
    for r in range(rank):
        while int(R[r, i]) == 0:
            i += 1
        pr.append(i)
        i += 1
    A = [rows[i] for i in pr]
    if all(q.is_constant() for r in A for q in r):
        def ci(q):
            return int(q.leading_coefficient()) if not q.is_zero() else 0
        M = fmpq_mat(k - 1, k - 1, [fmpq(ci(r[j])) for r in A for j in range(k - 1)])
        b = fmpq_mat(k - 1, 1, [fmpq(-ci(r[k - 1])) for r in A])
        try:
            s = M.solve(b)
        except ZeroDivisionError:
            return None
        sol = [F.el(s[i, 0]) for i in range(k - 1)] + [F.one]
    else:
        A = [[El(F, q) for q in r] for r in A]
        m = k - 1
        for c in range(m):
            cand = [r for r in range(c, m) if A[r][c]]
            if not cand:
                return None
            b = min(cand, key=lambda r: len(A[r][c].n.to_dict()) + len(A[r][c].d.to_dict()))
            A[c], A[b] = A[b], A[c]
            inv = A[c][c].inv()
            A[c] = [q * inv if q else q for q in A[c]]
            for r in range(m):
                if r != c and A[r][c]:
                    f = A[r][c]
                    A[r] = [a - f * b2 if b2 else a for a, b2 in zip(A[r], A[c])]
        sol = [-A[i][m] for i in range(m)] + [F.one]
    for r in rows:
        s = F.zero
        for q, v in zip(r, sol):
            if not q.is_zero() and v:
                s = s + El(F, q) * v
        if s:
            return None
    return sol


# ---------------------------------------------------------------- matrices of SymPy expressions
def rref(rows):
    """rows: lists of expressions, rational in their symbols -> (reduced rows without zero rows, pivot columns)"""
    M = [[sp.sympify(e) for e in r] for r in rows]
    n = len(M[0]) if M else 0
    F, idx = Field(None), {}
    for s in sorted(set().union(*[e.free_symbols for r in M for e in r]) if M else (), key=str):
        idx[s] = F.add('k%d' % len(idx), s, 'c')
    F.freeze()

    def conv(e):
        if e.is_Rational:
            return F.el(e)
        if e.is_Symbol:
            return F.gen(idx[e])
        if e.is_Add or e.is_Mul:
            r = conv(e.args[0])
            for a in e.args[1:]:
                r = r + conv(a) if e.is_Add else r * conv(a)
            return r
        if e.is_Pow and e.exp.is_Integer:
            return conv(e.base) ** int(e.exp)
        raise ValueError('not rational: %s' % e)
    mat = []
    for r in M:
        c = [conv(e) for e in r]
        den = F.one_p
        for v in c:
            den = common(den, v.d)
        mat.append({j: mul(v.n, quo(den, v.d)) for j, v in enumerate(c) if v})
    N = const_nullspace(F, [r for r in mat if r], n, n)
    free = []
    for v in N:                     # each has a 1 at its free column, and nothing right of it
        free.append(max(j for j in range(n) if v[j]))
    piv = [j for j in range(n) if j not in free]
    out = [[sp.S.One if j == p else sp.S.Zero for j in range(n)] for p in piv]
    for v, j in zip(N, free):
        for i, p in enumerate(piv):
            if v[p]:
                out[i][j] = (-v[p]).expr()
    return out, piv


# ---------------------------------------------------------------- residues modulo P
def _matrix(rows, n):
    return nmod_mat(len(rows), n, [int(a) % P for r in rows for a in r], P)


def modular(rows, n):
    """basis of the null space, reduced"""
    X, r = _matrix(rows, n).nullspace()
    if r == 0:
        return []
    N, rk = nmod_mat(r, n, [int(X[i, j]) for j in range(r) for i in range(n)], P).rref()
    return [[int(N[i, j]) for j in range(n)] for i in range(rk)]


def leftmost(rows, n):
    """null vectors, each with its last non-zero entry as far left as possible"""
    R, rk = _matrix(rows, n).rref()
    piv, out = [], []
    for j in range(n):
        i = len(piv)
        if i < rk and int(R[i, j]) == 1 and all(int(R[k, j]) == 0 for k in range(rk) if k != i):
            piv.append(j)
            continue
        v = [0] * n
        v[j] = 1
        for i, k in enumerate(piv):
            v[k] = -int(R[i, j]) % P
        out.append(v)
    return out


def rank(rows, n):
    return _matrix(rows, n).rank()


def rational(a, bound=10 ** 7 if P > 2 ** 32 else 4 * 10 ** 4):
    """the rational number with small numerator and denominator, or None"""
    r0, r1, s0, s1 = P, a % P, 0, 1
    while r1 > bound:
        k = r0 // r1
        r0, r1, s0, s1 = r1, r0 - k * r1, s1, s0 - k * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return sp.Rational(r1, s1)
