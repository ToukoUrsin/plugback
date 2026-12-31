"""Special solutions y = N/D of y' = F(x, y) with N, D in the span of small monomials of the coefficient field: for every
starting value y0 mod p the power series along the flow is computed and N - y D = 0 is tested by linear algebra; hits for
several primes are joined by the Chinese remainder theorem and put into the equation.
Idea: Bostan, Cheze, Cluzeau, Weil, Efficient algorithms for rational first integrals and Darboux polynomials (2013),
arXiv 1310.2778 (series of the general solution instead of the extactic determinant)."""
import itertools
import sympy as sp, flint
from sympy import Rational
from .tower import Frac


class _Late:
    """numpy is fetched (a page loads 3 MB for it) when a search over all starting values really begins"""
    def __getattr__(self, name):
        import numpy
        return getattr(numpy, name)


np = _Late()
PRIMES = [1009, 1013, 1019, 1021, 1031]

def smul1(a, b, q, N):
    r = np.zeros(N, dtype=np.int64)
    for i in range(N):
        if a[i]: r[i:] = (r[i:] + a[i] * b[:N - i]) % q
    return r

def sinv1(a, q, N):
    i0 = pow(int(a[0]), q - 2, q); r = np.zeros(N, dtype=np.int64); r[0] = i0
    for k in range(1, N): r[k] = (-(int(np.sum(a[1:k + 1] * r[k - 1::-1][:k] % q)) % q) * i0) % q
    return r

class Flow:
    """series mod q of the generators of K along d/dx from a random point"""
    def __init__(self, K, used, q, N, start):
        self.K, self.q, self.N = K, q, N
        need = set(used); todo = list(used)
        while todo:
            i = todo.pop(); d = K.D[0][i]
            if d is None: raise ValueError('depth')
            for j in range(K.nv):
                if d.has(j) and j not in need: need.add(j); todo.append(j)
        self.need = sorted(need)
        S = {i: np.zeros(N, dtype=np.int64) for i in need}
        for i in need: S[i][0] = start[i] % q
        self.S = S
        # Picard steps double the number of right terms at best; one term each time is enough here
        n = 1
        while n < N:
            m = min(N, n + 1)
            new = {}
            for i in need:
                d = self.frac(K.D[0][i], m)
                new[i] = d[n - 1] * pow(n, q - 2, q) % q
            for i in need: S[i][n] = new[i]
            n += 1
    def poly(self, p, N=None):
        N = N or self.N; q = self.q; tot = np.zeros(N, dtype=np.int64); cache = {}
        def pw(i, k):
            if (i, k) not in cache: cache[(i, k)] = self.S[i][:N] if k == 1 else smul1(pw(i, k - 1), self.S[i][:N], q, N)
            return cache[(i, k)]
        for e, c in p.to_dict().items():
            t = None
            for i, k in enumerate(e):
                if k: t = pw(i, k) if t is None else smul1(t, pw(i, k), q, N)
            if t is None: tot[0] = (tot[0] + int(c)) % q
            else: tot = (tot + int(c) % q * t) % q
        return tot
    def frac(self, f, N=None):
        N = N or self.N
        n = self.poly(f.n, N)
        if f.d.is_one(): return n
        d = self.poly(f.d, N)
        if d[0] == 0: raise ZeroDivisionError
        return smul1(n, sinv1(d, self.q, N), self.q, N)

def all_series(num, den, q, N):
    """num, den: lists of coefficient series in y-degree; solutions for y0 = 0..q-1 as N x q array"""
    Y = np.zeros((N, q), dtype=np.int64); Y[0] = np.arange(q)
    my = max(len(num), len(den))
    inv = np.array([0] + [pow(v, q - 2, q) for v in range(1, q)], dtype=np.int64)
    P = np.zeros((my, N, q), dtype=np.int64); P[0, 0] = 1
    def ev(c, k):
        s = np.zeros(q, dtype=np.int64)
        for r, a in enumerate(c):
            for t in range(k + 1):
                if a[t]: s = (s + a[t] * P[r, k - t]) % q
        return s
    Q = np.zeros((N, q), dtype=np.int64); g = np.zeros((N, q), dtype=np.int64); good = None; simple = len(den) == 1
    for k in range(N - 1):
        for r in range(1, my):
            s = np.zeros(q, dtype=np.int64)
            for t in range(k + 1): s += Y[t] * P[r - 1, k - t]
            P[r, k] = s % q
        a = ev(num, k)
        Q[k] = ev(den, k)
        if k == 0: good = Q[0] != 0; iQ = inv[Q[0]]
        for t in range(1, k + 1): a = (a - Q[t] * g[k - t]) % q
        g[k] = a * iQ % q
        Y[k + 1] = g[k] * int(inv[(k + 1) % q]) % q
    return Y, good

def monomials(K, used, level):
    """exponent vectors (over 'used') tried for N and D"""
    n = len(used)
    if n == 1: return [(k,) for k in range([4, 8][level])]
    if n == 2: box = [(3, 2), (5, 3)][level]
    elif n == 3: box = [(1, 1, 1), (2, 2, 1)][level]
    else: return None
    order = sorted(used, key=lambda i: 0 if K.vals.get(K.syms[i]) is None else 1)
    pos = {i: k for k, i in enumerate(order)}
    return [t for t in itertools.product(*[range(box[pos[i]] + 1) for i in used])]

def generators_of(K, els):
    used = [i for i in K.xgens if any(f.has(i) for f in els)]
    for i in list(used):
        for k in range(K.nv):
            if K.D[0][i] is not None and K.D[0][i].has(k) and k not in used and k in K.xgens: used.append(k)
    return used

START = (46, 35, 58, 75, 62, 29, 83, 51, 68, 39, 74, 57, 43, 86, 31, 91, 65, 53, 79, 37, 88, 61, 47, 94)       # not small: solutions like 1/(x - 3) have poles there

class Span:
    """membership of a series in the span of quotients N/D of the monomials"""
    def __init__(self, K, fl, used, mons, q, N):
        self.q, self.N, self.m = q, N, len(mons)
        ms = []
        for t in mons:
            p = K.one_p
            for i, k in zip(used, t): p = p * K.gp[i] ** k
            ms.append(fl.poly(p))
        self.ms = ms; m = self.m
        Mx = flint.nmod_mat(N, m, [int(ms[c][r]) for r in range(N) for c in range(m)], q)
        X, nul = Mx.transpose().nullspace()            # left kernel: L * M = 0
        L = np.array([[int(X[r, c]) for r in range(N)] for c in range(nul)], dtype=np.int64)
        self.blocks = []
        for c in range(m):
            Tm = np.zeros((N, N), dtype=np.int64)
            for r in range(N): Tm[r, :r + 1] = ms[c][r::-1]
            self.blocks.append(L @ Tm % q)
        self.nul = nul
    def filter(self, Y, cand):
        """indices of columns of Y (N x M) that are quotients"""
        q, m = self.q, self.m
        if not len(cand): return []
        B = np.stack([b @ Y[:, cand] % q for b in self.blocks])
        out = []
        for j, y0 in enumerate(cand):
            if flint.nmod_mat(B.shape[1], m, [int(v) for v in B[:, :, j].T.reshape(-1)], q).rank() < m: out.append(int(y0))
        return out
    def solve(self, s):
        """coefficients of N and D, D reduced to the fewest leading terms"""
        q, m, N = self.q, self.m, self.N
        B = np.stack([b @ s % q for b in self.blocks])   # m x nul
        M = flint.nmod_mat(self.nul, m, [int(v) for v in B.T.reshape(-1)], q)
        Z, k = M.nullspace()
        RR, rk = flint.nmod_mat(k, m, [int(Z[r, c]) for c in range(k) for r in range(m)], q).rref()
        de = [int(RR[rk - 1, c]) for c in range(m)]
        yd = np.zeros(N, dtype=np.int64)
        for c in range(m):
            if de[c]: yd = (yd + de[c] * smul1(self.ms[c], s, q, N)) % q
        aug = flint.nmod_mat(N, m + 1, [int(v) for r in range(N) for v in ([int(self.ms[c][r]) for c in range(m)] + [int(yd[r])])], q)
        E, rk2 = aug.rref(); nu = [0] * m
        for r in range(rk2):
            pc = next(c for c in range(m + 1) if int(E[r, c]) != 0)
            if pc < m: nu[pc] = int(E[r, m])
        return nu + de

def raw_y(K, F, used, mons, q, parv):
    """vectors (N, D) of all special solutions mod q"""
    j = K.idx[K.y]; m = len(mons); N = 2 * m + 6
    nc = K.coeffs_p(F.n, j); dc = K.coeffs_p(F.d, j)
    start = {i: v for i, v in zip(K.xgens, START)}; start.update(parv)
    fl = Flow(K, set(used) | set(parv), q, N, start)
    z = np.zeros(N, dtype=np.int64)
    num = [fl.poly(nc[k]) if k in nc else z for k in range(max(nc) + 1)]
    den = [fl.poly(dc[k]) if k in dc else z for k in range(max(dc) + 1)]
    Y, good = all_series(num, den, q, N)
    sp_ = Span(K, fl, used, mons, q, N)
    hits = sp_.filter(Y, [i for i in range(q) if good[i]])
    if len(hits) > 40: return 'family'
    return [sp_.solve(Y[:, y0]) for y0 in hits]

def raw_pair(K, Fs, used, mons, q, parv):
    """s = w2 + w3, p = w2 w3 for two solutions of w' = -F1 w - F2 - f3/w; both coefficients are searched over all q^2 starts"""
    F1, F2, f3 = Fs; m = len(mons); N = 2 * m + 5
    start = {i: v for i, v in zip(K.xgens, START)}; start.update(parv)
    fl = Flow(K, set(used) | set(parv), q, N, start)
    a, b, c = [fl.frac(f) for f in Fs]
    M = q * q; S = np.zeros((N, M), dtype=np.int64); P = np.zeros((N, M), dtype=np.int64)
    S[0] = np.repeat(np.arange(q), q); P[0] = np.tile(np.arange(q), q)
    inv = np.array([0] + [pow(v, q - 2, q) for v in range(1, q)], dtype=np.int64)
    good = P[0] != 0; ip0 = inv[P[0]]
    R = np.zeros((N, M), dtype=np.int64)              # R = s/p
    U = np.zeros((N, M), dtype=np.int64)              # U = 1 + ... : s*R
    conv = lambda k, u, V: sum(int(u[t]) * V[k - t] for t in range(k + 1) if u[t]) % q
    for k in range(N - 1):
        r = S[k].copy()
        for t in range(1, k + 1): r = (r - P[t] * R[k - t]) % q
        R[k] = r * ip0 % q
        u = np.zeros(M, dtype=np.int64)
        for t in range(k + 1): u += S[t] * R[k - t]
        U[k] = u % q
        ds = (-2 * int(b[k]) - conv(k, a, S) - conv(k, c, R)) % q
        dp = (2 * int(c[k]) - conv(k, b, S) - 2 * conv(k, a, P) - conv(k, c, U)) % q
        i = int(inv[(k + 1) % q]); S[k + 1] = ds * i % q; P[k + 1] = dp * i % q
    sp_ = Span(K, fl, used, mons, q, N)
    # quick filter: first syndromes of a random combination would not save much, rank tests are cheap
    h = sp_.filter(S, np.nonzero(good)[0]); h = sp_.filter(P, h)
    if len(h) > 30: return 'family'
    return [sp_.solve(S[:, y]) + sp_.solve(P[:, y]) for y in h]

def crt_lift(tabs, limit=6):
    """[(q, vectors)] -> rational vectors with the same support mod every q"""
    key = lambda v: tuple(k for k, a in enumerate(v) if a)
    ds = []; keys = None
    for q, h in tabs:
        d = {}
        for v in h: d.setdefault(key(v), []).append(v)
        ds.append((q, d)); keys = set(d) if keys is None else keys & set(d)
    out = []
    for ky in sorted(keys, key=len):
        for combo in itertools.islice(itertools.product(*[d[ky] for q, d in ds]), 3000):
            M = 1; vec = None
            for (q, _), v in zip(ds, combo):
                if vec is None: vec = list(v); M = q
                else:
                    iv = pow(M, -1, q); vec = [a + M * ((b - a) * iv % q) for a, b in zip(vec, v)]; M *= q
            # one spare prime worth of digits separates right from wrong combinations
            r = [ratrec(a, M, 9) for a in vec]
            if any(x is None for x in r): continue
            out.append(r)
            if len(out) >= limit: return out
    return out

def elements(K, used, mons, r):
    """(N, D) pairs -> field elements; entries of r may be field elements (parameters)"""
    m = len(mons); out = []
    for o in range(0, len(r), 2 * m):
        def comb(c):
            s = K.zero
            for t, a in zip(mons, c):
                if isinstance(a, Frac) and a.is_zero() or not isinstance(a, Frac) and a == 0: continue
                e = a if isinstance(a, Frac) else K.const(a)
                for i, k in zip(used, t): e = e * K.gen(i) ** k
                s = s + e
            return s
        de = comb(r[o + m:o + 2 * m])
        if de.is_zero(): return None
        out.append(comb(r[o:o + m]) / de)
    return out

def search(K, raw, used, pars, levels, primes, test):
    """raw(mons, q, parv) -> vectors mod q. No parameter: lift; one or two parameters: lift for several values, interpolate"""
    for level in levels:
        mons = monomials(K, used, level)
        if mons is None: return []
        def at(parv, need=None):
            tabs = []
            for q in primes:
                try: h = raw(mons, q, parv)
                except (ZeroDivisionError, ValueError): continue
                if h == 'family': return 'family'
                if not h: return []
                tabs.append((q, h))
                if len(tabs) == (3 if primes[0] > 500 else 5): break
            return crt_lift(tabs) if len(tabs) >= 3 else []
        if not pars:
            v = at({})
            if v == 'family': return v
            out = []
            for r in v:
                e = elements(K, used, mons, r)
                if e and test(*e) and not any(all((a - b).is_zero() for a, b in zip(e, o)) for o in out): out.append(e)
            if out: return out
            continue
        if len(pars) > 1: return []
        a = pars[0]; vals = [2, 3, 5, 7, 4, 6, 9, 11, 13]; data = []
        key = lambda v: tuple(k for k, z in enumerate(v) if z)
        for z in vals[:7]:
            v = at({a: z})
            if v == 'family' or not v: break
            data.append((z, v))
        if len(data) < 5: continue
        out = []
        ks = set(key(v) for v in data[0][1])
        for z, v in data[1:]: ks &= set(key(u) for u in v)
        for ky in ks:
            lists = [[u for u in v if key(u) == ky] for z, v in data]
            for first in itertools.islice(itertools.product(*lists), 64):
                r = []
                for k in range(len(first[0])):
                    e = interpolate(K, a, [z for z, _ in data], [u[k] for u in first])
                    if e is None: break
                    r.append(e)
                else:
                    e = elements(K, used, mons, r)
                    if e and test(*e) and not any(all((p - q).is_zero() for p, q in zip(e, o)) for o in out): out.append(e)
        if out: return out
    return []

def interpolate(K, a, zs, ws):
    """rational function of the parameter of small degree through the points"""
    if all(w == ws[0] for w in ws): return K.const(ws[0])
    n = len(zs)
    for tot in range(1, n - 1):
        for dd in range(0, tot + 1):
            nn = tot - dd
            M = sp.Matrix([[z ** i for i in range(nn + 1)] + [-w * z ** i for i in range(dd + 1)] for z, w in zip(zs, ws)])
            ns = M.nullspace()
            if len(ns) != 1: continue
            v = list(ns[0]); g = K.gen(a)
            nu = sum((g ** i * v[i] for i in range(nn + 1)), K.zero); de = sum((g ** i * v[nn + 1 + i] for i in range(dd + 1)), K.zero)
            if de.is_zero(): continue
            return nu / de
    return None

def special_solutions(K, F, limit=6, levels=(0, 1)):
    """list of solutions, or 'family' when a whole one-parameter set is rational"""
    j = K.idx[K.y]
    if K.algs or len(K.ygens) != 1: return []
    pars = [i for i in range(K.nv) if i not in K.xgens and i != j and F.has(i)]
    used = generators_of(K, [F])
    if not used or len(used) > 3: return []
    r = search(K, lambda mons, q, pv: raw_y(K, F, used, mons, q, pv), used, pars, levels, PRIMES, lambda S: holds(K, F, S))
    return r if r == 'family' else [e[0] for e in r]

SMALL = [97, 101, 103, 107, 109]

def pair_solutions(K, F1, F2, f3, levels=(0, 1)):
    """(s, p) in K: w^2 - s w + p has two solutions of w' = -F1 w - F2 - f3/w as roots"""
    if K.algs: return []
    pars = [i for i in range(K.nv) if i not in K.xgens and any(f.has(i) for f in (F1, F2, f3))]
    used = generators_of(K, [F1, F2, f3])
    if not used or len(used) > 2: return []
    def test(s, p):
        if p.is_zero(): return False
        return (s.dx() + F2 * 2 + F1 * s + s * f3 / p).is_zero() and (p.dx() - f3 * 2 + s * F2 + F1 * p * 2 + s * s * f3 / p).is_zero()
    r = search(K, lambda mons, q, pv: raw_pair(K, (F1, F2, f3), used, mons, q, pv), used, pars, levels, SMALL, test)
    return [] if r == 'family' else r

def ratrec(a, M, spare=1):
    r0, r1, s0, s1 = M, a % M, 0, 1
    B = int((M // 2 // spare) ** 0.5)
    while r1 > B: q = r0 // r1; r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    if s1 == 0 or abs(s1) > B: return None
    return Rational(r1, s1)

def holds(K, F, S):
    j = K.idx[K.y]
    def ev(p):
        c = K.coeffs_p(p, j); t = K.zero
        for k, a in c.items(): t = t + Frac(K, a) * S ** k
        return t
    d = ev(F.d)
    if d.is_zero(): return False
    return (S.dx() - ev(F.n) / d).is_zero()
