"""Nonlinear systems: block-triangular order of the unknowns, elimination to one equation of order two, orbits, first integrals, Euler's rigid-body
equations (DLMF 22.19), Clairaut systems. Linear ones: plugback/linear/systems.py."""
import itertools, random, time
import sympy as sp
import mpmath as mp
from ..lang import jacobicn, jacobidn, rename
from .tools import *
from .first import solve1
from ..check import ST, system as system_ok
from .main import say
t = x                                                     # the variable is called x inside

# ---------- entry ----------
def first_order_form(pr, full=False):
    fs = list(pr['functions_wanted']); vn = pr['variable']; arb = tuple(pr.get('functions') or ())
    V = sp.Symbol(vn); E = [parse(e, tuple(fs)+arb) for e in pr['equations']]
    ren = {s: sp.Symbol('par_'+s.name) for e in E for s in e.free_symbols if s != V and s.name in ('x', 'y', 't', 'C1', 'C2', 'C3', 'C4')}
    E = [e.subs(ren) for e in E]; back_ = {v: k for k, v in ren.items()}
    n = {f: max([d.derivative_count for e in E for d in e.atoms(sp.Derivative) if d.expr == sp.Function(f)(V)] or [0]) for f in fs}
    if any(v == 0 for v in n.values()) or len(E) != len(fs): return None
    Zs = {f: [sp.Symbol('Z_%s_%d' % (f, k)) for k in range(n[f]+1)] for f in fs}
    for f in fs:
        for k in range(n[f], 0, -1): E = [e.subs(sp.Derivative(sp.Function(f)(V), (V, k)) if k > 1 else sp.Derivative(sp.Function(f)(V), V), Zs[f][k]) for e in E]
        E = [e.subs(sp.Function(f)(V), Zs[f][0]) for e in E]
    E = [e.subs(V, t) for e in E]
    Z = [Zs[f][k] for f in fs for k in range(n[f])]; top = [Zs[f][n[f]] for f in fs]
    params = sorted(set().union(*[e.free_symbols for e in E])-{t}-set(Z)-set(top), key=str)
    # solve for the highest derivatives
    N = [sp.numer(sp.together(e)) for e in E]
    J = sp.Matrix(N).jacobian(top)
    if not any(J.has(a) for a in top):
        if sp.simplify(J.det()) == 0: return None
        sol = [list(J.LUsolve(-sp.Matrix(N).subs({a: 0 for a in top})))]
    else:
        r = tryit(8, sp.solve, N, top, dict=True); sol = [[d[a] for a in top] for d in r or [] if all(a in d for a in top)]
        if not sol: return None
    sol = [[nf(e, 1) for e in s] for s in sol]
    rhs = [];
    for s in sol:
        o = []; it = dict(zip(top, s))
        for f in fs:
            for k in range(n[f]): o.append(it[top[fs.index(f)]] if k == n[f]-1 else Zs[f][k+1])
        rhs.append(o)
    return (rhs, Z, params, ren, n, V) if not full else (rhs, Z, params, ren, back_, n, V, N, top, Zs, fs, arb)

def run(pr, end):
    r = first_order_form(pr, True)
    if r is None: return None
    rhs, Z, params, ren, back_, n, V, N, top, Zs, fs, arb = r; vn = pr['variable']
    P = Problem(rhs, Z, params, pr.get('assume') or {}, end, [Zs[f][0] for f in fs], arb, N, top, Zs, fs, n); P.start = bool(pr.get('conditions')); say('system', rhs)
    A = P.solve()
    if A and pr.get('conditions'): A = P.conditions(A, pr['conditions'], vn, ren)
    if not A: return None
    out_ = []
    for S in A:
        if 'values' in S:
            out_.append({'kind': 'explicit', 'values': {f: show(rename(S['values'][Z.index(Zs[f][0])], {**back_, t: V}), bool(arb)) for f in fs}})
        else:
            m = {Zs[f][0]: sp.Function(f)(V) for f in fs}; m[t] = V
            out_.append({'kind': 'implicit', 'relations': [show(rename(r, {**back_, **m})) for r in S['relations']]})
    return {'solutions': out_}

class Problem:
    def __init__(s, rhs, Z, params, assume, end, main, arb, N, top, Zs, fs, order):
        s.rhs, s.Z, s.params, s.assume, s.end, s.main, s.arb, s.N, s.top, s.Zs, s.fs, s.order = rhs, Z, params, assume, end, main, arb, N, top, Zs, fs, order
        s.T = ST(rhs, Z, params, assume)
    def ok(s, sols, name, sec=15):
        if s.arb: return True
        try: j = system_ok(s.T, sols, len(s.Z), min(s.end, time.time()+sec))
        except Exception as ex: j = 'crash %r' % ex
        say(name, sols, j); return j == 'correct'
    def solve(s):
        Z = s.Z; parts = []
        r = tryit(8, s.clairaut) if len(s.rhs) > 1 or any(e.has(sp.sqrt) for e in s.rhs[0]) else None
        if r: return r
        for f in s.rhs:
            r = s.one(f)
            if not r: return None
            parts += r
        if len(s.rhs) > 1 and not s.ok(parts, 'all'): return None
        return parts
    def one(s, f):
        Z = s.Z; J = sp.Matrix(f).jacobian(Z); s.T1 = ST([f], Z, s.params, s.assume); full = s.T; s.T = s.T1
        try:
            left = lambda: s.end-time.time()
            if all(zero(sp.diff(a, z)) is True for a in J for z in Z):
                if len(s.rhs) < 2 or s.arb: return None      # plugback/linear was asked before
                r = linear_block(J, [nf(sp.sympify(e).subs({z: 0 for z in Z}), 1) for e in f], s.end)
                if not r: return None
                S = [{'values': [sum(c*r[0][i, k] for k, c in enumerate(CC[:len(Z)]))+r[1][i] for i in range(len(Z))]}]
                return S if s.ok(S, 'linear branch') else None
            if s.arb: return None
            for g in (s.euler_top, s.triangular, s.polar, s.orbit, s.first_integrals, s.eliminate, s.blocks):
                for S in tryit(max(3, left()*.6), g, f) or []:
                    if s.start and any('values' not in q_ for q_ in S): continue     # start values need the functions themselves
                    if S and s.ok(S, g.__name__): return clean(S)
        finally: s.T = full
    # ---------- nonlinear ----------
    def triangular(s, f):
        """unknowns one after the other; roots keep both signs"""
        Z = s.Z; n = len(Z); dep = {i: {j for j in range(n) if j != i and f[i].has(Z[j])} for i in range(n)}
        K = [sp.Symbol('K%d_' % (i+1)) for i in range(n)]; toC = dict(zip(K, CC))
        states = [({}, [], [])]; done = set()
        while len(done) < n:
            nx = [i for i in range(n) if i not in done and dep[i] <= done]
            if not nx: return []
            i = min(nx, key=lambda i: size(f[i])); k = len(done); new = []
            for val, hint, rel in states:
                g = nf(sp.powdenest(f[i].subs(val, simultaneous=True)), 2); ds = [d for d in solve1(g.subs(Z[i], y), t, y, 10) if d.get('ps')]
                if not ds: return []
                d = ds[0]; phi = d.get('phi'); h = [K[k]-phi.subs(y, Z[i])] if phi is not None else []
                for e in d['ps']: 
                    e = e.subs(C1, K[k]); new.append(({**val, Z[i]: nf(e, 1) if size(e) < 80 else e}, hint+h, rel+h))
            states = new; done.add(i)
            if len(states) > 16: return []
        res = []; R = states[0][2]
        if len(states) > 1 and len(R) == n and not any(len(r.free_symbols & set(K)) > 1 for r in R) and all(str(st[2]) == str(R) for st in states):
            res.append([{'relations': [r.subs(toC) for r in R]}])      # no unknown needs a root of an earlier one
        res.append([{'values': [v[z].subs(toC) for z in Z], 'hint': [q_.subs(toC) for q_ in h]} for v, h, _ in states])
        return res
    def first_integrals(s, f):
        """n integrals Phi_i(t,X)=C_i are the answer; n-1: one quadrature more"""
        from .fint import system_integrals
        n = len(s.Z)
        if n > 4: return []
        L = system_integrals(f, s.Z, t, s.params); say('integrals', L)
        if len(L) == n: return [[{'relations': [C-e for C, e in zip(CC, L)], 'hint': [C-e for C, e in zip(CC, L)]}]]
        if len(L) != n-1 or n < 2: return []
        res = []
        for k in range(n):                                  # the others as functions of X_k (and t)
            u = s.Z[k]; states = [{}]
            for C, e in zip(CC, L):
                new = []
                for v in states:
                    g = C-e.subs(v); un = [z for z in s.Z if z is not u and z not in v and g.has(z)]
                    if not un: continue
                    r = tryit(3, solve_for, g, un[0]) or []
                    for q_ in r: new.append({**{a: b.subs(un[0], q_) for a, b in v.items()}, un[0]: q_})
                states = new[:4]
            if not states or any(len(v) < n-1 for v in states): continue
            K = [sp.Symbol('K%d_' % i) for i in range(1, n)]; back = dict(zip(K, CC)); out_ = []
            for v in states:
                g = nf(f[k].subs(v, simultaneous=True).subs(dict(zip(CC, K))), 2)
                ds = [d for d in solve1(g.subs(u, y), t, y, 8) if d.get('phi') is not None]
                if not ds: out_ = []; break
                out_.append({'relations': [C-e for C, e in zip(CC, L)][:0]+[z-v[z] for z in s.Z if z is not u]+[ds[0]['phi'].subs(y, u).subs(back)-CC[n-1]], 'hint': [C-e for C, e in zip(CC, L)]})
            if out_: res.append(out_); break
        return res
    def blocks(s, f):
        """linear coupled blocks among scalar ones, in the order of dependence"""
        Z = s.Z; n = len(Z); dep = [[j for j in range(n) if f[i].has(Z[j])] for i in range(n)]
        reach = [set([i]) for i in range(n)]
        for _ in range(n):
            for i in range(n): reach[i] |= set(j for k in list(reach[i]) for j in dep[k])
        comp = []
        for i in range(n):
            c = {j for j in reach[i] if i in reach[j]}
            if c not in comp: comp.append(c)
        if len(comp) < 2 or all(len(c) == 1 for c in comp): return []
        K = [sp.Symbol('K%d_' % (i+1)) for i in range(n)]; k = 0; val = {}; done = set()
        while comp:
            c = next(c for c in comp if all(reach[i] <= c | done for i in c)); comp.remove(c); I_ = sorted(c)
            g = [sp.expand(f[i].subs(val, simultaneous=True)) for i in I_]; Zc = [Z[i] for i in I_]; J = sp.Matrix(g).jacobian(Zc)
            if len(I_) == 1:
                ds = [d for d in solve1(g[0].subs(Zc[0], y), t, y, 10) if d.get('ps')]
                if not ds: return []
                v = [ds[0]['ps'][0].subs(C1, K[k])]
            elif not any(e.has(*Zc) for e in J):
                r = linear_block(J.applyfunc(lambda e: nf(e, 1)), [nf(sp.sympify(e).subs({z: 0 for z in Zc}), 1) for e in g], s.end)
                if not r: return []
                v = [sum(K[k+q_]*r[0][i, q_] for q_ in range(len(I_)))+r[1][i] for i in range(len(I_))]
            else: return []
            val.update(dict(zip(Zc, v))); k += len(I_); done |= c
        m = dict(zip(K, CC)); return [[{'values': [val[z].subs(m) for z in Z]}]]
    def eliminate(s, f):
        """two unknowns: u''=w(t,u,u') for one of them"""
        from . import order2
        if len(s.Z) != 2: return []
        res = []
        for i, j in ((0, 1), (1, 0)):
            u, v = s.Z[i], s.Z[j]; F, G = f[i], f[j]
            if not F.has(v): continue
            vs = tryit(4, solve_for, F-p, v)
            if not vs: continue
            for Vv in vs:
                w = (sp.diff(F, t)+sp.diff(F, u)*p+sp.diff(F, v)*G).subs(v, Vv).subs(u, y); w = nf(w, 3)
                A = type('A', (), {})(); A.params, A.assume, A.end = s.params, s.assume, s.end; got = None
                sub = tryit(min(25, s.end-time.time()-2), order2.one, w, A, min(s.end-3, time.time()+22))
                if not sub: continue
                Vy = Vv.subs(u, y); L = []
                for S in sub:
                    if S['kind'] == 'explicit': a = S['y']; b = Vy.subs({y: a, p: sp.diff(a, t)}, simultaneous=True); L.append({'values': [a, b] if i == 0 else [b, a]})
                    elif S['kind'] == 'implicit':
                        R = S['relation']; q1 = -sp.diff(R, t)/sp.diff(R, y); rel = nf(sp.numer(sp.together(v-Vy.subs(p, q1))), 1); L.append({'relations': [R.subs(y, u), rel.subs(y, u)]})
                    else: L = None; break
                if L: res.append(L); break
        return res
    def orbit(s, f):
        """autonomous up to a common factor h(t): dv/du = G/F, then a quadrature for t"""
        if len(s.Z) != 2: return []
        u, v = s.Z; F, G = f; h = sp.S.One
        res = []
        for (a, b, A, B) in ((u, v, F, G), (v, u, G, F)):
            r = nf(B/A, 2)
            if zero(sp.diff(r, t)) is not True: return []
            r = pick1(r, t); h = 1
            if not free(A, t):
                from .first import split_var
                h = nf(A.subs({u: sp.Rational(7, 3), v: sp.Rational(5, 2)}), 1); A1 = nf(A/h, 1)
                if zero(sp.diff(A1, t)) is not True: return []
                A = pick1(A1, t)
            for d in solve1(r, a, b, 8):
                L = []; phi = d.get('phi')
                for P in d.get('ps', []):
                    try: I1 = INT(nf(1/A.subs(b, P), 1), a); H = INT(h, t) if h != 1 else t
                    except NoInt: L = []; break
                    L.append({'relations': [b-P, H+C2-I1], 'hint': [C1-phi] if phi is not None else []})
                if L:
                    ex = []
                    for S in L:
                        e = S['relations'][1]; z = tryit(4, solve_for, e, a); 
                        if not z: ex = None; break
                        for z0 in z:
                            val = {a: z0, b: (b-S['relations'][0]).subs(a, z0)}; ex.append({'values': [val[u], val[v]]})
                    if ex: res.append(ex)
                    if phi is not None and len(L) == 2:
                        # the root in P is b itself: one relation for both signs
                        L2 = {'relations': [C1-phi, L[0]['relations'][1]]}
                    res.append(L)
        return res
    def euler_top(s, f):
        if len(s.Z) != 3: return []
        X, Y_, Zz = s.Z; pr_ = [Y_*Zz, X*Zz, X*Y_]; c = [nf(e/q_, 1) for e, q_ in zip(f, pr_)]
        if any(e.has(*s.Z) for e in c): return []
        h = 1
        if any(e.has(t) for e in c): h = nf(c[0]/c[0].subs(t, 1), 1); c = [nf(e/h, 1) for e in c]
        if any(e.has(t) for e in c) or any(e == 0 for e in c): return []
        tau = INT(h, t) if h != 1 else t; res = []
        for perm in itertools.permutations(range(3)):
            a, b, d = [c[i] for i in perm]
            if (a*b).is_number and (a*b) > 0 and perm != (2, 1, 0): continue
            w = sp.sqrt(-a*b); arg = C1*w*(tau+CC[2]); m = -d*C2**2/(b*C1**2)
            v = [C2*w/b*jacobicn(arg, m), C2*jacobisn(arg, m), C1*jacobidn(arg, m)]; val = [None]*3
            for i, e in zip(perm, v): val[i] = e
            A, B, D = [s.Z[i] for i in perm]
            res.append([{'values': val, 'hint': [C2**2-B**2+b/a*A**2, C1**2-(D**2-d/b*B**2)]}])
            if (a*b).is_number and (a*d).is_number and a*b > 0 and a*d > 0:     # equal signs: ds, ns, cs (DLMF 22.13.7-9)
                sn, cn, dn = [g_(C1*sp.sqrt(a*d)*(tau+CC[2]), C2) for g_ in (jacobisn, jacobicn, jacobidn)]; v = [C1*sp.sqrt(a/b)*dn/sn, C1/sn, -C1*sp.sqrt(d/b)*cn/sn]; v = [-e for e in v] if a < 0 else v
                for i, e in zip(perm, v): val[i] = e
                res[-1:] = [[{'values': list(val), 'hint': [C1**2-(B**2-b/d*D**2), C2*C1**2-(B**2-b/a*A**2)]}]]
            if len(res) >= 3: break
        return res
    def polar(s, f):
        """x=r cos u, y=r sin u: (r^2)' = A(t,r^2), u' = B(t,r^2)"""
        if len(s.Z) != 2: return []
        X, Y_ = s.Z; F, G = f; R = sp.Symbol('R_'); th = sp.Symbol('th_')
        A, B = 2*(X*F+Y_*G), (X*G-Y_*F)/(X**2+Y_**2); A, B = nf(A, 2), nf(B, 2)
        for e in (A, B):
            if zero(X*sp.diff(e, Y_)-Y_*sp.diff(e, X)) is not True: return []
        A, B = [nf(e.subs(Y_, 0).subs(X, sp.sqrt(R)), 1) for e in (A, B)]
        if B == 0: return []
        res = []
        for d in solve1(A.subs(R, y), t, y, 8):
            out_ = []
            for P in d.get('ps', []):
                U = INT(nf(B.subs(R, P), 1), t)+C2; q_ = [C1-d['phi'].subs(y, X**2+Y_**2)] if d.get('phi') is not None else []
                out_.append({'values': [sp.sqrt(P)*sp.cos(U), sp.sqrt(P)*sp.sin(U)], 'hint': q_})
            if out_: res.append(out_); break
        return res
    def clairaut(s):
        """solutions linear in t"""
        fs = s.fs
        if any(s.order[f] != 1 for f in fs) or len(fs) > 3: return None
        a = [sp.Symbol('a%d_' % i) for i in range(len(fs))]; b = [sp.Symbol('b%d_' % i) for i in range(len(fs))]
        sub = {}
        for i, f in enumerate(fs): sub[s.Zs[f][0]] = a[i]*t+b[i]; sub[s.Zs[f][1]] = a[i]
        eqs = []
        for e in s.N:
            k = sp.expand(e.subs(sub, simultaneous=True))
            try: eqs += sp.Poly(k, t).all_coeffs()
            except sp.PolynomialError: return None
        eqs = [e for e in eqs if e != 0]
        r = sp.solve(eqs, b, dict=True)
        if len(r) != 1 or any(q_ not in r[0] for q_ in b): return None
        sols = [{'values': [(a[i]*t+r[0][b[i]]).subs(dict(zip(a, CC))) for i in range(len(fs))]}]
        return sols if s.ok(sols, 'clairaut') else None
    def conditions(s, A, conds, vn, ren):
        """starting values: the constants of one member of the family, then its own test"""
        import re
        C = [sp.Symbol('C%d' % i) for i in range(1, len(s.Z)+1)]; cs = []
        for c in conds:
            m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*?)\)\s*=\s*(.*)$', c)
            if not m or (m.group(2) or m.group(3)) not in s.Zs: return None
            cs.append((s.Zs[m.group(2) or m.group(3)][0], int(m.group(1) or 1) if m.group(2) else 0, parse(m.group(4)).subs(ren), parse(m.group(5)).subs(ren)))
        for S in A:
            if 'values' not in S: continue
            v = S['values']; eqs = [sp.diff(v[s.Z.index(z)], t, k).subs(t, a)-b for z, k, a, b in cs]
            r = tryit(6, sp.linsolve, eqs, C); r = [dict(zip(C, list(r)[0]))] if r else tryit(8, sp.solve, eqs, C, dict=True) or []
            for q_ in r:
                w = [nf(e.subs(q_), 2) for e in v]
                if not any(set(C) & e.free_symbols for e in w) and tryit(8, s.member, w, cs, default=False): return [{'values': w}]
        return None
    def member(s, w, cs):
        """the curve w(t) keeps the conditions and solves the system on both sides of the start"""
        from ..nums import lam, rnd
        ps = sorted(set().union(*[sp.sympify(e).free_symbols for e in w]+[sp.sympify(q_).free_symbols for c in cs for q_ in c[2:]]+[set(s.params)])-{t}, key=str); rng = random.Random(4)
        F = lam([t]+ps, list(w)+[sp.diff(e, t) for e in w]); R = [lam([t]+s.Z+ps, f) for f in s.rhs]; n = len(w)
        G = [lam([t]+ps, sp.diff(w[s.Z.index(z)], t, k)) for z, k, _, _ in cs]; H = lam(ps, [q_ for c in cs for q_ in c[2:]])
        for _ in range(2 if ps else 1):
            mp.mp.dps = 40; pv = [abs(rnd(rng)) if s.assume.get(str(c)) in ('positive', 'nonnegative') else rnd(rng) for c in ps]; h = list(H(*pv)); good = 0
            for g, a, b in zip(G, h[::2], h[1::2]):
                if any(abs(g(a+h_*mp.mpf(10)**-30, *pv)-b) > mp.mpf(10)**-15*(1+abs(b)) for h_ in (1, -1)): return False
            for d in (.01, -.01, .1, -.1, .27, -.27, .6, -.6, 1.3, -1.3):
                try: v = [mp.mpmathify(q_) for q_ in F(h[0]+mp.mpf(d), *pv)]; f = [[mp.mpmathify(q_) for q_ in r(h[0]+mp.mpf(d), *v[:n], *pv)] for r in R]
                except ERR: continue
                if any(abs(mp.im(q_)) > 1e-25*(1+abs(q_)) for q_ in v): continue
                if all(any(abs(a-b) > mp.mpf(10)**-20*(1+abs(a)+max(abs(q_) for q_ in v[:n])) for a, b in zip(v[n:], r)) for r in f): return False
                good += 1
            if good < 3: return False
        return True
def pick1(a, z):
    from .first import pick
    return pick(a, z)
def clean(S): return [{k: v for k, v in q_.items() if k != 'hint'} for q_ in S]

def linear_block(A, b, end):
    """fundamental matrix and particular solution of z' = A(t) z + b(t) from plugback/linear"""
    from .. import lang
    from ..linear.systems import linear_system
    to = lambda M, d: M.applyfunc(lambda e: lang.translate(e, d))
    r = linear_system(to(A, 'linear'), to(sp.Matrix(b), 'linear'), t, (), lambda: time.time() > end)
    return r and (to(r[0], 'order2'), list(to(r[1], 'order2')))
