"""Second order: split into y''=w branches, run the methods, keep the first answer that passes our own test."""
import time
import sympy as sp
from .tools import *
from ..check import Tester, order_n as judge
from .second import lie_route, removal
from .sym import symmetries, kernels
from .transform import *
from .main import say
from .first import expo

def branches(e): return branches_of(e, q)
def branches_of(e, q):
    """y'' = w for every factor of the equation"""
    N = sp.numer(sp.together(e)); o = []
    try: fs = [f for f, _ in sp.factor_list(N)[1]]
    except sp.PolynomialError: fs = [N]
    for f in fs:
        if not f.has(q): continue
        r = tryit(5, solve_for, f, q)
        if not r: return None
        o += [nf(t, 2) for t in r]
    return o

KEEP = False
def attack(A):
    global KEEP; KEEP = getattr(A, 'keep', False)
    ws = branches(A.e); say('branches', ws)
    if not ws or len(ws) > 4:
        from .higher import clairaut
        return tryit(20, clairaut, A)
    if len(ws) > 1 and any(w.atoms(sp.Pow) for w in ws):
        from .higher import clairaut
        r = tryit(10, clairaut, A)
        if r: return r
    easy = all(tryit(3, as_linear, w) for w in ws)
    if len(ws) > 1 and not easy:
        S = tryit(15, by_slope, A.e, default=[]) or []
        if S:
            for s in S: s['hint'] = []
            t = Tester(A.e, 2, A.params, A.assume); j = judge(t, S, min(A.end, time.time()+15)); say('slope', S, j)
            if j == 'correct': return clean(S)
    parts = []; left = A.end-time.time()
    for i, w in enumerate(ws):
        r = one(w, A, time.time()+(A.end-time.time())/(len(ws)-i))
        if not r: return None
        parts += r
    if len(ws) > 1:
        t = Tester(A.e, 2, A.params, A.assume)
        j = judge(t, parts, A.end)
        say('all branches', j)
        if j != 'correct': return None
    return clean(parts)

def arb_ok(w, sols):
    """arbitrary functions: with C1, C2 written as functions of (x,y,p) the relation is an identity and both are constant along solutions"""
    slopes = []
    for s in sols:
        h = {c: None for c in (C1, C2)}
        for e in s.get('hint', []):
            for c in h:
                if h[c] is None and zero(sp.diff(e, c, 2)) is True and not free(e, c) and not any(e.has(o) for o in h if o != c): h[c] = nf(-e.subs(c, 0)/sp.diff(e, c), 1)
        if s['kind'] == 'parametric':
            dX, dY = sp.diff(s['x'], P_), sp.diff(s['y'], P_); p1 = dY/dX
            if zero(sp.diff(p1, P_)/dX-w.subs({x: s['x'], y: s['y'], p: nf(p1, 1)}, simultaneous=True)) is not True: return False
            continue
        R = y-s['y'] if s['kind'] == 'explicit' else s.get('relation')
        if R is None: return False
        if h[C1] is None:                                   # linear in both constants: two equations R=0, DR=0
            r = sp.solve([R, sp.diff(R, x)+p*sp.diff(R, y)], [C1, C2], dict=True)
            if len(r) != 1: return False
            h.update(r[0])
        if h[C1] is not None and free(sp.diff(R, C2), x) and free(sp.diff(R, C2), y) and not sp.diff(R, C2).has(C2):
            f = h[C1]
            if zero(sp.diff(f, x)+p*sp.diff(f, y)+w*sp.diff(f, p)) is not True: return False
            slopes.append((sp.diff(R, x)+p*sp.diff(R, y)).subs(C1, f)); continue
        if h[C2] is None:
            r = solve_for(R, C2)
            if not r: return False
            h[C2] = r[0].subs(C1, h[C1])
        for c in h:
            f = h[c]
            if zero(sp.diff(f, x)+p*sp.diff(f, y)+w*sp.diff(f, p)) is not True: return False
    return not slopes or zero(sp.Mul(*slopes)) is True        # +root and -root: one of them fits each datum

def one(w, A, end):
    A.arb_ = has_arb(w)
    if A.arb_:
        for name, sols in candidates(w, A, end):
            j = tryit(8, arb_ok, w, sols, default=False); say('arb', name, j, sols)
            if j: return sols
        return None
    T = Tester(q-w, 2, [c for c in A.params if w.has(c)], A.assume); T.make_data(); say('data', len(T.data))
    if len(T.data) < 12: return None
    half, soft = [], None; rad = any(t.exp.is_Rational and not t.exp.is_Integer and (t.base.has(y) or t.base.has(p)) for t in w.atoms(sp.Pow)) or w.has(sp.log, sp.Abs)
    for name, sols in candidates(w, A, end):
        if time.time() > end-1: break
        if not sols: continue
        sols = [s for s in sols if all(any(s[k].has(c) for k in ('x', 'y', 'relation') if k in s) for c in (C1, C2))]
        if not sols: continue
        if any(v.has(sp.nan, sp.zoo, sp.oo) for s in sols for k, v in s.items() if k in ('x', 'y', 'relation')): continue
        if getattr(A, 'want', None):                        # starting values: one member is enough, and it has its own test
            for c in [c for c in tryit(4, forms, sols) or [] if 'y' in c[0]]+[sols]:
                if A.want(c): return c
            continue
        try: j = judge(T, sols, min(end, time.time()+14))
        except Exception as ex:
            j = 'crash %r' % ex
            import traceback; from . import main
            if main.DBG: traceback.print_exc()
        if j[:5] in ('incom', 'false') and any(s.get('hint') for s in sols):
            bare = [{k: v for k, v in s.items() if k != 'hint'} for s in sols]
            try: j2 = judge(T, bare, min(end, time.time()+7))
            except Exception: j2 = ''
            if j2 == 'correct': j, sols = j2, bare
        say('   ', name, round(end-time.time(), 1), j, [{k: v for k, v in s.items() if k != 'kind'} for s in sols])
        if j == 'correct':
            r = tryit(12, rootless, sols, T, end)
            if r: return r
            return tryit(12, solved, sols, T, end) or sols if all(s['kind'] == 'implicit' and s['relation'].atoms(sp.exp) and not s['relation'].replace(lambda e: isinstance(e, sp.exp), lambda e: sp.S.One).has(y) for s in sols) else sols
        if j.startswith('partial') and rad:
            if j.startswith('partial:'):                     # logarithms often stand for one arc only: look on for a while
                o = tryit(12, rootless, sols, T, end)
                if o or all(solved_for_y(s)['kind'] == 'explicit' for s in sols): return o or sols
                soft = soft or (sols, time.time())
            else: half.append(sols)
        if (half or soft) and end-time.time() < 14 or soft and time.time() > soft[1]+12: break
    if soft: return soft[0]
    for sols in half[:2]:
        o = signs(T, sols, end, ((C1, sp.exp(C1)), (C1, -sp.exp(C1)), (C2, sp.exp(C2)), (C2, -sp.exp(C2))))
        if o: return o
def signs(T, sols, end, changes):
    """some choices of the constants give a false root. Harmless when only complex ones do; else C = exp(K) or -exp(K) may keep to the good sign"""
    bare = [{k: v for k, v in s.items() if k != 'hint'} for s in sols]
    for c, e in changes:
        o = [{k: v.subs(c, e) if k != 'kind' else v for k, v in s.items()} for s in bare]
        if time.time() > end-2: break
        try: j = judge(T, o, min(end, time.time()+4))
        except Exception: continue
        say('sign', c, e, j)
        if j == 'correct' or j.startswith('partial:'): return o
def rootless(sols, T, end):
    for c in tryit(6, forms, sols) or []:
        n = sum(size(s['relation']) for s in sols)
        if sum(size(s.get('y', s.get('relation'))) for s in c) > (2*n+10 if 'y' in c[0] else n): continue
        j = judge(T, c, min(end, time.time()+6)); say('no root', c, j)
        if j == 'correct': return c
    return None
def forms(sols):
    """shorter forms of a general solution, still to be tested. Relations that differ by the sign of one square root of y: their product has no
    root; then y itself where that is a square root at most"""
    if any(s['kind'] != 'implicit' for s in sols): return None
    hint = [e for e in sols[0].get('hint', []) if not e.has(C2)]
    R = sols[0]['relation']; L = [l for l in R.atoms(sp.log) if l.has(y)]
    if len(L) == 1:                                         # A + B log G = 0
        l = sp.Dummy('l'); g = R.subs(L[0], l); a = sp.diff(g, l)
        if g.has(y) or a.has(l): return None
        R = L[0].args[0]-sp.exp(nf(-g.subs(l, 0)/a, 1))     # C2 stays a shift of x: a factor exp(k C2) has no natural size
    rad = {e.base for e in R.atoms(sp.Pow) if e.exp.is_Rational and not e.exp.is_Integer and e.has(y)}
    if not rad:                                             # roots of the constants only: common factors may hide y
        ks = {e.base: sp.Dummy('k', positive=True) for e in R.atoms(sp.Pow) if e.exp.is_Rational and not e.exp.is_Integer}
        if not ks or any(e.exp.q != 2 for e in R.atoms(sp.Pow) if e.base in ks and e.exp.is_Rational): return None
        F = R.replace(lambda e: e.is_Pow and e.base in ks and e.exp.is_Rational, lambda e: ks[e.base]**(2*e.exp)).subs({b: k**2 for b, k in ks.items() if b.is_Symbol})
        N = sp.numer(sp.cancel(sp.together(F))); a = sp.diff(N, y)
        if a == 0 or a.has(y): return None
        e = nf(-N.subs(y, 0)/a, 1).subs({k: sp.sqrt(b) for b, k in ks.items()})
        return [[{'kind': 'explicit', 'y': e, 'hint': hint}]]
    if len(rad) != 1 or any(e.exp.q > 2 for e in R.atoms(sp.Pow) if e.exp.is_Rational and e.has(y)): return None
    b = rad.pop(); w = sp.Dummy('w'); F = R.replace(lambda e: e.is_Pow and e.exp.is_Rational and e.base == b, lambda e: w**(2*e.exp))
    if F.has(sp.log, sp.atan, sp.asin) and any(e.has(w) for e in F.atoms(sp.Function)): return None
    N = sp.expand(sp.numer(sp.together(F))*sp.numer(sp.together(F.subs(w, -w))))
    N = sp.rem(sp.Poly(N, w), sp.Poly(w**2-b, w)).as_expr()
    fs = [f for f, _ in sp.factor_list(sp.numer(sp.together(N)))[1] if f.has(y) and (f.has(C1) or f.has(C2))]
    if len(fs) != 1 or fs[0].has(w): return None
    N = fs[0]; o = []
    po = sp.Poly(N, y) if N.is_polynomial(y) else None
    if po is not None and po.degree() in (1, 2):
        v = [nf(-po.nth(0)/po.LC(), 1)]; v = v if po.degree() == 1 else [sp.sqrt(v[0]), -sp.sqrt(v[0])] if po.nth(1) == 0 else solve_for(N, y) or []
        if v: o.append([{'kind': 'explicit', 'y': min((e, sp.powsimp(e), sp.factor(sp.powsimp(sp.expand(e)))), key=size)} for e in v])
    es = {e for e in N.atoms(sp.exp) if e.has(y)}
    if len(es) == 1:                                        # linear in exp(h(y)): h(y) = log(..)
        e = es.pop(); g = N.subs(e, w); a = sp.diff(g, w)
        if not g.has(y) and not a.has(w):
            r = e.args[0]-sp.log(sp.factor(-g.subs(w, 0)/a)); v = solve_for(r, y, 2)
            v = [q_.replace(sp.log, lambda u: sp.log(sp.factor(u))) for q_ in v or []]
            if v and len(v) < 3 and not any(q_.has(sp.LambertW) for q_ in v): o.append([{'kind': 'explicit', 'y': q_} for q_ in v])
            o.append([{'kind': 'implicit', 'relation': r}])
    if not any(e.has(y) for e in N.atoms(sp.exp)): o.append([{'kind': 'implicit', 'relation': N}])
    return [[{**s, 'hint': hint} for s in c] for c in o]
def solved(sols, T, end):
    """towers exp(exp(..) y): the solution solved for y is easier to evaluate; equal branches are kept once"""
    o = []
    for s in sols:
        if s['kind'] != 'implicit': return None
        ks = [e for e in s['relation'].atoms(sp.exp) if e.has(y)]
        W_ = sp.Dummy('W', positive=True); m = {}
        for k in ks:
            c = nf(sp.diff(k.args[0], y)/sp.diff(ks[0].args[0], y), 1)
            if not c.is_Rational or sp.simplify(k.args[0]-c*ks[0].args[0]) != 0: return None
            m[k] = W_**c
        r = solve_for(s['relation'].subs(m), W_, 4)
        if not r or len(r) > 2: return None
        for v in r:
            e = nf(sp.expand((sp.log(nf(v, 1))-ks[0].args[0].subs(y, 0))/sp.diff(ks[0].args[0], y)), 1)
            if not any(zero(sp.simplify(sp.exp(sp.diff(ks[0].args[0], y)*(e-f['y'])))-1) is True for f in o): o.append({'kind': 'explicit', 'y': e, 'hint': s.get('hint', [])})
    if len(o) != 1 and not any(e.args[0].has(sp.exp) for s in sols for e in s['relation'].atoms(sp.exp)): return None
    j = judge(T, o, min(end, time.time()+10)); say('solved', o, j)
    return o if j == 'correct' else None
def clean(sols): return sols if KEEP else [solved_for_y({k: v for k, v in s.items() if k != 'hint'}) for s in sols]
def solved_for_y(s):
    """a relation that is linear in y"""
    if s['kind'] != 'implicit': return s
    a = sp.diff(s['relation'], y)
    if a == 0 or a.has(y): return s
    return {'kind': 'explicit', 'y': sp.expand(-s['relation'].subs(y, 0)/a) if size(a) < 3 else -s['relation'].subs(y, 0)/a}

def candidates(w, A, end, depth=0):
    """solution sets for y''=w, cheapest and safest first"""
    left = lambda: end-time.time()
    L = as_linear(w)
    if L:
        r = tryit(min(20, left()), linear2, *L)
        if r:
            u1, u2, up = r; yield 'linear', [{'kind': 'explicit', 'y': C1*u1+C2*u2+up}]
        return
    S = tryit(8, symmetries, w, [c for c in A.params if w.has(c)], default=[]) or []
    say('w =', w, 'sym', S, 'depth', depth)
    S.sort(key=lambda X: size(X[0])+size(X[1]))
    changes = []
    if depth < 2:
        U = tryit(6, removal, w)
        if U is not None and U != y: changes.append(('normal form u=%s' % U, x, U, lambda: change_y(w, U)))
        for g in undamped(w): changes.append(('no y_1: %s' % (g[:2],),)+g)
        if depth == 0 and sp.diff(w, p, 3) != 0: changes.append(('swap', y, x, lambda: swap(w)))
        for g, mk in algebraic(w): changes.append(('u=%s' % (g,),)+mk)
    if depth == 0:
        say('.. integrals'); yield from by_integrals(w, A, end)
    made = {}
    def after(c):
        """the equation in new variables"""
        if c[0] not in made: made[c[0]] = tryit(5, c[3])
        return made[c[0]]
    def carried(c, end_, d):
        name, Tx, U, _ = c
        for nm, sols in candidates(after(c), A, end_, d):
            r = tryit(5, carry, sols, Tx, U)
            if r: yield name+' > '+nm, r
    if depth == 0:                                       # does one change make it linear?
        for c in list(changes):
            if left() > 4 and after(c) is not None and tryit(3, as_linear, after(c)):
                changes.remove(c); yield from carried(c, min(end, time.time()+20), 2)
    say('.. liouville'); lv = tryit(8, liouville, w)
    if lv: yield 'liouville', lv
    lie = lambda X, sec: ((('lie %s' % (X,)), sols) for sols in steps(min(sec, left()), lie_route(w, X)))
    if depth == 0 and not getattr(A, 'arb_', False):
        for X in S[:2]:                                  # a short look first
            say('.. short', X); t0 = time.time(); yield from lie(X, 4)
            if time.time()-t0 < 3.9: S = [Z for Z in S if Z is not X]
        from .flat import flat
        say('.. flat')
        fl = tryit(6, flat, w)                           # None: not finished
        for s_ in fl or []: yield 'flat', s_
    first = [c for c in changes if c[0][0] == 'n']
    order = [('l', X) for X in S[:2]]+[('f', w)]*(depth == 0 and not getattr(A, 'arb_', False) and fl is None)+[('c', c) for c in first]+[('l', X) for X in S[2:7]]+[('c', c) for c in changes if c not in first]+[('l', X) for X in S[7:12]]
    for k, o in order:
        if left() < 2: return
        say('..', depth, k, o if k != 'c' else o[0])
        if k == 'f':
            for s_ in tryit(min(20, left()*.5), flat, w, default=[]) or []: yield 'flat', s_
            continue
        if k == 'l': yield from lie(o, 16)
        elif after(o) is not None and after(o) != w: yield from carried(o, time.time()+(left()*.7 if first or len(changes) < 2 else left()/2), depth+1)

def undamped(w):
    """y'' = a(x) y' + F(x, y): u = y exp(-int a/2), or t = int exp(int a) dx, leaves no first derivative (Kamke 1944, C 6.1)"""
    a = sp.diff(w, p)
    if a == 0 or not free(a, p) or not free(a, y) or zero(sp.diff(w, y, 2)) is True: return []
    a = pick2(a, [p, y])
    if a is None: return []
    try: E = expo(INT(a, x, 5, False), x)
    except NoInt: return []
    o = [(x, y/sp.sqrt(E), lambda: change_y(w, y/sp.sqrt(E)))] 
    try: t_ = nf(INT(E, x, 5, False), 1); o.append((t_, y, lambda: change_x(w, t_)))
    except NoInt: pass
    return o

def by_integrals(w, A, end):
    """two first integrals: eliminate y'; one: a first-order equation remains"""
    from .fint import exact, independent, scalar_integrals
    from .first import solve1
    L = tryit(6, scalar_integrals, w, [c for c in A.params if w.has(c)], default=[]) or []
    if len(L) < 2: L = tryit(4, independent, L+(tryit(5, exact, w, 2) or []), [y, p], 2) or L
    say('integrals', L)
    if not L or not L[0].has(p) and len(L) < 2: return
    if len(L) == 2:
        for a, b, c, d in ((L[0], L[1], C1, C2), (L[1], L[0], C2, C1)):
            if not a.has(p): continue
            ps = tryit(4, solve_for, a-c, p)
            if not ps: continue
            sols = [{'kind': 'implicit', 'relation': nf(b.subs(p, r), 1)-d, 'hint': [c-a, d-b]} for r in ps]
            if not b.has(p): sols = sols[:1]
            yield 'integrals', sols; break
    for a in L:
        if not a.has(p) or end-time.time() < 3: continue
        ps = tryit(4, solve_for, a-C1, p); K = sp.Symbol('K_')
        if not ps or len(ps) > 4: continue
        sols = []
        for r in ps:
            ds = tryit(8, solve1, nf(r.subs(C1, K), 1), x, y, default=[]) or []
            ds = [d for d in ds if d.get('phi') is not None]
            if not ds: sols = None; break
            ph = ds[0]['phi'].subs(K, C1); fr_ = ds[0].get('frac'); sols.append({'kind': 'implicit', 'relation': ph-C2 if not fr_ else fr_[0].subs(K, C1)-C2*fr_[1].subs(K, C1), 'hint': [C1-a]})
        if sols: yield 'one integral', sols

def liouville(w):
    """y''+g(y)y'^2+f(x)y'=0 (Liouville; Kamke 1944, C 6.50): int exp(int g) dy = C1 int exp(-int f) dx + C2"""
    from .first import expo
    g = -nf(sp.diff(w, p, 2)/2, 1); f = -nf(sp.expand(w+g*p**2)/p, 1); g, f = pick2(g, [p, x]), pick2(f, [p, y])
    if g is None or f is None or g.has(x) or g.has(p) or f.has(y) or f.has(p) or g == 0 or f == 0 or zero(w+g*p**2+f*p) is not True: return None
    G, F = expo(INT(g, y), y), expo(-INT(f, x), x)
    return [{'kind': 'implicit', 'relation': INT(nf(G, 1), y)-C1*INT(nf(F, 1), x)-C2, 'hint': [C1-p*G/F]}]
def slope1(F, t, z, s):
    """F(t,z,s)=0, s=dz/dt, not solved for s: z=G(t,s) gives ds/dt=(s-G_t)/G_s, t=G(z,s) gives ds/dz=(1/s-G_z)/G_s
    (Lagrange-d'Alembert; Kamke 1944, A 4.18). List of (t(P_), z(P_), first integral) for every branch, or None"""
    from .first import solve1, v_
    for kind in (0, 1):
        a, b = (z, t) if kind == 0 else (t, z)                       # a = G(b, s)
        gs = tryit(4, solve_for, F, a)
        if not gs or len(gs) > 4: continue
        out_ = []
        for G in gs:
            r = s if kind == 0 else 1/s
            if sp.diff(G, s) == 0: continue
            g = nf((r-sp.diff(G, b))/sp.diff(G, s), 1); got = None
            for d in tryit(8, solve1, g, b, s, default=[]) or []:
                for T_, S_ in [(t_.subs(s, P_), P_) for t_ in d.get('ts', [])] or [(u.subs(v_, P_), w.subs(v_, P_)) for u, w, _ in d.get('par', [])] or [(P_, w.subs(b, P_)) for w in d.get('ps', [])]:
                    Z = G.subs({b: T_, s: S_}, simultaneous=True); got = (got or [])+[(T_, Z, d.get('phi')) if kind == 0 else (Z, T_, d.get('phi'))]
                if got: break
            if not got: out_ = None; break
            out_ += got
        if out_: return out_
    return None
def by_slope(e):
    """y missing or x missing, not solved for y''"""
    s = sp.Symbol('s_')
    if free(e, y): F, t, z, h = e.subs({p: y, q: s}, simultaneous=True), x, y, {x: x, y: p, s: q}
    elif free(e, x): F, t, z, h = sp.expand(e.subs({q: s*p}, simultaneous=True)).subs({y: x, p: y}, simultaneous=True), x, y, {x: y, y: p, s: q/p}
    else: return []
    r = slope1(F, t, z, s); say('slope', r)
    if not r: return []
    sols = []
    for T_, Z, phi in r:
        J = tryit(6, INT, nf(Z*sp.diff(T_, P_), 1) if free(e, y) else nf(sp.diff(T_, P_)/Z, 1), P_)
        if J is None: return []
        hh = [C1-phi.subs(h, simultaneous=True)] if phi is not None else []
        sols.append({'kind': 'parametric', 'x': T_, 'y': J+C2, 'hint': hh} if free(e, y) else {'kind': 'parametric', 'x': J+C2, 'y': T_, 'hint': hh})
    return sols

def algebraic(w):
    """replace x or y by a kernel so that the equation becomes rational"""
    kx, ky = kernels(w); o = []
    for v, ks in ((y, ky), (x, kx)):
        c = set()
        for k in ks:
            if isinstance(k, sp.exp):
                a = sp.diff(k.args[0], v)
                if not a.has(v): c.add(sp.exp(abs(a)*v) if a.is_number else k)
            elif isinstance(k, sp.log) and not sp.diff(k.args[0], v, 2).has(v): c.add(k)
            elif k.is_Pow and k.base == v: c.add(k)
        for g in sorted(c, key=str)[:2]:
            if v == y: o.append((g, (x, g, lambda g=g: change_y(w, g))))
            else: o.append((g, (g, y, lambda g=g: change_x(w, g))))
    return o

def pick2(a, vs):
    from .first import pick
    for v in vs: a = pick(a, v) if a is not None and a.has(v) else a
    return a
