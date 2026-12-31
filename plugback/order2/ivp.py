"""Starting values for nonlinear equations of order two and more: constants from the general solution, then the branch through the point."""
import re, random
import sympy as sp
import mpmath as mp
from .tools import *
from ..check import total
from .main import say
from .first import lamb

def read(conds, fn, ren, n):
    """(x0, [y0, y0', ..]) or None"""
    v = {}; x0 = None
    for c in conds:
        m = re.match(r'\s*(?:D(\d*)\((\w+)\)|(\w+))\((.*?)\)\s*=\s*(.*)$', c)
        if not m: return None
        k = int(m.group(1) or 1) if m.group(2) else 0; a = parse(m.group(4)).subs(ren)
        if x0 is not None and sp.simplify(a-x0) != 0: return None
        x0 = a; v[k] = parse(m.group(5)).subs(ren)
    return (x0, [v[k] for k in range(n)]) if set(v) == set(range(n)) else None

def impose(A, sols, x0, y0):
    """particular solutions as expressions y(x), tested"""
    n = A.n; at = {x: x0, **{Y[k]: y0[k] for k in range(n)}}; C = CC[:n]; res = []
    for S in sols:
        if S['kind'] == 'parametric': continue
        R = y-S['y'] if S['kind'] == 'explicit' else S['relation']
        L = [h for h in S.get('hint', [])]; vals = [{}]
        eqs = L+total(R, n)[:n]
        for e in eqs:                                       # one constant after the other
            new = []
            for v in vals:
                f = e.subs(v); un = [c for c in C if f.has(c) and c not in v]
                if len(un) != 1: new.append(v); continue
                g = tryit(3, lambda: sp.simplify(f.subs(at)))
                if g is None or g.has(sp.nan, sp.zoo, sp.oo): new.append(v); continue
                r = tryit(4, solve_for, g, un[0]) or []
                new += [{**v, un[0]: nf(t, 1)} for t in r] or [v]
            vals = new[:6]
        for v in vals:
            if len(v) < n: continue
            r = nf(R.subs(v), 2)
            ys = [S['y'].subs(v)] if S['kind'] == 'explicit' else tryit(3, solve_for, sp.numer(sp.together(r)), y) or tryit(2, solve_for, sp.expand_log(r, force=True), y) or []
            for e in [b for a in ys for b in lamb(a)]:
                e = nf(e, 2); say('try', e)
                if tryit(12, holds, A, e, x0, y0, default=False): return [{'kind': 'explicit', 'y': e}]
            if S['kind'] == 'implicit' and tryit(8, follows, A, r, x0, y0, default=False): res.append({'kind': 'implicit', 'relation': r})
    return res[:1] or None

def follows(A, R, x0, y0):
    """the curve R(x, y) = 0 through the starting point, traced to both sides by Newton's method: starting values and equation"""
    n, ps, rng = A.n, A.params, random.Random(3)
    L = total(R, n); Ry = sp.diff(R, y)
    if Ry == 0 or R.free_symbols & set(CC): return False
    F, D = lam([x, y]+ps, [R, Ry]), [lam([x]+Y[:k]+ps, [L[k].subs(Y[k], 0), Ry]) for k in range(1, n+1)]
    E, X = lam([x]+Y[:n+1]+ps, A.e), lam(ps, [x0]+list(y0))
    for i in range(3 if ps else 1):
        pv = [abs(rnd(rng)) if A.assume.get(str(c)) == 'positive' else rnd(rng) for c in ps]
        mp.mp.dps = 50; x_, *y_ = [mp.mpmathify(t) for t in X(*pv)]
        for sg in (1, -1):
            v = y_[0]; good = 0
            for j, h in enumerate(('1e-40', '1e-9', '1e-7', '1e-5', '1e-4', '1e-3', '.004', '.015', '.05', '.1', '.2', '.3')):      # the curve may end soon
                z = x_+sg*mp.mpf(h)*(1+abs(x_))
                for _ in range(40):
                    a, b = F(z, v, *pv); d = a/b; v -= d if abs(d) < 1+abs(v) else d/abs(d)
                    if abs(v) > 1e6: return False            # exp(v) would not fit into memory
                    if abs(d) < mp.mpf(10)**-42*(1+abs(v)): break
                else: break
                if abs(mp.im(v)) > mp.mpf(10)**-30*(1+abs(v)): break
                c = [v]
                for k in range(n):
                    a, b = D[k](z, *c, *pv); c.append(-a/b)
                if j == 0 and any(abs(s-t) > mp.mpf(10)**-18*(1+abs(t)) for s, t in zip(c, y_)): return False
                if abs(E(z, *c, *pv)) > mp.mpf(10)**-25*(1+max(abs(t) for t in c))**3: return False
                good += 1
            if good < 4: return False
    return True

def holds(A, e, x0, y0):
    """equation near x0 on both sides, and the starting values"""
    n = A.n; rng = random.Random(3); ps = A.params; a = [x]+ps; d = [e]
    for k in range(n): d.append(sp.diff(d[-1], x))
    F = lam(a, d); E = lam([x]+Y[:n+1]+ps, A.e); X = lam(ps, [x0]+list(y0)); good = 0
    if any(t.has(sp.Derivative, sp.Subs) for t in d): return False
    for i in range(40):
        pv = []
        for c in ps:
            v = rnd(rng); s = A.assume.get(str(c), ''); pv.append(abs(v) if s == 'positive' else v)
        mp.mp.dps = 60; x_, *y_ = [mp.mpmathify(t) for t in X(*pv)]
        for h in (mp.mpf('1e-40'), -mp.mpf('1e-40')):
            v = F(x_+h, *pv)
            if any(abs(v[k]-y_[k]) > mp.mpf(10)**-18*(1+abs(y_[k])) for k in range(n)): return False
        for h in [rng.uniform(-.3, .3)*(1+abs(float(x_)))*10**rng.uniform(-2, 0) for _ in range(4)]:
            v = F(x_+mp.mpf(h), *pv); r = E(x_+mp.mpf(h), *v, *pv)
            if mp.im(v[0]) and abs(mp.im(v[0])) > 1e-40: continue               # beyond a branch point
            if abs(r) > mp.mpf(10)**-28*(1+max(abs(t) for t in v)): return False
            good += 1
        if good >= 16: return True
    return good >= 6
