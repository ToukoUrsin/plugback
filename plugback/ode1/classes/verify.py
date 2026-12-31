"""Own test of an answer Phi(x,y) = C1 for y' = f: Phi_x + Phi_y f = 0 at random real points of every region, 40 digits."""
import random
from ...signs import sign as balanced
import sympy as sp, mpmath as mp
from .evalnum import lam, ellipf
from sympy.core.function import AppliedUndef

def concrete(e, rnd_id=0, names=None):
    """arbitrary functions -> fixed smooth functions, for testing only"""
    fs = {a.func for a in e.atoms(AppliedUndef)} if names is None else names
    if not fs: return e
    z = sp.Dummy('z')
    bank = [lambda *t: 1 + sum((i + 1) * u for i, u in enumerate(t)) / 3 + sum(t) ** 2 / 7,
            lambda *t: 2 + sum(t) / 5 - sum(t) ** 2 / 11, lambda *t: 1 + sum(t) ** 2 / 3, lambda *t: sum(t) / 2 + sp.Rational(5, 3)]
    if rnd_id: bank = [lambda *t: -1 - sum(t) ** 2 / 9 - sum(t) / 3, lambda *t: sum(t) ** 2 / 4 - 2, lambda *t: -sum(t) + sp.Rational(7, 5), lambda *t: 2 - sum(t) ** 2 / 5]
    for i, f in enumerate(sorted(fs, key=str)):
        b = bank[(i + rnd_id) % len(bank)]
        e = e.replace(f, lambda *t, b=b: b(*t))
    return e.doit()

def real_somewhere(f, x, y, assume=None, n=160):
    """False when f is not real at any sampled real point (then this branch of y' is never asked for)"""
    g = concrete(f)
    if g.has(sp.Integral, sp.Derivative, sp.Subs): return True
    pars = sorted(g.free_symbols - {x, y}, key=str); G = lam(g, [x, y] + pars); rnd = random.Random(11); fin = 0
    for i in range(n):
        s = [0.5, 2, 6, 20][i % 4]
        a = [mp.mpf(rnd.uniform(-s, s)) for _ in range(2)] + [mp.mpf(rnd.uniform(0.1, 3)) * (1 if (assume or {}).get(str(p)) == 'positive' or rnd.random() < 0.6 else -1) for p in pars]
        try: v = G(*a)
        except Exception: continue
        if not mp.isfinite(v): continue
        fin += 1
        if abs(mp.im(v)) <= 1e-12 * abs(v): return True
    return fin == 0

def check(Phi, f, x, y, *a, **k):
    r = check1(Phi, f, x, y, *a, **k)
    if r is True and f.atoms(AppliedUndef) and not k.get('rid'):
        k['rid'] = 1
        r2 = check1(Phi, f, x, y, *a, **k)
        return False if r2 is False else True
    return r

def check1(Phi, f, x, y, assume=None, npts=40, dps=40, seed=1, debug=False, only=None, rid=0):
    """True / False / None (too few points)"""
    if Phi is None or Phi.has(sp.nan, sp.zoo, sp.oo): return False
    hasint = Phi.has(sp.Integral)
    names = {a.func for a in Phi.atoms(AppliedUndef) | f.atoms(AppliedUndef)}
    if Phi.atoms(AppliedUndef) or f.atoms(AppliedUndef):
        if hasint:
            # derivative of the unevaluated integral is symbolic
            dx = sp.diff(Phi, x); dy = sp.diff(Phi, y)
            dx = concrete(dx, rid, names); dy = concrete(dy, rid, names); g = concrete(f, rid, names)
        else:
            P = concrete(Phi, rid, names); g = concrete(f, rid, names); dx = sp.diff(P, x); dy = sp.diff(P, y)
    else:
        if hasint: return False
        dx = sp.diff(Phi, x); dy = sp.diff(Phi, y); g = f
    if any(e.has(sp.Integral, sp.Derivative, sp.Subs) for e in (dx, dy, g)): return None
    pars = sorted((dx.free_symbols | dy.free_symbols | g.free_symbols) - {x, y}, key=str)
    A = lam(dx, [x, y] + pars); B = lam(dy, [x, y] + pars); G = lam(g, [x, y] + pars)
    rnd = random.Random(seed)
    good = 0; quad = {}; bad = 0; tried = 0; hole = 0; lost = 0
    sizes = [(1, 1), (3, 3), (0.4, 2), (2, 0.4), (8, 8), (20, 3), (3, 20)]
    draws = [None]
    if pars:
        draws = []
        for k in range(4):
            dr = []
            for j, s in enumerate(pars):
                v = mp.mpf(rnd.randint(150, 3000)) / 1009
                sg = balanced(k, j)
                if s.is_positive or (assume or {}).get(str(s)) == 'positive': sg = 1
                if k == 0: sg = 1
                dr.append(v * sg)
            draws.append(dr)
    if Phi.has(ellipf): npts = 140
    need = npts
    with mp.workdps(dps):
        for it in range(npts * 5):
            tried += 1
            sx, sy = sizes[it % len(sizes)]
            q = (it // len(sizes) + it) % 4 if only is None else only
            x0 = mp.mpf(rnd.uniform(0.03, 1) * sx) * (1 if q in (0, 1) else -1)
            y0 = mp.mpf(rnd.uniform(0.03, 1) * sy) * (1 if q in (0, 2) else -1)
            pv = draws[it % len(draws)] or []
            try:
                fv = G(x0, y0, *pv)
                if not mp.isfinite(fv): continue
                if abs(mp.im(fv)) > mp.mpf(10) ** (-dps + 8) * abs(fv): continue
            except Exception: continue
            fv = mp.re(fv)
            try:
                a = A(x0, y0, *pv); b = B(x0, y0, *pv)
            except (ZeroDivisionError, OverflowError): hole += 1; continue
            except Exception as ex:
                if debug: print('eval', type(ex), ex)
                bad += 1
                if bad > 6 and good < 3: return False
                continue
            if not (mp.isfinite(a) and mp.isfinite(b)): hole += 1; continue
            r = a + b * fv; m = abs(a) + abs(b * fv)
            if m != 0 and abs(r) <= m * mp.mpf(10) ** (-dps + 14):
                good += 1; quad[q] = quad.get(q, 0) + 1
            else:
                ok = False; seen = None
                last = abs(r / m) if m != 0 else mp.mpf(1)
                for d2 in (2 * dps, 5 * dps, 12 * dps, 25 * dps):
                    with mp.workdps(d2):
                        try:
                            fv = mp.re(G(x0, y0, *pv)); a = A(x0, y0, *pv); b = B(x0, y0, *pv)
                            r = a + b * fv; m = abs(a) + abs(b * fv)
                            if m == 0: last = mp.mpf(10); continue
                            if abs(r) <= m * mp.mpf(10) ** (-dps + 14): ok = True; break
                            new = abs(r / m)
                            # the same derivatives twice: a real difference, not lost digits
                            if seen and all(abs(u - w) <= mp.mpf(10) ** -12 * abs(u) for u, w in zip((a, b), seen)): break
                            last = new; seen = (a, b)
                        except Exception: break
                if ok: good += 1; quad[q] = quad.get(q, 0) + 1; continue
                # exp(exp(20)) and the like: no digit is right at any affordable precision, the point does not count
                try:
                    vals = []
                    for d2 in (6 * dps, 14 * dps):
                        with mp.workdps(d2): vals.append((mp.re(G(x0, y0, *pv)), A(x0, y0, *pv), B(x0, y0, *pv)))
                    if any(abs(u - v) > mp.mpf(10) ** -15 * (abs(u) + abs(v)) for u, v in zip(*vals)) or vals[1][1] == 0 or vals[1][2] == 0: lost += 1; continue
                except Exception: lost += 1; continue
                if debug: print('fail', x0, y0, pv, mp.nstr(last, 5))
                return False
            if hole > 3 and hole > good: return False
            if good >= need and (len(quad) == 4 or only is not None and good >= 10): return True
    if debug: print('good', good, quad, 'bad', bad)
    if only is not None and good + bad == 0: return 'empty'
    return True if good >= (6 if only is None else 4) and bad == 0 else None
