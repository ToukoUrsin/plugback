"""Tools for start values (../start.py): y isolated from the first integral through (x0, y0), and the test of an explicit answer.
Logarithms with commensurable coefficients are joined (Ince, ch. 2)."""
import random
import sympy as sp
import mpmath as mp
from sympy import S
from .core import *
from .integ import clean_exp
from .explicit import isolate, simp
from . import implicit as im

def candidates(I, x, y, x0, y0):
    """expressions y(x) with I(x, y) = I(x0, y0)"""
    I = sp.expand(I)
    K = I.subs({x: x0, y: y0}, simultaneous=True)
    out = []
    if K.has(sp.nan, sp.zoo, sp.oo): return out
    w = attempt(lambda: isolate(I, y, K), 2)
    if w is not None: out += [w]
    logs, rest = [], S.Zero
    ok = True
    for t in sp.Add.make_args(sp.expand(sp.expand_log(I, force=True))):
        if not t.has(y): rest += t; continue
        c, l = t.as_independent(y, as_Add=False)
        if isinstance(l, sp.log): logs.append((c, l.args[0]))
        elif not logs or True: ok = False if not isinstance(l, sp.log) else ok
    if logs and ok:
        c0 = logs[0][0]
        r = [sp.nsimplify(sp.cancel(c/c0)) for c, _ in logs]
        if all(q.is_Rational for q in r):
            m = sp.ilcm(*[q.q for q in r])
            E = sp.Mul(*[p**(q*m) for q, (_, p) in zip(r, logs)])
            g = clean_exp(sp.exp(sp.expand(rest*m/c0)))
            k = simp(E.subs({x: x0, y: y0}, simultaneous=True)*g.subs(x, x0))
            out += attempt(lambda: im.poly_solve(sp.together(E*g - k), y), 5) or []
    if I.has(y) and not logs:
        out += attempt(lambda: im.poly_solve(I - K, y), 5) or []
    return out

def joined(I, x, y):
    """I = sum c_i log p_i + r(x) with commensurable c_i -> prod p_i^(m c_i/c_1) exp(m r/c_1), constant where I is"""
    logs, rest = [], S.Zero
    for t in sp.Add.make_args(sp.expand(sp.expand_log(sp.expand(I), force=True))):
        c, l = t.as_independent(x, y, as_Add=False)
        if isinstance(l, sp.log): logs.append((c, l.args[0]))
        else: rest += t
    if not logs: return None
    c0 = logs[0][0]
    r = [sp.nsimplify(sp.cancel(c/c0)) for c, _ in logs]
    if not all(q.is_Rational for q in r) or max(q.q for q in r) > 12: return None
    m = sp.ilcm(*[q.q for q in r])
    if any(abs(q*m) > 12 for q in r): return None
    return sp.Mul(*[p**(q*m) for q, (_, p) in zip(r, logs)])*clean_exp(sp.exp(sp.expand(rest*m/c0)))

def good(F, x, y, p, e, x0, y0):
    """e(x0) = y0 and the equation holds at every real point near x0 where e is real"""
    d = e.diff(x)
    with mp.workdps(60):
        syms = order(F.free_symbols - {x, y, p})
        rnd = random.Random(4)
        for draw in range(2 if syms else 1):
            par = {s: mp.mpf(rnd.randrange(10**6, 3*10**6))/10**6*rnd.choice((1, -1)) for s in syms}
            a = val(sp.sympify(x0), par); b = val(sp.sympify(y0), par)
            v = val(e, {**par, x: a + mp.mpf(10)**-45})
            if abs(v - b) > mp.mpf(10)**-35*(1 + abs(b)): return False
            n = 0
            for sg in (1, -1):
                last = None
                for k in range(1, 40):
                    X = a + sg*mp.mpf(k)*mp.mpf('0.0773')
                    env = {**par, x: X}
                    try:
                        Y, Q = val(e, env), val(d, env)
                        if any(isinstance(z, mp.mpc) and abs(z.imag) > mp.mpf(10)**-30*(1 + abs(z)) for z in (Y, Q)): break
                        env.update({y: mp.re(Y), p: mp.re(Q)})
                        r = val(F, env)
                    except im.NUM: break
                    if not is_zero(r, im.mag(F, env), 30): return False
                    n += 1
            if n < 8: return False
    return True
