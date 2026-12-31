"""Text of the answers of this folder; the order of the methods stands in ../solve.py.
explicit.py: canonical coordinates and linear symmetries; darboux.py: Darboux polynomials, integrating factors;
implicit.py: higher degree in y'; integ.py: antiderivatives (own + FriCAS); core.py: language and numerics."""
import time
import sympy as sp
from . import core, integ, explicit
from .core import *
from ...lang import read_symmetry as read_problem, show_symmetry as show
from .integ import FR
from .implicit import C1, T_

def text(sols, P):
    ren = {P.y: '%s(%s)' % (P.fn, P.vn), C1: 'C1', T_: '_p'}
    out = []
    for s in sols:
        if s.kind == 'I':
            r = show(nice(s.e), ren) + ' - C1'
            if s.guard is not None: r = 'piecewise(%s, re(%s) > 0, 1)' % (r, show(s.guard, ren))
            out.append({'kind': 'implicit', 'relation': r})
        elif s.kind == 'R':
            out.append({'kind': 'implicit', 'relation': show(s.e, ren)})
        elif s.kind == 'E':
            out.append({'kind': 'explicit', 'y': show(s.e, ren)})
        else:
            out.append({'kind': 'parametric', 'x': show(s.e[0], ren), 'y': show(s.e[1], ren)})
    return out

def nice(e):
    """integration variables get plain names"""
    ds = sorted({d for d in e.atoms(sp.Dummy)}, key=str)
    e = e.xreplace({})
    k = 0
    for I in list(e.atoms(sp.Integral)):
        for l in I.limits:
            if isinstance(l[0], sp.Dummy):
                k += 1
                e = e.xreplace({l[0]: sp.Symbol('_s%d' % k, real=True)})
    for r in list(e.atoms(rootsum)) + list(e.atoms(rootof)):
        if isinstance(r.args[1], sp.Dummy):
            k += 1
            e = e.xreplace({r.args[1]: sp.Symbol('_t%d' % k, real=True)})
    return e

def clear():
    core._fun.clear(); integ._cache.clear(); FR.p = None; explicit._rat.clear()

def reset():
    pass

def run(problem, seconds, log=None):
    """nothing: the methods of this folder are asked by ../solve.py, which answers behind the door of ../classes/solve.py"""
    return None
