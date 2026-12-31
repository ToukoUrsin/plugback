"""The methods of classes/ for a right side f(x, y) written in the names of symmetry/ (real symbols), and back."""
import sympy as sp

from .. import lang
from .classes import solve as C
from .symmetry.core import left


def native(f, x, y):
    """(f in the names of classes/, names to go back)"""
    m = {s: sp.Symbol('par_' + s.name if s.name in ('x', 'y') else s.name) for s in f.free_symbols - {x, y}}
    m.update({x: C.X, y: C.Y})
    return lang.translate(f, 'classes').xreplace(m), {v: k for k, v in m.items()}


def integral(f, x, y, how=None, sec=12):
    """a first integral from classes/ in the names of symmetry/, or None"""
    if any(isinstance(a, sp.Dummy) for a in f.free_symbols - {x, y}):
        return None
    g, back = native(f, x, y)
    B = C.Branch(g, {}, min(sec, left()))
    Phi = (how or (lambda b: b.view(g, C.X, C.Y, False)))(B)
    return None if Phi is None else lang.translate(Phi, 'symmetry').xreplace(back)
