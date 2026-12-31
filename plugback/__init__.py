"""Plugback solves differential equations and integrals and checks each answer by putting it back into the equation.

    import plugback
    plugback.ask("y'' + y = sin(x), y(0) = 1, y'(0) = 0")      ordinary notation -> dict: answer, check, steps (fields: docs/AGENTS.md)
    plugback.solve({...}, seconds)                             a differential equation in the form of docs/SPEC.md -> its solutions or None
    plugback.Solver()                                          the same as ask, in a process of its own that is ended when it hangs
SPEC in the comments of this package means docs/SPEC.md."""
from .solve import solve  # noqa: F401

__version__ = '0.1.0'


def ask(problem, start=None, seconds=30.0, steps=True):
    """problem: text in ordinary notation, or a dict in the form of docs/SPEC.md section 2; start: further start values, such as ["y(0) = 1"].
    Runs in this process. Its time limit can be late when a library call cannot be interrupted, and in a thread that is not the main one; Solver has neither fault."""
    import time
    from .agent.run import tidy
    from .steps.ask import ask as whole
    t = time.time()
    r = whole(problem, start, float(seconds), steps)
    return tidy(r, time.time() - t, 0.0)


def __getattr__(name):
    if name == 'Solver':
        from .agent.run import Solver
        return Solver
    raise AttributeError(name)
