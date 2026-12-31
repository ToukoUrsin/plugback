"""The solver inside a page or a worker (Pyodide): no signals, no programs.

    import plugback.browser
    plugback.browser.start(arm)        arm(sec) must set the interrupt buffer to 2 after sec seconds, arm(0) calls that off
    plugback.browser.ask(text)         one JSON problem -> one JSON line {"status", "result", "trace", "seconds"}
    plugback.browser.read(text)        ordinary notation -> JSON {"tex", "notes", "doubt", "choices"} or {"why", "choices"}; works before start(), without SymPy
    plugback.browser.answer(text, seconds, tell)    the whole of plugback/steps/ask.py; tell(part, JSON) as soon as a part is ready
    plugback.browser.late(name, load)  a package that is fetched only when somebody uses it: load() must put it on the path
A long flint call cannot be interrupted: the page must be able to end the worker and start a new one."""
import json
import signal
import sys
import time
import types

from . import clock


def _solve():
    import importlib
    return importlib.import_module('plugback.solve')


def start(arm):
    clock.use(arm or (lambda seconds: None))                       # without a timer only code that asks the clock stops by itself; the page ends the rest
    if arm is not None:
        signal.signal(signal.SIGINT, clock.ring)
    _solve().load()
    from .integ import front, definite                             # noqa: F401
    from . import follow, repair                                   # noqa: F401
    from .steps import ask as a                                    # noqa: F401
    import sympy.integrals.manualintegrate                         # noqa: F401


def ask(text, seconds=57.0, options=None):
    trace, t = [], time.time()
    r = {'status': 'none'}
    try:
        a = _solve().solve(json.loads(text), seconds, {'fricas': False, **(json.loads(options) if options else {}), 'trace': trace})
        if a:
            r = {'status': 'answer', 'result': a}
    except clock.Timeout:
        pass
    return json.dumps({**r, 'trace': trace, 'seconds': round(time.time() - t, 3)})


def read(text):
    from .steps import read as r
    try:
        q = r.read(text)
        return json.dumps({'tex': q.tex, 'notes': q.notes, 'doubt': q.doubt, 'choices': q.choices})
    except r.Refused as e:
        return json.dumps({'why': str(e), 'choices': e.choices})
    except RecursionError:
        return json.dumps({'why': 'This is nested too deeply.'})


def answer(text, seconds=30.0, tell=None):
    from .steps.ask import ask as whole
    return json.dumps(whole(text, None, float(seconds), True, (lambda part, d: tell(part, json.dumps(d))) if tell else None))


class _Late(types.ModuleType):
    def __init__(self, name, load):
        types.ModuleType.__init__(self, name)
        self.__dict__['_load'] = load

    def __getattr__(self, k):
        if k.startswith('__'):
            raise AttributeError(k)
        import importlib
        n = self.__name__
        if sys.modules.get(n) is self:
            del sys.modules[n]
            self.__dict__['_load']()
            importlib.invalidate_caches()
        return getattr(importlib.import_module(n), k)


def late(name, load):
    sys.modules[name] = _Late(name, load)
