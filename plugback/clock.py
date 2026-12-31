"""Time limits for the whole package: one stack of deadlines, one timer.

    with clock.limit(sec):  body        raises Timeout inside the body after sec seconds, or earlier when a frame around it is over
    clock.Clock(sec)                    a deadline that is only asked: left(), over(), check(); calling it gives over()

Three ways to ring (the first that works is taken):
  signals   SIGALRM, in the main thread of a normal Python
  a host    use(arm): the page or worker calls ring() when arm(sec) has run down (Pyodide: through the interrupt buffer)
  polling   nothing rings; code that calls check() or left() still stops
A ring that library code swallows comes again after half a second."""
import signal
import sys
import time


class Timeout(Exception):
    """a limit inside a method is over"""


class Stop(BaseException):
    """the share of time of a whole part is over; no "except Exception" on the way may hold it"""


TICK = 0.5
EARLY = 0.005
_stack = []             # open frames, outermost first
_host = [None]          # arm(sec) of a host; sec = 0 switches the timer off
_old = [None]


def use(arm):
    """a host without signals gives its own timer"""
    _host[0] = arm


def _signals():
    return _host[0] is None and hasattr(signal, 'setitimer') and hasattr(signal, 'SIGALRM')


def _set(sec):
    if _host[0] is not None:
        _host[0](sec)
    elif hasattr(signal, 'setitimer'):
        try:
            signal.setitimer(signal.ITIMER_REAL, sec, TICK if sec else 0)
        except ValueError:
            pass


def _arm():
    _set(max(0.001, _stack[-1].end - time.time()) if _stack else 0)


def ring(*_):
    """the timer has run down: raise for the outermost frame that is over"""
    if not _stack:
        return
    now = time.time()
    if now < _stack[-1].end - EARLY:
        return _arm()
    if _host[0] is not None:
        _set(TICK)
    first = max([i for i, f in enumerate(_stack) if f.shield] or [0])
    for i, f in enumerate(_stack):
        if now >= f.end - EARLY and (i >= first or not issubclass(f.exc, Exception)):
            raise f.exc()


class limit:
    """exc: what is raised; shield: ordinary limits outside this frame do not raise inside it (their time still counts)"""
    exc = Timeout

    def __init__(self, sec, exc=None, shield=False):
        self.sec, self.shield = sec, shield
        if exc is not None:
            self.exc = exc

    def __enter__(self):
        self.end = time.time() + self.sec
        if _stack:
            self.end = min(self.end, _stack[-1].end)
        elif _signals():
            try:
                _old[0] = signal.signal(signal.SIGALRM, ring)
            except ValueError:          # not the main thread
                _old[0] = None
        self.at = len(_stack)
        _stack.append(self)
        _arm()
        return self

    def __exit__(self, t, v, tb):
        del _stack[self.at:]
        _arm()
        if not _stack and _old[0] is not None:
            signal.signal(signal.SIGALRM, _old[0])
            _old[0] = None
        return False


def limiter(name):
    """a limit class with an exception class of its own"""
    return type('limit', (limit,), {'exc': name})


def top():
    """end of the innermost open frame, or None"""
    return _stack[-1].end if _stack else None


def check():
    """for code that no timer can reach: raises when a frame is over"""
    if _stack and time.time() >= _stack[-1].end - EARLY:
        ring()


class Clock:
    def __init__(self, seconds):
        self.end = time.time() + seconds

    def left(self):
        return self.end - time.time()

    def over(self):
        return time.time() > self.end

    __call__ = over

    def check(self):
        if self.over():
            raise Timeout()

    def limit(self, sec=None, exc=None):
        return limit(self.left() if sec is None else min(sec, self.left()), exc)


def seconds(c, default=8.0):
    """a Clock, a number or None -> seconds left"""
    return default if c is None else c.left() if hasattr(c, 'left') else float(c)


class depth:
    """room for n nested calls from here on"""
    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self.old = sys.getrecursionlimit()
        f, k = sys._getframe(), 0
        while f is not None:
            f, k = f.f_back, k + 1
        sys.setrecursionlimit(k + self.n)

    def __exit__(self, *a):
        try:
            sys.setrecursionlimit(self.old)
        except RecursionError:
            pass
        return False
