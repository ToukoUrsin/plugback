"""FriCAS (BSD licence) as a separate program, optional: where it is, whether it may be used, and every process that was started.
The old parts keep their own dialogue with it; they all start and stop it here."""
import os
import shutil
import signal
import subprocess

_use = [None]           # None: when found; False: never; text: this program
_live = []
_paused = [0]


def use(what):
    _use[0] = None if what is True else what


class pause:
    """no questions to FriCAS inside this block, not to a running one either"""
    def __init__(self, yes=True):
        self.n = 1 if yes else 0

    def __enter__(self):
        _paused[0] += self.n

    def __exit__(self, *a):
        _paused[0] -= self.n
        return False


def paused():
    return _paused[0] > 0


def find():
    """path of the program, or None"""
    if _use[0] is False or _paused[0]:
        return None
    for c in ([_use[0]] if _use[0] else [os.environ.get('FRICAS'), os.environ.get('FRICAS_BIN'), 'fricas']):
        if not c:
            continue
        for p in (c, os.path.join(c, 'bin', 'fricas'), shutil.which(c)):
            if p and os.path.isfile(p) and os.access(p, os.X_OK):
                return p
    return None


def start(args=('-nosman',), **k):
    """a FriCAS process in a session of its own with pipes, or None"""
    b = find()
    if not b:
        return None
    env = dict(os.environ)
    env.pop('FRICAS', None)
    env['PATH'] = os.path.dirname(os.path.realpath(b)) + ':' + os.path.dirname(b) + ':' + env.get('PATH', '/usr/bin:/bin')
    try:
        p = subprocess.Popen([b, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, start_new_session=True, **{'stderr': subprocess.STDOUT, **k})
    except OSError:
        return None
    _live.append(p)
    return p


def stop(p):
    """the program and everything below it"""
    if p is None:
        return
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    for f in (p.stdin, p.stdout):
        try:
            f.close()
        except (OSError, ValueError, AttributeError):
            pass
    try:
        p.wait(2)
    except subprocess.TimeoutExpired:
        pass
    if p in _live:
        _live.remove(p)


def stop_all():
    _paused[0] = 0
    for p in list(_live):
        stop(p)
