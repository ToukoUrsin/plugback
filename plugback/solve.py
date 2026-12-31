"""solve(problem, seconds, options) -> answer or None: asks the parts in a fixed order, in this process, and keeps a trace.

problem   one bare statement of SPEC section 2 (dict)
answer    {"solutions": [...]} of SPEC section 3
options   fricas   True: used when found (default); False: never; a path: this program
          integ    which integrator the parts get, see plugback/integ/__init__.py; auto (default): old with FriCAS, shared without
          parts    names of the parts to ask, in this order
          trace    a list that receives one line for every part asked: {"part", "result", "seconds", "share", "note"}
A caller that must not wait for one long library call (flint cannot be interrupted) runs this in a process or worker that it can end."""
import importlib
import json
import re
import sys
import time

import mpmath

from . import clock, finish, follow, fricas, integ, repair, steady, stepwise

PARTS = {'linear': 'plugback.linear.solve', 'order2': 'plugback.order2.solve', 'symmetry': 'plugback.ode1.symmetry.solve', 'classes': 'plugback.ode1.classes.solve'}
DEPTH = {'order2': 6000}
DEFAULTS = {'fricas': True, 'integ': 'auto', 'parts': tuple(PARTS), 'trace': None, '_no': ()}


def part(name):
    return importlib.import_module(PARTS[name])


def load():
    """imports everything now (a server or a page does this once)"""
    for n in PARTS:
        part(n)


def owners(names, problem):
    """parts that can own this problem: symmetry and classes know first order only, order2 the rest; linear looks at everything"""
    high = part('order2').mine(problem)
    return [n for n in names if n == 'linear' or (n == 'order2') == high]


def one(name, problem, share, log):
    """(answer or None, note)"""
    m = part(name)
    m.reset()
    integ.begin(problem.get('assume'))
    try:
        with clock.limit(share, clock.Stop), clock.depth(DEPTH.get(name, 1000)), mpmath.workdps(15):
            r = m.run(json.loads(json.dumps(problem)), share, log)
            if not isinstance(r, dict) or not r.get('solutions'):
                return None, 'none'
            json.dumps(r)
            return {'solutions': r['solutions']}, str(r.get('method') or '')
    except clock.Stop:
        return None, 'time over'
    except (Exception, clock.Timeout) as e:
        return None, 'error %s: %s' % (type(e).__name__, str(e)[:150])
    except BaseException as e:
        if isinstance(e, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            raise
        return None, 'error %s' % type(e).__name__
    finally:
        fricas.stop_all()


def solve(problem, seconds=57.0, options=None):
    """the answer, looked over once more when it has start values (finish.py); the parts of the engine that ask for a smaller problem get it as it is"""
    t = time.time()
    a = _solve(problem, seconds, options)
    if a and problem.get('conditions') and not (options or {}).get('_no'):
        o, log = dict(options or {}), []
        ask = lambda p, s: _solve(p, s, {**o, 'trace': None, '_no': ('finish',)})
        with mpmath.workdps(15):
            b = steady.attempt(lambda: finish.quiet(finish.finish, problem, a, ask, max(2.5, min(12.0, seconds - (time.time() - t))), log), max(3.0, min(14.0, seconds - (time.time() - t))))
        if log and o.get('trace') is not None:
            o['trace'].append({'part': 'finish', 'result': 'answer', 'seconds': 0.0, 'share': 0.0, 'note': '; '.join(log)[:400]})
        a = b or a
    return a


def _solve(problem, seconds, options):
    o = dict(DEFAULTS, **(options or {}))
    bad = set(o) - set(DEFAULTS)
    if bad:
        raise ValueError('unknown options: ' + ', '.join(sorted(bad)))
    trace = o['trace'] if o['trace'] is not None else []
    fricas.use(o['fricas'])
    integ.use(o['integ'] if o['integ'] != 'auto' else 'new+old' if fricas.find() else 'new+shared')
    if sys.modules.get('plugback.linear.ivp'):
        sys.modules['plugback.linear.ivp'].impossible.clear()
    problem = steady.attempt(lambda: stepwise.quiet(stepwise.plain, problem), 2) or problem
    c, names = clock.Clock(seconds), owners(o['parts'], problem)
    start, partial = repair.has_start(problem), []           # partial: answers that are true on a piece around the start
    again = lambda no: lambda p, s: solve(p, s, {**o, 'trace': None, '_no': (*o['_no'], *no)})
    jumps = 'pieces' not in o['_no'] and steady.attempt(lambda: stepwise.here(problem), 3, False)       # piecewise, sign, abs, floor, ..
    if jumps:
        t, log = time.time(), []
        try:
            with mpmath.workdps(15):
                a = steady.attempt(lambda: stepwise.solve(problem, again(['pieces']), c.left() * .75, log), c.left() * .8)
        except stepwise.NoSolution:
            trace.append({'part': 'pieces', 'result': 'no solution', 'seconds': round(time.time() - t, 3), 'share': 0.0, 'note': 'no solution satisfies all the given values'})
            return None
        trace.append({'part': 'pieces', 'result': 'answer' if a else 'none', 'seconds': round(time.time() - t, 3), 'share': 0.0, 'note': '; '.join(map(str, log))[:400]})
        if a:
            return a
    elif start:
        a = steady.attempt(lambda: repair.constant(problem), 4)
        if a:
            trace.append({'part': 'constant', 'result': 'answer', 'seconds': 0.0, 'share': 0.0, 'note': ''})
            return a
    for i, n in enumerate(names):
        if c.left() < 1:
            trace.append({'part': n, 'result': 'not asked', 'seconds': 0.0, 'share': 0.0, 'note': 'no time left'})
            continue
        share, t, log = c.left() / (len(names) - i), time.time(), []
        a, note = one(n, problem, share, log)
        if n == 'linear' and a and start and c.left() > 8 and integ.engine() != 'old':      # an answer that leaves the solution: once more with the other integrators, whose form may hold
            r = follow.along(problem, a['solutions'][0], 5) if len(a['solutions']) == 1 else None
            if r is not None and r.state == 'false' and r.kind != 'start':
                if not repair.gate(problem, a, 6.0, None, partial):
                    was = integ.engine()
                    integ.use('old')
                    b, note2 = one(n, problem, min(share, c.left() * .5), log)
                    integ.use(was)
                    if b and len(b['solutions']) == 1 and follow.along(problem, b['solutions'][0], 6).state == 'true':
                        a, note = b, note2 + ' second integrator'
        if n == 'linear' and not a and sys.modules.get('plugback.linear.ivp') and sys.modules['plugback.linear.ivp'].impossible:
            trace.append({'part': n, 'result': 'no solution', 'seconds': round(time.time() - t, 3), 'share': round(share, 2), 'note': sys.modules['plugback.linear.ivp'].impossible.pop()})
            return None
        trace.append({'part': n, 'result': 'answer' if a else 'none', 'seconds': round(time.time() - t, 3), 'share': round(share, 2),
                      'note': note if a or note != 'none' else '; '.join(str(x)[:120] for x in log[-6:]), **({'integ': integ.faults()} if integ.faults() else {})})
        if a and (start or problem.get('type') == 'system' and problem.get('conditions')):
            t, log = time.time(), []
            a = steady.attempt(lambda: repair.gate(problem, a, max(3.0, min(24.0, c.left() * .7)), log, partial), max(5.0, c.left()))
            trace[-1].update(result='answer' if a else 'false', truth='; '.join(log)[:400], test=round(time.time() - t, 3))
        elif a and problem.get('type') != 'system' and c.left() > 3:
            t, log = time.time(), []
            a = steady.attempt(lambda: repair.general(problem, a, min(6.0, c.left() * .6), log), min(8.0, c.left() * .8), a)
            trace[-1].update(truth='; '.join(log)[:400], test=round(time.time() - t, 3))
        if a:
            return a
    if start and c.left() > 2:
        t, log = time.time(), []
        a = steady.attempt(lambda: repair.by_square(problem, again(['lower']), c.left() / 3, log), c.left() / 2)
        a = a and steady.attempt(lambda: repair.gate(problem, a, max(3.0, c.left() * .7), log), c.left())
        if a or log:
            trace.append({'part': 'square', 'result': 'answer' if a else 'none', 'seconds': round(time.time() - t, 3), 'share': 0.0, 'note': '; '.join(log)[:300]})
        if a:
            return a
    if start and 'lower' not in o['_no'] and c.left() > 2:
        t, log = time.time(), []
        a = steady.attempt(lambda: repair.lower(problem, again(['lower']), c.left() - 1, log), c.left())
        if a or log:
            trace.append({'part': 'lower', 'result': 'answer' if a else 'none', 'seconds': round(time.time() - t, 3), 'share': 0.0, 'note': '; '.join(log)[:300]})
        if a:
            return a
    if partial:
        trace.append({'part': 'piece', 'result': 'answer', 'seconds': 0.0, 'share': 0.0, 'note': '%d answers that hold on a piece' % len(partial)})
        return {'solutions': [max(partial, key=lambda q: q[0])[1]]}
    return None


def main(argv):
    """one JSON problem on standard input (or as the argument); one JSON line back"""
    import argparse
    import contextlib
    ap = argparse.ArgumentParser(prog='python -m plugback.problem', description=main.__doc__)
    ap.add_argument('problem', nargs='?', help='JSON; without it one line is read from standard input')
    ap.add_argument('--seconds', type=float, default=57.0)
    ap.add_argument('--no-fricas', action='store_true')
    ap.add_argument('--integ', default=DEFAULTS['integ'])
    ap.add_argument('--trace', action='store_true', help='also say what was tried')
    z = ap.parse_args(argv)
    p = json.loads(z.problem if z.problem else sys.stdin.readline())
    t = []
    with contextlib.redirect_stdout(sys.stderr):
        a = solve(p, z.seconds, {'fricas': not z.no_fricas, 'integ': z.integ, 'trace': t})
    r = {'status': 'answer', 'result': a} if a else {'status': 'none'}
    if z.trace:
        r['trace'] = t
    print(json.dumps(r))
    return 0
