"""Keeps one solver process alive and ends it when it does not answer in time.

    s = Solver(); s.ask("y' = y", start=["y(0) = 1"], seconds=20, steps=True) -> dict (see docs/AGENTS.md); s.close()
The solver works in a process of its own because some library calls cannot be interrupted from inside. One question at a time (a lock)."""
import json
import os
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRACE, START, MEMORY = 3.0, 60.0, 4 << 30


def serve():
    """the solver process: a JSON question on each line of standard input, a JSON answer on each line of the first standard output"""
    out = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)                                               # nothing that a library prints may mix with the answers
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    except (ImportError, ValueError, OSError):
        pass
    sys.path.insert(0, ROOT)
    import plugback.browser
    plugback.browser._solve().load()
    from plugback.steps.ask import ask
    out.write('ready\n')
    out.flush()
    for line in sys.stdin:
        q = json.loads(line)
        try:
            r = ask(q['text'], q.get('start'), q['seconds'], q['steps'])
        except MemoryError:
            r = {'status': 'broken', 'why': 'The solver ran out of memory (4 GB).'}
        except Exception as e:                                  # the next question must still find a solver
            r = {'status': 'broken', 'why': 'The solver stopped with an error: %s: %s' % (type(e).__name__, str(e)[:200])}
        out.write(json.dumps(r) + '\n')
        out.flush()


class Solver:
    def __init__(self):
        self.p, self.lock = None, threading.Lock()

    def _start(self):
        self.p = subprocess.Popen([sys.executable, os.path.abspath(__file__)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        if self._line(START) != 'ready':
            self.close()
            raise RuntimeError('The solver could not start. Are the packages that it needs installed (pip install sympy mpmath python-flint numpy)?')

    def _line(self, seconds):
        """one line, or None when the time is over or the process has ended"""
        box, p = [], self.p
        t = threading.Thread(target=lambda: box.append(p.stdout.readline()), daemon=True)
        t.start()
        t.join(seconds)
        return box[0].rstrip('\n') if box and box[0] else None

    def close(self):
        p, self.p = self.p, None
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (OSError, AttributeError):
            p.kill()
        p.wait()
        for f in (p.stdin, p.stdout):
            try:
                f.close()
            except OSError:
                pass

    def ask(self, text, start=None, seconds=30.0, steps=True):
        with self.lock:
            t = time.time()
            if self.p is None or self.p.poll() is not None:
                self.close()
                self._start()
            t1 = time.time()
            try:
                self.p.stdin.write(json.dumps({'text': text, 'start': start, 'seconds': seconds, 'steps': steps}) + '\n')
                self.p.stdin.flush()
                line = self._line(seconds + GRACE)
            except (BrokenPipeError, OSError):
                line = None
            if line is None:
                died = self.p.poll() is not None
                self.close()
                r = {'status': 'broken', 'why': 'The solver process died (perhaps out of memory).'} if died else {'status': 'stopped', 'why': 'No answer within %g s. The calculation could not be interrupted, so the solver process was ended.' % seconds}
            else:
                r = json.loads(line)
            return tidy(r, time.time() - t1, t1 - t)


def steps_of(r, o):
    m, s = r.get('method') or {}, r.get('steps')
    if m:
        o['method'] = m.get('name', '') + ('. ' + m['say'] if m.get('say') else '')
    if s:
        o['steps_complete'] = s['full']
        if s['full']:
            o['steps'] = [{'text': q['say'], 'tex': q['lines']} for q in s['list']]


def tidy(r, seconds, starting):
    """the answer of plugback/steps/ask.py in the form that docs/AGENTS.md describes"""
    o = {'status': {'answer': 'answered', 'none': 'no_answer', 'diverges': 'no_finite_value', 'no solution': 'no_solution', 'refused': 'not_understood', 'stopped': 'time_over', 'broken': 'solver_error'}[r['status']]}
    if r.get('why'):
        o['message'] = r['why']
    if r['status'] in ('diverges', 'no solution'):              # a result, though not an answer
        o['message'] = r['say']
        o['checked'] = r['check']['state'] == 'checked'
        if r.get('where'):
            o['where'] = r['where']
        steps_of(r, o)
    if r.get('choices'):                                       # two readings: the texts to choose from
        o['spell_it_so'] = [{'meaning': a, 'problem': b} for a, b in r['choices']]
    if 'input' in r:
        o['understood_as'] = {'tex': r['input']['tex'], 'notes': r['input']['notes'], **({'only_if': r['input']['doubt'], 'other_readings': [{'meaning': a, 'problem': b} for a, b in r['input']['choices']]} if r['input'].get('doubt') else {})}
    if 'answer' in r:
        a = r['answer']
        o['answer'] = {k: a[k] for k in ('form', 'text', 'tex', 'number', 'note') if k in a}
        if a.get('each'):                                       # several solutions through the same start values
            o['answer']['solutions'] = [{'text': s['text'], 'tex': s['tex'], **({'valid_when': s['valid_when']['text']} if 'valid_when' in s else {}), **({'solution_ends': s['exists']['say']} if 'exists' in s else {})} for s in a['each']]
        if a.get('complex'):
            o['answer']['complex'] = True
        if a.get('hint2') or r.get('solved', {}).get('hint2'):
            o['answer']['where_solutions_end'] = a.get('hint2') or r['solved']['hint2']
        if a.get('hint'):
            o['answer']['solver_note'] = a['hint']
        if 'solved' in r:
            s = r['solved']
            o['answer_solved_for_unknown'] = {'text': s['text'], 'tex': s['tex'], **({'valid_when': s['valid_when']['say']} if 'valid_when' in s else {}), **({'solution_ends': s['exists']['say']} if 'exists' in s else {})}
        if a.get('valid_when'):
            o['valid_when'] = {'condition': a['valid_when']['text'], 'tex': a['valid_when']['tex'], 'say': a['valid_when']['say']}
        if a.get('diverges_when'):
            o['no_finite_value_when'] = {'condition': a['diverges_when']['text'], 'tex': a['diverges_when']['tex']}
        if a.get('exists'):
            o['solution_ends'] = {'from': a['exists']['lo'], 'to': a['exists']['hi'], 'say': a['exists']['say']}
        if a.get('unfinished'):
            o['unfinished'] = True
        o['checked'] = r['check']['state'] == 'checked'
        if r['check'].get('upto'):
            o['checked_range'] = {'from': r['check']['upto'][0], 'to': r['check']['upto'][1]}
        if r['check'].get('failed'):
            o['test_failed'] = True
        o['check'] = r['check']['say']
        steps_of(r, o)
    if r.get('tried'):
        o['tried'] = r['tried']
    o['seconds'] = {'answering': round(seconds, 2), 'starting': round(starting, 2)}
    return o


if __name__ == '__main__':
    serve()
