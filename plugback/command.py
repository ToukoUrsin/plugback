"""The command: plugback "y'' + y = sin(x), y(0) = 1, y'(0) = 0" prints the answer and what was tested, as text. With --json as the first word everything as JSON,
for programs (agent/solve.py, fields in docs/AGENTS.md)."""
import argparse
import sys

from .agent import solve
from .agent.run import Solver

EXAMPLES = '''examples:
  plugback "y'' + y = sin(x), y(0) = 1, y'(0) = 0"
  plugback "x' = x + 2y, y' = 2x + y"
  plugback "int x*exp(x) dx" --steps
  plugback "int_0^1 x^2 dx"
exit code: 0 checked result (also "no finite value" and "no solution"), 1 result not checked, 2 no answer, 3 not understood, 4 time over or solver error'''


def plain(s):
    """a sentence with formulas between $ signs, without the signs"""
    return s.replace('$', '')


def show(r, steps=False):
    """the lines that a person reads"""
    out = [plain(s) for s in r.get('understood_as', {}).get('notes', [])]
    out = ['Read as: ' + ' '.join(out), ''] if out else []
    if r.get('understood_as', {}).get('only_if'):
        out[-1:] = [plain(r['understood_as']['only_if'])] + ['For %s write: %s' % (plain(c['meaning']), c['problem']) for c in r['understood_as'].get('other_readings', [])] + ['']
    a = r.get('answer')
    if a:
        many = a.get('solutions')
        if many:
            for s in many:
                t = s['text'] if isinstance(s['text'], str) else ', '.join(s['text'])
                out.append('  ' + t + ('    (for %s)' % s['valid_when'] if s.get('valid_when') else ''))
                if s.get('solution_ends'):
                    out.append('    ' + plain(s['solution_ends']))
        else:
            out += ['  ' + s + (' + C' if a['form'] == 'antiderivative' else '') for s in a['text']]
        if a.get('number') and a['number'] not in a['text']:
            out.append('  = ' + str(a['number']))
        out += ['', *[plain(a[k]) for k in ('note', 'where_solutions_end', 'solver_note') if a.get(k)]]
        if r.get('valid_when'):
            out.append(plain(r['valid_when']['say']))
        if r.get('solution_ends'):
            z = r['solution_ends']
            out.append('The solution through this start value exists only' + (' from %s' % z['from'] if z.get('from') else '') + (' to %s' % z['to'] if z.get('to') else '') + '.')
        if r.get('no_finite_value_when'):
            out.append('No finite value for ' + r['no_finite_value_when']['condition'] + '.')
        if r.get('unfinished'):
            out.append('An integral is left that was not solved.')
        out.append(('Checked: ' if r['checked'] else 'A TEST SPEAKS AGAINST THIS ANSWER: ' if r.get('test_failed') else 'NOT CHECKED: ') + plain(r['check']))
        if r.get('checked_range'):
            out.append('Tested only from %s to %s.' % (r['checked_range']['from'], r['checked_range']['to']))
    else:
        out.append(plain(r.get('message', r['status'])))
        if 'checked' in r and not r['checked']:
            out.append('NOT CHECKED.')
        out += ['For %s write: %s' % (plain(c['meaning']), c['problem']) for c in r.get('spell_it_so', [])]
        out += ['Tried: ' + s for s in r.get('tried', [])]
    if steps and r.get('method'):
        out += ['', 'Method: ' + plain(r['method'])]
        for i, s in enumerate(r.get('steps', []), 1):
            out += ['', '%d. %s' % (i, plain(s['text']))] + ['     ' + t for t in ([s['tex']] if isinstance(s['tex'], str) else s['tex'])]
        if not r.get('steps'):
            out.append('There are no steps to show for this one.')
    while '' in out and out[-1] == '':
        out.pop()
    return '\n'.join(out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--json']:
        return solve.main(argv[1:])
    ap = argparse.ArgumentParser(prog='plugback', description='Solves a differential equation, a system or an integral and checks the answer.', epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('text', help='the equation or integral in ordinary notation; "-" reads standard input')
    ap.add_argument('--start', action='append', help='a start value such as "y(0) = 1"; may be given several times')
    ap.add_argument('--seconds', type=float, default=30.0, help='time limit, 1 to 120 (default 30)')
    ap.add_argument('--steps', action='store_true', help='also show the steps, formulas in TeX')
    ap.add_argument('--json', action='store_true', help='as the first word: everything as JSON, see plugback --json --help')
    a = ap.parse_args(argv)
    if a.json:
        ap.error('--json must be the first word')
    if not 1 <= a.seconds <= 120:
        ap.error('--seconds must lie between 1 and 120')
    s = Solver()
    try:
        r = s.ask(sys.stdin.read() if a.text == '-' else a.text, a.start, a.seconds, a.steps)
    except RuntimeError as e:
        r = {'status': 'solver_error', 'message': str(e)}
    finally:
        s.close()
    print(show(r, a.steps))
    return solve.CODE.get(r['status'], 0 if r.get('checked') else 1)


if __name__ == '__main__':
    sys.exit(main())
