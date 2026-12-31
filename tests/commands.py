"""python tests/commands.py: the command and the MCP server from outside, with a solver that hangs on purpose. Prints what failed; exit code 0 when nothing did."""
import json
import os
import subprocess
import sys
import time

from plugback.agent import run

bad = []


def want(name, ok, got=''):
    print('ok   ' if ok else 'FAIL ', name, '' if ok else str(got)[:300])
    if not ok:
        bad.append(name)


def command(*a):
    r = subprocess.run([sys.executable, '-m', 'plugback', '--json', *a], capture_output=True, text=True, timeout=100)
    return r.returncode, r.stdout, r.stderr


c, o, e = command("y'' + y = sin(x), y(0) = 1, y'(0) = 0")
r = json.loads(o)
want('command: checked answer with steps, code 0', c == 0 and r['checked'] and r['steps_complete'] and len(r['steps']) > 4, o + e)
c, o, e = command('int x*exp(x) dx', '--no-steps', '--seconds', '10')
want('command: integral without steps', c == 0 and 'steps' not in json.loads(o), o + e)
c, o, e = command("y' = y", '--start', 'y(0) = 3')
want('command: start value apart', c == 0 and '3*exp(x)' in json.loads(o)['answer']['text'][0].replace(' ', ''), o + e)
c, o, e = command('int x^x dx')
want('command: no answer, code 2, tried', c == 2 and json.loads(o)['tried'], o + e)
c, o, e = command("y' = 1/2x")
want('command: two readings, code 3, hint', c == 3 and 'brackets' in json.loads(o)['message'], o + e)
c, o, e = command('int_-1^1 1/x dx')
r = json.loads(o)
want('command: no finite value, checked, code 0', c == 0 and r['status'] == 'no_finite_value' and r['checked'] and r['where'] == 'at 0' and 'answer' not in r and r['steps_complete'], o + e)
c, o, e = command("y'' + y = 0, y(0) = 0, y(pi) = 1")
r = json.loads(o)
want('command: no solution, checked, code 0', c == 0 and r['status'] == 'no_solution' and r['checked'] and 'answer' not in r, o + e)
c, o, e = command("y y'' + y'^2 = f(x)")
r = json.loads(o)
want('command: found but not checked, code 1', c == 1 and r['status'] == 'answered' and r['checked'] is False and 'test_failed' not in r, o + e)
c, o, e = command("y' = y", '--seconds', '0')
want('command: bad time limit', c == 2 and 'between 1 and 120' in e, o + e)

p = subprocess.Popen([sys.executable, '-m', 'plugback.agent.mcp'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def rpc(m):
    p.stdin.write((m if isinstance(m, str) else json.dumps({'jsonrpc': '2.0', **m})) + '\n')
    p.stdin.flush()
    return json.loads(p.stdout.readline())


tool = lambda i, **a: rpc({'id': i, 'method': 'tools/call', 'params': {'name': 'solve_math', 'arguments': a}})
r = rpc({'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 'test', 'version': '0'}}})
want('mcp: initialize', r['result']['protocolVersion'] == '2025-06-18' and 'tools' in r['result']['capabilities'], r)
p.stdin.write('{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
r = rpc({'id': 2, 'method': 'tools/list'})
want('mcp: one tool with a schema', len(r['result']['tools']) == 1 and r['result']['tools'][0]['inputSchema']['required'] == ['problem'], r)
r = tool(3, problem="x' = x + 2y, y' = 2x + y")
want('mcp: system, checked', r['result']['structuredContent']['checked'] and not r['result']['isError'], r)
want('mcp: text and structure agree', json.loads(r['result']['content'][0]['text']) == r['result']['structuredContent'], r)
r = tool(4, problem="y'' = -y", start_values=['y(0) = 0', "y'(0) = 1"], seconds=20, steps=False)
want('mcp: start values', 'sin(x)' in r['result']['structuredContent']['answer']['text'][0], r)
r = tool(41, problem='int_0^1 x^a dx')['result']['structuredContent']
want('mcp: valid_when', r['checked'] and r['valid_when']['condition'] == 'a > -1' and r['no_finite_value_when']['condition'] == 'a <= -1', r)
r = tool(42, problem="y' = 1 + y^2, y(0) = 0")['result']['structuredContent']
want('mcp: where the solution ends', r['solution_ends']['from'] == '-pi/2' and r['solution_ends']['to'] == 'pi/2', r)
r = tool(43, problem="asin(y') = y")['result']['structuredContent']
want('mcp: range of the unknown', r['checked'] and r['valid_when']['condition'] == 'abs(y(x)) <= pi/2', r)
r = tool(44, problem='int_0^oo sin(x) dx', steps=False)['result']
want('mcp: no finite value is no error', not r['isError'] and r['structuredContent']['status'] == 'no_finite_value' and 'steps' not in r['structuredContent'], r)
r = tool(45, problem="y'' + y = u(t-2), y(0) = 0, y'(0) = 1")['result']['structuredContent']
want('mcp: a switched right side, read, checked over the jump', r['checked'] and 'unit step' in ' '.join(r['understood_as']['notes']) and 'starts again behind it' in r['check'] and r['steps_complete'], r)
r = tool(47, problem="y' = 3 y^(2/3), y(0) = 0")['result']['structuredContent']
want('mcp: two solutions through one point', r['checked'] and len(r['answer']['solutions']) == 2 and 'do not fix one solution' in r['answer']['note'], r)
r = tool(48, problem="y' = u (t-pi/2)")['result']
want('mcp: two readings, both spellings', r['isError'] and len(r['structuredContent']['spell_it_so']) == 2, r)
r = tool(49, problem="y' = u(x-1), y(0) = 0")['result']['structuredContent']
want('mcp: a likely reading says so', r['checked'] and 'unit step' in r['understood_as']['only_if'], r)
r = tool(50, problem="y'^2 + y^2 = 16, y(0) = 5")['result']['structuredContent']
want('mcp: complex solutions are named', r['answer']['complex'] and 'No real solution' in r['answer']['note'], r)
r = tool(51, problem="x' = 5/t, x(0) = 3")['result']['structuredContent']
want('mcp: no solution from a singular start', r['status'] == 'no_solution' and r['checked'], r)
r = tool(46, problem="y' + y = delta(t-2)")['result']
want('mcp: an impulse is refused with a hint', r['isError'] and 'impulse' in r['structuredContent']['message'], r)
r = tool(5, problem='y = 3')
want('mcp: not understood is an error with a hint', r['result']['isError'] and 'derivative' in r['result']['structuredContent']['message'], r)
for i, (a, word) in enumerate((({}, 'missing'), ({'problem': "y' = y", 'seconds': 'x'}, 'seconds'), ({'problem': "y' = y", 'equation': 1}, 'Unknown argument'))):
    r = tool(10 + i, **a)
    want('mcp: wrong arguments: ' + word, r['result']['isError'] and word in r['result']['content'][0]['text'], r)
want('mcp: not JSON', rpc('hello')['error']['code'] == -32700)
want('mcp: unknown method', rpc({'id': 20, 'method': 'foo'})['error']['code'] == -32601)
want('mcp: unknown tool', rpc({'id': 21, 'method': 'tools/call', 'params': {'name': 'x'}})['error']['code'] == -32602)
p.stdin.close()
want('mcp: ends when its input ends', p.wait(10) == 0)

# a solver that never answers: the process is stopped with SIGSTOP, as a library call that cannot be interrupted
s = run.Solver()
want('solver: first answer', s.ask("y' = y", seconds=10)['checked'])
pid = s.p.pid
os.kill(pid, 19)
t = time.time()
r = s.ask("y' = 2y", seconds=1)
want('solver: hang is ended after the limit', r['status'] == 'time_over' and time.time() - t < 6, (r, time.time() - t))
time.sleep(.2)
try:
    os.kill(pid, 0)
    want('solver: the old process is gone', False)
except ProcessLookupError:
    want('solver: the old process is gone', True)
r = s.ask("y' = 2y", seconds=10)
want('solver: a new one answers', r.get('checked'), r)
os.kill(s.p.pid, 9)
time.sleep(.2)
want('solver: killed from outside, answers again', s.ask("y' = 3y", seconds=10).get('checked'))
s.close()
print('%d failed' % len(bad))
sys.exit(bool(bad))
