"""MCP server over standard input and output (one JSON-RPC message on each line) with one tool, solve_math. No other package is needed.
Protocol: https://modelcontextprotocol.io/specification (lifecycle, tools, stdio transport)."""
import json
import os
import sys

from .run import Solver

VERSIONS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')
TOOL = {
    'name': 'solve_math',
    'title': 'Solve a differential equation or an integral',
    'description': "Exact solution of an ordinary differential equation, a system, an initial value problem or an integral, with steps. The answer is put back into the problem numerically; "
                   "\"checked\" is true only when that test passed. Do not present an answer with checked = false as certain, and pass on valid_when (the answer holds only there), checked_range (tested only between these places) and every entry of answer.solutions (all fit the same start values). "
                   "status no_finite_value: the integral diverges; no_solution: nothing fits the given values; no_answer: nothing was found, which proves nothing. If the text can be read in two ways it is refused with a hint; spell_it_so holds the texts to choose from. understood_as.only_if: a likely reading, not a sure one. answer.complex: no real solution, say so.",
    'inputSchema': {
        'type': 'object',
        'properties': {
            'problem': {'type': 'string', 'description': "Ordinary notation. Examples: \"y'' + y = sin(x)\"; \"dy/dx = x*y\"; \"x' = y, y' = -x\"; \"(2*x*y + 3) dx + (x^2 - 1) dy = 0\"; \"int x*exp(x) dx\"; \"int_0^1 x^2 dx\". Switched right sides: \"y'' + y = u(t - 2)\" (unit step, also heaviside(t - 2)), \"y' + y = f(t), f(t) = 0 for t < 2, 3 for t > 2\", piecewise(0, t < 2, 3). LaTeX works too."},
            'start_values': {'type': 'array', 'items': {'type': 'string'}, 'description': "Optional, for example [\"y(0) = 1\", \"y'(0) = 0\"]."},
            'seconds': {'type': 'number', 'minimum': 1, 'maximum': 120, 'default': 30, 'description': 'Time limit.'},
            'steps': {'type': 'boolean', 'default': True, 'description': 'Also give the steps.'}},
        'required': ['problem'],
        'additionalProperties': False},
    'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'idempotentHint': True, 'openWorldHint': False}}


def wrong(a):
    """what is wrong with the arguments, or None"""
    if not isinstance(a, dict):
        return 'The arguments must be an object.'
    extra = set(a) - set(TOOL['inputSchema']['properties'])
    if extra:
        return 'Unknown argument: %s. Known: problem, start_values, seconds, steps.' % ', '.join(sorted(extra))
    if not isinstance(a.get('problem'), str) or not a['problem'].strip():
        return '"problem" is missing: give the equation or integral as text.'
    v = a.get('start_values')
    if v is not None and not (isinstance(v, list) and all(isinstance(t, str) for t in v)):
        return '"start_values" must be a list of texts such as "y(0) = 1".'
    s = a.get('seconds', 30)
    if isinstance(s, bool) or not isinstance(s, (int, float)) or not 1 <= s <= 120:
        return '"seconds" must be a number from 1 to 120.'
    if not isinstance(a.get('steps', True), bool):
        return '"steps" must be true or false.'
    return None


def call(solver, a):
    e = wrong(a)
    if e:
        return {'content': [{'type': 'text', 'text': e}], 'isError': True}
    try:
        r = solver.ask(a['problem'], a.get('start_values') or None, float(a.get('seconds', 30)), a.get('steps', True))
    except RuntimeError as z:
        r = {'status': 'solver_error', 'message': str(z)}
    return {'content': [{'type': 'text', 'text': json.dumps(r, ensure_ascii=False)}], 'structuredContent': r, 'isError': r['status'] in ('not_understood', 'solver_error', 'time_over')}


def main():
    solver, out = Solver(), sys.stdout

    def send(m):
        out.write(json.dumps({'jsonrpc': '2.0', **m}, ensure_ascii=False) + '\n')
        out.flush()
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                m = json.loads(line)
            except ValueError:
                send({'id': None, 'error': {'code': -32700, 'message': 'This line is not JSON.'}})
                continue
            if not isinstance(m, dict) or 'method' not in m:
                if isinstance(m, dict) and ('result' in m or 'error' in m):
                    continue
                send({'id': m.get('id') if isinstance(m, dict) else None, 'error': {'code': -32600, 'message': 'This is not a request.'}})
                continue
            if 'id' not in m:                                   # a notification
                continue
            k, p = m['method'], m.get('params') or {}
            if k == 'initialize':
                v = p.get('protocolVersion')
                send({'id': m['id'], 'result': {'protocolVersion': v if v in VERSIONS else VERSIONS[0], 'capabilities': {'tools': {}}, 'serverInfo': {'name': 'plugback', 'version': '0.1.0'}}})
            elif k == 'ping':
                send({'id': m['id'], 'result': {}})
            elif k == 'tools/list':
                send({'id': m['id'], 'result': {'tools': [TOOL]}})
            elif k == 'tools/call':
                if p.get('name') != TOOL['name']:
                    send({'id': m['id'], 'error': {'code': -32602, 'message': 'Unknown tool: %s. There is one tool: %s.' % (p.get('name'), TOOL['name'])}})
                else:
                    send({'id': m['id'], 'result': call(solver, p.get('arguments') or {})})
            else:
                send({'id': m['id'], 'error': {'code': -32601, 'message': 'Unknown method: %s' % k}})
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        solver.close()


if __name__ == '__main__':
    main()
