"""Solves one differential equation, system or integral and prints JSON. plugback --json "y' = 2x*y, y(0) = 1" [--start "y(0) = 1"] [--seconds 30] [--no-steps]"""
import argparse
import json
import os
import sys

from .run import Solver

CODE = {'no_answer': 2, 'not_understood': 3, 'time_over': 4, 'solver_error': 4}


def main(argv=None):
    ap = argparse.ArgumentParser(prog='plugback --json', description='Solves a differential equation, a system or an integral, checks the answer and prints JSON.',
                                 epilog='Exit code: 0 checked result (also "no finite value" and "no solution"), 1 result not checked, 2 no answer, 3 not understood, 4 time over or solver error.')
    ap.add_argument('text', help='''ordinary notation: "y'' + y = sin(x)", "dy/dx = x*y", "x' = y, y' = -x", "int x*exp(x) dx", "int_0^1 x^2 dx"; "-" reads standard input''')
    ap.add_argument('--start', action='append', help='a start value such as "y(0) = 1"; may be given several times')
    ap.add_argument('--seconds', type=float, default=30.0, help='time limit, 1 to 120 (default 30)')
    ap.add_argument('--no-steps', action='store_true', help='only answer and check')
    a = ap.parse_args(argv)
    if not 1 <= a.seconds <= 120:
        ap.error('--seconds must lie between 1 and 120')
    s = Solver()
    try:
        r = s.ask(sys.stdin.read() if a.text == '-' else a.text, a.start, a.seconds, not a.no_steps)
    except RuntimeError as e:
        r = {'status': 'solver_error', 'message': str(e)}
    finally:
        s.close()
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return CODE.get(r['status'], 0 if r.get('checked') else 1)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
