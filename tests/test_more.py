"""Four older test files that are also programs of their own: ways of typing, given results, own integrals, the command and the MCP server."""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_ways_of_typing():
    import reading
    for cases in (reading.CASES, reading.LATER, reading.STEPS):
        n = reading.main(cases=cases)
        assert not any(n.get(k) for k in ('wrong', 'crash', 'read though doubtful')), n


def test_given_answers_over_jumps():
    import results
    assert results.claims() == 0


def test_own_integrals():
    import integrals
    assert integrals.main() == 0


def test_command_and_server():
    r = subprocess.run([sys.executable, os.path.join(HERE, 'commands.py')], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]


@pytest.mark.skipif(not os.environ.get('PLUGBACK_LONG'), reason='about two minutes; set PLUGBACK_LONG=1')
def test_results():
    import results
    assert results.main() == 0
