"""The examples in README.md are the real output of the command, letter by letter."""
import os
import re
import shlex
import subprocess
import sys

import pytest

TEXT = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'README.md'), encoding='utf-8').read()
EXAMPLES = re.findall(r'^    \$ plugback (.*)\n((?:    .*\n|\n)*)', TEXT, re.M)


@pytest.mark.parametrize('words,shown', EXAMPLES, ids=[w for w, _ in EXAMPLES])
def test_example(words, shown):
    r = subprocess.run([sys.executable, '-m', 'plugback', *shlex.split(words)], capture_output=True, text=True, timeout=120)
    want = '\n'.join(s[4:] for s in shown.strip('\n').split('\n')).strip()
    assert ' '.join(r.stdout.split()) == ' '.join(want.split())
    assert r.returncode == 0


def test_there_are_three():
    assert len(EXAMPLES) == 3
