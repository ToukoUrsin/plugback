"""Sets of expressions in one fixed order: Python changes the order of a set from run to run (PYTHONHASHSEED), and with it which of several ways is tried first."""
from sympy import default_sort_key


def srt(s):
    return sorted(s, key=default_sort_key)
