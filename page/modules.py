"""python page/modules.py > page/modules.txt: the SymPy modules that a few typical questions load; build.py compiles these ahead. Normal Python with the packages that pyproject.toml names."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import plugback.browser                                             # noqa: E402
from plugback.steps.ask import ask                                  # noqa: E402

plugback.browser._solve().load()
for s in ("y'' + y = sin(x)", "y' = 1 + y^2, y(0) = 0", "x' = y, y' = -x", 'int sqrt(1 - x^2) dx', 'int x exp(x) dx', "y'' + y = tan(x)", "y' = y/x + x", "x^2 y'' + x y' + (x^2 - 1) y = 0", 'int_0^1 x^2 dx', "y = x y' + (y')^2", 'int_-1^1 1/x dx', "y'' + y = 0, y(0) = 0, y(pi) = 1", "y' + y = f(t), f(t) = 0 for t < 2, 3 for t > 2, y(0) = 1"):
    ask(s, seconds=15)
print('\n'.join(sorted(m for m in sys.modules if m.split('.')[0] == 'sympy')))
