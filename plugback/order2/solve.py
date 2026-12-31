"""nonlinear equations of order two and higher and nonlinear systems"""
import re, time
from . import first, main, tools, higher, order2, systems, ivp, flat, fint

def mine(pr):
    """cheap test on the text"""
    if pr.get('type') == 'system': return True
    s = pr.get('equation', '')
    return int(pr.get('order') or 0) >= 2 or bool(re.search(r'diff\(\w+\(\w+\),\w+,\d', s))

def run(problem, seconds, log=None):
    if not mine(problem): return None
    return main.run(problem, time.time()+min(float(seconds), 50.0)-1.0)

def reset():
    first.spent[0] = 0.0
    tools._ic.clear(); tools.SIGNED.clear(); tools.Env.fri = None
