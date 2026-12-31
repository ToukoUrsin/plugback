"""python normal.py TASKS.json OUT.json: the same texts through the same function in normal Python, one after the other in one process, for comparison with browser.py"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import plugback.browser                                             # noqa: E402
plugback.browser._solve().load()
from plugback.steps.ask import ask                                  # noqa: E402

R = []
for q in json.load(open(sys.argv[1])):
    t = time.time()
    r = ask(q['text'], seconds=30)
    R.append({'k': q['k'], 'd': r, 'wall': round(time.time() - t, 3)})
json.dump(R, open(sys.argv[2], 'w'))
print('normal Python: done', len(R))
