# The page

One page, no server part: Pyodide runs the solver in a web worker. To try it, build it and open it from a server on your own computer.

    python3 page/fetch.py VENDOR                       once: the unchanged parts, with hashes (25 MB, outside git)
    python3.14 page/build.py VENDOR OUT                puts the folder OUT together (25 MB; --no-copies: without gzip copies)
    python3 page/serve.py OUT 8765                     http://127.0.0.1:8765/ ; end it with Ctrl-C

- **index.html, style.css, app.js**: the page. **worker.js**: starts Pyodide, SymPy (compiled ahead), python-flint, plugback; numpy only when a method asks for it.
- **Stopping.** Python asks its interrupt buffer every few instructions; ours is a clock and no shared memory (worker.js), so the solver keeps its time limits without cross-origin isolation. Library calls that do not listen: the page ends the worker 4 s after the limit and starts a new one. The stop button and Escape do the same at once.
- **What the solver sends** (plugback/steps/ask.py): how the text was read, the answer, the check, the steps, each as soon as it is there.
- **modules.txt**: the SymPy modules that are loaded at the start; only these are compiled ahead. Made by modules.py; make it again when SymPy or the solver changes.
- **test/**: browser.py (a real browser through Playwright), normal.py and compare.py (the same texts in normal Python, and the comparison).
- **NOTICE, licences/**: every part with its licence. python-flint's wheel is handed out unchanged; it holds FLINT, GMP and MPFR (LGPL) as separate files that can be exchanged.

On a public host the page needs no headers of its own and may lie in any folder (all paths are relative). The large files are stored compressed. Own files carry a version in their address, so old and new ones never mix. The policy in index.html lets the page load nothing from other sites. A link with #q= and the encoded text opens the page with that problem and solves it.
