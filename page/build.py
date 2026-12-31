"""Puts the page together: python3.14 page/build.py VENDOR OUT [--plugback DIR] [--no-copies]

VENDOR is the folder that fetch.py filled, OUT becomes a folder of plain files that any web server can hand out. Needs Python 3.14 (its compiled
files are what Pyodide 314 reads). What it does: unpacks Pyodide, KaTeX and python-flint unchanged; packs SymPy, mpmath and plugback/ into three zip files in
which the modules that are used at the start (modules.txt) are compiled ahead and all others stay as they are; writes gzip copies beside the text files (--no-copies: none, for hosts
that compress by themselves). All paths are relative: the folder may lie anywhere on a host."""
import gzip
import hashlib
import importlib.util
import io
import marshal
import os
import re
import shutil
import sys
import tarfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FLINT, NUMPY = 'python_flint-0.9.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl', 'numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl'


def compiled(source, name):
    return importlib.util.MAGIC_NUMBER + bytes(12) + marshal.dumps(compile(source, name, 'exec', dont_inherit=True, optimize=0))


def pack(out, files, ahead):
    """files: {path in the zip: bytes}; ahead: test whether a path is compiled"""
    n, raw = 0, io.BytesIO()
    with zipfile.ZipFile(raw, 'w', zipfile.ZIP_STORED) as z:
        for p in sorted(files):
            i = zipfile.ZipInfo(p + 'c' if p.endswith('.py') and ahead(p) else p, (2026, 12, 25, 0, 0, 0))
            z.writestr(i, compiled(files[p], p) if i.filename != p else files[p])
            n += i.filename != p
    with gzip.GzipFile(out, 'wb', compresslevel=9, mtime=0) as g:         # one stream around all: smaller, and the browser unpacks it faster than Python
        g.write(raw.getvalue())
    print('%-14s %8d bytes, %d files, %d compiled ahead' % (os.path.basename(out), os.path.getsize(out), len(files), n))


def wheel(path):
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith('/')}


def stamp(out):
    """__V__ in our own files becomes a number made from their content, so that a new version is never mixed with old files from a cache"""
    h = hashlib.sha256()
    own = ['index.html', 'app.js', 'worker.js', 'style.css', 'lib/plugback.zipgz']
    for f in own:
        h.update(open(out + '/' + f, 'rb').read())
    v = h.hexdigest()[:10]
    for f in own[:3]:
        t = open(out + '/' + f, encoding='utf-8').read()
        open(out + '/' + f, 'w', encoding='utf-8').write(t.replace('__V__', v))
    return v


def main(vendor, out, plugback, copies=True):
    if sys.version_info[:2] != (3, 14):
        sys.exit('needs Python 3.14')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out + '/py')
    os.makedirs(out + '/lib')
    os.makedirs(out + '/katex/fonts')
    with tarfile.open(vendor + '/pyodide-314.0.8.tgz') as t:
        for n in ('pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json'):
            open(out + '/py/' + n, 'wb').write(t.extractfile('package/' + n).read())
    with tarfile.open(vendor + '/katex-0.19.2.tgz') as t:
        for m in t.getmembers():
            n = m.name
            if n in ('package/dist/katex.min.js', 'package/dist/katex.min.css', 'package/LICENSE') or re.match(r'package/dist/fonts/.*\.woff2$', n):
                open(out + '/katex/' + n.split('dist/')[-1].replace('package/', ''), 'wb').write(t.extractfile(n).read())
    shutil.copy(vendor + '/' + FLINT, out + '/lib/')
    shutil.copy(vendor + '/' + NUMPY, out + '/lib/')
    used = set(open(HERE + '/modules.txt').read().split())
    name = lambda p: re.sub(r'(/__init__)?\.py$', '', p).replace('/', '.')
    S = wheel(vendor + '/sympy-1.14.0-py3-none-any.whl')
    pack(out + '/lib/sympy.zipgz', {k: v for k, v in S.items() if not re.search(r'/(tests|benchmarks)/', k)}, lambda p: name(p) in used)
    pack(out + '/lib/mpmath.zipgz', {k: v for k, v in wheel(vendor + '/mpmath-1.4.1-py3-none-any.whl').items() if '/tests/' not in k}, lambda p: True)
    O = {}
    for d, ds, fs in os.walk(plugback, followlinks=True):
        ds[:] = [q for q in ds if q not in ('__pycache__', 'dev', 'agent')]
        for f in fs:
            if f.endswith('.py') and not f.startswith('test_'):
                p = os.path.join(d, f)
                O['plugback/' + os.path.relpath(p, plugback)] = open(p, 'rb').read()
    pack(out + '/lib/plugback.zipgz', O, lambda p: True)
    for f in ('index.html', 'style.css', 'app.js', 'worker.js', 'NOTICE'):
        shutil.copy(HERE + '/' + f, out)
    print('version', stamp(out))
    b = open(out + '/py/pyodide.asm.wasm', 'rb').read()         # worker.js unpacks it; see there
    with gzip.GzipFile(out + '/py/pyodide.asm.wasm.zipgz', 'wb', compresslevel=9, mtime=0) as g:
        g.write(b)
    os.remove(out + '/py/pyodide.asm.wasm')
    os.rename(out + '/NOTICE', out + '/NOTICE.txt')
    os.makedirs(out + '/licences')
    F = wheel(vendor + '/' + FLINT)
    for k, v in F.items():
        if '/licenses/' in k:
            open(out + '/licences/python-flint--' + k.split('/licenses/')[1].replace('/', '--') + '.txt', 'wb').write(v)
    for pre, W in (('sympy', S), ('mpmath', wheel(vendor + '/mpmath-1.4.1-py3-none-any.whl')), ('numpy', wheel(vendor + '/' + NUMPY))):
        for k, v in W.items():
            if '.dist-info/' in k and re.search(r'(LICEN[CS]E|COPYING)', k):
                open(out + '/licences/%s--%s.txt' % (pre, re.sub(r'.*\.dist-info/(licenses/)?', '', k).replace('/', '--')), 'wb').write(v)
    shutil.copy(out + '/katex/LICENSE', out + '/licences/katex--LICENSE.txt')
    for f in ('LICENSE', 'NOTICE'):
        shutil.copy(os.path.dirname(HERE) + '/' + f, out + '/licences/plugback--' + f + '.txt')
    for f in os.listdir(HERE + '/licences'):
        shutil.copy(HERE + '/licences/' + f, out + '/licences/')
    total = 0
    for d, _, fs in os.walk(out):
        for f in fs:
            p = os.path.join(d, f)
            if copies and f.endswith(('.mjs', '.js', '.css', '.json', '.html')):
                b = io.BytesIO()
                with gzip.GzipFile(fileobj=b, mode='wb', compresslevel=9, mtime=0) as g:
                    g.write(open(p, 'rb').read())
                open(p + '.gz', 'wb').write(b.getvalue())
    first = ['py/pyodide.mjs.gz', 'py/pyodide.asm.mjs.gz', 'py/pyodide.asm.wasm.zipgz', 'py/python_stdlib.zip', 'py/pyodide-lock.json.gz', 'lib/sympy.zipgz', 'lib/mpmath.zipgz', 'lib/plugback.zipgz', 'lib/' + FLINT, 'katex/katex.min.js.gz',
             'katex/katex.min.css.gz', 'index.html.gz', 'app.js.gz', 'worker.js.gz', 'style.css.gz']
    for f in first:
        f = f if os.path.exists(out + '/' + f) else f[:-3]
        total += os.path.getsize(out + '/' + f)
        print('%9d  %s' % (os.path.getsize(out + '/' + f), f))
    print('first visit: %.1f MB, and numpy (%.1f MB) only when a method asks for it' % (total / 1e6, os.path.getsize(out + '/lib/' + NUMPY) / 1e6))


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0], a[1], a[a.index('--plugback') + 1] if '--plugback' in a else os.path.dirname(HERE) + '/plugback', '--no-copies' not in a)
