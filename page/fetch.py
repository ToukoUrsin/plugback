"""Fetches the unchanged parts of the page from their official release places, once, and tests every hash.

    python3 page/fetch.py DIR         DIR: a folder outside git (about 25 MB)
What is there already with the right hash is not fetched again. One connection, 5 s between files. Licences: NOTICE beside this file."""
import hashlib
import os
import sys
import time
import urllib.request

CDN = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/'
PARTS = [
    ('pyodide-314.0.8.tgz', 'https://registry.npmjs.org/pyodide/-/pyodide-314.0.8.tgz', '9a52704e0ae5b07aaacb8e4fed9f1658e8024694a078695ea45ac79dee4cefcb'),
    ('katex-0.19.2.tgz', 'https://registry.npmjs.org/katex/-/katex-0.19.2.tgz', 'ab03f720b27c71ec59be660cbfb50be2971644f9fa02ea3c33e4c4dc7afb65d1'),
    # the hashes of the next three stand in pyodide-lock.json of the first
    ('sympy-1.14.0-py3-none-any.whl', CDN + 'sympy-1.14.0-py3-none-any.whl', '61ea8bb98049ba1c702ba3ad2607acb7ab94b9af0b6f97498741f50d3249f428'),
    ('mpmath-1.4.1-py3-none-any.whl', CDN + 'mpmath-1.4.1-py3-none-any.whl', 'e5ebd537e74b9066341a5152e83b63ff2fc37a6388fa7351e766b6e4640f7eee'),
    ('numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl', CDN + 'numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl', 'a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf'),
    # the hash is the one PyPI states for this file
    ('python_flint-0.9.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl',
     'https://files.pythonhosted.org/packages/2f/6b/660e6982354b07080fc23459b0e30e02b84076dc7876c48de07e30e1da4b/python_flint-0.9.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl',
     'b31f5c00e0e36040ab58d00b3025156e20869b990d776e4bf90f870b1ee11ad3')]


def digest(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main(folder):
    os.makedirs(folder, exist_ok=True)
    first = True
    for name, url, want in PARTS:
        p = os.path.join(folder, name)
        if os.path.exists(p) and digest(p) == want:
            print('there    ', name)
            continue
        if not first:
            time.sleep(5)
        first = False
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Python-urllib'}), timeout=120) as r, open(p + '.part', 'wb') as f:
            while b := r.read(1 << 16):
                f.write(b)
        if digest(p + '.part') != want:
            os.remove(p + '.part')
            sys.exit('wrong hash: ' + name)
        os.rename(p + '.part', p)
        print('fetched  ', name, os.path.getsize(p))


if __name__ == '__main__':
    main(sys.argv[1])
