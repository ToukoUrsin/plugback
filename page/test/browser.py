"""The page in a real browser (Playwright): python3 browser.py FOLDER BROWSER TASKS.json OUT.json [SHOTS]

Served like on a simple public host: under /plugback/, without headers of its own, without gzip copies.

TASKS.json: [{"k": .., "text": ..}]. Measures the start with an empty cache and again with a filled one, types every text, waits for the end, keeps what
the page got from its solver and what it shows, and the size of the solver's memory. Headless."""
import json
import os
import subprocess
import sys
import time
from urllib.parse import quote

from playwright.sync_api import sync_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
folder, which, tasks, out = sys.argv[1:5]
shots = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != 'plain' else None
server = subprocess.Popen([sys.executable, HERE + '/serve.py', folder, '8765', '--plain', '--under', 'plugback'], stdout=subprocess.PIPE, text=True)
url = server.stdout.readline().strip()
R = {'browser': which, 'answers': [], 'errors': [], 'others': []}


def until(p, test, limit):
    """asks again and again: wait_for_function would need eval, which the page forbids"""
    end = time.time() + limit
    while time.time() < end:
        if p.evaluate('Boolean(%s)' % test):
            return
        time.sleep(.02)
    raise TimeoutError(test)


def ready(p, limit=120):
    t = time.time()
    until(p, 'window.page && (page.ready || page.fail)', limit)
    r = p.evaluate('page.fail ? {fail: page.fail.why} : {...page.ready, since: performance.now()}')
    r['waited'] = round(time.time() - t, 2)
    return r


def ask(p, text, limit=40):
    p.evaluate('page.last = null; page.stopped = null')
    p.fill('#q', text)
    t = time.time()
    p.press('#q', 'Enter')
    until(p, 'page.last || page.stopped', limit)
    r = p.evaluate('({d: page.last && page.last.d, heap: page.last && page.last.heap, times: page.last && page.last.times, stopped: page.stopped, shown: document.getElementById("out").innerText.slice(0, 300), raw: document.querySelectorAll("[data-raw]").length, wide: document.documentElement.scrollWidth > document.documentElement.clientWidth})')
    r['wall'] = round(time.time() - t, 3)
    return r


try:
    with sync_playwright() as pw:
        B = getattr(pw, 'chromium' if which == 'chrome' else which)
        opt = {'channel': 'chrome'} if which == 'chrome' else {}
        os.makedirs('/tmp/prof-' + which, exist_ok=True)

        def watch(p):
            p.on('console', lambda m: R['errors'].append(m.text[:400]) if m.type in ('error', 'warning') else None)
            p.on('request', lambda q: R['others'].append(q.url) if not q.url.startswith((url, 'data:', 'blob:')) else None)
            p.on('pageerror', lambda e: R['errors'].append(str(e)[:400]))
        starts = []
        for turn in range(3):                       # the first with an empty cache, the others with a filled one, each a new browser
            c = B.launch_persistent_context('/tmp/prof-' + which, headless=True, viewport={'width': 1200, 'height': 900}, **opt)
            p = c.pages[0] if c.pages else c.new_page()
            watch(p)
            size = []
            p.goto(url, wait_until='load')
            shown = p.evaluate('performance.now()')
            r = ready(p)
            r['page shown ms'] = round(shown)
            starts.append(r)
            print(which, 'start', turn, json.dumps(r), flush=True)
            if 'fail' in r:
                sys.exit('the solver did not start')
            if turn < 2:
                c.close()
        R['starts'] = starts
        R['version'] = c.browser.version if c.browser else ''
        T = json.load(open(tasks))
        for i, q in enumerate(T):
            try:
                r = ask(p, q['text'])
            except Exception as e:
                r = {'fail': str(e)[:300]}
                p.reload()
                ready(p)
            r['k'] = q['k']
            R['answers'].append(r)
            if r.get('stopped'):
                ready(p)
            if i % 20 == 19:
                print(which, i + 1, 'asked', flush=True)
        # the stop button, and a new start of the solver
        p.fill('#q', "y' = x^2 + y^3 + sin(x*y)")
        p.evaluate('page.ready = null; page.stopped = null; page.last = null')
        p.press('#q', 'Enter')
        p.wait_for_timeout(1500)
        busy = p.inner_text('#go')
        p.keyboard.press('Escape')
        t = time.time()
        ready(p)
        R['stop'] = {'button while busy': busy, 'ready again after s': round(time.time() - t, 2), 'then': ask(p, "y' = 2x")['shown'][:80]}
        # a solver that never answers (the worker is ended behind the page's back): the page must notice after the time limit and start a new one
        p.select_option('#limit', '10')
        p.evaluate('page.ready = null; page.stopped = null; page.last = null; worker.terminate()')
        p.fill('#q', "y' = y")
        t = time.time()
        p.press('#q', 'Enter')
        until(p, 'page.stopped', 30)
        R['hang'] = {'noticed after s': round(time.time() - t, 1), 'text': p.evaluate('page.stopped'), 'shown': p.inner_text('#out')[:160]}
        ready(p)
        R['hang']['then'] = ask(p, "y' = 2x")['shown'][:40]
        # keyboard only: type, Enter, Tab reaches every control
        p.goto('about:blank')
        p.goto(url)
        ready(p)
        p.fill('#q', '')
        p.focus('#q')
        p.keyboard.type("y' = 3y, y(0) = 1")
        p.keyboard.press('Enter')
        until(p, 'page.last', 40)
        seen = []
        for _ in range(24):
            p.keyboard.press('Tab')
            seen.append(p.evaluate('(document.activeElement.innerText || document.activeElement.id || document.activeElement.tagName).slice(0, 18)'))
        R['keyboard'] = {'answer': p.inner_text('.answer')[:60], 'Tab': seen}
        # a link with the question in it: put in and solved
        q2 = c.new_page()
        watch(q2)
        q2.goto(url + '#q=' + quote("y' + y = u(t-pi/2) + 1, y(0) = 1", safe=''))
        until(q2, 'window.page && page.last', 60)
        R['link'] = [q2.input_value('#q'), q2.inner_text('.answer')[:200], q2.evaluate('location.hash'), [b for b in q2.locator('#out button, #out a').all_inner_texts()]]
        # a text with two readings: the question, its buttons, and a likely reading with its own badge
        q2.fill('#q', "y' = u (t-pi/2)")
        q2.wait_for_timeout(500)
        B2 = q2.locator('.choices button')
        R['question'] = [q2.inner_text('#seen'), B2.count()]
        q2.evaluate('page.last = null')
        B2.nth(1).click()
        until(q2, 'page.last', 40)
        R['question'] += [q2.input_value('#q'), q2.inner_text('.answer')[:160]]
        R['doubt'] = ask(q2, "y' = u(x-1), y(0) = 0")['shown']
        # the solver keeps its own time limit without shared memory
        q2.select_option('#limit', '10')
        t = time.time()
        r = ask(q2, "y'' = x*y^3 + sin(y')*exp(x*y) + y^y")
        R['own limit'] = [round(time.time() - t, 1), (r['d'] or {}).get('status'), r['stopped']]
        R['isolated'] = q2.evaluate('self.crossOriginIsolated')
        R['kept'] = q2.evaluate('[document.cookie, localStorage.length, sessionStorage.length]')
        c.close()
        if shots:
            os.makedirs(shots, exist_ok=True)
            b = B.launch(headless=True, **opt)
            P = [('start', None), ('ode', "y'' + y = sin(x), y(0) = 1, y'(0) = 0"), ('system', "x' = x + 2y, y' = 2x + y"), ('integral', 'int x^2 sin(x) dx'), ('limits', 'int_0^oo 1/(e^x + 1) dx'),
                 ('holds-on-a-piece', "asin(y') = x"), ('no-finite-value', 'int_-1^1 1/x dx'), ('no-solution', "y'' + y = 0, y(0) = 0, y(pi) = 1"), ('not-checked', "y y'' + y'^2 = f(x)"),
                 ('switched', "y' + y = f(t), f(t) = 0 for t < 2, 3 for t > 2, y(0) = 1"), ('letters', 'int_0^1 1/x^p dx'), ('two-solutions', "y' = 3 y^(2/3), y(0) = 0"), ('no-answer', 'int x^x dx'), ('refused', "y' = 1/2x"), ('question', "y' = u (t-pi/2)"), ('likely-reading', "y' = u(x-1), y(0) = 0"), ('no-start', "x' = 5/t, x(0) = 3"), ('complex', "y'^2 + y^2 = 16, y(0) = 5")]
            dark = ('start', 'holds-on-a-piece', 'no-finite-value', 'no-solution', 'not-checked', 'switched')
            for name, w, h, mobile in (('desktop', 1200, 900, False), ('phone', 390, 844, True)):
                for scheme in ('light', 'dark'):
                    c = b.new_context(viewport={'width': w, 'height': h}, color_scheme=scheme, device_scale_factor=2 if mobile else 1, **({'is_mobile': True, 'has_touch': True} if mobile and which != 'firefox' else {}))
                    p = c.new_page()
                    p.goto(url)
                    ready(p)
                    for k, text in P:
                        if scheme == 'dark' and k not in dark:
                            continue
                        if text:
                            r = ask(p, text)
                            R.setdefault('looks', []).append([name, scheme, k, r['raw'], r['wide']])
                        p.evaluate('document.activeElement.blur(); scrollTo(0, 0)')
                        p.wait_for_timeout(150)
                        p.screenshot(path='%s/%s-%s-%s.jpg' % (shots, name, scheme, k), type='jpeg', quality=38, full_page=True)
                    c.close()
            b.close()
finally:
    server.terminate()
    json.dump(R, open(out, 'w'))
    print('errors on the page:', len(R['errors']), R['errors'][:5])
    if R['answers']:
        print('answers', len(R['answers']), 'heap', max((r.get('heap') or 0) for r in R['answers']) / 1e6, 'MB')
    print('requests to other places:', len(R['others']), R['others'][:3])
    for k in ('stop', 'hang', 'keyboard', 'link', 'question', 'doubt', 'own limit', 'isolated', 'kept'):
        print(k, R.get(k))
