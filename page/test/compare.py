"""python compare.py NORMAL.json BROWSER.json ..: are the answers of the page those of normal Python? Same text, else both checked; prints the rest"""
import json
import sys

N = {q['k']: q for q in json.load(open(sys.argv[1]))}
med = lambda v: sorted(v)[len(v) // 2] if v else None
for f in sys.argv[2:]:
    B = json.load(open(f))
    for g in dict.fromkeys(str(q['k']).split('|')[0] for q in B['answers'] if '|' in str(q['k'])):      # "group|key": every group for itself too
        G = [q for q in B['answers'] if str(q['k']).startswith(g + '|')]
        w = sorted(q.get('wall') or 0 for q in G)
        n = sorted(N[q['k']]['wall'] for q in G)
        print('  %-8s %3d asked: median %.2f s, 95 %% %.2f, longest %.1f; normal Python %.2f, %.2f, %.1f; statuses %s' % (g, len(G), med(w), w[int(len(w) * .95)], w[-1], med(n), n[int(len(n) * .95)], n[-1],
              {s: sum((q.get('d') or {}).get('status', q.get('stopped') and 'ended') == s for q in G) for s in sorted({(q.get('d') or {}).get('status') or 'ended' for q in G})}))
    same = other = 0
    rest, t, tn = [], [], []
    for q in B['answers']:
        n, d = N[q['k']], q.get('d') or {}
        r = n['d']
        a, b = (r.get('answer') or {}).get('text'), (d.get('answer') or {}).get('text')
        ca, cb = (r.get('check') or {}).get('state'), (d.get('check') or {}).get('state')
        fa, fb = (r.get('steps') or {}).get('full'), (d.get('steps') or {}).get('full')
        va, vb = ({k: (z.get('answer') or {}).get(k) for k in ('valid_when', 'exists', 'note', 'each', 'hint')} for z in (r, d))
        if a == b and ca == cb and r['status'] == d.get('status') and fa == fb and va == vb and r.get('say') == d.get('say'):
            same += 1
        elif a and b and ca == cb == 'checked' and fa == fb:
            other += 1
        else:
            rest.append((q['k'], r['status'], d.get('status') or q.get('stopped') or q.get('fail'), ca, cb, fa, fb, 'seconds', n['wall'], q.get('wall')))
        if d.get('status') in ('answer', 'diverges', 'no solution'):
            t.append(q['wall'])
            tn.append(n['wall'])
    s = B['starts']
    print('%s %s: %d the same, %d another form but both checked, %d differ' % (B['browser'], B.get('version'), same, other, len(rest)))
    print('  start: empty cache %.1f s, then %s s; page visible after %s ms' % (s[0]['since'] / 1000, ', '.join('%.1f' % (x['since'] / 1000) for x in s[1:]), [x['page shown ms'] for x in s]))
    print('  answered: median %.2f s, 95 %% %.2f s, longest %.1f s; normal Python %.2f, %.2f, %.1f' % (med(t), sorted(t)[int(len(t) * .95)], max(t), med(tn), sorted(tn)[int(len(tn) * .95)], max(tn)))
    print('  WebAssembly memory: after the start %.0f MB, highest %.0f MB; formulas that KaTeX refused: %d; page wider than the screen: %d' % (s[0]['heap'] / 1e6, max(q.get('heap') or 0 for q in B['answers']) / 1e6, sum(q.get('raw') or 0 for q in B['answers']), sum(bool(q.get('wide')) for q in B['answers'])))
    print('  numpy was fetched:', any((q.get('times') or {}).get('numpy') for q in B['answers']), ' stop button:', {k: v for k, v in B.get('stop', {}).items() if k != 'then'})
    for x in rest:
        print('   ', *x)
