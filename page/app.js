'use strict';
const $ = id => document.getElementById(id), q = $('q'), go = $('go'), out = $('out'), state = $('state'), seen = $('seen'), bar = $('bar');
const STAGES = ['', 'Step 1 of 3: fetching Python (6 MB on the first visit).', 'Step 2 of 3: fetching the algebra libraries (17 MB on the first visit).', 'Step 3 of 3: starting the solver.'];
const EXAMPLES = ["y' = y(1 - y), y(0) = 1/2", "y'' + y = sin(x)", "x y' + y = x^2", "(2xy + 3) dx + (x^2 - 1) dy = 0", "x' = x + 2y, y' = 2x + y", 'int x exp(x) dx', 'int_0^pi x sin(x) dx', 'int_0^1 1/x dx', "y'' + y = 0, y(0) = 0, y(pi) = 1", "y' + y = f(t), f(t) = 0 for t < 2, 3 for t > 2, y(0) = 1"];
const REPO = 'https://github.com/ToukoUrsin/plugback/issues/new';
const KEYS = [["y'", "'"], ['∫', 'int  dx', 4], ['√', 'sqrt()', 5], ['xⁿ', '^'], ['( )', '()', 1], ['eˣ', 'e^()', 3], ['π', 'pi'], ['u(t − a)', 'u(t - )', 6], ['=', '='], [',', ', ']];
let worker, ready = false, reader = false, job = null, id = 0, readId = 0, clock = 0, began = 0;
window.page = { log: [] };                               // for the tests

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
function math(tex, block) {
  const parts = block ? tex.split(',\\quad ') : [];
  if (parts.length > 1) { const e = el('div', 'math several'); e.append(...parts.map((p, i) => math('\\displaystyle ' + p + (i < parts.length - 1 ? ',' : '')))); return e; }
  const e = el(block ? 'div' : 'span', block ? 'math' : '');
  try { katex.render(block ? '\\displaystyle ' + tex : tex, e, { throwOnError: true, displayMode: false, strict: false, output: 'htmlAndMathml' }); } catch { e.textContent = tex; e.dataset.raw = '1'; }
  return e;
}
// ---- texts that can be spelled in two ways: one button for each meaning
function choices(list, lead) {
  const box = el('div', 'choices');
  if (lead) box.append(el('p', 'small', lead));
  list.forEach(([label, text]) => { const b = el('button', '', label); b.type = 'button'; b.onclick = () => { if (job) return; q.value = text; look(); ask(); }; box.append(b); });
  return box;
}
const link = text => location.href.split('#')[0] + '#q=' + encodeURIComponent(text);
function sentence(e, s) { s.split('$').forEach((t, i) => { if (t) e.append(i % 2 ? math(t) : t); }); return e; }

// ---- the worker
function launch() {
  ready = reader = false;
  worker = new Worker('worker.js?v=__V__', { type: 'module' });
  worker.onmessage = e => hear(e.data);
  worker.onerror = e => hear({ t: 'fail', why: e.message || 'the solver could not be loaded' });
  if (job) worker.postMessage(job.send);
}
function hear(m) {
  if (m.t === 'load') { if (!ready) say(STAGES[m.n]); }
  else if (m.t === 'reader') { reader = true; look(); }
  else if (m.t === 'ready') { ready = true; page.ready = m; if (job) run(); else say('Ready.'); }
  else if (m.t === 'fail') { page.fail = m; worker.terminate(); worker = null; finish(); say('The solver could not start: ' + m.why + '. Please reload the page.'); }
  else if (m.t === 'read') { if (m.id === readId && !job) show(m.d); }
  else if (job && m.id === job.send.id) {
    if (m.t === 'part') part(m.part, m.d); else { page.last = m; finish(); done(m.d); }
  }
}
function say(s) { state.textContent = s; }

// ---- while typing
let pause;
function look() {
  const text = q.value.trim();
  if (!text) { seen.replaceChildren(HINT); return; }
  if (reader && !job && worker) worker.postMessage({ t: 'read', id: ++readId, text });
}
const HINT = $('hint');
function show(d) {
  if (d.why) { seen.replaceChildren(el('p', 'why', d.why), ...(d.choices && d.choices.length ? [choices(d.choices)] : [])); return; }
  const box = el('div');
  box.append(el('p', 'small', 'Understood as'), ...d.tex.map(t => math(t, true)), el('p', 'small', d.notes.join(' ')));
  if (d.choices && d.choices.length) box.append(choices(d.choices, 'Did you mean something else?'));
  seen.replaceChildren(box); reach(seen);
}
q.addEventListener('input', () => { clearTimeout(pause); pause = setTimeout(look, 200); });
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!job) $('form').requestSubmit(); } });

// ---- one question
$('form').addEventListener('submit', e => { e.preventDefault(); if (job) stop('You stopped it.'); else ask(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && job) stop('You stopped it.'); });

function ask() {
  const text = q.value.trim();
  if (!text) { q.focus(); return; }
  history.replaceState(null, '', '#q=' + encodeURIComponent(text)); page.asked = text;
  job = { send: { t: 'ask', id: ++id, text, seconds: +$('limit').value }, got: {} };
  go.textContent = 'Stop'; go.classList.add('stop');
  out.hidden = true; out.replaceChildren();
  if (worker) worker.postMessage(job.send); else { page.fail = null; launch(); }
  if (ready) run(); else say('Your question waits until the solver has started. ' + state.textContent);
}
function run() {
  began = performance.now(); bar.hidden = false;
  const limit = job.send.seconds;
  const tick = () => {
    const s = (performance.now() - began) / 1000;
    bar.firstElementChild.style.width = Math.min(100, 100 * s / limit) + '%';
    if (s > limit + 4) { stop('The time limit of ' + limit + ' s was reached inside a calculation that cannot be interrupted, so the solver was ended.'); return; }
    const g = job.got, now = g.check ? 'Checked, writing the steps: ' : g.answer ? 'Answer found, testing it: ' : 'Working: ';
    say(now + s.toFixed(0) + ' of at most ' + limit + ' s.' + (!g.answer && !g.check && g.tried ? ' No result yet from ' + g.tried + '; trying the next.' : ''));
  };
  tick(); clock = setInterval(tick, 200);
}
function finish() {
  clearInterval(clock); bar.hidden = true; job = null;
  go.textContent = 'Solve'; go.classList.remove('stop'); say('');
}
function stop(why) {
  const got = job.got; worker.terminate(); finish(); page.stopped = why;
  if (got.status) { settled(got); out.append(el('p', 'small', why)); }
  else if (got.answer) { got.check ||= { state: 'not checked', say: 'The calculation ended before the test was done.' }; draw(got); out.append(el('p', 'small', why)); }
  else { out.replaceChildren(el('h2', '', 'No answer'), el('p', '', why)); out.hidden = false; }
  say('The solver is starting again.'); launch();
}
function part(name, d) {
  if (name === 'input') { show(d); job.got.input = d; return; }
  if (name === 'tried') { job.got.tried = d.part; return; }
  if (name === 'result') { Object.assign(job.got, d); settled(job.got); return; }
  if (name === 'answer') Object.assign(job.got, d); else job.got[name] = d;
  if (name === 'check') for (const k of ['exists', 'note', 'diverges_when', 'hint2']) if (d[k]) job.got.answer[k] = d[k];
  draw(job.got);
}
function done(d) {
  say(d.seconds ? 'Done in ' + Object.values(d.seconds).reduce((a, b) => a + b, 0).toFixed(1) + ' s.' : '');
  if (d.status === 'answer') draw(d);
  else if (d.status === 'diverges' || d.status === 'no solution') settled(d);
  else if (d.status === 'refused') { show(d); say(d.choices && d.choices.length ? 'Please choose what you mean.' : 'Not solved: the text could not be read.'); q.focus(); }
  else {
    out.replaceChildren(el('h2', '', 'No answer'), el('p', '', d.status === 'broken' ? 'The solver stopped with an error: ' + d.why : d.why));
    if (d.tried) { const u = el('ul'); d.tried.forEach(t => u.append(el('li', '', t))); out.append(el('p', '', 'What was tried:'), u); }
    out.hidden = false;
  }
}

// ---- the result
function draw(d) {
  const doubt = d.input && d.input.doubt, a = d.answer, c = d.check, good = c && c.state === 'checked', box = el('div', 'answer ' + (!c ? 'wait' : good ? 'good' : 'open'));
  if (c && !good) box.append(el('p', 'badge', c.failed ? 'A test speaks against this answer: do not rely on it' : 'Found, but could not be checked: this may be wrong'));
  if (d.solved) { d.solved.tex.forEach(t => box.append(math(t, true))); for (const k of ['valid_when', 'exists']) if (d.solved[k]) box.append(sentence(el('p', 'holds'), d.solved[k].say)); if (d.solved.hint2) box.append(sentence(el('p', 'holds'), d.solved.hint2)); box.append(el('p', 'small', 'The program found it in this form; both were tested:')); }
  if (a.each) a.each.forEach(s => { s.tex.forEach(t => box.append(math(t, true))); if (s.valid_when) box.append(sentence(el('p', 'holds'), (good ? '' : 'Not tested: ') + s.valid_when.say)); if (s.exists) box.append(sentence(el('p', 'holds'), s.exists.say)); });
  else a.tex.forEach(t => box.append(math(t, true)));
  if (a.number) box.append(el('p', 'small', '≈ ' + a.number));
  if (a.valid_when) box.append(sentence(el('p', 'holds'), (good ? '' : 'Not tested yet: ').replace('yet', c ? 'successfully' : 'yet') + a.valid_when.say));
  if (a.diverges_when) box.append(sentence(el('p', 'holds'), a.diverges_when.say));
  if (a.exists) box.append(sentence(el('p', 'holds'), a.exists.say));
  if (a.note) box.append(sentence(el('p', 'holds'), a.note));
  if (a.hint2) box.append(sentence(el('p', 'holds'), a.hint2));
  if (a.hint) box.append(sentence(el('p', 'holds'), a.hint));
  if (!c) box.append(el('p', 'small', 'The check is running.'));
  else { if (good) box.append(el('p', 'badge', c.upto ? 'Checked in part' : doubt ? 'Checked for this way of reading it' : a.complex ? 'Checked, complex solutions' : 'Checked')); if (doubt) box.append(el('p', '', doubt)); box.append(sentence(el('p'), c.say)); if (doubt && d.input.choices.length) box.append(choices(d.input.choices, 'If you meant something else:')); }
  const nodes = [el('h2', '', a.unfinished ? 'Not finished' : 'Answer'), box];
  const cp = el('div', 'copy'), copy = (n, s) => { const b = el('button', '', n); b.type = 'button'; b.onclick = async () => { try { await navigator.clipboard.writeText(s); b.textContent = 'Copied'; } catch { b.textContent = 'Copying is not allowed here'; } setTimeout(() => { b.textContent = n; }, 1500); }; cp.append(b); };
  const s = d.solved || a;
  copy('Copy as text', s.text.join('\n')); copy('Copy as TeX', s.tex.join(' \\\\ ')); copy('Copy link', link(page.asked));
  nodes.push(cp);
  wrong(s.text.join('\n') + '\n' + (good ? 'Checked. ' : 'Not checked. ') + (c ? c.say : ''), nodes);
  explain(d, nodes);
  out.replaceChildren(...nodes); out.hidden = false; reach(out);
}
function settled(d) {                                     // no answer, but a result: the integral has no finite value, or nothing fits the given values
  const c = d.check, good = c.state === 'checked', box = el('div', 'answer ' + (good ? 'fact' : 'open'));
  if (!good) box.append(el('p', 'badge', 'Found, but could not be checked'));
  box.append(sentence(el('p'), c.say));
  if (good) box.append(el('p', 'badge', 'Checked'));
  const nodes = [el('h2', '', d.status === 'diverges' ? 'No finite value' : 'No solution'), box];
  wrong((d.status === 'diverges' ? 'No finite value. ' : 'No solution. ') + c.say, nodes);
  explain(d, nodes);
  out.replaceChildren(...nodes); out.hidden = false; reach(out);
}
function wrong(says, nodes) {                             // opens a prefilled form on GitHub; nothing is sent before it is submitted there
  const a = $('report'), b = el('a', '', 'Report a wrong answer'), p = el('p', 'small');
  b.href = a.href = REPO + '?title=' + encodeURIComponent('Wrong answer: ' + page.asked.slice(0, 120)) + '&body=' + encodeURIComponent('Problem:\n```\n' + page.asked + '\n```\nPlugback says:\n```\n' + says.slice(0, 1500) + '\n```\nWhat is wrong:\n');
  for (const l of [a, b]) { l.target = '_blank'; l.rel = 'noopener noreferrer'; }
  p.append(b); nodes.push(p);
}
function explain(d, nodes) {
  if (d.steps && d.steps.full) {
    const ol = el('ol', 'steps');
    d.steps.list.forEach(t => { const li = el('li'); li.append(sentence(el('p'), t.say), ...t.lines.map(l => math(l, true))); ol.append(li); });
    nodes.push(el('h2', '', 'Steps'), el('p', 'small', 'Method: ' + d.method.name + '. Every line was tested by the program before it was shown.'), ol);
  } else if (d.method && d.steps) {
    nodes.push(el('h2', '', 'How it was found'), el('p', '', (d.method.say || d.method.name) + ' There are no steps to show for this one.'));
  }
}
function reach(box) {                                    // a formula that is wider than its place can be scrolled with the keyboard too
  box.querySelectorAll('.math').forEach(e => { if (e.scrollWidth > e.clientWidth + 1) { e.tabIndex = 0; e.setAttribute('role', 'group'); e.setAttribute('aria-label', 'wide formula, can be scrolled'); } else e.removeAttribute('tabindex'); });
}
addEventListener('resize', () => reach(document));

// ---- small things
EXAMPLES.forEach(t => { const b = el('button', '', t), li = el('li'); b.type = 'button'; b.onclick = () => { if (job) return; q.value = t; look(); ask(); scrollTo({ top: 0 }); }; li.append(b); document.querySelector('#examples ul').append(li); });
KEYS.forEach(([label, text, at]) => {
  const b = el('button', '', label); b.type = 'button'; b.setAttribute('aria-label', 'insert ' + text.trim());
  b.onclick = () => { const s = q.selectionStart, e = q.selectionEnd; q.setRangeText(text, s, e, 'end'); if (at !== undefined) q.selectionStart = q.selectionEnd = s + at; q.focus(); q.dispatchEvent(new Event('input')); };
  $('keys').append(b);
});
function typed() {                                       // #q=.. of a shared link: put in and solved
  const m = /^#q=(.+)$/s.exec(location.hash);
  if (!m) return false;
  const form = /%2B/i.test(m[1]) && !/%20| /.test(m[1]);   // + stands for a space only in links that some other program has written
  try { q.value = decodeURIComponent(form ? m[1].replace(/\+/g, '%20') : m[1]).slice(0, 4000); } catch { return false; }
  return Boolean(q.value.trim());
}
addEventListener('hashchange', () => { if (!job && typed()) { look(); ask(); } });
const shared = typed();
if (typeof WebAssembly === 'undefined') say('This browser cannot run the solver: it has no WebAssembly.'); else { launch(); if (shared) ask(); }
