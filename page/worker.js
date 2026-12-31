// The solver: Pyodide, SymPy (compiled ahead), python-flint and plugback. The page may end this worker at any time and start a new one.
import { loadPyodide } from './py/pyodide.mjs';

const FLINT = 'lib/python_flint-0.9.0-cp314-cp314-pyemscripten_2026_0_wasm32.whl';
const NUMPY = 'lib/numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl';
const t0 = performance.now(), times = {}, waiting = [];
const mark = n => { times[n] = Math.round(performance.now() - t0); };
const get = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u + ': ' + r.status); return new Uint8Array(await r.arrayBuffer()); };
const unzip = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u + ': ' + r.status); return new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); };
// The reader of the notation alone, straight from the archive: it needs neither SymPy nor the rest of plugback, which would load both.
const EARLY = `
import importlib.util, json, zipimport
_z = zipimport.zipimporter('/lib-page/plugback.zip/plugback/steps')
_s = _z.find_spec('read')
_r = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_r)
def early(text):
    try:
        q = _r.read(text)
        return json.dumps({'tex': q.tex, 'notes': q.notes, 'doubt': q.doubt, 'choices': q.choices})
    except _r.Refused as e:
        return json.dumps({'why': str(e), 'choices': e.choices})
    except RecursionError:
        return json.dumps({'why': 'This is nested too deeply.'})
early
`;
let py, plugback, early, full = false;

function timer() {
  // Python looks into its "interrupt buffer" every few instructions. This one is no memory but a clock: it says 2 (stop) once when the time is over.
  // So the solver keeps its time limits without shared memory, which would need headers that simple hosts do not send.
  let at = Infinity;
  py.setInterruptBuffer({ get 0() { if (Date.now() < at) return 0; at = Infinity; return 2; }, set 0(_) { /* Python clears the bell; nothing to do */ } });
  return s => { at = s > 0 ? Date.now() + s * 1000 : Infinity; };
}

// The large WebAssembly file lies on the host in compressed form, because not every host compresses it by itself.
const fetched = self.fetch.bind(self);
self.fetch = async (u, o) => {
  if (!/\/pyodide\.asm\.wasm$/.test(String(u && u.url || u))) return fetched(u, o);
  const r = await fetched(String(u && u.url || u) + '.zipgz');
  if (!r.ok) throw new Error('pyodide.asm.wasm: ' + r.status);
  return new Response(r.body.pipeThrough(new DecompressionStream('gzip')), { headers: { 'Content-Type': 'application/wasm' } });
};

function late(url) {                                     // numpy: fetched when a method first asks for it
  const r = new XMLHttpRequest();
  r.open('GET', url, false);
  r.responseType = 'arraybuffer';
  r.send();
  if (r.status !== 200) throw new Error(url + ': ' + r.status);
  py.unpackArchive(r.response, 'wheel');
  times.numpy = Math.round(performance.now() - t0);
}

async function start() {
  const files = [unzip('lib/plugback.zipgz?v=__V__'), unzip('lib/mpmath.zipgz'), unzip('lib/sympy.zipgz'), get(FLINT)];
  files.forEach(f => f.catch(() => {}));
  postMessage({ t: 'load', n: 1 });
  py = await loadPyodide({ indexURL: new URL('./py/', location.href).href });
  mark('python');
  const put = (n, b) => { py.FS.mkdirTree('/lib-page'); py.FS.writeFile('/lib-page/' + n, b); py.runPython('import sys; sys.path.insert(0, "/lib-page/' + n + '")'); };
  put('plugback.zip', await files[0]);
  early = py.runPython(EARLY);
  mark('reader');
  postMessage({ t: 'reader' });
  await turn();
  postMessage({ t: 'load', n: 2 });
  put('mpmath.zip', await files[1]);
  put('sympy.zip', await files[2]);
  mark('fetched');
  py.unpackArchive(await files[3], 'wheel');
  mark('unpacked');
  postMessage({ t: 'load', n: 3 });
  py.runPython('import sympy');
  mark('sympy');
  plugback = py.pyimport('plugback.browser');
  plugback.late('numpy', () => late(NUMPY));
  await turn();
  py.runPython('import flint');
  mark('flint');
  plugback.start(timer());
  full = true;
  mark('ready');
  postMessage({ t: 'ready', times, heap: py._module.HEAPU8.length, isolated: self.crossOriginIsolated });
}

const turn = () => new Promise(r => setTimeout(r));      // lets waiting messages in

function handle(m) {
  if (m.t === 'read') {
    if (early) postMessage({ t: 'read', id: m.id, d: JSON.parse(early(m.text)) });
  } else if (!full) {
    waiting.push(m);
  } else {
    let d;
    try {
      d = JSON.parse(plugback.answer(m.text, m.seconds, (part, s) => { if (part !== 'done') postMessage({ t: 'part', id: m.id, part, d: JSON.parse(s) }); }));
    } catch (e) {
      d = { status: 'broken', why: String(e.message || e).trim().split('\n').pop().slice(0, 300) };
    }
    postMessage({ t: 'end', id: m.id, d, heap: py._module.HEAPU8.length, times });
  }
}

onmessage = e => handle(e.data);
start().then(() => { waiting.splice(0).forEach(handle); }, e => postMessage({ t: 'fail', why: String(e.message || e).slice(-400) }));
