// UI for the live creature: loads the trained rule, runs it every frame with
// WebGPU (or the WebGL2 fallback), renders the state, and turns pointer drags
// into wounds.
import { GLEngine, GLRenderer } from './gl-engine.js';
import { inspectCell } from './inspect.js';
import { CanvasRenderer, loadModel, makeEngine } from './renderer.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view');
const params = new URLSearchParams(location.search);
const modelName = params.get('model') || 'creatures';

function showFallback(msg) {
  const f = $('fallback');
  f.hidden = false;
  f.innerHTML = msg;
  $('hint').hidden = true;
}

/** WebGPU when available, otherwise WebGL2 (?gl forces the fallback). */
async function createBackend(model) {
  const adapter = !params.has('gl') && await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (adapter) {
    const device = await adapter.requestDevice();
    device.lost.then((info) => showFallback(`The GPU device was lost (${info.message}). Reload to restart.`));
    const eng = makeEngine(device, model);
    return { eng, view: new CanvasRenderer(device, eng, canvas, model.renderSrc), backend: 'WebGPU' };
  }
  const gl = canvas.getContext('webgl2', { antialias: false });
  if (!gl) throw new Error('This page needs WebGPU or WebGL2.');
  const eng = new GLEngine(gl, model, { seed: (Math.random() * 2 ** 32) >>> 0 });
  return { eng, view: new GLRenderer(eng, canvas), backend: 'WebGL2' };
}

async function main() {
  const model = await loadModel(modelName);
  const { meta } = model;
  const { eng, view, backend } = await createBackend(model);
  $('backend').textContent = backend;
  // Genome models: one button per species; picking one sets the genome every
  // cell reads and plants a fresh seed.
  let rewound = null; // index of the snapshot being viewed, or null when live
  const species = meta.genomes ? Object.keys(meta.genomes) : [];
  const pickSpecies = (name) => {
    eng.setGenome(meta.genomes[name]);
    rewound = null;
    $('rewindOut').textContent = 'live';
    eng.reset(); // (the rewind ring is created below; reset() skips it until then)
    for (const b of document.querySelectorAll('#speciesBtns button')) b.setAttribute('aria-pressed', String(b.dataset.name === name));
  };
  if (species.length) {
    $('speciesSel').hidden = false;
    for (const name of species) {
      const b = document.createElement('button');
      b.textContent = name[0].toUpperCase() + name.slice(1);
      b.dataset.name = name;
      b.onclick = () => pickSpecies(name);
      $('speciesBtns').append(b);
    }
    pickSpecies(params.get('species') && meta.genomes[params.get('species')] ? params.get('species') : species[0]);
  } else {
    eng.reset();
  }


  const ui = {
    running: true,
    speed: 2,
    brush: 4,
    mode: 0,
    morph: 4,
    morphScale: [1, 1, 1],
    cursor: [-1, -1],
    pendingSteps: 0,
    tool: 0, // 0 cut, 1 toxin, 2 growth factor, 'inspect'
    inspect: null, // [x, y] of the inspected cell
  };
  const SNAP_EVERY = 10;
  eng.enableHistory(60); // 60 snapshots x 10 steps = the last 600 steps
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { ui.speed = 1; $('speed').value = 1; $('speedOut').textContent = 1; }

  // ---- controls ----
  const setRunning = (v) => {
    ui.running = v;
    $('play').textContent = v ? 'Pause' : 'Play';
    $('play').setAttribute('aria-pressed', String(v));
  };
  // Continuing after a rewind resumes from the rewound state (history branches there).
  const leaveRewind = () => {
    if (rewound === null) return;
    eng.truncateHistory(rewound);
    rewound = null;
    $('rewindOut').textContent = 'live';
  };
  const reset = () => { rewound = null; $('rewindOut').textContent = 'live'; eng.reset(); };
  $('play').onclick = () => { leaveRewind(); setRunning(!ui.running); };
  $('stepBtn').onclick = () => { leaveRewind(); setRunning(false); ui.pendingSteps++; };
  $('reset').onclick = reset;
  $('speed').oninput = (e) => { ui.speed = +e.target.value; $('speedOut').textContent = ui.speed; };
  $('brush').oninput = (e) => { ui.brush = +e.target.value; $('brushOut').textContent = ui.brush; };
  const setMode = (m) => {
    ui.mode = m;
    document.querySelector(`input[name=mode][value="${m}"]`).checked = true;
    $('morphSel').hidden = m !== 2;
    document.dispatchEvent(new CustomEvent('nc:mode', { detail: m }));  // guide.js updates the caption
  };
  for (const r of document.querySelectorAll('input[name=mode]')) r.onchange = (e) => setMode(+e.target.value);
  $('morph').onchange = (e) => { ui.morph = +e.target.value; };
  for (const r of document.querySelectorAll('input[name=tool]')) {
    r.onchange = (e) => { ui.tool = e.target.value === 'inspect' ? 'inspect' : +e.target.value; };
  }

  // ---- rewind ----
  $('rewind').oninput = (e) => {
    setRunning(false);
    rewound = +e.target.value;
    $('rewindOut').textContent = `step ${eng.restore(rewound)}`;
  };
  const syncRewind = () => {
    if (rewound !== null) return;
    $('rewind').max = Math.max(eng.hist.count - 1, 0);
    $('rewind').value = $('rewind').max;
  };
  $('aboutBtn').onclick = () => $('about').showModal();
  addEventListener('keydown', (e) => {
    if (e.target.closest?.('input, dialog')) return;
    if (e.key === ' ') { e.preventDefault(); leaveRewind(); setRunning(!ui.running); }
    else if (e.key === '.') { leaveRewind(); setRunning(false); ui.pendingSteps++; }
    else if (e.key === 'r' || e.key === 'R') reset();
    else if (e.key === 'v' || e.key === 'V') setMode((ui.mode + 1) % 3);
  });

  // ---- pointer: drag = wound, shift-click / long-press = new seed ----
  const toCell = (e) => view.toCell(e);
  let drag = null, longPress = 0;
  const cutAlong = (a, b) => {
    const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / (ui.brush * 0.5)));
    for (let i = 1; i <= n; i++) {
      eng.brush(a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n, ui.brush, ui.tool, 0.6);
    }
  };
  canvas.addEventListener('pointerdown', (e) => {
    const p = toCell(e);
    canvas.setPointerCapture(e.pointerId);
    if (e.shiftKey) { eng.plantSeed(Math.floor(p[0]), Math.floor(p[1])); return; }
    if (ui.tool === 'inspect') { ui.inspect = [Math.floor(p[0]), Math.floor(p[1])]; showInspector(); return; }
    drag = p;
    eng.brush(p[0], p[1], ui.brush, ui.tool, 0.6);
    $('hint').classList.add('gone');
    clearTimeout(longPress);
    if (e.pointerType === 'touch') {
      longPress = setTimeout(() => { if (drag && Math.hypot(drag[0] - p[0], drag[1] - p[1]) < 0.5) eng.plantSeed(Math.floor(p[0]), Math.floor(p[1])); }, 650);
    }
  });
  canvas.addEventListener('pointermove', (e) => {
    const p = toCell(e);
    ui.cursor = p;
    if (drag) { cutAlong(drag, p); drag = p; }
  });
  const end = () => { drag = null; clearTimeout(longPress); };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);
  canvas.addEventListener('pointerleave', () => { ui.cursor = [-1, -1]; });

  // ---- stats (occasional readback; 48x48x16 floats is ~150 KB) ----
  let reading = false, lastSteps = 0, lastT = performance.now();
  async function stats() {
    if (reading) return;
    reading = true;
    const s = await eng.readState();
    let alive = 0;
    const mags = [[], [], []];
    for (let i = 0; i < s.length; i += eng.CH) {
      if (s[i + 3] <= 0.1) continue;
      alive++;
      for (let k = 0; k < 3; k++) mags[k].push(Math.abs(s[i + ui.morph + k]));
    }
    // Normalise each shown morphogen by its 90th-percentile magnitude.
    ui.morphScale = mags.map((m) => {
      if (!m.length) return 1;
      m.sort((a, b) => a - b);
      return 1 / Math.max(m[Math.floor(m.length * 0.9)], 1e-3);
    });
    $('stAlive').textContent = alive;
    if (ui.inspect) drawInspector(inspectCell(eng, s, ...ui.inspect));
    const now = performance.now();
    $('stRate').textContent = Math.round(((eng.stepCount - lastSteps) * 1000) / (now - lastT));
    lastSteps = eng.stepCount; lastT = now;
    reading = false;
  }
  setInterval(stats, 500);

  // ---- inspector drawing ----
  const bars = (vals, h, colour) => {
    const m = Math.max(...vals.map(Math.abs), 1e-6), bw = 256 / vals.length;
    return vals.map((v, i) => {
      const bh = (Math.abs(v) / m) * (h / 2 - 2);
      return `<rect x="${i * bw + 1}" y="${v >= 0 ? h / 2 - bh : h / 2}" width="${bw - 2}" height="${bh}" fill="${colour(i)}"><title>ch ${i}: ${v.toFixed(3)}</title></rect>`;
    }).join('') + `<line x1="0" x2="256" y1="${h / 2}" y2="${h / 2}" stroke="rgba(255,255,255,0.2)"/>`;
  };
  const chColour = (i) => ['#ff6b6b', '#6bff8e', '#6bb5ff', '#e6e9f2'][i] ?? 'var(--accent-2)';
  function showInspector() {
    $('inspector').hidden = false;
    $('inspXY').textContent = `(${ui.inspect[0]}, ${ui.inspect[1]})`;
    stats();
  }
  function drawInspector(r) {
    $('inspChannels').innerHTML = bars(r.channels, 70, chColour);
    $('inspNet').hidden = !r.hidden;
    if (!r.hidden) return;
    const m = Math.max(...r.hidden, 1e-6);
    $('inspHidN').textContent = r.hidden.length;  // 128 or 192, depending on the model
    $('inspHidden').setAttribute('viewBox', `0 0 ${r.hidden.length * 2} 20`);
    $('inspHidden').innerHTML = r.hidden.map((v, i) => `<rect x="${i * 2}" y="0" width="2" height="20" fill="rgba(255,143,177,${(v / m).toFixed(3)})"/>`).join('');
    $('inspUpdate').innerHTML = bars(r.update, 70, chColour);
  }

  function tick() {
    if (rewound === null) {
      const before = eng.stepCount;
      if (ui.running) eng.step(ui.speed);
      else if (ui.pendingSteps) { eng.step(ui.pendingSteps); ui.pendingSteps = 0; }
      if (Math.floor(eng.stepCount / SNAP_EVERY) > Math.floor(before / SNAP_EVERY) || eng.hist.count === 0) {
        eng.snapshot();
        syncRewind();
      }
    }
    $('stStep').textContent = eng.stepCount;

    view.draw(ui);
  }
  const frame = () => { tick(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
  window.__nca = eng; // handy for debugging and automated checks
  window.__app = { ui, tick, stats }; // tick: for automated checks (rAF stops in hidden tabs)
}

main().catch((e) => { console.error(e); showFallback(`Something went wrong: ${e.message}`); });
