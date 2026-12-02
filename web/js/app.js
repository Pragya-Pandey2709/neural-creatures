// UI for the live creature: loads the trained rule, runs it every frame with
// WebGPU, renders the state buffer, and turns pointer drags into wounds.
import { NCAEngine, shaderDefines } from './engine.js';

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

async function loadText(p) {
  const r = await fetch(p);
  if (!r.ok) throw new Error(`${p}: ${r.status}`);
  return r.text();
}

async function main() {
  if (!navigator.gpu) {
    showFallback('This page needs WebGPU (Chrome/Edge 113+, Safari 26+, or Firefox 141+ on Windows).<br>A WebGL2 fallback is on the roadmap.');
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) { showFallback('No WebGPU adapter is available on this device.'); return; }
  const device = await adapter.requestDevice();
  device.lost.then((info) => showFallback(`The GPU device was lost (${info.message}). Reload to restart.`));

  const [meta, weights, update, life, brush, render, updatePlastic, lifePlastic] = await Promise.all([
    fetch(`models/${modelName}.json`).then((r) => r.json()),
    fetch(`models/${modelName}.bin`).then((r) => r.arrayBuffer()),
    loadText('nca.wgsl'), loadText('life.wgsl'), loadText('brush.wgsl'), loadText('render.wgsl'),
    loadText('nca_plastic.wgsl'), loadText('life_plastic.wgsl'),
  ]);
  const eng = new NCAEngine(device, { meta, weights: new Float32Array(weights) },
    { update, life, brush, updatePlastic, lifePlastic },
    { seed: (Math.random() * 2 ** 32) >>> 0 });
  // Genome models: one button per species; picking one sets the genome every
  // cell reads and plants a fresh seed.
  const species = meta.genomes ? Object.keys(meta.genomes) : [];
  const pickSpecies = (name) => {
    eng.setGenome(meta.genomes[name]);
    eng.reset();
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

  // Render pipeline reads the engine's state buffer directly.
  const ctx = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });
  const mod = device.createShaderModule({ code: shaderDefines(render, { CH: eng.CH, W: eng.W, H: eng.H }) });
  const pipe = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: mod, entryPoint: 'vs' },
    fragment: { module: mod, entryPoint: 'fs', targets: [{ format }] },
    primitive: { topology: 'triangle-list' },
  });
  const viewBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const bg = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: eng.stateBuf } }, { binding: 1, resource: { buffer: viewBuf } }],
  });

  const ui = {
    running: true,
    speed: 2,
    brush: 4,
    mode: 0,
    morph: 4,
    morphScale: [1, 1, 1],
    cursor: [-1, -1],
    pendingSteps: 0,
  };
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { ui.speed = 1; $('speed').value = 1; $('speedOut').textContent = 1; }

  function resize() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const r = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(r.width * dpr));
    canvas.height = Math.max(1, Math.round(r.height * dpr));
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  // ---- controls ----
  const setRunning = (v) => {
    ui.running = v;
    $('play').textContent = v ? 'Pause' : 'Play';
    $('play').setAttribute('aria-pressed', String(v));
  };
  $('play').onclick = () => setRunning(!ui.running);
  $('stepBtn').onclick = () => { setRunning(false); ui.pendingSteps++; };
  $('reset').onclick = () => eng.reset();
  $('speed').oninput = (e) => { ui.speed = +e.target.value; $('speedOut').textContent = ui.speed; };
  $('brush').oninput = (e) => { ui.brush = +e.target.value; $('brushOut').textContent = ui.brush; };
  const setMode = (m) => {
    ui.mode = m;
    document.querySelector(`input[name=mode][value="${m}"]`).checked = true;
    $('morphSel').hidden = m !== 2;
  };
  for (const r of document.querySelectorAll('input[name=mode]')) r.onchange = (e) => setMode(+e.target.value);
  $('morph').onchange = (e) => { ui.morph = +e.target.value; };
  $('aboutBtn').onclick = () => $('about').showModal();
  addEventListener('keydown', (e) => {
    if (e.target.closest?.('input, dialog')) return;
    if (e.key === ' ') { e.preventDefault(); setRunning(!ui.running); }
    else if (e.key === '.') { setRunning(false); ui.pendingSteps++; }
    else if (e.key === 'r' || e.key === 'R') eng.reset();
    else if (e.key === 'v' || e.key === 'V') setMode((ui.mode + 1) % 3);
  });

  // ---- pointer: drag = wound, shift-click / long-press = new seed ----
  const toCell = (e) => {
    const r = canvas.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * eng.W, ((e.clientY - r.top) / r.height) * eng.H];
  };
  let drag = null, longPress = 0;
  const cutAlong = (a, b) => {
    const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / (ui.brush * 0.5)));
    for (let i = 1; i <= n; i++) {
      eng.brush(a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n, ui.brush, 0);
    }
  };
  canvas.addEventListener('pointerdown', (e) => {
    const p = toCell(e);
    canvas.setPointerCapture(e.pointerId);
    if (e.shiftKey) { eng.plantSeed(Math.floor(p[0]), Math.floor(p[1])); return; }
    drag = p;
    eng.brush(p[0], p[1], ui.brush, 0);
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
    const now = performance.now();
    $('stRate').textContent = Math.round(((eng.stepCount - lastSteps) * 1000) / (now - lastT));
    lastSteps = eng.stepCount; lastT = now;
    reading = false;
  }
  setInterval(stats, 500);

  const t0 = performance.now();
  function frame() {
    if (ui.running) eng.step(ui.speed);
    else if (ui.pendingSteps) { eng.step(ui.pendingSteps); ui.pendingSteps = 0; }
    $('stStep').textContent = eng.stepCount;

    const v = new ArrayBuffer(48);
    new Float32Array(v, 0, 6).set([canvas.width, canvas.height, ui.cursor[0], ui.cursor[1], ui.brush, (performance.now() - t0) / 1000]);
    new Uint32Array(v, 24, 2).set([ui.mode, ui.morph]);
    new Float32Array(v, 32, 4).set([...ui.morphScale, 0]);
    device.queue.writeBuffer(viewBuf, 0, v);
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    });
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  window.__nca = eng; // handy for debugging and automated checks
}

main().catch((e) => { console.error(e); showFallback(`Something went wrong: ${e.message}`); });
