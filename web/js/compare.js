// Side-by-side: the Hebbian-plastic axolotl and its static control run live on
// the same GPU, from the same seed and update schedule, and every wound is
// applied to both. Below, the measured recovery curves from nca/evaluate.py.
import { CanvasRenderer, loadEngine } from './renderer.js';

const $ = (id) => document.getElementById(id);
const SEED = 20261204; // same stochastic update schedule for both creatures

async function main() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('This page needs WebGPU (Chrome/Edge 113+, Safari 26+).');
  const device = await adapter.requestDevice();
  // ?variant=homeostatic swaps the left creature for the plastic rule with learned synaptic decay.
  const variant = new URLSearchParams(location.search).get('variant') === 'homeostatic' ? 'homeostatic' : 'plastic';
  for (const o of document.querySelectorAll('#variant option')) o.selected = o.value === variant;
  $('variant').onchange = (e) => { location.search = e.target.value === 'plastic' ? '' : `?variant=${e.target.value}`; };
  $('leftName').textContent = variant === 'homeostatic' ? 'Hebbian + decay' : 'Hebbian-plastic';
  const sides = await Promise.all([
    loadEngine(device, `axolotl_${variant}`, SEED),
    loadEngine(device, 'axolotl_static', SEED),
  ]);
  const [plastic, stat] = sides.map((s, i) => ({
    ...s, view: new CanvasRenderer(device, s.eng, $(i ? 'cvStatic' : 'cvPlastic'), s.renderSrc),
  }));
  const engines = [plastic.eng, stat.eng];
  const ui = { running: true, speed: 2, brush: 4, cursor: [-1, -1] };
  const reset = () => engines.forEach((e) => e.reset());
  reset();
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { ui.speed = 1; $('speed').value = 1; $('speedOut').textContent = 1; }

  const setRunning = (v) => {
    ui.running = v;
    $('play').textContent = v ? 'Pause' : 'Play';
    $('play').setAttribute('aria-pressed', String(v));
  };
  $('play').onclick = () => setRunning(!ui.running);
  $('reset').onclick = reset;
  $('speed').oninput = (e) => { ui.speed = +e.target.value; $('speedOut').textContent = ui.speed; };

  // Identical wounds for both. Preset wounds are ones neither model was trained on.
  const W = plastic.eng.W, H = plastic.eng.H;
  const disc = (x, y, r) => engines.forEach((e) => e.brush(x, y, r, 0));
  const fill = (inside) => {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (inside(x + 0.5, y + 0.5)) disc(x + 0.5, y + 0.5, 0.75);
  };
  $('woundHalf').onclick = () => fill((x, y) => y >= H / 2);
  $('woundSlash').onclick = () => fill((x, y) => Math.abs((x - W / 2) - (y - H / 2)) < 2);
  $('woundHead').onclick = () => fill((x, y) => y < H * 0.36);

  for (const side of [plastic, stat]) {
    const cv = side.view.canvas;
    let drag = null;
    const cut = (a, b) => {
      const n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / (ui.brush * 0.5)));
      for (let i = 1; i <= n; i++) disc(a[0] + ((b[0] - a[0]) * i) / n, a[1] + ((b[1] - a[1]) * i) / n, ui.brush);
    };
    cv.addEventListener('pointerdown', (e) => {
      cv.setPointerCapture(e.pointerId);
      drag = side.view.toCell(e);
      disc(drag[0], drag[1], ui.brush);
    });
    cv.addEventListener('pointermove', (e) => {
      const p = side.view.toCell(e);
      ui.cursor = p;
      if (drag) { cut(drag, p); drag = p; }
    });
    const end = () => { drag = null; };
    cv.addEventListener('pointerup', end);
    cv.addEventListener('pointercancel', end);
    cv.addEventListener('pointerleave', () => { ui.cursor = [-1, -1]; });
  }

  // Live readouts: living cells, and how much the plastic synapses are changing.
  let reading = false, lastP = null;
  setInterval(async () => {
    if (reading) return;
    reading = true;
    const count = async (e) => {
      const s = await e.readState();
      let n = 0;
      for (let i = 3; i < s.length; i += e.CH) if (s[i] > 0.1) n++;
      return n;
    };
    $('alivePlastic').textContent = await count(plastic.eng);
    $('aliveStatic').textContent = await count(stat.eng);
    const p = await plastic.eng.readState(plastic.eng.plastBuf);
    if (lastP) {
      let d = 0, n = 0;
      for (let i = 0; i < p.length; i++) if (p[i] !== 0 || lastP[i] !== 0) { d += Math.abs(p[i] - lastP[i]); n++; }
      $('plastAct').textContent = n ? (d / n).toExponential(1) : '0';
    }
    lastP = p;
    reading = false;
  }, 1000);

  function frame() {
    if (ui.running) engines.forEach((e) => e.step(ui.speed));
    $('stStep').textContent = plastic.eng.stepCount;
    plastic.view.draw(ui);
    stat.view.draw(ui);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  window.__pair = engines;

  drawCurves();
}

// ---- measured recovery curves (median relative error after the wound) ----
const LABELS = { circle: 'Circle (trained on)', half: 'Half amputation (unseen)', slash: 'Slash (unseen)' };

async function drawCurves() {
  const r = await fetch('data/m3_recovery.json');
  if (!r.ok) { $('curvesNote').textContent = 'Measured results are not available yet.'; return; }
  const d = await r.json();
  $('curvesNote').textContent = d.note;
  const box = $('curves');
  for (const kind of Object.keys(LABELS)) {
    const series = [['plastic', 'var(--accent)'], ['homeostatic', '#ffd166'], ['static', 'var(--accent-2)']]
      .filter(([k]) => d[k])
      .map(([k, c]) => ({ k, c, ys: d[k][kind].curve, s: d[k][kind] }));
    const ymax = Math.max(...series.flatMap((s) => s.ys)) * 1.05;
    const n = series[0].ys.length;
    const Wd = 320, Ht = 180, L = 40, B = 24;
    const px = (i) => L + (i / (n - 1)) * (Wd - L - 8);
    const py = (v) => 8 + (1 - v / ymax) * (Ht - 8 - B);
    const paths = series.map((s) => `<path d="${s.ys.map((v, i) => `${i ? 'L' : 'M'}${px(i).toFixed(1)},${py(v).toFixed(1)}`).join('')}" fill="none" stroke="${s.c}" stroke-width="2"/>`).join('');
    const ticks = [0, ymax / 2, ymax].map((v) => `<text x="${L - 4}" y="${py(v) + 4}" text-anchor="end">${v.toFixed(2)}</text>`).join('');
    const fig = document.createElement('figure');
    fig.innerHTML = `
      <svg viewBox="0 0 ${Wd} ${Ht}" role="img" aria-label="${LABELS[kind]} recovery curves">
        <line x1="${L}" y1="${Ht - B}" x2="${Wd - 8}" y2="${Ht - B}" class="axis"/>
        <line x1="${L}" y1="8" x2="${L}" y2="${Ht - B}" class="axis"/>
        ${ticks}<text x="${(Wd + L) / 2}" y="${Ht - 4}" text-anchor="middle">steps after wound (0–${d.regen_steps})</text>
        ${paths}
      </svg>
      <figcaption><strong>${LABELS[kind]}</strong><br>
        ${series.map((s) => `<span style="color:${s.c}">${s.k}</span>: healed ${(s.s.success_rate * 100).toFixed(0)}% of ${s.s.n}`).join(' · ')}
      </figcaption>`;
    box.append(fig);
  }
}

main().catch((e) => {
  console.error(e);
  document.querySelector('.pair').insertAdjacentHTML('beforebegin', `<p class="fallback-inline">${e.message}</p>`);
});
