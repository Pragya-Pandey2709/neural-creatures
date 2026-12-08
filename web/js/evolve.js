// Breeding and auto-evolution of genome-coded creatures. Every dish runs the
// same trained rule (models/creatures) with its own 8-number genome; children
// get each gene from one parent at random (uniform crossover) plus Gaussian
// mutation. Same algorithm and traits as nca/evolve.py, which measures it.
import { CanvasRenderer, loadModel, makeEngine } from './renderer.js';
import { TRAITS, meanColour, scoreTrait } from './traits.js';

const $ = (id) => document.getElementById(id);
const POP = 6, ELITE = 2, GROW_STEPS = 200;

let nextId = 1;
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const crossover = (a, b) => a.map((g, i) => (Math.random() < 0.5 ? g : b[i]));
const mutate = (g, sigma) => g.map((v) => v + gauss() * sigma);

async function main() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('This page needs WebGPU (Chrome/Edge 113+, Safari 26+).');
  const device = await adapter.requestDevice();
  const model = await loadModel('creatures');
  const species = model.meta.genomes;

  // ---- dishes: one engine + canvas each ----
  const dishes = [];
  for (let i = 0; i < POP; i++) {
    const fig = document.createElement('figure');
    fig.className = 'dish';
    fig.innerHTML = `<button class="dish-btn" aria-pressed="false"><div class="stage"><canvas></canvas></div></button>
      <figcaption><span class="dish-name"></span> <span class="small dish-score"></span></figcaption>`;
    $('dishes').append(fig);
    const eng = makeEngine(device, model);
    const view = new CanvasRenderer(device, eng, fig.querySelector('canvas'), model.renderSrc);
    const d = { fig, eng, view, ind: null, selected: false };
    fig.querySelector('.dish-btn').onclick = () => toggleSelect(d);
    dishes.push(d);
  }

  // ---- individuals and lineage ----
  const lineage = []; // every individual ever made: {id, gen, genome, parents, label, colour, score}
  let gen = 0;
  const history = []; // per generation: {gen, best, mean, trait}
  const ui = { speed: 4, sigma: 0.15, auto: false, trait: 'size' };

  function place(d, ind) {
    d.ind = ind;
    d.eng.setGenome(ind.genome);
    d.eng.reset();
    d.fig.querySelector('.dish-name').textContent = ind.label;
    d.fig.querySelector('.dish-btn').setAttribute('aria-label', `${ind.label}: select as a parent`);
    d.fig.querySelector('.dish-score').textContent = '';
  }

  function newIndividual(genome, parents, label) {
    const ind = { id: nextId++, gen, genome, parents, label, colour: '#666', score: null };
    lineage.push(ind);
    return ind;
  }

  function restart() {
    gen = 0;
    lineage.length = 0;
    history.length = 0;
    const names = Object.keys(species);
    const g = names.map((n) => species[n]);
    const mix = (a, b) => a.map((v, i) => (v + b[i]) / 2);
    const start = [...names.map((n, i) => [g[i], [], n]), [mix(g[0], g[1]), [], `${names[0]}×${names[1]}`], [mix(g[2], g[3]), [], `${names[2]}×${names[3]}`]];
    start.forEach(([genome, parents, label], i) => place(dishes[i], newIndividual(genome, parents, label)));
    clearSelection();
    drawTree();
    drawChart();
  }

  // ---- selection UI ----
  const selected = () => dishes.filter((d) => d.selected);
  function toggleSelect(d) {
    if (ui.auto) return;
    d.selected = !d.selected;
    if (selected().length > 2) selected().find((x) => x !== d).selected = false;
    refreshSelection();
  }
  function refreshSelection() {
    for (const x of dishes) x.fig.querySelector('.dish-btn').setAttribute('aria-pressed', String(x.selected));
    const n = selected().length;
    $('breed').disabled = n !== 2;
    $('mutate').disabled = n !== 1;
    $('status').textContent = n === 2 ? 'Ready to breed.' : n === 1 ? 'One parent selected: breed needs two, or mutate this one.' : 'Click two dishes to choose parents.';
  }
  function clearSelection() {
    for (const d of dishes) d.selected = false;
    refreshSelection();
  }

  // Next generation: parents are kept (regrown from a seed), the rest are children.
  function nextGeneration(parents, makeChild) {
    gen++;
    const kept = parents.map((p) => newIndividual(p.genome, [p.id], p.label.split(' ')[0]));
    const kids = [];
    for (let i = kept.length; i < POP; i++) kids.push(newIndividual(...makeChild(i)));
    [...kept, ...kids].forEach((ind, i) => place(dishes[i], ind));
    kept.forEach((k) => { k.label = `${k.label} (kept)`; });
    clearSelection();
    drawTree();
  }
  const label = (i) => `G${gen}·${i + 1}`; // called after gen++, so this is the child's generation
  function breed(a, b) {
    nextGeneration([a, b], (i) => [mutate(crossover(a.genome, b.genome), ui.sigma), [a.id, b.id], label(i)]);
  }
  $('breed').onclick = () => { const [a, b] = selected().map((d) => d.ind); breed(a, b); };
  $('mutate').onclick = () => {
    const [a] = selected().map((d) => d.ind);
    nextGeneration([a], (i) => [mutate(a.genome, ui.sigma), [a.id], label(i)]);
  };
  $('restart').onclick = () => { setAuto(false); restart(); };
  $('sigma').oninput = (e) => { ui.sigma = +e.target.value; $('sigmaOut').textContent = ui.sigma.toFixed(2); };
  $('speed').oninput = (e) => { ui.speed = +e.target.value; $('speedOut').textContent = ui.speed; };
  for (const [k, t] of Object.entries(TRAITS)) $('trait').insertAdjacentHTML('beforeend', `<option value="${k}">${t.label}</option>`);
  $('trait').onchange = (e) => {
    // New trait: regrow the current generation so it is scored on the new trait at step GROW_STEPS.
    ui.trait = e.target.value;
    history.length = 0;
    for (const d of dishes) { d.ind.score = null; d.eng.reset(); }
    drawChart();
  };
  const setAuto = (v) => {
    ui.auto = v;
    $('auto').textContent = v ? 'Stop auto-evolution' : 'Start auto-evolution';
    $('auto').setAttribute('aria-pressed', String(v));
    if (v) clearSelection();
    $('status').textContent = v ? `Auto-evolving for ${TRAITS[ui.trait].label.toLowerCase()}…` : 'Click two dishes to choose parents.';
  };
  $('auto').onclick = () => {
    setAuto(!ui.auto);
    // If this generation has already been scored, select from it right away.
    if (ui.auto && !scoring && dishes.every((d) => d.ind.score != null)) selectAndBreed();
  };

  // ---- scoring once a generation has grown ----
  let scoring = false;
  async function scoreGeneration() {
    scoring = true;
    const scores = [];
    for (const d of dishes) {
      const s = await d.eng.readState();
      const v = scoreTrait(s, d.eng.W, d.eng.H, d.eng.CH, ui.trait);
      d.ind.score = v;
      d.ind.colour = meanColour(s, d.eng.W, d.eng.H, d.eng.CH);
      d.fig.querySelector('.dish-score').textContent = `${TRAITS[ui.trait].label.split(' ')[0].toLowerCase()} ${TRAITS[ui.trait].fmt(v)}`;
      scores.push(v);
    }
    history.push({ gen, best: Math.max(...scores), mean: scores.reduce((a, b) => a + b, 0) / scores.length });
    drawChart();
    drawTree();
    scoring = false;
    if (ui.auto) selectAndBreed();
  }
  function selectAndBreed() {
    const ranked = [...dishes].sort((a, b) => b.ind.score - a.ind.score);
    breed(ranked[0].ind, ranked[1].ind);
  }

  // ---- drawing: chart and family tree ----
  function drawChart() {
    const svg = $('chart');
    if (!history.length) { svg.innerHTML = `<text x="140" y="64" text-anchor="middle">Scores appear after each generation grows</text>`; return; }
    const ys = history.flatMap((h) => [h.best, h.mean]);
    const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
    const px = (i) => 30 + (i / Math.max(history.length - 1, 1)) * 240;
    const py = (v) => 100 - ((v - lo) / span) * 88;
    const line = (k, c) => `<path d="${history.map((h, i) => `${i ? 'L' : 'M'}${px(i)},${py(h[k])}`).join('')}" fill="none" stroke="${c}" stroke-width="2"/>`;
    svg.innerHTML = `<text x="26" y="16" text-anchor="end">${TRAITS[ui.trait].fmt(hi)}</text><text x="26" y="104" text-anchor="end">${TRAITS[ui.trait].fmt(lo)}</text>
      <text x="150" y="117" text-anchor="middle">generation (best: pink, mean: teal)</text>
      ${line('best', 'var(--accent)')}${line('mean', 'var(--accent-2)')}`;
  }

  function drawTree() {
    const svg = $('tree');
    const gens = Math.max(...lineage.map((x) => x.gen), 0);
    const byGen = Array.from({ length: gens + 1 }, (_, g) => lineage.filter((x) => x.gen === g));
    const pos = new Map();
    const colW = 64, rowH = 54, padX = 40, padY = 26;
    byGen.forEach((row, g) => row.forEach((ind, i) => pos.set(ind.id, [padX + i * colW, padY + g * rowH])));
    const w = padX * 2 + (POP - 1) * colW, h = padY * 2 + gens * rowH;
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.style.height = `${h}px`;
    const edges = lineage.flatMap((ind) => ind.parents.filter((p) => pos.has(p)).map((p) => {
      const [x1, y1] = pos.get(p), [x2, y2] = pos.get(ind.id);
      return `<path d="M${x1},${y1} C${x1},${(y1 + y2) / 2} ${x2},${(y1 + y2) / 2} ${x2},${y2}" class="edge"/>`;
    }));
    const nodes = lineage.map((ind) => {
      const [x, y] = pos.get(ind.id);
      const sc = ind.score == null ? '' : ` · ${TRAITS[ui.trait].fmt(ind.score)}`;
      return `<g><title>${ind.label}${sc}\ngenome [${ind.genome.map((v) => v.toFixed(2)).join(', ')}]</title>
        <circle cx="${x}" cy="${y}" r="11" fill="${ind.colour}" class="node"/>
        <text x="${x}" y="${y + 24}" text-anchor="middle">${ind.label.split(' ')[0].slice(0, 9)}</text></g>`;
    });
    const rows = byGen.map((_, g) => `<text x="6" y="${padY + g * rowH + 4}" class="gen">G${g}</text>`);
    svg.innerHTML = rows.join('') + edges.join('') + nodes.join('');
    svg.parentElement.scrollTop = svg.parentElement.scrollHeight;
  }

  restart();
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { ui.speed = 1; $('speed').value = 1; $('speedOut').textContent = 1; }

  // Grow exactly GROW_STEPS steps, pause to score, then keep living.
  function tick() {
    const steps = dishes[0].eng.stepCount;
    if (steps < GROW_STEPS) {
      const n = Math.min(ui.speed, GROW_STEPS - steps);
      for (const d of dishes) d.eng.step(n);
    } else if (dishes[0].ind.score == null) {
      if (!scoring) scoreGeneration();
    } else {
      for (const d of dishes) d.eng.step(ui.speed);
    }
    for (const d of dishes) d.view.draw();
  }
  const frame = () => { tick(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
  window.__evo = { dishes, lineage, history, ui, tick }; // tick: for automated checks (rAF stops in hidden tabs)
}

main().catch((e) => {
  console.error(e);
  $('status').textContent = e.message;
});
