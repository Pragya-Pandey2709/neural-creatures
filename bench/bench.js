// GPU benchmark for the NCA step kernels (docs/ENGINEERING.md has the results).
// Measures, on whatever GPU the page runs on:
//   1. step throughput vs grid size: production WebGPU engine, WebGPU with
//      many steps batched into one command buffer, and the WebGL2 fallback;
//   2. the fused update kernel vs a naive one-kernel-per-layer version;
//   3. workgroup size, render cost, and (if available) GPU timestamps per kernel.
// Every variant is first checked to produce the same cells as the production
// engine, so the comparison is between equivalent computations.
import { NCAEngine, shaderDefines } from '../js/engine.js';
import { GLEngine } from '../js/gl-engine.js';
import { loadModel, CanvasRenderer } from '../js/renderer.js';

const $ = (id) => document.getElementById(id);
const log = (s) => { $('log').textContent += s + '\n'; };
const GRIDS = [32, 48, 64, 96, 128, 192, 256, 384, 512];
const MIN_MS = 400;     // each measurement runs at least this long
const REPEATS = 3;      // median of 3

async function text(p) { const r = await fetch(p); if (!r.ok) throw new Error(p); return r.text(); }
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];

// ---------------------------------------------------------------- variants

/** Production engine plus extra pipelines for the naive and batched variants. */
class BenchEngine extends NCAEngine {
  constructor(device, model, shaders, naiveSrc, opts, scalarSrc = null) {
    super(device, model, shaders, opts);
    const m = this.meta;
    const consts = { CH: this.CH, HID: m.hidden, NF: m.n_filters, GD: this.GD, W: this.W, H: this.H };
    const cells = this.W * this.H;
    const IN = this.CH * m.n_filters + this.GD;
    const S = GPUBufferUsage.STORAGE;
    // The naive and scalar kernels read W2 in its exported [CH][HID] layout
    // (the production kernel reads the transposed copy, this.w2t).
    const o = m.offsets;
    const w2 = model.weights.subarray(o.w2[0], o.w2[1]);
    this.w2 = device.createBuffer({ size: w2.byteLength, usage: S | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.w2, 0, w2);
    this.perceptBuf = device.createBuffer({ size: cells * IN * 4, usage: S });
    this.hiddenBuf = device.createBuffer({ size: cells * m.hidden * 4, usage: S });
    const mod = device.createShaderModule({ code: shaderDefines(naiveSrc, consts) });
    const pipe = (entry) => device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: entry } });
    this.naive = ['perceive', 'hidden_layer', 'output_layer'].map((e) => {
      const p = pipe(e);
      const all = [[0, this.stateBuf], [1, this.nextBuf], [2, this.w1], [3, this.b1], [4, this.w2], [5, this.paramBuf],
        [6, this.preBuf], [7, this.genomeBuf], [8, this.perceptBuf], [9, this.hiddenBuf]];
      // 'auto' layouts only contain the bindings the entry point uses.
      const used = { perceive: [0, 6, 7, 8], hidden_layer: [2, 3, 8, 9], output_layer: [0, 1, 4, 5, 9] }[e];
      const bg = device.createBindGroup({ layout: p.getBindGroupLayout(0),
        entries: all.filter(([b]) => used.includes(b)).map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
      return [p, bg];
    });

    // Batched: up to MAXB steps in one command buffer. The per-step uniform
    // (step index) lives in one buffer at 256-byte strides, selected with a
    // dynamic offset, so no queue.writeBuffer is needed between steps.
    this.MAXB = 64;
    this.batchParams = device.createBuffer({ size: 256 * this.MAXB, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const ro = { type: 'read-only-storage' }, rw = { type: 'storage' };
    const C = GPUShaderStage.COMPUTE;
    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: C, buffer: ro }, { binding: 1, visibility: C, buffer: rw },
      { binding: 2, visibility: C, buffer: ro }, { binding: 3, visibility: C, buffer: ro },
      { binding: 4, visibility: C, buffer: ro },
      { binding: 5, visibility: C, buffer: { type: 'uniform', hasDynamicOffset: true } },
      { binding: 6, visibility: C, buffer: rw }, { binding: 7, visibility: C, buffer: ro },
    ] });
    this.batchPipe = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      compute: { module: device.createShaderModule({ code: shaderDefines(shaders.update, consts) }), entryPoint: 'update' },
    });
    this.batchBG = device.createBindGroup({ layout, entries: [
      [0, this.stateBuf], [1, this.nextBuf], [2, this.w1], [3, this.b1], [4, this.w2t],
      [5, this.batchParams, 16], [6, this.preBuf], [7, this.genomeBuf],
    ].map(([binding, buffer, size]) => ({ binding, resource: size ? { buffer, size } : { buffer } })) });
    this.gx = Math.ceil(this.W / 8);
    this.gy = Math.ceil(this.H / 8);

    // The original scalar fused kernel (shipped before the vec4 rewrite).
    if (scalarSrc) {
      this.scalarPipe = device.createComputePipeline({ layout: 'auto',
        compute: { module: device.createShaderModule({ code: shaderDefines(scalarSrc, consts) }), entryPoint: 'update' } });
      this.scalarBG = device.createBindGroup({ layout: this.scalarPipe.getBindGroupLayout(0), entries: [
        [0, this.stateBuf], [1, this.nextBuf], [2, this.w1], [3, this.b1], [4, this.w2], [5, this.paramBuf],
        [6, this.preBuf], [7, this.genomeBuf]].map(([binding, buffer]) => ({ binding, resource: { buffer } })) });
    }
  }

  /** Same as step(n), with the scalar update kernel in place of nca.wgsl. */
  stepScalar(n = 1) {
    const dev = this.device;
    for (let i = 0; i < n; i++) {
      dev.queue.writeBuffer(this.paramBuf, 0, new Uint32Array([this.stepCount, this.seed, this.fireThreshold, 0]));
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.scalarPipe); pass.setBindGroup(0, this.scalarBG); pass.dispatchWorkgroups(this.gx, this.gy);
      pass.setPipeline(this.lifePipe); pass.setBindGroup(0, this.lifeBG); pass.dispatchWorkgroups(this.gx, this.gy);
      pass.end();
      dev.queue.submit([enc.finish()]);
      this.stepCount++;
    }
  }

  /** Same result as step(n), but 4 dispatches per step (3 naive kernels + life). */
  stepNaive(n = 1) {
    const dev = this.device;
    for (let i = 0; i < n; i++) {
      dev.queue.writeBuffer(this.paramBuf, 0, new Uint32Array([this.stepCount, this.seed, this.fireThreshold, 0]));
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (const [p, bg] of this.naive) { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(this.gx, this.gy); }
      pass.setPipeline(this.lifePipe); pass.setBindGroup(0, this.lifeBG); pass.dispatchWorkgroups(this.gx, this.gy);
      pass.end();
      dev.queue.submit([enc.finish()]);
      this.stepCount++;
    }
  }

  /** Same result as step(n), with up to MAXB steps per submit. */
  stepBatched(n = 1) {
    const dev = this.device;
    while (n > 0) {
      const b = Math.min(n, this.MAXB);
      const u = new Uint32Array(64 * b);
      for (let i = 0; i < b; i++) u.set([this.stepCount + i, this.seed, this.fireThreshold, 0], 64 * i);
      dev.queue.writeBuffer(this.batchParams, 0, u);
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let i = 0; i < b; i++) {
        pass.setPipeline(this.batchPipe); pass.setBindGroup(0, this.batchBG, [256 * i]); pass.dispatchWorkgroups(this.gx, this.gy);
        pass.setPipeline(this.lifePipe); pass.setBindGroup(0, this.lifeBG); pass.dispatchWorkgroups(this.gx, this.gy);
      }
      pass.end();
      dev.queue.submit([enc.finish()]);
      this.stepCount += b;
      n -= b;
    }
  }
}

// ---------------------------------------------------------------- helpers

/** A grown creature (from the 48x48 model) tiled across a WxH grid, so every
 * grid size runs on realistic tissue rather than an empty dish. */
function tile(src, sw, sh, ch, w, h) {
  const out = new Float32Array(w * h * ch);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const s = ((y % sh) * sw + (x % sw)) * ch;
    out.set(src.subarray(s, s + ch), (y * w + x) * ch);
  }
  return out;
}

/** Time `run(n)` (which issues n steps) until it covers MIN_MS; returns steps/s. */
async function rate(run, sync, start = 8) {
  run(4); await sync();                         // warm-up (pipeline compile, caches)
  let n = start, ms = 0;
  for (;;) {
    const t = performance.now(); run(n); await sync(); ms = performance.now() - t;
    if (ms >= MIN_MS) break;
    n = Math.ceil(n * Math.min(8, (MIN_MS * 1.2) / Math.max(ms, 1)));
  }
  const rs = [n / (ms / 1000)];
  for (let r = 1; r < REPEATS; r++) {
    const t = performance.now(); run(n); await sync(); rs.push(n / ((performance.now() - t) / 1000));
  }
  return median(rs);
}

function maxDiff(a, b) { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; }

// ---------------------------------------------------------------- main

async function main() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU not available');
  const hasTS = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: hasTS ? ['timestamp-query'] : [],
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize } });
  const info = adapter.info ?? {};
  const env = { ua: navigator.userAgent, vendor: info.vendor, arch: info.architecture, timestampQuery: hasTS, date: new Date().toISOString() };
  log(`adapter: ${info.vendor ?? '?'} ${info.architecture ?? ''}, timestamp-query: ${hasTS}`);

  const model = await loadModel('creatures');   // paths are relative to bench.html (web/)
  const naiveSrc = await text('bench/naive.wgsl');
  const scalarSrc = await text('bench/fused_scalar.wgsl');
  const m = model.meta;
  const genome = m.genomes ? m.genomes.axolotl : [];
  const mk = (w, h, seed = 7) => {
    const e = new BenchEngine(device, model, model.shaders, naiveSrc, { width: w, height: h, seed }, scalarSrc);
    e.setGenome(genome);
    return e;
  };
  const sync = () => device.queue.onSubmittedWorkDone();

  // Grow one creature on the training grid; it seeds every grid size.
  const g0 = mk(m.grid, m.grid);
  g0.reset(); g0.step(400);
  const grown = await g0.readState();
  const IN = m.channels * m.n_filters + (m.genome_dim ?? 0);
  const flopsPerCell = 2 * m.hidden * IN + 2 * m.hidden * m.channels + m.channels * 9 * 4 * 2;
  const results = { env, model: { name: 'creatures', hidden: m.hidden, inputs: IN, channels: m.channels, flopsPerCellStep: flopsPerCell },
    equivalence: [], webgpu: [], webgl2: [], workgroup: [], render: [], timestamps: [] };

  // 1. Equivalence: naive and batched must reproduce the production engine.
  for (const g of [48, 128]) {
    const init = tile(grown, m.grid, m.grid, m.channels, g, g);
    const out = {};
    for (const v of ['step', 'stepNaive', 'stepBatched', 'stepScalar']) {
      const e = mk(g, g); e.setState(init); e[v](100); out[v] = await e.readState();
    }
    const r = { grid: g, steps: 100, naiveVsProduction: maxDiff(out.step, out.stepNaive), batchedVsPerStep: maxDiff(out.step, out.stepBatched),
      scalarVsProduction: maxDiff(out.step, out.stepScalar) };
    results.equivalence.push(r);
    log(`equivalence ${g}x${g}, 100 steps: naive vs production max|diff| ${r.naiveVsProduction.toExponential(2)}, batched vs per-step ${r.batchedVsPerStep.toExponential(2)}, scalar vs production ${r.scalarVsProduction.toExponential(2)}`);
  }

  // 2. WebGPU throughput vs grid size: production (vec4 fused) per-step and
  //    batched, the original scalar fused kernel, and the naive multi-kernel one.
  for (const g of GRIDS) {
    const e = mk(g, g);
    e.setState(tile(grown, m.grid, m.grid, m.channels, g, g));
    const production = await rate((n) => e.step(n), sync);
    const batched = await rate((n) => e.stepBatched(n), sync);
    const scalar = await rate((n) => e.stepScalar(n), sync);
    const naive = await rate((n) => e.stepNaive(n), sync, 2);
    const row = { grid: g, cells: g * g, production, batched, scalar, naive,
      productionCellsPerSec: production * g * g, productionGflops: production * g * g * flopsPerCell / 1e9 };
    results.webgpu.push(row);
    log(`webgpu ${g}x${g}: production ${production.toFixed(0)} steps/s, batched ${batched.toFixed(0)}, scalar ${scalar.toFixed(0)}, naive ${naive.toFixed(0)}  (${row.productionGflops.toFixed(1)} GFLOP/s)`);
    for (const b of [e.stateBuf, e.nextBuf, e.preBuf, e.perceptBuf, e.hiddenBuf, e.batchParams, e.w2, e.w2t]) b.destroy();
  }

  // 3. Workgroup size (fused kernel, batched submission, 256x256).
  for (const [wx, wy] of [[4, 4], [8, 8], [16, 16], [32, 2], [64, 1]]) {
    const src = model.shaders.update.replace('@workgroup_size(8, 8)', `@workgroup_size(${wx}, ${wy})`);
    const e = new BenchEngine(device, model, { ...model.shaders, update: src }, naiveSrc, { width: 256, height: 256, seed: 7 });
    e.setGenome(genome);
    e.setState(tile(grown, m.grid, m.grid, m.channels, 256, 256));
    e.gx = Math.ceil(256 / wx); e.gy = Math.ceil(256 / wy);
    // the life pass keeps its 8x8 groups; only the update kernel changes
    const lifeGX = Math.ceil(256 / 8);
    const run = (n) => {
      for (let left = n; left > 0;) {
        const b = Math.min(left, e.MAXB);
        const u = new Uint32Array(64 * b);
        for (let i = 0; i < b; i++) u.set([e.stepCount + i, e.seed, e.fireThreshold, 0], 64 * i);
        device.queue.writeBuffer(e.batchParams, 0, u);
        const enc = device.createCommandEncoder(); const pass = enc.beginComputePass();
        for (let i = 0; i < b; i++) {
          pass.setPipeline(e.batchPipe); pass.setBindGroup(0, e.batchBG, [256 * i]); pass.dispatchWorkgroups(e.gx, e.gy);
          pass.setPipeline(e.lifePipe); pass.setBindGroup(0, e.lifeBG); pass.dispatchWorkgroups(lifeGX, lifeGX);
        }
        pass.end(); device.queue.submit([enc.finish()]); e.stepCount += b; left -= b;
      }
    };
    const r = await rate(run, sync);
    results.workgroup.push({ size: `${wx}x${wy}`, stepsPerSec: r });
    log(`workgroup ${wx}x${wy} @256: ${r.toFixed(0)} steps/s`);
  }

  // 4. GPU timestamps per kernel (fused update vs life vs naive stages), if supported.
  if (hasTS) {
    for (const g of [48, 256]) {
      const e = mk(g, g);
      e.setState(tile(grown, m.grid, m.grid, m.channels, g, g));
      const stages = [['update (production, vec4)', [[e.updatePipe, e.updateBG]]], ['update (scalar)', [[e.scalarPipe, e.scalarBG]]],
        ['life', [[e.lifePipe, e.lifeBG]]],
        ...e.naive.map(([p, bg], i) => [['naive perceive', 'naive hidden', 'naive output'][i], [[p, bg]]])];
      const N = 50;
      const qs = device.createQuerySet({ type: 'timestamp', count: 2 * stages.length });
      const qb = device.createBuffer({ size: 16 * stages.length, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const rb = device.createBuffer({ size: 16 * stages.length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const acc = new Array(stages.length).fill(0).map(() => []);
      device.queue.writeBuffer(e.paramBuf, 0, new Uint32Array([0, e.seed, e.fireThreshold, 0]));
      // The naive stages need their inputs; run one naive step first so the buffers hold real data.
      e.stepNaive(1);
      for (let it = 0; it < N; it++) {
        const enc = device.createCommandEncoder();
        stages.forEach(([, list], si) => {
          const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * si, endOfPassWriteIndex: 2 * si + 1 } });
          for (const [p, bg] of list) { pass.setPipeline(p); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(e.gx, e.gy); }
          pass.end();
        });
        enc.resolveQuerySet(qs, 0, 2 * stages.length, qb, 0);
        enc.copyBufferToBuffer(qb, 0, rb, 0, 16 * stages.length);
        device.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const t = new BigUint64Array(rb.getMappedRange().slice(0));
        rb.unmap();
        stages.forEach((_, si) => acc[si].push(Number(t[2 * si + 1] - t[2 * si]) / 1000));
      }
      const row = { grid: g };
      stages.forEach(([name], si) => { row[name] = median(acc[si]); });
      results.timestamps.push(row);
      log(`timestamps ${g}x${g} (median µs): ` + stages.map(([n], si) => `${n} ${median(acc[si]).toFixed(1)}`).join(', '));
    }
  }

  // 5. Render cost: the production render.wgsl at 720x720 for two grid sizes.
  const canvas = $('cv');
  for (const g of [48, 256]) {
    const e = mk(g, g);
    e.setState(tile(grown, m.grid, m.grid, m.channels, g, g));
    const rr = new CanvasRenderer(device, e, canvas, model.renderSrc);
    canvas.width = 720; canvas.height = 720;
    const draws = await rate((n) => { for (let i = 0; i < n; i++) rr.draw(); }, sync);
    results.render.push({ grid: g, canvas: '720x720', drawsPerSec: draws, msPerDraw: 1000 / draws });
    log(`render ${g}x${g} -> 720x720 canvas: ${(1000 / draws).toFixed(3)} ms per frame`);
  }

  // 6. WebGL2 fallback throughput vs grid size.
  const glc = document.createElement('canvas');
  const gl = glc.getContext('webgl2');
  if (gl) {
    const pix = new Float32Array(4);
    const glSync = async () => {   // readPixels of one texel blocks until the GPU has finished
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, glEng.sets[glEng.cur].tex[0], 0);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pix);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb);
    };
    let glEng;
    // equivalence with WebGPU on the same tiled state
    {
      const g = 64, init = tile(grown, m.grid, m.grid, m.channels, g, g);
      glEng = new GLEngine(gl, { meta: m, weights: model.weights }, { width: g, height: g, seed: 7 });
      glEng.setGenome(genome); glEng.setState(init); glEng.step(100);
      const a = glEng.readNow();
      const e = mk(g, g); e.setState(init); e.step(100);
      const d = maxDiff(a, await e.readState());
      results.equivalence.push({ grid: g, steps: 100, webgl2VsWebgpu: d });
      log(`equivalence ${g}x${g}, 100 steps: WebGL2 vs WebGPU max|diff| ${d.toExponential(2)}`);
    }
    const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    for (const g of GRIDS.filter((x) => x <= maxTex)) {
      glEng = new GLEngine(gl, { meta: m, weights: model.weights }, { width: g, height: g, seed: 7 });
      glEng.setGenome(genome);
      glEng.setState(tile(grown, m.grid, m.grid, m.channels, g, g));
      const r = await rate((n) => glEng.step(n), glSync, 2);
      results.webgl2.push({ grid: g, cells: g * g, stepsPerSec: r, cellsPerSec: r * g * g });
      log(`webgl2 ${g}x${g}: ${r.toFixed(0)} steps/s`);
      for (const s of glEng.sets) { s.tex.forEach((t) => gl.deleteTexture(t)); gl.deleteFramebuffer(s.fb); }
    }
  }

  window.__bench = results;
  $('status').textContent = 'done';
  $('json').textContent = JSON.stringify(results, null, 1);
}

$('run').onclick = () => {
  $('run').disabled = true;
  $('status').textContent = 'running… (keep this tab in the foreground)';
  main().catch((e) => { $('status').textContent = 'ERROR: ' + e.message; window.__bench = { error: e.message }; console.error(e); });
};
if (new URLSearchParams(location.search).has('auto')) $('run').click();
