// Shared page plumbing: load a model + shaders into an NCAEngine, and draw an
// engine's state buffer onto a canvas with render.wgsl.
import { NCAEngine, shaderDefines } from './engine.js';

async function loadText(p) {
  const r = await fetch(p);
  if (!r.ok) throw new Error(`${p}: ${r.status}`);
  return r.text();
}

/** Fetch models/<name>.{json,bin} and every shader source once. */
export async function loadModel(name) {
  const [meta, weights, update, life, brush, renderSrc, updatePlastic, lifePlastic] = await Promise.all([
    fetch(`models/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`models/${name}.json: ${r.status}`);
      return r.json();
    }),
    fetch(`models/${name}.bin`).then((r) => r.arrayBuffer()),
    loadText('nca.wgsl'), loadText('life.wgsl'), loadText('brush.wgsl'), loadText('render.wgsl'),
    loadText('nca_plastic.wgsl'), loadText('life_plastic.wgsl'),
  ]);
  return { meta, weights: new Float32Array(weights), shaders: { update, life, brush, updatePlastic, lifePlastic }, renderSrc };
}

/** A new engine for an already-loaded model (several engines can share one download). */
export function makeEngine(device, model, seed = (Math.random() * 2 ** 32) >>> 0) {
  return new NCAEngine(device, { meta: model.meta, weights: model.weights }, model.shaders, { seed });
}

/** Load a model and build one engine for it; returns {eng, meta, renderSrc}. */
export async function loadEngine(device, name, seed) {
  const model = await loadModel(name);
  return { eng: makeEngine(device, model, seed), meta: model.meta, renderSrc: model.renderSrc };
}

/** Draws one engine onto one canvas; keeps the canvas sized to its CSS box. */
export class CanvasRenderer {
  constructor(device, eng, canvas, renderSrc) {
    this.device = device;
    this.eng = eng;
    this.canvas = canvas;
    this.ctx = canvas.getContext('webgpu');
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device, format, alphaMode: 'opaque' });
    const mod = device.createShaderModule({ code: shaderDefines(renderSrc, { CH: eng.CH, W: eng.W, H: eng.H }) });
    this.pipe = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: mod, entryPoint: 'vs' },
      fragment: { module: mod, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });
    this.viewBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bg = device.createBindGroup({
      layout: this.pipe.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: eng.stateBuf } }, { binding: 1, resource: { buffer: this.viewBuf } }],
    });
    this.t0 = performance.now();
    const resize = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      const r = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.round(r.width * dpr));
      canvas.height = Math.max(1, Math.round(r.height * dpr));
    };
    new ResizeObserver(resize).observe(canvas);
    resize();
  }

  /** Canvas pointer event -> continuous cell coordinates. */
  toCell(e) {
    const r = this.canvas.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * this.eng.W, ((e.clientY - r.top) / r.height) * this.eng.H];
  }

  draw({ cursor = [-1, -1], brush = 4, mode = 0, morph = 4, morphScale = [1, 1, 1] } = {}) {
    const { canvas, device } = this;
    const v = new ArrayBuffer(48);
    new Float32Array(v, 0, 6).set([canvas.width, canvas.height, cursor[0], cursor[1], brush, (performance.now() - this.t0) / 1000]);
    new Uint32Array(v, 24, 2).set([mode, morph]);
    new Float32Array(v, 32, 4).set([...morphScale, 0]);
    device.queue.writeBuffer(this.viewBuf, 0, v);
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }],
    });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bg);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
}
