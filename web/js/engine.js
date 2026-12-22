// WebGPU NCA engine: owns the cell-state buffers and runs the learned update
// rule with compute shaders. No DOM here, so the same code runs in the browser
// and in the Node parity test (web/test/parity.mjs).

const WG = 8;

export function shaderDefines(src, consts) {
  let out = src;
  for (const [k, v] of Object.entries(consts)) {
    out = out.replace(new RegExp(`\\b${k}\\b`, 'g'), `${v}u`);
  }
  return out;
}

export class NCAEngine {
  /**
   * @param {GPUDevice} device
   * @param {{meta: object, weights: Float32Array}} model  exported by nca/export.py
   * @param {{update: string, life: string, brush: string, updatePlastic?: string, lifePlastic?: string}} shaders
   *   WGSL sources; the *Plastic pair is needed for arch "plastic" / "static" models.
   */
  constructor(device, model, shaders, { width, height, seed = 1 } = {}) {
    const m = model.meta;
    this.device = device;
    this.meta = m;
    this.CH = m.channels;
    this.W = width ?? m.grid;
    this.H = height ?? m.grid;
    this.seed = seed >>> 0;
    this.stepCount = 0;
    this.GD = m.genome_dim ?? 0;
    this.arch = m.arch ?? 'nca';
    this.plastic = this.arch !== 'nca';  // plastic or static: both carry per-cell P buffers
    this.K = m.k ?? 0;
    const o = m.offsets;
    const consts = { CH: this.CH, HID: m.hidden, NF: m.n_filters, GD: this.GD, W: this.W, H: this.H };
    if (this.plastic) {
      Object.assign(consts, {
        K: this.K, PLASTIC: this.arch === 'static' ? 0 : 1, DECAY: this.arch === 'homeostatic' ? 1 : 0,
        O_W1: o.w1[0], O_B1: o.b1[0], O_WZ: o.wz[0], O_W2: o.w2[0], O_HEBB: o.hebb[0],
      });
    }

    const cells = this.W * this.H;
    const S = GPUBufferUsage.STORAGE;
    const CD = GPUBufferUsage.COPY_DST;
    const CS = GPUBufferUsage.COPY_SRC;
    this.stateBuf = device.createBuffer({ size: cells * this.CH * 4, usage: S | CD | CS });
    this.nextBuf = device.createBuffer({ size: cells * this.CH * 4, usage: S | CS });
    this.preBuf = device.createBuffer({ size: cells * 4, usage: S });
    this.paramBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    this.brushBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | CD });
    this.genomeBuf = device.createBuffer({ size: Math.max(this.GD, 4) * 4, usage: S | CD });  // read as vec4s

    const mk = (arr) => {
      const b = device.createBuffer({ size: arr.byteLength, usage: S | CD });
      device.queue.writeBuffer(b, 0, arr);
      return b;
    };
    const w = model.weights;
    this.weights = w; // kept for the CPU-side cell inspector
    if (this.plastic) {
      this.wts = mk(w);
      this.plastBuf = device.createBuffer({ size: cells * this.CH * this.K * 4, usage: S | CD | CS });
      this.nextPlastBuf = device.createBuffer({ size: cells * this.CH * this.K * 4, usage: S });
    } else {
      this.w1 = mk(w.subarray(o.w1[0], o.w1[1]));
      this.b1 = mk(w.subarray(o.b1[0], o.b1[1]));
      // nca.wgsl reads W2 transposed, [HID][CH], so each hidden unit's
      // contribution to the 16 channels is 4 contiguous vec4s.
      if (m.n_filters !== 4 || (this.CH * m.n_filters + this.GD) % 4) throw new Error('nca.wgsl needs 4 filters and a multiple-of-4 input size');
      const w2 = w.subarray(o.w2[0], o.w2[1]);
      const w2t = new Float32Array(w2.length);
      for (let c = 0; c < this.CH; c++) for (let k = 0; k < m.hidden; k++) w2t[k * this.CH + c] = w2[c * m.hidden + k];
      this.w2t = mk(w2t);
    }

    const pipe = (src, entry, c = consts) => device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: shaderDefines(src, c) }), entryPoint: entry },
    });
    this.updatePipe = pipe(this.plastic ? shaders.updatePlastic : shaders.update, 'update');
    this.lifePipe = pipe(this.plastic ? shaders.lifePlastic : shaders.life, 'life');
    this.brushPipe = pipe(shaders.brush, 'brush_main');
    // Erasing also wipes the plastic synapses: same brush, compiled for a CH*K stride.
    if (this.plastic) this.brushPlastPipe = pipe(shaders.brush, 'brush_main', { ...consts, CH: this.CH * this.K });

    const bg = (p, bufs) => device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: bufs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
    if (this.plastic) {
      this.updateBG = bg(this.updatePipe, [
        [0, this.stateBuf], [1, this.nextBuf], [2, this.wts], [3, this.paramBuf], [4, this.preBuf],
        [5, this.genomeBuf], [6, this.plastBuf], [7, this.nextPlastBuf],
      ]);
      this.lifeBG = bg(this.lifePipe, [
        [0, this.stateBuf], [1, this.nextBuf], [2, this.preBuf], [3, this.plastBuf], [4, this.nextPlastBuf],
      ]);
      this.brushPlastBG = bg(this.brushPlastPipe, [[0, this.plastBuf], [1, this.brushBuf]]);
    } else {
      this.updateBG = bg(this.updatePipe, [
        [0, this.stateBuf], [1, this.nextBuf], [2, this.w1], [3, this.b1], [4, this.w2t],
        [5, this.paramBuf], [6, this.preBuf], [7, this.genomeBuf],
      ]);
      this.lifeBG = bg(this.lifePipe, [[0, this.stateBuf], [1, this.nextBuf], [2, this.preBuf]]);
    }
    this.brushBG = bg(this.brushPipe, [[0, this.stateBuf], [1, this.brushBuf]]);
    this.fireThreshold = Math.floor(m.fire_rate * 4294967296);
  }

  /** Set the genome every cell reads (array of genome_dim numbers). */
  setGenome(g) {
    if (this.GD) this.device.queue.writeBuffer(this.genomeBuf, 0, new Float32Array(g));
    this.genome = Array.from(g);
  }

  /** Clear the dish and plant one seed cell (alpha + hidden channels = 1). */
  reset(x = this.W >> 1, y = this.H >> 1) {
    this.device.queue.writeBuffer(this.stateBuf, 0, new Float32Array(this.W * this.H * this.CH));
    if (this.plastic) this.device.queue.writeBuffer(this.plastBuf, 0, new Float32Array(this.W * this.H * this.CH * this.K));
    this.plantSeed(x, y);
    this.stepCount = 0;
    this.clearHistory();
  }

  plantSeed(x, y) {
    const v = new Float32Array(this.CH);
    v.fill(1, 3);
    this.device.queue.writeBuffer(this.stateBuf, (y * this.W + x) * this.CH * 4, v);
  }

  setState(arr, plast = null) {
    this.device.queue.writeBuffer(this.stateBuf, 0, arr);
    if (this.plastic) this.device.queue.writeBuffer(this.plastBuf, 0, plast ?? new Float32Array(this.W * this.H * this.CH * this.K));
  }

  /** Run n NCA steps. Each step = update pass + life pass. */
  step(n = 1) {
    const dev = this.device;
    const gx = Math.ceil(this.W / WG);
    const gy = Math.ceil(this.H / WG);
    for (let i = 0; i < n; i++) {
      // Uniform writes are ordered with submits, so submit each step separately.
      dev.queue.writeBuffer(this.paramBuf, 0, new Uint32Array([this.stepCount, this.seed, this.fireThreshold, 0]));
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.updatePipe);
      pass.setBindGroup(0, this.updateBG);
      pass.dispatchWorkgroups(gx, gy);
      pass.setPipeline(this.lifePipe);
      pass.setBindGroup(0, this.lifeBG);
      pass.dispatchWorkgroups(gx, gy);
      pass.end();
      dev.queue.submit([enc.finish()]);
      this.stepCount++;
    }
  }

  /**
   * Apply a brush to a disc of cells (centre and radius in cell units).
   * mode 0 = erase (injury). Other modes are added in later milestones.
   */
  brush(cx, cy, radius, mode = 0, strength = 1) {
    const buf = new ArrayBuffer(32);
    new Float32Array(buf, 0, 4).set([cx, cy, radius, strength]);
    new Uint32Array(buf, 16, 4).set([mode, 0, 0, 0]);
    this.device.queue.writeBuffer(this.brushBuf, 0, buf);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.brushPipe);
    pass.setBindGroup(0, this.brushBG);
    pass.dispatchWorkgroups(Math.ceil(this.W / WG), Math.ceil(this.H / WG));
    if (this.plastic && mode === 0) {
      pass.setPipeline(this.brushPlastPipe);
      pass.setBindGroup(0, this.brushPlastBG);
      pass.dispatchWorkgroups(Math.ceil(this.W / WG), Math.ceil(this.H / WG));
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  /**
   * Rewind support: a ring of past states kept on the GPU (no CPU round trip).
   * snapshot() appends the current state; restore(k) copies snapshot k back.
   */
  enableHistory(slots = 60) {
    const size = this.stateBuf.size;
    this.hist = { slots, size, count: 0, head: 0, steps: [],
      buf: this.device.createBuffer({ size: size * slots, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }) };
  }

  snapshot() {
    const h = this.hist;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.stateBuf, 0, h.buf, h.head * h.size, h.size);
    this.device.queue.submit([enc.finish()]);
    h.steps[h.head] = this.stepCount;
    h.head = (h.head + 1) % h.slots;
    h.count = Math.min(h.count + 1, h.slots);
  }

  /** k = 0 is the oldest kept snapshot, count - 1 the newest. Returns its step number. */
  restore(k) {
    const h = this.hist;
    const slot = (h.head - h.count + k + h.slots) % h.slots;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(h.buf, slot * h.size, this.stateBuf, 0, h.size);
    this.device.queue.submit([enc.finish()]);
    this.stepCount = h.steps[slot];
    return this.stepCount;
  }

  /** Forget snapshots newer than k (after rewinding and resuming, history branches). */
  truncateHistory(k) {
    const h = this.hist;
    h.head = (h.head - h.count + k + 1 + h.slots) % h.slots;
    h.count = k + 1;
  }

  clearHistory() {
    if (this.hist) Object.assign(this.hist, { count: 0, head: 0 });
  }

  /** Copy a buffer (default: the state, [H][W][CH] float32) back to the CPU. */
  async readState(buf = this.stateBuf) {
    const size = buf.size;
    const rb = this.device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, rb, 0, size);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    rb.destroy();
    return out;
  }
}

/** Parse the exported model: meta JSON + raw little-endian float32 weights. */
export function parseModel(meta, buffer) {
  return { meta, weights: new Float32Array(buffer) };
}
