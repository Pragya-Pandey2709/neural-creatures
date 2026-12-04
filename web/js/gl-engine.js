// WebGL2 fallback engine for browsers without WebGPU. Same maths as
// nca.wgsl + life.wgsl (and the same hashed update schedule, so it is checked
// against the same PyTorch fixtures in test/parity.html), implemented as
// fragment-shader passes:
//   state   16 channels per cell = 4 RGBA32F textures (channels 0-3, 4-7, ...)
//   update  cur -> tmp   perceive + MLP + stochastic residual update
//   life    cur, tmp -> out   alive masking (pre from cur, post from tmp)
//   brush   cur -> out   erase / toxin / growth factor
// Three texture sets rotate so no pass reads what it writes.
// Plain and genome models only (the plastic models need WebGPU).

const VS = `#version 300 es
in vec2 pos; out vec2 uv;
void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }`;

const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D s0, s1, s2, s3;
const int W = __W__, H = __H__;
vec4 tex(int k, ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= W || p.y >= H) return vec4(0.0);
  if (k == 0) return texelFetch(s0, p, 0);
  if (k == 1) return texelFetch(s1, p, 0);
  if (k == 2) return texelFetch(s2, p, 0);
  return texelFetch(s3, p, 0);
}
`;

const UPDATE = COMMON + `
uniform sampler2D wts;
uniform uint stepN, seedN, thresh;
uniform float genome[__GDA__];
const int HID = __HID__, GD = __GD__, IN = 64 + GD;
const int O_W1 = __OW1__, O_B1 = __OB1__, O_W2 = __OW2__;
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2; layout(location = 3) out vec4 o3;
uint pcg(uint v) {
  uint s = v * 747796405u + 2891336453u;
  uint word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (word >> 22u) ^ word;
}
vec4 wv(int i) { int t = i >> 2; return texelFetch(wts, ivec2(t & 255, t >> 8), 0); }  // 4 weights from float index i
float wf(int i) { return wv(i)[i & 3]; }
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float p[IN];
  for (int k = 0; k < 4; k++) {
    vec4 a = tex(k, c + ivec2(-1, -1)), b = tex(k, c + ivec2(0, -1)), d = tex(k, c + ivec2(1, -1));
    vec4 e = tex(k, c + ivec2(-1, 0)),  f = tex(k, c),                g = tex(k, c + ivec2(1, 0));
    vec4 h = tex(k, c + ivec2(-1, 1)),  i = tex(k, c + ivec2(0, 1)),  j = tex(k, c + ivec2(1, 1));
    vec4 sx = ((d + 2.0 * g + j) - (a + 2.0 * e + h)) / 8.0;
    vec4 sy = ((h + 2.0 * i + j) - (a + 2.0 * b + d)) / 8.0;
    vec4 lp = ((a + d + h + j) + 2.0 * (b + e + g + i) - 12.0 * f) / 16.0;
    for (int q = 0; q < 4; q++) {
      int ch = k * 4 + q;
      p[ch * 4 + 0] = f[q]; p[ch * 4 + 1] = sx[q]; p[ch * 4 + 2] = sy[q]; p[ch * 4 + 3] = lp[q];
    }
  }
  for (int n = 0; n < GD; n++) p[64 + n] = genome[n];
  float hid[HID];
  for (int k = 0; k < HID; k++) {
    float s = wf(O_B1 + k);
    for (int n = 0; n < IN; n += 4) s += dot(wv(O_W1 + k * IN + n), vec4(p[n], p[n + 1], p[n + 2], p[n + 3]));
    hid[k] = max(s, 0.0);
  }
  float dx[16];
  for (int ch = 0; ch < 16; ch++) {
    float s = 0.0;
    for (int k = 0; k < HID; k += 4) s += dot(wv(O_W2 + ch * HID + k), vec4(hid[k], hid[k + 1], hid[k + 2], hid[k + 3]));
    dx[ch] = s;
  }
  uint idx = uint(c.y * W + c.x);
  float fire = pcg(seedN + pcg(stepN + pcg(idx))) < thresh ? 1.0 : 0.0;
  o0 = tex(0, c) + vec4(dx[0], dx[1], dx[2], dx[3]) * fire;
  o1 = tex(1, c) + vec4(dx[4], dx[5], dx[6], dx[7]) * fire;
  o2 = tex(2, c) + vec4(dx[8], dx[9], dx[10], dx[11]) * fire;
  o3 = tex(3, c) + vec4(dx[12], dx[13], dx[14], dx[15]) * fire;
}`;

const LIFE = COMMON + `
uniform sampler2D n0, n1, n2, n3;  // tmp (post-update) state
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2; layout(location = 3) out vec4 o3;
float nextAlpha(ivec2 p) {
  if (p.x < 0 || p.y < 0 || p.x >= W || p.y >= H) return 0.0;
  return texelFetch(n0, p, 0).a;
}
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  float pre = 0.0, post = 0.0;
  for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
    pre = max(pre, tex(0, c + ivec2(dx, dy)).a);
    post = max(post, nextAlpha(c + ivec2(dx, dy)));
  }
  float keep = (pre > 0.1 && post > 0.1) ? 1.0 : 0.0;
  o0 = texelFetch(n0, c, 0) * keep; o1 = texelFetch(n1, c, 0) * keep;
  o2 = texelFetch(n2, c, 0) * keep; o3 = texelFetch(n3, c, 0) * keep;
}`;

const BRUSH = COMMON + `
uniform vec4 brush;  // cx, cy, radius, strength
uniform int mode;
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2; layout(location = 3) out vec4 o3;
void main() {
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 v0 = tex(0, c), v1 = tex(1, c), v2 = tex(2, c), v3 = tex(3, c);
  vec2 d = vec2(c) + 0.5 - brush.xy;
  float r2 = dot(d, d), R2 = brush.z * brush.z;
  if (r2 <= R2) {
    if (mode == 0) { v0 = vec4(0.0); v1 = vec4(0.0); v2 = vec4(0.0); v3 = vec4(0.0); }
    else if (v0.a > 0.0) {  // toxin (1) / growth factor (2) act on hidden channels of living cells
      float k = (mode == 1 ? -1.0 : 1.0) * brush.w * (1.0 - r2 / R2);
      v1 += k; v2 += k; v3 += k;
    }
  }
  o0 = v0; o1 = v1; o2 = v2; o3 = v3;
}`;

const RENDER = COMMON + `
uniform vec2 canvas, cursor;
uniform float brushR, time;
uniform int mode, morph;
uniform vec3 morphScale;
in vec2 uv; out vec4 outColor;
vec4 texel(ivec2 p) { return clamp(tex(0, p), 0.0, 1.0); }
vec4 samp(vec2 c) {
  vec2 q = c - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = fract(q);
  return mix(mix(texel(i), texel(i + ivec2(1, 0)), f.x), mix(texel(i + ivec2(0, 1)), texel(i + ivec2(1, 1)), f.x), f.y);
}
float chan(ivec2 p, int ch) { return tex(ch / 4, p)[ch % 4]; }
vec3 morph3(vec2 c) {
  vec2 q = c - 0.5; ivec2 i = ivec2(floor(q)); vec2 f = fract(q); vec3 r;
  for (int k = 0; k < 3; k++) {
    int ch = morph + k;
    r[k] = mix(mix(chan(i, ch), chan(i + ivec2(1, 0), ch), f.x), mix(chan(i + ivec2(0, 1), ch), chan(i + ivec2(1, 1), ch), f.x), f.y);
  }
  return r;
}
void main() {
  vec2 suv = vec2(uv.x, 1.0 - uv.y);  // cell rows run top to bottom
  vec2 c = suv * vec2(float(W), float(H));
  vec4 cell = samp(c);
  float dd = length(suv - 0.5);
  vec3 bg = mix(vec3(0.035, 0.045, 0.075), vec3(0.008, 0.01, 0.02), smoothstep(0.1, 0.75, dd));
  vec3 col = bg;
  vec4 glow = vec4(0.0);
  for (int k = 0; k < 12; k++) { float a = float(k) * 0.5236 + time * 0.05; glow += samp(c + vec2(cos(a), sin(a)) * 2.2); }
  col += glow.rgb / 12.0 * 0.55;
  if (mode == 2) {
    vec3 m = clamp(morph3(c) * morphScale, vec3(-1.5), vec3(1.5)), am = abs(m);
    float total = am.x + am.y + am.z, inside = smoothstep(0.02, 0.3, cell.a + 0.15 * length(m));
    vec3 field = (vec3(1.0, 0.25, 0.65) * am.x + vec3(0.2, 0.9, 1.0) * am.y + vec3(1.0, 0.85, 0.25) * am.z) / max(total, 1e-3) * (1.0 - exp(-total * 0.9));
    float iso = (1.0 - smoothstep(0.0, 0.08, abs(fract(m.x * 4.0 + 0.5) - 0.5))) + (1.0 - smoothstep(0.0, 0.08, abs(fract(m.y * 4.0 + 0.5) - 0.5)));
    col = bg * 0.8 + (field + vec3(0.6) * iso * 0.25) * inside;
  } else if (mode == 1) {
    col = mix(col, mix(vec3(0.05, 0.1, 0.35), vec3(0.3, 0.95, 0.85), cell.a), smoothstep(0.0, 0.05, cell.a) * 0.9);
  } else {
    float edge = smoothstep(0.08, 0.55, cell.a);
    vec3 rgb = clamp(cell.rgb / max(cell.a, 0.02), 0.0, 1.0);
    vec2 g = vec2(samp(c + vec2(0.6, 0.0)).a - samp(c - vec2(0.6, 0.0)).a, samp(c + vec2(0.0, 0.6)).a - samp(c - vec2(0.0, 0.6)).a);
    vec3 n = normalize(vec3(-g * 1.4, 1.0));
    float light = 0.82 + 0.28 * dot(n, normalize(vec3(-0.5, -0.6, 0.65)));
    col = mix(col, rgb * light, edge);
  }
  if (cursor.x >= 0.0) {
    float ring = 1.0 - smoothstep(0.0, 1.5 * float(W) / canvas.x, abs(length(c - cursor) - brushR));
    col = mix(col, vec3(1.0, 0.45, 0.45), ring * 0.8);
  }
  outColor = vec4(col, 1.0);
}`;

function compile(gl, vs, fs) {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(`WebGL2 shader: ${gl.getShaderInfoLog(sh)}`);
    gl.attachShader(prog, sh);
  }
  gl.bindAttribLocation(prog, 0, 'pos');
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(`WebGL2 link: ${gl.getProgramInfoLog(prog)}`);
  return prog;
}

export class GLEngine {
  constructor(gl, model, { width, height, seed = 1 } = {}) {
    const m = model.meta;
    if ((m.arch ?? 'nca') !== 'nca') throw new Error('The plastic models need WebGPU.');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('This GPU cannot render to float textures (EXT_color_buffer_float).');
    this.gl = gl;
    this.meta = m;
    this.CH = m.channels;
    this.W = width ?? m.grid;
    this.H = height ?? m.grid;
    this.GD = m.genome_dim ?? 0;
    this.seed = seed >>> 0;
    this.stepCount = 0;
    this.plastic = false;
    this.weights = model.weights;
    this.fireThreshold = Math.floor(m.fire_rate * 4294967296) >>> 0;
    const o = m.offsets;
    const sub = (src) => src.replace(/__W__/g, this.W).replace(/__H__/g, this.H).replace(/__HID__/g, m.hidden)
      .replace(/__GDA__/g, Math.max(this.GD, 1)).replace(/__GD__/g, this.GD)
      .replace(/__OW1__/g, o.w1[0]).replace(/__OB1__/g, o.b1[0]).replace(/__OW2__/g, o.w2[0]);
    this.progs = {
      update: compile(gl, VS, sub(UPDATE)), life: compile(gl, VS, sub(LIFE)),
      brush: compile(gl, VS, sub(BRUSH)), render: compile(gl, VS, sub(RENDER)),
    };

    // Full-screen triangle.
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    // Weights: float texture, 256 texels (1024 floats) per row.
    const n4 = Math.ceil(model.weights.length / 4), rows = Math.ceil(n4 / 256);
    const wdata = new Float32Array(rows * 256 * 4);
    wdata.set(model.weights);
    this.wtex = this.texture(256, rows, wdata);

    // Three sets of 4 state textures + a framebuffer for each.
    this.sets = [0, 1, 2].map(() => {
      const tex = [0, 1, 2, 3].map(() => this.texture(this.W, this.H, null));
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      tex.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
      gl.drawBuffers([0, 1, 2, 3].map((i) => gl.COLOR_ATTACHMENT0 + i));
      return { tex, fb };
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.cur = 0;
    this.genome = new Float32Array(Math.max(this.GD, 1));
  }

  texture(w, h, data) {
    const gl = this.gl;
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    return t;
  }

  bindState(prog, set, names, unit0 = 0) {
    const gl = this.gl;
    names.forEach((name, i) => {
      gl.activeTexture(gl.TEXTURE0 + unit0 + i);
      gl.bindTexture(gl.TEXTURE_2D, this.sets[set].tex[i]);
      gl.uniform1i(gl.getUniformLocation(prog, name), unit0 + i);
    });
  }

  pass(prog, outSet, setup) {
    const gl = this.gl;
    gl.useProgram(prog);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sets[outSet].fb);
    gl.viewport(0, 0, this.W, this.H);
    setup();
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  others() { return [0, 1, 2].filter((i) => i !== this.cur); }

  setGenome(g) {
    this.genome = new Float32Array(Math.max(this.GD, 1));
    this.genome.set(g.slice(0, this.GD));
  }

  /** Upload a [H][W][CH] Float32Array into the current state. */
  setState(arr) {
    const gl = this.gl, { W, H, CH } = this;
    for (let k = 0; k < 4; k++) {
      const part = new Float32Array(W * H * 4);
      for (let i = 0; i < W * H; i++) for (let q = 0; q < 4; q++) part[i * 4 + q] = arr[i * CH + k * 4 + q];
      gl.bindTexture(gl.TEXTURE_2D, this.sets[this.cur].tex[k]);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, W, H, gl.RGBA, gl.FLOAT, part);
    }
  }

  reset(x = this.W >> 1, y = this.H >> 1) {
    this.setState(new Float32Array(this.W * this.H * this.CH));
    this.plantSeed(x, y);
    this.stepCount = 0;
    this.clearHistory();
  }

  plantSeed(x, y) {
    const gl = this.gl;
    const one = new Float32Array([1, 1, 1, 1]);
    gl.bindTexture(gl.TEXTURE_2D, this.sets[this.cur].tex[0]);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, 1, 1, gl.RGBA, gl.FLOAT, new Float32Array([0, 0, 0, 1]));
    for (let k = 1; k < 4; k++) {
      gl.bindTexture(gl.TEXTURE_2D, this.sets[this.cur].tex[k]);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, 1, 1, gl.RGBA, gl.FLOAT, one);
    }
  }

  step(n = 1) {
    const gl = this.gl, P = this.progs;
    for (let s = 0; s < n; s++) {
      const [tmp, out] = this.others();
      this.pass(P.update, tmp, () => {
        this.bindState(P.update, this.cur, ['s0', 's1', 's2', 's3']);
        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_2D, this.wtex);
        gl.uniform1i(gl.getUniformLocation(P.update, 'wts'), 4);
        gl.uniform1ui(gl.getUniformLocation(P.update, 'stepN'), this.stepCount >>> 0);
        gl.uniform1ui(gl.getUniformLocation(P.update, 'seedN'), this.seed);
        gl.uniform1ui(gl.getUniformLocation(P.update, 'thresh'), this.fireThreshold);
        gl.uniform1fv(gl.getUniformLocation(P.update, 'genome'), this.genome);
      });
      this.pass(P.life, out, () => {
        this.bindState(P.life, this.cur, ['s0', 's1', 's2', 's3']);
        this.bindState(P.life, tmp, ['n0', 'n1', 'n2', 'n3'], 4);
      });
      this.cur = out;
      this.stepCount++;
    }
  }

  brush(cx, cy, radius, mode = 0, strength = 1) {
    const gl = this.gl, P = this.progs;
    const [out] = this.others();
    this.pass(P.brush, out, () => {
      this.bindState(P.brush, this.cur, ['s0', 's1', 's2', 's3']);
      gl.uniform4f(gl.getUniformLocation(P.brush, 'brush'), cx, cy, radius, strength);
      gl.uniform1i(gl.getUniformLocation(P.brush, 'mode'), mode);
    });
    this.cur = out;
  }

  /** Read the current state back as [H][W][CH] float32 (same layout as the WebGPU engine). */
  async readState() { return this.readNow(); }

  readNow() {
    const gl = this.gl, { W, H, CH } = this;
    const out = new Float32Array(W * H * CH), part = new Float32Array(W * H * 4);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    for (let k = 0; k < 4; k++) {
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.sets[this.cur].tex[k], 0);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, W, H, gl.RGBA, gl.FLOAT, part);
      for (let i = 0; i < W * H; i++) for (let q = 0; q < 4; q++) out[i * CH + k * 4 + q] = part[i * 4 + q];
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fb);
    return out;
  }

  // Rewind: CPU-side snapshots (readPixels is synchronous in WebGL2).
  enableHistory(slots = 60) { this.hist = { slots, count: 0, head: 0, steps: [], states: [] }; }
  snapshot() {
    const h = this.hist;
    h.states[h.head] = this.readNow();
    h.steps[h.head] = this.stepCount;
    h.head = (h.head + 1) % h.slots;
    h.count = Math.min(h.count + 1, h.slots);
  }
  restore(k) {
    const h = this.hist;
    const slot = (h.head - h.count + k + h.slots) % h.slots;
    this.setState(h.states[slot]);
    this.stepCount = h.steps[slot];
    return this.stepCount;
  }
  truncateHistory(k) {
    const h = this.hist;
    h.head = (h.head - h.count + k + 1 + h.slots) % h.slots;
    h.count = k + 1;
  }
  clearHistory() { if (this.hist) Object.assign(this.hist, { count: 0, head: 0 }); }
}

/** Draws a GLEngine's state onto its own canvas (the default framebuffer). */
export class GLRenderer {
  constructor(eng, canvas) {
    this.eng = eng;
    this.canvas = canvas;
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

  toCell(e) {
    const r = this.canvas.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * this.eng.W, ((e.clientY - r.top) / r.height) * this.eng.H];
  }

  draw({ cursor = [-1, -1], brush = 4, mode = 0, morph = 4, morphScale = [1, 1, 1] } = {}) {
    const eng = this.eng, gl = eng.gl, prog = eng.progs.render;
    gl.useProgram(prog);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    eng.bindState(prog, eng.cur, ['s0', 's1', 's2', 's3']);
    const u = (n) => gl.getUniformLocation(prog, n);
    gl.uniform2f(u('canvas'), this.canvas.width, this.canvas.height);
    gl.uniform2f(u('cursor'), cursor[0], cursor[1]);
    gl.uniform1f(u('brushR'), brush);
    gl.uniform1f(u('time'), (performance.now() - this.t0) / 1000);
    gl.uniform1i(u('mode'), mode);
    gl.uniform1i(u('morph'), morph);
    gl.uniform3f(u('morphScale'), ...morphScale);
    gl.bindVertexArray(eng.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
