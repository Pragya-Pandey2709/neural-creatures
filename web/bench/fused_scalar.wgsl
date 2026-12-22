// Benchmark only: the original scalar version of the fused update kernel,
// which shipped until the vec4 rewrite in nca.wgsl. Same maths and bindings,
// except binding 4 holds W2 in its exported [CH][HID] layout.
// One NCA step, split into two passes so every cell reads a consistent state.
//   update: perceive -> MLP -> stochastic residual update   (state -> next)
//   life:   alive masking (pre flag + post from next)       (next -> state)
// (life.wgsl holds the second pass.)
// Mirrors nca/model.py NCA.forward with hash_fire_mask. Constants are
// substituted by JS before compilation: CH, HID, NF, GD (genome length), W, H.

struct Params {
  step: u32,
  seed: u32,
  fire_threshold: u32,   // fire if hash < threshold (exact integer test)
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> state: array<f32>;       // [H][W][CH]
@group(0) @binding(1) var<storage, read_write> next: array<f32>;  // [H][W][CH]
@group(0) @binding(2) var<storage, read> w1: array<f32>;          // [HID][CH*NF]
@group(0) @binding(3) var<storage, read> b1: array<f32>;          // [HID]
@group(0) @binding(4) var<storage, read> w2: array<f32>;          // [CH][HID]
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read_write> pre: array<u32>;   // [H][W] alive before update
@group(0) @binding(7) var<storage, read> genome: array<f32>;      // [max(GD,1)], same for every cell

const ALPHA: u32 = 3u;
const ALIVE: f32 = 0.1;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (word >> 22u) ^ word;
}

fn cell(x: i32, y: i32, c: u32) -> f32 {
  if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { return 0.0; }
  return state[(u32(y) * W + u32(x)) * CH + c];
}

fn pre_alive(x: i32, y: i32) -> bool {
  var m = 0.0;  // zero padding (alpha of an empty cell)
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) { m = max(m, cell(x + dx, y + dy, ALPHA)); }
  }
  return m > ALIVE;
}

@compute @workgroup_size(8, 8)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let x = i32(gid.x); let y = i32(gid.y);
  let base = (gid.y * W + gid.x) * CH;

  // Perception: for each channel, identity, sobel-x, sobel-y, laplacian;
  // then the genome, appended to every cell's input.
  var p: array<f32, CH * NF + GD>;
  for (var c = 0u; c < CH; c++) {
    let a = cell(x - 1, y - 1, c); let b = cell(x, y - 1, c); let d = cell(x + 1, y - 1, c);
    let e = cell(x - 1, y, c);     let f = cell(x, y, c);     let g = cell(x + 1, y, c);
    let h = cell(x - 1, y + 1, c); let i = cell(x, y + 1, c); let j = cell(x + 1, y + 1, c);
    p[c * NF + 0u] = f;
    p[c * NF + 1u] = ((d + 2.0 * g + j) - (a + 2.0 * e + h)) / 8.0;
    p[c * NF + 2u] = ((h + 2.0 * i + j) - (a + 2.0 * b + d)) / 8.0;
    p[c * NF + 3u] = ((a + d + h + j) + 2.0 * (b + e + g + i) - 12.0 * f) / 16.0;
  }
  for (var n = 0u; n < GD; n++) { p[CH * NF + n] = genome[n]; }

  var dx: array<f32, CH>;
  for (var k = 0u; k < HID; k++) {
    var s = b1[k];
    let row = k * (CH * NF + GD);
    for (var n = 0u; n < CH * NF + GD; n++) { s += w1[row + n] * p[n]; }
    s = max(s, 0.0);
    if (s > 0.0) {
      for (var c = 0u; c < CH; c++) { dx[c] += w2[c * HID + k] * s; }
    }
  }

  let idx = gid.y * W + gid.x;
  pre[idx] = select(0u, 1u, pre_alive(x, y));
  let r = pcg(params.seed + pcg(params.step + pcg(idx)));
  let fire = select(0.0, 1.0, r < params.fire_threshold);
  for (var c = 0u; c < CH; c++) {
    next[base + c] = state[base + c] + dx[c] * fire;
  }
}
