// Benchmark only: the same NCA update as nca.wgsl, split into one kernel per
// stage, with every intermediate written to global memory. This is how you
// would write it as separate "layers"; bench.js compares it against the fused
// production kernel (nca.wgsl), which keeps all intermediates in registers.
//   perceive: state -> percept [cells][IN]       (and the pre-update alive flag)
//   hidden:   percept -> hidden [cells][HID]     (W1, bias, ReLU)
//   output:   hidden -> next                     (W2, stochastic residual update)
// followed by the unchanged life.wgsl pass. Constants substituted by JS:
// CH, HID, NF, GD, W, H.

struct Params { step: u32, seed: u32, fire_threshold: u32, _pad: u32 };

@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<storage, read_write> next: array<f32>;
@group(0) @binding(2) var<storage, read> w1: array<f32>;
@group(0) @binding(3) var<storage, read> b1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read_write> pre: array<u32>;
@group(0) @binding(7) var<storage, read> genome: array<f32>;
@group(0) @binding(8) var<storage, read_write> percept: array<f32>;  // [cells][IN]
@group(0) @binding(9) var<storage, read_write> hidden: array<f32>;   // [cells][HID]

const ALPHA: u32 = 3u;
const ALIVE: f32 = 0.1;
const IN: u32 = CH * NF + GD;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (word >> 22u) ^ word;
}

fn cell(x: i32, y: i32, c: u32) -> f32 {
  if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { return 0.0; }
  return state[(u32(y) * W + u32(x)) * CH + c];
}

@compute @workgroup_size(8, 8)
fn perceive(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let x = i32(gid.x); let y = i32(gid.y);
  let idx = gid.y * W + gid.x;
  let o = idx * IN;
  for (var c = 0u; c < CH; c++) {
    let a = cell(x - 1, y - 1, c); let b = cell(x, y - 1, c); let d = cell(x + 1, y - 1, c);
    let e = cell(x - 1, y, c);     let f = cell(x, y, c);     let g = cell(x + 1, y, c);
    let h = cell(x - 1, y + 1, c); let i = cell(x, y + 1, c); let j = cell(x + 1, y + 1, c);
    percept[o + c * NF + 0u] = f;
    percept[o + c * NF + 1u] = ((d + 2.0 * g + j) - (a + 2.0 * e + h)) / 8.0;
    percept[o + c * NF + 2u] = ((h + 2.0 * i + j) - (a + 2.0 * b + d)) / 8.0;
    percept[o + c * NF + 3u] = ((a + d + h + j) + 2.0 * (b + e + g + i) - 12.0 * f) / 16.0;
  }
  for (var n = 0u; n < GD; n++) { percept[o + CH * NF + n] = genome[n]; }
  var m = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) { m = max(m, cell(x + dx, y + dy, ALPHA)); }
  }
  pre[idx] = select(0u, 1u, m > ALIVE);
}

@compute @workgroup_size(8, 8)
fn hidden_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let idx = gid.y * W + gid.x;
  for (var k = 0u; k < HID; k++) {
    var s = b1[k];
    let row = k * IN;
    for (var n = 0u; n < IN; n++) { s += w1[row + n] * percept[idx * IN + n]; }
    hidden[idx * HID + k] = max(s, 0.0);
  }
}

@compute @workgroup_size(8, 8)
fn output_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let idx = gid.y * W + gid.x;
  var dx: array<f32, CH>;
  for (var k = 0u; k < HID; k++) {
    let s = hidden[idx * HID + k];
    if (s > 0.0) {
      for (var c = 0u; c < CH; c++) { dx[c] += w2[c * HID + k] * s; }
    }
  }
  let r = pcg(params.seed + pcg(params.step + pcg(idx)));
  let fire = select(0.0, 1.0, r < params.fire_threshold);
  for (var c = 0u; c < CH; c++) { next[idx * CH + c] = state[idx * CH + c] + dx[c] * fire; }
}
