// One NCA step, split into two passes so every cell reads a consistent state.
//   update: perceive -> MLP -> stochastic residual update   (state -> next)
//   life:   alive masking (pre flag + post from next)       (next -> state)
// (life.wgsl holds the second pass.)
// Mirrors nca/model.py NCA.forward with hash_fire_mask.
//
// Written with vec4 arithmetic (1.7-2.1x faster than the scalar version kept in
// bench/fused_scalar.wgsl; docs/ENGINEERING.md has the measurements).
// Perception already produces 4 numbers per channel (identity, sobel-x,
// sobel-y, laplacian), so the inputs are (CH*NF + GD)/4 vec4s and layer 1 is a
// row of dot products per hidden unit. Layer 2 reads W2 transposed to
// [HID][CH] (engine.js packs it) as CH/4 vec4s per hidden unit.
// Needs NF == 4 and (CH*NF + GD) % 4 == 0 (engine.js checks).
// Constants are substituted by JS before compilation: CH, HID, NF, GD, W, H.

struct Params { step: u32, seed: u32, fire_threshold: u32, _pad: u32 };

@group(0) @binding(0) var<storage, read> state: array<vec4<f32>>;       // [H][W][CH/4]
@group(0) @binding(1) var<storage, read_write> next: array<vec4<f32>>;  // [H][W][CH/4]
@group(0) @binding(2) var<storage, read> w1: array<vec4<f32>>;          // [HID][IN/4]
@group(0) @binding(3) var<storage, read> b1: array<f32>;                // [HID]
@group(0) @binding(4) var<storage, read> w2t: array<vec4<f32>>;         // [HID][CH/4]
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage, read_write> pre: array<u32>;
@group(0) @binding(7) var<storage, read> genome: array<vec4<f32>>;      // [max(GD,4)/4], same for every cell

const ALIVE: f32 = 0.1;
const C4: u32 = CH / 4u;
const IN4: u32 = (CH * NF + GD) / 4u;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (word >> 22u) ^ word;
}

// Four channels (4q .. 4q+3) of one cell, zero outside the grid.
fn cell4(x: i32, y: i32, q: u32) -> vec4<f32> {
  if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { return vec4<f32>(0.0); }
  return state[(u32(y) * W + u32(x)) * C4 + q];
}

@compute @workgroup_size(8, 8)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let x = i32(gid.x); let y = i32(gid.y);
  let idx = gid.y * W + gid.x;

  var p: array<vec4<f32>, IN4>;  // p[c] = (identity, sobel-x, sobel-y, laplacian) of channel c
  var alive = 0.0;
  for (var q = 0u; q < C4; q++) {
    let a = cell4(x - 1, y - 1, q); let b = cell4(x, y - 1, q); let d = cell4(x + 1, y - 1, q);
    let e = cell4(x - 1, y, q);     let f = cell4(x, y, q);     let g = cell4(x + 1, y, q);
    let h = cell4(x - 1, y + 1, q); let i = cell4(x, y + 1, q); let j = cell4(x + 1, y + 1, q);
    let sx = ((d + 2.0 * g + j) - (a + 2.0 * e + h)) / 8.0;
    let sy = ((h + 2.0 * i + j) - (a + 2.0 * b + d)) / 8.0;
    let lp = ((a + d + h + j) + 2.0 * (b + e + g + i) - 12.0 * f) / 16.0;
    for (var k = 0u; k < 4u; k++) { p[q * 4u + k] = vec4<f32>(f[k], sx[k], sy[k], lp[k]); }
    if (q == 0u) {  // alpha is channel 3: the pre-update alive test reuses these loads
      alive = max(max(max(a.w, b.w), max(d.w, e.w)), max(max(f.w, g.w), max(max(h.w, i.w), j.w)));
    }
  }
  for (var n = 0u; n < GD / 4u; n++) { p[CH + n] = genome[n]; }

  var dx: array<vec4<f32>, C4>;
  for (var k = 0u; k < HID; k++) {
    var s = b1[k];
    let row = k * IN4;
    for (var n = 0u; n < IN4; n++) { s += dot(w1[row + n], p[n]); }
    s = max(s, 0.0);
    if (s > 0.0) {
      for (var q = 0u; q < C4; q++) { dx[q] += w2t[k * C4 + q] * s; }
    }
  }

  pre[idx] = select(0u, 1u, alive > ALIVE);
  let r = pcg(params.seed + pcg(params.step + pcg(idx)));
  let fire = select(0.0, 1.0, r < params.fire_threshold);
  for (var q = 0u; q < C4; q++) { next[idx * C4 + q] = state[idx * C4 + q] + dx[q] * fire; }
}
