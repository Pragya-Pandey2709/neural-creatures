// Hebbian-plastic NCA step, pass 1 (mirrors nca/plastic.py PlasticNCA.forward).
// Same perception as nca.wgsl, then:
//   h = relu(W1 p + b1);  z = tanh(Wz h);  dx = (W2 + P) z
//   P <- clip(P + eta * (A*post*z + B*z + C*post + D) * fire, -1, 1),  post = tanh(dx)
// P (CH x K per cell) is cell state. All weights live in one buffer (storage
// buffer count is limited to 8 per stage); offsets are substituted by JS:
// O_W1, O_B1, O_WZ, O_W2, O_HEBB, plus CH, HID, NF, GD, K, W, H, PLASTIC (0/1),
// DECAY (0/1: homeostatic variant, hebb row 5 = per-synapse decay rate).

struct Params {
  step: u32,
  seed: u32,
  fire_threshold: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> state: array<f32>;        // [H][W][CH]
@group(0) @binding(1) var<storage, read_write> next: array<f32>;   // [H][W][CH]
@group(0) @binding(2) var<storage, read> wts: array<f32>;          // w1 | b1 | wz [K][HID] | w2 [CH][K] | hebb [5][CH][K]
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read_write> pre: array<u32>;    // [H][W]
@group(0) @binding(5) var<storage, read> genome: array<f32>;       // [max(GD,1)]
@group(0) @binding(6) var<storage, read> plast: array<f32>;        // [H][W][CH][K]
@group(0) @binding(7) var<storage, read_write> next_plast: array<f32>;

const ALPHA: u32 = 3u;
const ALIVE: f32 = 0.1;

// tanh that can't overflow: some GPU drivers compute tanh(x) as a ratio of
// exponentials, which is inf/inf = NaN for large |x|. tanh(15) == 1.0 in f32.
fn safe_tanh(v: f32) -> f32 { return tanh(clamp(v, -15.0, 15.0)); }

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
  var m = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) { m = max(m, cell(x + dx, y + dy, ALPHA)); }
  }
  return m > ALIVE;
}

@compute @workgroup_size(8, 8)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let x = i32(gid.x); let y = i32(gid.y);
  let idx = gid.y * W + gid.x;
  let base = idx * CH;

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

  // z = tanh(Wz relu(W1 p + b1)), accumulated one hidden unit at a time.
  var z: array<f32, K>;
  for (var k = 0u; k < HID; k++) {
    var s = wts[O_B1 + k];
    let row = O_W1 + k * (CH * NF + GD);
    for (var n = 0u; n < CH * NF + GD; n++) { s += wts[row + n] * p[n]; }
    s = max(s, 0.0);
    if (s > 0.0) {
      for (var q = 0u; q < K; q++) { z[q] += wts[O_WZ + q * HID + k] * s; }
    }
  }
  for (var q = 0u; q < K; q++) { z[q] = safe_tanh(z[q]); }

  let r = pcg(params.seed + pcg(params.step + pcg(idx)));
  let fire = select(0.0, 1.0, r < params.fire_threshold);
  let pb = idx * CH * K;
  let CK = CH * K;
  for (var c = 0u; c < CH; c++) {
    var dxc = 0.0;
    for (var q = 0u; q < K; q++) { dxc += (wts[O_W2 + c * K + q] + plast[pb + c * K + q]) * z[q]; }
    next[base + c] = state[base + c] + dxc * fire;
    let post = safe_tanh(dxc);
    for (var q = 0u; q < K; q++) {
      let i = c * K + q;
      var pv = plast[pb + i];
      if (PLASTIC == 1u) {
        if (DECAY == 1u) { pv = pv * (1.0 - wts[O_HEBB + 5u * CK + i] * fire); }  // homeostatic relaxation
        let hebb = wts[O_HEBB + i] * post * z[q] + wts[O_HEBB + CK + i] * z[q]
                 + wts[O_HEBB + 2u * CK + i] * post + wts[O_HEBB + 3u * CK + i];
        pv = clamp(pv + wts[O_HEBB + 4u * CK + i] * hebb * fire, -1.0, 1.0);
      }
      next_plast[pb + i] = pv;
    }
  }
  pre[idx] = select(0u, 1u, pre_alive(x, y));
}
