// Pass 2 for the plastic NCA: alive masking for the state and for each cell's
// plastic synapses (a cell that dies, or is cut away, loses what it learned).

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> next: array<f32>;
@group(0) @binding(2) var<storage, read> pre: array<u32>;
@group(0) @binding(3) var<storage, read_write> plast: array<f32>;
@group(0) @binding(4) var<storage, read> next_plast: array<f32>;

const ALPHA: u32 = 3u;
const ALIVE: f32 = 0.1;

@compute @workgroup_size(8, 8)
fn life(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let x = i32(gid.x); let y = i32(gid.y);
  var m = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let xx = x + dx; let yy = y + dy;
      if (xx < 0 || yy < 0 || xx >= i32(W) || yy >= i32(H)) { continue; }
      m = max(m, next[(u32(yy) * W + u32(xx)) * CH + ALPHA]);
    }
  }
  let idx = gid.y * W + gid.x;
  let keep = select(0.0, 1.0, m > ALIVE && pre[idx] == 1u);
  for (var c = 0u; c < CH; c++) { state[idx * CH + c] = next[idx * CH + c] * keep; }
  for (var i = 0u; i < CH * K; i++) { plast[idx * CH * K + i] = next_plast[idx * CH * K + i] * keep; }
}
