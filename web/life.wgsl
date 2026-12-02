// Second pass of an NCA step: a cell survives only if it had a living
// neighbour (alpha > 0.1 in its 3x3 block) both before and after the update.
// Anything else is cleared to zero, so dead space stays truly empty.

@group(0) @binding(0) var<storage, read_write> state: array<f32>;  // [H][W][CH] output
@group(0) @binding(1) var<storage, read> next: array<f32>;         // [H][W][CH]
@group(0) @binding(2) var<storage, read> pre: array<u32>;          // [H][W]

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
}
