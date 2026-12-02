// Brush: acts on every cell inside a disc. Mode 0 = erase (an injury):
// the cells are removed entirely, hidden channels included.

struct Brush {
  cx: f32, cy: f32, radius: f32, strength: f32,
  mode: u32, _a: u32, _b: u32, _c: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<uniform> brush: Brush;

@compute @workgroup_size(8, 8)
fn brush_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= W || gid.y >= H) { return; }
  let d = vec2<f32>(f32(gid.x) + 0.5 - brush.cx, f32(gid.y) + 0.5 - brush.cy);
  if (dot(d, d) > brush.radius * brush.radius) { return; }
  let base = (gid.y * W + gid.x) * CH;
  if (brush.mode == 0u) {
    for (var c = 0u; c < CH; c++) { state[base + c] = 0.0; }
  }
}
