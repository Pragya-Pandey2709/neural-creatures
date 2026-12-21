// Brush: acts on every cell inside a disc.
//   mode 0 = erase (an injury): the cells are removed entirely, hidden channels included.
//   mode 1 = toxin:          hidden "morphogen" channels pushed down (strength, soft falloff).
//   mode 2 = growth factor:  hidden channels pushed up.
// Toxin and growth factor perturb only the hidden channels a cell uses to
// signal its neighbours; whether the body copes is up to the learned rule.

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
  let r2 = dot(d, d);
  if (r2 > brush.radius * brush.radius) { return; }
  let base = (gid.y * W + gid.x) * CH;
  if (brush.mode == 0u) {
    for (var c = 0u; c < CH; c++) { state[base + c] = 0.0; }
    return;
  }
  if (state[base + 3u] <= 0.0) { return; }  // chemicals only act on living tissue
  let falloff = 1.0 - r2 / (brush.radius * brush.radius);
  let sgn = select(1.0, -1.0, brush.mode == 1u);
  for (var c = 4u; c < CH; c++) { state[base + c] += sgn * brush.strength * falloff; }
}
