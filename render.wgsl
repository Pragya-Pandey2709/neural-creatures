// Draws the live cell state. Nothing here is pre-rendered: every pixel is
// sampled from the NCA state buffer the compute shaders just wrote.
// Constants CH, W, H are substituted by JS.

struct View {
  canvas: vec2<f32>,
  cursor: vec2<f32>,     // in cell units, negative = hidden
  brush: f32,            // brush radius in cell units
  time: f32,
  mode: u32,             // 0 = creature, 1 = alpha (life) field, 2 = morphogens
  morph: u32,            // first of the 3 hidden channels shown in mode 2
  morph_scale: vec4<f32>, // 1 / typical |value| of each shown channel (from JS)
};

@group(0) @binding(0) var<storage, read> state: array<f32>;
@group(0) @binding(1) var<uniform> view: View;

struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
  let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VOut;
  o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2<f32>(p.x, 1.0 - p.y);
  return o;
}

fn chan(x: i32, y: i32, c: u32) -> f32 {
  if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { return 0.0; }
  return state[(u32(y) * W + u32(x)) * CH + c];
}

// Bilinear sample of three hidden channels starting at c0.
fn morph3(c: vec2<f32>, c0: u32) -> vec3<f32> {
  let q = c - 0.5;
  let i = vec2<i32>(floor(q));
  let f = fract(q);
  var res = vec3<f32>(0.0);
  for (var k = 0u; k < 3u; k++) {
    let a = mix(chan(i.x, i.y, c0 + k), chan(i.x + 1, i.y, c0 + k), f.x);
    let b = mix(chan(i.x, i.y + 1, c0 + k), chan(i.x + 1, i.y + 1, c0 + k), f.x);
    res[k] = mix(a, b, f.y);
  }
  return res;
}

fn texel(x: i32, y: i32) -> vec4<f32> {
  if (x < 0 || y < 0 || x >= i32(W) || y >= i32(H)) { return vec4<f32>(0.0); }
  let b = (u32(y) * W + u32(x)) * CH;
  return clamp(vec4<f32>(state[b], state[b + 1u], state[b + 2u], state[b + 3u]), vec4<f32>(0.0), vec4<f32>(1.0));
}

// Bilinear sample of premultiplied RGBA at continuous cell coordinates.
fn sample(c: vec2<f32>) -> vec4<f32> {
  let q = c - 0.5;
  let i = vec2<i32>(floor(q));
  let f = fract(q);
  let a = mix(texel(i.x, i.y), texel(i.x + 1, i.y), f.x);
  let b = mix(texel(i.x, i.y + 1), texel(i.x + 1, i.y + 1), f.x);
  return mix(a, b, f.y);
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let c = in.uv * vec2<f32>(f32(W), f32(H));
  let cell = sample(c);

  // Petri-dish background: deep blue-black with a soft vignette.
  let d = length(in.uv - 0.5);
  let bg = mix(vec3<f32>(0.035, 0.045, 0.075), vec3<f32>(0.008, 0.01, 0.02), smoothstep(0.1, 0.75, d));
  var col = bg;

  // Bioluminescent halo: wide blur of the creature's own colour.
  var glow = vec4<f32>(0.0);
  for (var k = 0; k < 12; k++) {
    let a = f32(k) * 0.5236 + view.time * 0.05;
    glow += sample(c + vec2<f32>(cos(a), sin(a)) * 2.2);
  }
  glow /= 12.0;
  col += glow.rgb * 0.55;

  if (view.mode == 2u) {
    // Morphogens: three hidden channels as glowing chemical fields, with
    // iso-concentration contours (the look of a reaction-diffusion pattern).
    let m = clamp(morph3(c, view.morph) * view.morph_scale.xyz, vec3<f32>(-1.5), vec3<f32>(1.5));
    let inside = smoothstep(0.02, 0.3, cell.a + 0.15 * length(m));
    let mag = vec3<f32>(1.0, 0.25, 0.65);
    let cya = vec3<f32>(0.2, 0.9, 1.0);
    let yel = vec3<f32>(1.0, 0.85, 0.25);
    // Hue from the mix of the three chemicals, brightness from their total,
    // so strong overlaps stay coloured instead of clipping to white.
    let am = abs(m);
    let total = am.x + am.y + am.z;
    var field = (mag * am.x + cya * am.y + yel * am.z) / max(total, 1e-3) * (1.0 - exp(-total * 0.9));
    let iso = (1.0 - smoothstep(0.0, 0.08, abs(fract(m.x * 4.0 + 0.5) - 0.5))) +
              (1.0 - smoothstep(0.0, 0.08, abs(fract(m.y * 4.0 + 0.5) - 0.5)));
    field += vec3<f32>(0.6) * iso * 0.25;
    col = bg * 0.8 + field * inside;
  } else if (view.mode == 1u) {
    // Life field: alpha (the "alive" channel) as a heat map.
    let a = cell.a;
    let heat = mix(vec3<f32>(0.05, 0.1, 0.35), vec3<f32>(0.3, 0.95, 0.85), a);
    col = mix(col, heat, smoothstep(0.0, 0.05, a) * 0.9);
  } else {
    // Cells as soft membranes: slight darkening near each cell's border.
    let fc = fract(c) - 0.5;
    let px_per_cell = view.canvas.x / f32(W);  // membranes fade out when cells are tiny
    let membrane = 1.0 - 0.04 * smoothstep(0.25, 0.55, length(fc)) * smoothstep(6.0, 14.0, px_per_cell);
    // Organic silhouette: sharpen the interpolated alpha into a soft edge, and
    // light the body as if it were a gel, using the alpha gradient as a normal.
    let edge = smoothstep(0.08, 0.55, cell.a);
    let rgb = cell.rgb / max(cell.a, 0.02);
    let g = vec2<f32>(sample(c + vec2<f32>(0.6, 0.0)).a - sample(c - vec2<f32>(0.6, 0.0)).a,
                      sample(c + vec2<f32>(0.0, 0.6)).a - sample(c - vec2<f32>(0.0, 0.6)).a);
    let n = normalize(vec3<f32>(-g * 1.4, 1.0));
    let light = 0.82 + 0.28 * dot(n, normalize(vec3<f32>(-0.5, -0.6, 0.65)));
    col = mix(col, clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * membrane * light, edge);
  }

  // Brush ring under the pointer.
  if (view.cursor.x >= 0.0) {
    let r = length(c - view.cursor);
    let px = f32(W) / view.canvas.x;  // one screen pixel in cell units
    let ring = 1.0 - smoothstep(0.0, 1.5 * px, abs(r - view.brush));
    col = mix(col, vec3<f32>(1.0, 0.45, 0.45), ring * 0.8);
  }
  return vec4<f32>(col, 1.0);
}
