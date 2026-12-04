// Traits scored on a grown creature for selection. Must match nca/evolve.py.
// `s` is the engine state, Float32Array [H][W][CH] (premultiplied RGBA first).

export const TRAITS = {
  size: { label: 'Size (living cells)', fmt: (v) => v.toFixed(0) },
  symmetry: { label: 'Left-right symmetry', fmt: (v) => v.toFixed(3) },
  redness: { label: 'Redness', fmt: (v) => v.toFixed(3) },
  elongation: { label: 'Elongation (height / width)', fmt: (v) => v.toFixed(2) },
};

export function scoreTrait(s, W, H, CH, name) {
  const alpha = (x, y) => Math.min(Math.max(s[(y * W + x) * CH + 3], 0), 1);
  let n = 0, sumA = 0, asym = 0, red = 0, x0 = W, x1 = -1, y0 = H, y1 = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const a = alpha(x, y);
      sumA += a;
      asym += Math.abs(a - alpha(W - 1 - x, y));
      if (a <= 0.1) continue;
      n++;
      const i = (y * W + x) * CH;
      const k = Math.max(a, 0.1);
      const c = (j) => Math.min(Math.min(Math.max(s[i + j], 0), 1) / k, 1); // unpremultiplied, in [0, 1]
      red += c(0) - (c(1) + c(2)) / 2;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
  }
  switch (name) {
    case 'size': return n;
    case 'symmetry': return 1 - asym / Math.max(sumA, 1e-6);
    case 'redness': return red / Math.max(n, 1);
    case 'elongation': return n ? (y1 - y0 + 1) / (x1 - x0 + 1) : 0;
    default: throw new Error(name);
  }
}

/** Mean unpremultiplied colour of living cells, for family-tree swatches. */
export function meanColour(s, W, H, CH) {
  let r = 0, g = 0, b = 0, n = 0;
  for (let i = 0; i < W * H; i++) {
    const a = s[i * CH + 3];
    if (a <= 0.1) continue;
    const k = Math.max(Math.min(a, 1), 0.1);
    r += Math.min(Math.max(s[i * CH], 0) / k, 1);
    g += Math.min(Math.max(s[i * CH + 1], 0) / k, 1);
    b += Math.min(Math.max(s[i * CH + 2], 0) / k, 1);
    n++;
  }
  if (!n) return '#333';
  const h = (v) => Math.round(Math.min(v / n, 1) * 255).toString(16).padStart(2, '0');
  return `#${h(r)}${h(g)}${h(b)}`;
}
