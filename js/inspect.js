// Cell inspector: recomputes one cell's update on the CPU from a state
// readback, with the same filters and weights as nca.wgsl, so the page can
// show what the cell senses, what its hidden units (128 or 192) do, and the change it
// proposes. (Plain and genome models; plastic models show channels only.)

const FILTERS = [
  [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
  [[-1 / 8, 0, 1 / 8], [-2 / 8, 0, 2 / 8], [-1 / 8, 0, 1 / 8]],
  [[-1 / 8, -2 / 8, -1 / 8], [0, 0, 0], [1 / 8, 2 / 8, 1 / 8]],
  [[1 / 16, 2 / 16, 1 / 16], [2 / 16, -12 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]],
];

export function inspectCell(eng, s, x, y) {
  const { W, H, CH, GD } = eng;
  const channels = Array.from(s.subarray((y * W + x) * CH, (y * W + x + 1) * CH));
  if (eng.plastic) return { channels };
  const at = (xx, yy, c) => (xx < 0 || yy < 0 || xx >= W || yy >= H ? 0 : s[(yy * W + xx) * CH + c]);
  const NF = 4, IN = CH * NF + GD;
  const p = new Float32Array(IN);
  for (let c = 0; c < CH; c++) {
    for (let f = 0; f < NF; f++) {
      let v = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) v += FILTERS[f][dy + 1][dx + 1] * at(x + dx, y + dy, c);
      p[c * NF + f] = v;
    }
  }
  for (let n = 0; n < GD; n++) p[CH * NF + n] = eng.genome?.[n] ?? 0;
  const w = eng.weights, o = eng.meta.offsets, HID = eng.meta.hidden;
  const hidden = new Float32Array(HID), update = new Float32Array(CH);
  for (let k = 0; k < HID; k++) {
    let a = w[o.b1[0] + k];
    for (let n = 0; n < IN; n++) a += w[o.w1[0] + k * IN + n] * p[n];
    hidden[k] = Math.max(a, 0);
  }
  for (let c = 0; c < CH; c++) {
    let a = 0;
    for (let k = 0; k < HID; k++) a += w[o.w2[0] + c * HID + k] * hidden[k];
    update[c] = a;
  }
  return { channels, hidden: Array.from(hidden), update: Array.from(update) };
}
