"""Small-multiple SVG of results/evolution.json: best trait value per generation
(mean of seeds; thin lines = individual seeds), selection vs random parents."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COL = {"selection": "#e0457b", "random": "#3a9a8a"}
LABEL = {"size": "size (living cells)", "symmetry": "left-right symmetry", "redness": "redness",
         "elongation": "elongation (h / w)"}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/evolution.json")
    ap.add_argument("--out", default="results/evolution.svg")
    a = ap.parse_args()
    r = json.loads(Path(a.inp).read_text())
    W, H, L, B, T = 300, 190, 46, 30, 26
    panels = []
    for pi, (t, modes) in enumerate(r["traits"].items()):
        vals = {m: np.array([[g["best"] for g in run] for run in runs]) for m, runs in modes.items()}
        lo = min(v.min() for v in vals.values())
        hi = max(v.max() for v in vals.values())
        gens = next(iter(vals.values())).shape[1]

        def px(i: float, gens: int = gens) -> float:
            return L + i / (gens - 1) * (W - L - 10)

        def py(v: float, lo: float = lo, hi: float = hi) -> float:
            return T + (1 - (v - lo) / (hi - lo or 1)) * (H - T - B)

        def path(ys) -> str:
            return "M" + " L".join(f"{px(i):.1f},{py(y):.1f}" for i, y in enumerate(ys))

        g = [f'<text x="{L}" y="16" font-weight="600">{LABEL[t]}</text>',
             f'<line x1="{L}" y1="{H - B}" x2="{W - 10}" y2="{H - B}" stroke="#999"/>',
             f'<text x="{L - 4}" y="{py(hi) + 4}" text-anchor="end">{hi:.3g}</text>',
             f'<text x="{L - 4}" y="{py(lo) + 4}" text-anchor="end">{lo:.3g}</text>',
             f'<text x="{(W + L) / 2}" y="{H - 8}" text-anchor="middle">generation 0-{gens - 1}</text>']
        for m, v in vals.items():
            g += [f'<path d="{path(run)}" fill="none" stroke="{COL[m]}" stroke-opacity="0.3"/>' for run in v]
            g.append(f'<path d="{path(v.mean(0))}" fill="none" stroke="{COL[m]}" stroke-width="2.5"/>')
        x0, y0 = (pi % 2) * W, (pi // 2) * H
        panels.append(f'<g transform="translate({x0},{y0})">{"".join(g)}</g>')
    legend = (f'<g transform="translate(10,{2 * H + 6})"><rect width="12" height="4" y="4" fill="{COL["selection"]}"/>'
              f'<text x="18" y="10">selection on the trait</text><rect x="170" width="12" height="4" y="4" '
              f'fill="{COL["random"]}"/><text x="188" y="10">random parents (control)</text></g>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * W} {2 * H + 24}" font-family="sans-serif" '
           f'font-size="11" fill="#555"><rect width="100%" height="100%" fill="white"/>{"".join(panels)}{legend}</svg>')
    Path(a.out).write_text(svg)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
