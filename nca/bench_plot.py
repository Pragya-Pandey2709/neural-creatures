"""SVG chart of the browser kernel benchmark (results/bench/*.json, written by
web/bench.html): NCA steps per second against grid size, log-log, one line per
engine variant. Dashed grey lines mark the 60 fps budget for 1 and 16 steps
per frame."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SERIES = [  # (key, label, light colour, dark colour)
    ("production", "WebGPU, vec4 fused (shipped)", "#0969da", "#58a6ff"),
    ("scalar", "WebGPU, scalar fused (before)", "#8250df", "#bc8cff"),
    ("webgl2", "WebGL2 fallback", "#bf3989", "#f778ba"),
    ("naive", "WebGPU, naive one kernel per layer", "#9a6700", "#d29922"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/bench/m1_run3_vec4_production.json")
    ap.add_argument("--out", default="docs/throughput.svg")
    a = ap.parse_args()
    r = json.loads(Path(a.inp).read_text())
    rows = {k: [(w["grid"], w[k]) for w in r["webgpu"]] for k in ("production", "scalar", "naive")}
    rows["webgl2"] = [(w["grid"], w["stepsPerSec"]) for w in r["webgl2"]]

    W, H, L, R, T, B = 720, 420, 64, 250, 20, 48
    gx = [g for g, _ in rows["production"]]
    x0, x1 = math.log10(gx[0]), math.log10(gx[-1])
    y0, y1 = 0.0, 4.0  # 1 .. 10,000 steps/s

    def px(g: float) -> float:
        return L + (math.log10(g) - x0) / (x1 - x0) * (W - L - R)

    def py(v: float) -> float:
        return T + (1 - (math.log10(v) - y0) / (y1 - y0)) * (H - T - B)

    css = ["text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;font-size:12px;fill:#1f2328}",
           ".bg{fill:#fff}.grid{stroke:#d0d7de;stroke-width:1}.axis{fill:#57606a}.fps{stroke:#8c959f;stroke-dasharray:4 4}"]
    dark = [".bg{fill:#0d1117}text{fill:#e6edf3}.grid{stroke:#30363d}.axis{fill:#8b949e}.fps{stroke:#6e7681}"]
    for i, (_, _, lc, dc) in enumerate(SERIES):
        css.append(f".l{i}{{stroke:{lc};fill:none}}.d{i}{{fill:{lc}}}")
        dark.append(f".l{i}{{stroke:{dc}}}.d{i}{{fill:{dc}}}")
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
            f'aria-label="NCA steps per second against grid size on an M1, for each engine variant">'),
           "<style>" + "".join(css) + "@media (prefers-color-scheme: dark){" + "".join(dark) + "}</style>",
           f'<rect class="bg" width="{W}" height="{H}"/>']
    for e in range(5):
        y = py(10**e)
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="axis" x="{L - 8}" y="{y + 4:.1f}" text-anchor="end">{10**e:,}</text>')
    for g in gx:
        x = px(g)
        out.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}"/>')
        out.append(f'<text class="axis" x="{x:.1f}" y="{H - B + 16}" text-anchor="middle">{g}²</text>')
    out.append(f'<text class="axis" x="{(L + W - R) / 2:.0f}" y="{H - 8}" text-anchor="middle">grid (cells per side, squared)</text>')
    out.append(f'<text class="axis" transform="translate(16 {(T + H - B) / 2:.0f}) rotate(-90)" text-anchor="middle">NCA steps per second</text>')
    for spf in (1, 16):
        y = py(60 * spf)
        out.append(f'<line class="fps" x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="axis" x="{px(gx[-2]) - 6:.1f}" y="{y - 5:.1f}" text-anchor="end">60 fps × {spf} step{"s" if spf > 1 else ""}/frame</text>')
    for i, (k, label, _, _) in enumerate(SERIES):
        pts = rows[k]
        d = "M" + " L".join(f"{px(g):.1f},{py(v):.1f}" for g, v in pts)
        out.append(f'<path class="l{i}" d="{d}" stroke-width="2.2"/>')
        out.extend(f'<circle class="d{i}" cx="{px(g):.1f}" cy="{py(v):.1f}" r="3"/>' for g, v in pts)
        ly = T + 18 + i * 22
        out.append(f'<line class="l{i}" x1="{W - R + 18}" x2="{W - R + 38}" y1="{ly - 4}" y2="{ly - 4}" stroke-width="2.2"/>')
        out.append(f'<text x="{W - R + 44}" y="{ly}">{label}</text>')
    out.append(f'<text class="axis" x="{W - R + 18}" y="{T + 18 + 4 * 22 + 8}">Apple M1, Chrome 152 (Metal),</text>')
    out.append(f'<text class="axis" x="{W - R + 18}" y="{T + 18 + 4 * 22 + 24}">17k-parameter 4-species model,</text>')
    out.append(f'<text class="axis" x="{W - R + 18}" y="{T + 18 + 4 * 22 + 40}">median of 3 timed runs per point</text>')
    out.append("</svg>")
    Path(a.out).write_text("\n".join(out) + "\n")
    print(a.out)


if __name__ == "__main__":
    main()
