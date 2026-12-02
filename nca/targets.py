"""Procedurally drawn target creatures.

Drawn with PIL rather than downloaded so the repo has no image licensing
questions. Each is a famous regenerator from biology. Drawn at 8x and
downsampled for anti-aliased edges; returned as premultiplied RGBA in [0, 1].
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

SS = 8  # supersampling factor


def _canvas(size: int) -> tuple[Image.Image, ImageDraw.ImageDraw, float]:
    img = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img), size * SS / 40.0  # draw in 40-unit coordinates


def _finish(img: Image.Image, size: int) -> np.ndarray:
    small = img.resize((size, size), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.float32) / 255.0
    a = np.clip(a, 0, 1)
    a[..., :3] *= a[..., 3:4]  # premultiply
    return a


def axolotl(size: int = 40) -> np.ndarray:
    """Top-down axolotl: the classic limb-regenerating salamander."""
    img, d, s = _canvas(size)

    def ell(cx, cy, rx, ry, fill):
        d.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], fill=fill)

    def line(pts, fill, w):
        d.line([(x * s, y * s) for x, y in pts], fill=fill, width=int(w * s), joint="curve")
        for x, y in (pts[0], pts[-1]):
            ell(x, y, w / 2, w / 2, fill)

    body = (247, 170, 190, 255)
    belly = (255, 214, 222, 255)
    gill = (226, 64, 120, 255)
    dark = (40, 20, 40, 255)
    # tail: tapering wiggle
    for i in range(14):
        t = i / 13
        x = 20 + 2.2 * math.sin(t * 3.0)
        y = 24 + t * 14
        ell(x, y, 3.6 * (1 - t) + 0.6, 1.6, body)
    # legs
    for sx in (-1, 1):
        line([(20 + sx * 4, 15), (20 + sx * 9, 13), (20 + sx * 10.5, 11)], body, 2.0)
        line([(20 + sx * 4, 24), (20 + sx * 9, 26), (20 + sx * 10.5, 28)], body, 2.0)
    # body
    ell(20, 19.5, 5.2, 8.5, body)
    ell(20, 19.5, 2.6, 6.0, belly)
    # gills: three feathery stalks each side
    for sx in (-1, 1):
        for k, ang in enumerate((-55, -25, 5)):
            a = math.radians(ang)
            x0, y0 = 20 + sx * 5.0, 7.5 + k * 1.2
            x1 = x0 + sx * 6.5 * math.cos(a)
            y1 = y0 + 6.5 * math.sin(a)
            line([(x0, y0), (x1, y1)], gill, 1.5)
    # head
    ell(20, 8, 7.0, 5.2, body)
    ell(17.2, 6.4, 1.1, 1.1, dark)
    ell(22.8, 6.4, 1.1, 1.1, dark)
    return _finish(img, size)


def starfish(size: int = 40) -> np.ndarray:
    """Five-armed sea star: regrows lost arms."""
    img, d, s = _canvas(size)
    orange, light, dot = (255, 140, 66, 255), (255, 190, 120, 255), (190, 70, 40, 255)
    for k in range(5):
        a = math.radians(-90 + k * 72)
        tip = (20 + 17 * math.cos(a), 20 + 17 * math.sin(a))
        l, r = math.radians(-90 + k * 72 - 90), math.radians(-90 + k * 72 + 90)
        base = [(20 + 5.5 * math.cos(l), 20 + 5.5 * math.sin(l)), (20 + 5.5 * math.cos(r), 20 + 5.5 * math.sin(r))]
        d.polygon([(x * s, y * s) for x, y in (base[0], tip, base[1])], fill=orange)
        d.ellipse([(tip[0] - 1.6) * s, (tip[1] - 1.6) * s, (tip[0] + 1.6) * s, (tip[1] + 1.6) * s], fill=orange)
        for t in (0.35, 0.6):
            x, y = 20 + (tip[0] - 20) * t, 20 + (tip[1] - 20) * t
            d.ellipse([(x - 1) * s, (y - 1) * s, (x + 1) * s, (y + 1) * s], fill=dot)
    d.ellipse([14 * s, 14 * s, 26 * s, 26 * s], fill=orange)
    d.ellipse([17.5 * s, 17.5 * s, 22.5 * s, 22.5 * s], fill=light)
    return _finish(img, size)


def planarian(size: int = 40) -> np.ndarray:
    """Flatworm: any fragment regrows a whole worm, head included."""
    img, d, s = _canvas(size)
    body, gut, eye = (168, 128, 96, 255), (120, 88, 66, 255), (250, 245, 235, 255)
    # Half-width profile from head (t=0) to tail (t=1): pointed snout, flared
    # auricles ("ears"), a neck, a broad body, then a long taper.
    prof = [(0.0, 0.6), (0.05, 3.5), (0.10, 6.2), (0.15, 4.4), (0.22, 4.6), (0.45, 5.6), (0.7, 4.6),
            (0.9, 2.2), (1.0, 0.6)]
    ts = np.linspace(0, 1, 60)
    ws = np.interp(ts, [p[0] for p in prof], [p[1] for p in prof])
    ys = 2.5 + ts * 35
    right = [(20 + w, y) for w, y in zip(ws, ys)]
    left = [(20 - w, y) for w, y in zip(ws[::-1], ys[::-1])]
    d.polygon([(x * s, y * s) for x, y in right + left], fill=body)
    d.ellipse([18.2 * s, 15 * s, 21.8 * s, 28 * s], fill=gut)
    for ex in (17.9, 22.1):
        d.ellipse([(ex - 1.2) * s, 5.0 * s, (ex + 1.2) * s, 7.6 * s], fill=eye)
        d.ellipse([(ex - 0.5) * s, 5.8 * s, (ex + 0.5) * s, 6.9 * s], fill=(20, 15, 10, 255))
    return _finish(img, size)


def hydra(size: int = 40) -> np.ndarray:
    """Freshwater hydra: a tube with a ring of tentacles; famously regrows its head."""
    img, d, s = _canvas(size)
    body, tent, foot = (120, 200, 110, 255), (165, 230, 140, 255), (90, 150, 80, 255)
    d.polygon([(x * s, y * s) for x, y in [(16.5, 16), (23.5, 16), (22, 34), (18, 34)]], fill=body)
    d.ellipse([16.5 * s, 32 * s, 23.5 * s, 37 * s], fill=foot)
    d.ellipse([15.5 * s, 12.5 * s, 24.5 * s, 19 * s], fill=body)
    for k, ang in enumerate((-160, -125, -90, -55, -20)):
        a = math.radians(ang)
        x, y, pts = 20.0, 14.5, []
        for i in range(10):
            bend = math.sin(i * 0.6 + k) * 0.25
            x += 1.35 * math.cos(a + bend)
            y += 1.35 * math.sin(a + bend)
            pts.append((x, y))
        d.line([(20 * s, 14.5 * s)] + [(px * s, py * s) for px, py in pts], fill=tent, width=int(1.4 * s), joint="curve")
        px, py = pts[-1]
        d.ellipse([(px - 0.8) * s, (py - 0.8) * s, (px + 0.8) * s, (py + 0.8) * s], fill=tent)
    return _finish(img, size)


TARGETS = {"axolotl": axolotl, "starfish": starfish, "planarian": planarian, "hydra": hydra}


def padded_target(name: str, grid: int, size: int = 40) -> np.ndarray:
    """Target centred in a grid x grid canvas, shape (4, grid, grid)."""
    t = TARGETS[name](size)
    p = (grid - size) // 2
    out = np.zeros((grid, grid, 4), dtype=np.float32)
    out[p : p + size, p : p + size] = t
    return out.transpose(2, 0, 1).copy()


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "axolotl"
    a = TARGETS[name](40)
    rgb = np.where(a[..., 3:4] > 0, a[..., :3] / np.maximum(a[..., 3:4], 1e-6), 0)
    bg = np.full_like(rgb, 0.1)
    comp = rgb * a[..., 3:4] + bg * (1 - a[..., 3:4])
    Image.fromarray((comp * 255).astype(np.uint8)).resize((400, 400), Image.Resampling.NEAREST).save(
        sys.argv[2] if len(sys.argv) > 2 else f"{name}.png"
    )
