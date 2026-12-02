"""Measure growth stability and regeneration for a trained NCA.

Everything reported in the README comes from this script's JSON output.

Success threshold: a creature "matches" its target when its RGBA mean squared
error is below TAU, where TAU = 2 x the 95th-percentile error of intact
creatures at step 200. The rule is fixed in code before looking at the damage
results, so the threshold is not tuned to make regeneration look good.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .export import load
from .model import NCA, seed_state
from .targets import padded_target
from .train import circle_damage


def mse(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def damage(kind: str, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Wound types. 'circle' is the training distribution; the rest are unseen."""
    b, _, h, w = x.shape
    if kind == "circle":
        return circle_damage(x, gen)
    keep = torch.ones(b, 1, h, w, device=x.device)
    if kind == "half":  # amputate one random half (left/right/top/bottom)
        for i in range(b):
            side = int(torch.randint(4, (1,), generator=gen))
            if side == 0:
                keep[i, :, :, : w // 2] = 0
            elif side == 1:
                keep[i, :, :, w // 2 :] = 0
            elif side == 2:
                keep[i, :, : h // 2] = 0
            else:
                keep[i, :, h // 2 :] = 0
    elif kind == "slash":  # a 3-cell-wide straight cut at a random angle through the body
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device) - h / 2,
                                torch.arange(w, device=x.device) - w / 2, indexing="ij")
        for i in range(b):
            a = float(torch.rand(1, generator=gen)) * np.pi
            off = (float(torch.rand(1, generator=gen)) - 0.5) * h * 0.3
            dist = (xx * np.sin(a) - yy * np.cos(a) - off).abs()
            keep[i, 0] = (dist > 1.5).float()
    else:
        raise ValueError(kind)
    return x * keep


@torch.no_grad()
def grow(model: NCA, x: torch.Tensor, steps: int, target: torch.Tensor, every: int = 1) -> tuple[torch.Tensor, list]:
    curve = []
    for s in range(steps):
        x = model(x)
        if (s + 1) % every == 0:
            curve.append(mse(x, target).cpu())
    return x, curve


def filmstrip(frames: list[torch.Tensor], path: Path, scale: int = 4) -> None:
    tiles = []
    for f in frames:
        rgba = f[0, :4].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        rgb = rgba[..., :3] + np.array([0.035, 0.045, 0.075]) * (1 - rgba[..., 3:4])
        tiles.append(np.pad(rgb, ((2, 2), (2, 2), (0, 0)), constant_values=0.02))
    img = Image.fromarray((np.concatenate(tiles, 1).clip(0, 1) * 255).astype(np.uint8))
    img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST).save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/axolotl/model.pt")
    ap.add_argument("--target", default="axolotl")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--n", type=int, default=64, help="creatures per test")
    ap.add_argument("--long", type=int, default=2000, help="steps for the long-term stability test")
    ap.add_argument("--regen-steps", type=int, default=300)
    ap.add_argument("--out", default="results/axolotl")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(1)
    gen = torch.Generator().manual_seed(1)
    model = load(Path(a.ckpt)).to(dev)
    target = torch.from_numpy(padded_target(a.target, a.grid, a.size)).to(dev)[None]

    # 1. Growth from a single seed, then long-term persistence.
    x = seed_state(a.n, a.grid, device=dev)
    x, curve = grow(model, x, a.long, target, every=10)
    curve = torch.stack(curve)  # (long/10, n)
    at = lambda s: curve[s // 10 - 1]
    intact200 = at(200)
    tau = float(2 * torch.quantile(intact200, 0.95))
    growth = {
        "n": a.n,
        "tau": tau,
        "mse_at_step": {s: {"median": float(at(s).median()), "max": float(at(s).max())}
                        for s in (50, 100, 200, 500, 1000, a.long) if s <= a.long},
        "first_step_below_tau_median": int(
            np.median([(np.argmax(c < tau) + 1) * 10 if (c < tau).any() else -1 for c in curve.T.numpy()])),
        "stable_fraction_at_long": float((at(a.long) < tau).float().mean()),
        "stable_fraction_all_checkpoints_after_200": float(
            (curve[200 // 10 - 1 :] < tau).all(dim=0).float().mean()),
    }

    # 2. Regeneration from grown creatures (grown for 300 steps), per wound type.
    base = seed_state(a.n, a.grid, device=dev)
    base, _ = grow(model, base, 300, target, every=300)
    regen = {}
    for kind in ("circle", "half", "slash"):
        xd = damage(kind, base.clone(), gen)
        before = mse(xd, target)
        _, rc = grow(model, xd, a.regen_steps, target, every=5)
        rc = torch.stack(rc)
        ok = rc[-1] < tau
        rec_steps = [(int(np.argmax(c < tau)) + 1) * 5 for c, k in zip(rc.T.numpy(), ok.cpu().numpy()) if k]
        regen[kind] = {
            "seen_in_training": kind == "circle",
            "success_rate": float(ok.float().mean()),
            "mse_after_damage_median": float(before.median()),
            "mse_after_regrowth_median": float(rc[-1].median()),
            "recovery_steps_median": float(np.median(rec_steps)) if rec_steps else None,
            "curve_median": [float(v) for v in rc.median(dim=1).values],
        }
        if kind == "half":
            # Filmstrip for the README: one creature losing half its body and regrowing.
            frames = [base[:1], xd[:1]]
            y = xd[:1].clone()
            for _ in range(4):
                y, _ = grow(model, y, 25, target, every=25)
                frames.append(y)
            filmstrip(frames, out / "regen_half.png")

    # Growth filmstrip.
    y = seed_state(1, a.grid, device=dev)
    frames, done = [y], 0
    for s in (10, 20, 30, 40, 60, 100):
        y, _ = grow(model, y, s - done, target, every=1000)
        done = s
        frames.append(y)
    filmstrip(frames, out / "growth.png")

    res = {"checkpoint": a.ckpt, "growth": growth, "regeneration": regen}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"growth": growth, "regen": {k: {kk: v[kk] for kk in ("success_rate", "recovery_steps_median",
                                                                          "seen_in_training")}
                                                  for k, v in regen.items()}}, indent=1))


if __name__ == "__main__":
    main()
