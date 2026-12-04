"""Measure growth stability and regeneration for a trained NCA.

Everything reported in the README comes from this script's JSON output.

Errors are RGBA mean squared error divided by the error of an empty canvas
("relative error": 0 = perfect, 1 = nothing there). Regeneration success is
paired per creature: it must remove 90% of the extra error its wound caused,
returning close to its own pre-wound state. (A first version used a global
threshold, 2x the intact creatures' error; on a half-trained checkpoint it
called barely-visible wounds "healed in 5 steps", so it was replaced before
evaluating the final model.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .export import load, load_genomes
from .model import NCA, seed_state
from .plastic import PlasticNCA
from .targets import padded_target
from .train import circle_damage


def mse(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))


def shift_mse(x: torch.Tensor, target: torch.Tensor, max_shift: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Best MSE over translations of up to max_shift cells, and the shift distance that achieved it.

    Pixel MSE against a fixed target counts a perfectly regrown but displaced
    creature as a failure; this separates "wrong shape" from "right shape, moved".
    """
    best = torch.full((x.shape[0],), float("inf"), device=x.device)
    dist = torch.zeros(x.shape[0], device=x.device)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            e = mse(torch.roll(x, (dy, dx), dims=(2, 3)), target)
            better = e < best
            best = torch.where(better, e, best)
            dist = torch.where(better, torch.full_like(dist, (dx * dx + dy * dy) ** 0.5), dist)
    return best, dist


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


class PackedPlastic(torch.nn.Module):
    """Steps a PlasticNCA with its synapses packed as extra state channels.

    State = [16 cell channels | CH*K plastic synapses], so cloning, wounding
    (which zeroes every channel, synapses included, as in training) and the
    metrics (which read only RGBA/alpha) work unchanged.
    """

    def __init__(self, model: PlasticNCA):
        super().__init__()
        self.model = model
        self.channels = model.channels + model.channels * model.k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        m = self.model
        p = x[:, m.channels :].permute(0, 2, 3, 1).reshape(b, h, w, m.channels, m.k)
        y, p = m(x[:, : m.channels], None, None, p)
        return torch.cat([y, p.reshape(b, h, w, -1).permute(0, 3, 1, 2)], dim=1)


class Conditioned(torch.nn.Module):
    """A genome model with its genome fixed, so it steps like a plain NCA."""

    def __init__(self, model: NCA, genome: torch.Tensor):
        super().__init__()
        self.model, self.genome = model, genome

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x, None, self.genome.expand(x.shape[0], -1))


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


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/axolotl/model.pt")
    ap.add_argument("--target", default="axolotl", help="creature; for genome models, also the species")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--n", type=int, default=64, help="creatures per test")
    ap.add_argument("--long", type=int, default=2000, help="steps for the long-term stability test")
    ap.add_argument("--regen-steps", type=int, default=300)
    ap.add_argument("--out", default="results/axolotl")
    ap.add_argument("--arch", default=None, help="'static' for a plastic-architecture control checkpoint")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(1)
    gen = torch.Generator().manual_seed(1)
    model = load(Path(a.ckpt), a.arch).to(dev)
    n_ch = model.channels
    if isinstance(model, PlasticNCA):
        model = PackedPlastic(model)
        n_ch = model.channels

    def seed(n: int) -> torch.Tensor:
        x = seed_state(n, a.grid, device=dev)  # plastic synapses (extra channels) start at 0
        return torch.cat([x, x.new_zeros(n, n_ch - x.shape[1], a.grid, a.grid)], dim=1)

    genomes = load_genomes(Path(a.ckpt))
    if genomes:
        model = Conditioned(model, torch.tensor(genomes[a.target], device=dev)[None])
    target = torch.from_numpy(padded_target(a.target, a.grid, a.size)).to(dev)[None]

    empty = float((target**2).mean())  # error of an empty canvas: the scale for "relative error"

    # 1. Growth from a single seed, then long-term persistence.
    x = seed(a.n)
    x, curve = grow(model, x, a.long, target, every=10)
    curve = torch.stack(curve)  # (long/10, n)
    at = lambda s: curve[s // 10 - 1]
    after200 = curve[200 // 10 - 1 :]
    growth = {
        "n": a.n,
        "empty_canvas_mse": empty,
        "relative_error_at_step": {s: {"median": float(at(s).median()) / empty, "max": float(at(s).max()) / empty}
                                   for s in (25, 50, 75, 100, 200, 500, 1000, a.long) if s <= a.long},
        # Stable = never drifts above 1.5x its own step-200 error (no decay, explosion or death).
        "stable_fraction": float((after200 <= 1.5 * at(200)).all(dim=0).float().mean()),
        "alive_cells_at_long_median": float(((x[:, 3] > 0.1).float().sum(dim=(1, 2))).median()),
        "target_alive_cells": float((target[0, 3] > 0.1).float().sum()),
    }

    # 2. Regeneration from grown creatures (grown for 300 steps), per wound type.
    #    recovered fraction r(t) = (mse_wounded - mse_t) / (mse_wounded - mse_twin_t), where the
    #    twin is the same creature left unwounded for the same number of steps (so slow drift
    #    of an intact creature is not counted against healing);
    #    success = r >= 0.9 at the end, i.e. 90% of the error the wound caused is gone.
    #    Wounds that removed < 10% of the living cells (a slash that missed) are excluded.
    base = seed(a.n)
    base, _ = grow(model, base, 300, target, every=300)
    pre = mse(base, target).cpu()
    alive_pre = (base[:, 3] > 0.1).float().sum(dim=(1, 2)).cpu()
    twin_x, twin = grow(model, base.clone(), a.regen_steps, target, every=5)
    twin = torch.stack(twin)  # (steps/5, n)
    twin_end_s, _ = (t.cpu() for t in shift_mse(twin_x, target))
    regen = {}
    for kind in ("circle", "half", "slash"):
        xd = damage(kind, base.clone(), gen)
        dmg = mse(xd, target).cpu()
        valid = ((xd[:, 3] > 0.1).float().sum(dim=(1, 2)).cpu() <= 0.9 * alive_pre) & (dmg > pre)
        if not valid.any():  # e.g. an untrained model with no body to wound
            regen[kind] = {"seen_in_training": kind == "circle", "n_valid_wounds": 0}
            continue
        xr, rc = grow(model, xd, a.regen_steps, target, every=5)
        rc = torch.stack(rc)  # (steps/5, n)
        r = (dmg - rc) / (dmg - twin).clamp_min(1e-9)
        ok = (r[-1] >= 0.9) & valid
        rec_steps = [(int(np.argmax(rr >= 0.9)) + 1) * 5 for rr, k in zip(r.T.numpy(), ok.numpy()) if k]
        # Secondary, translation-tolerant view of the final state (added after
        # inspecting failures: most regrew a whole axolotl a few cells away).
        end_s, end_shift = (t.cpu() for t in shift_mse(xr, target))
        r_shift = (dmg - end_s) / (dmg - twin_end_s).clamp_min(1e-9)
        ok_shift = (r_shift >= 0.9) & valid
        regen[kind] = {
            "seen_in_training": kind == "circle",
            "n_valid_wounds": int(valid.sum()),
            "success_rate": float(ok.sum() / valid.sum().clamp_min(1)),
            "cells_removed_median_fraction": float(
                (1 - (xd[:, 3] > 0.1).float().sum(dim=(1, 2)).cpu() / alive_pre)[valid].median()),
            "relative_error_before_wound_median": float(pre[valid].median()) / empty,
            "relative_error_after_wound_median": float(dmg[valid].median()) / empty,
            "relative_error_after_regrowth_median": float(rc[-1][valid].median()) / empty,
            "relative_error_unwounded_twin_median": float(twin[-1][valid].median()) / empty,
            "steps_to_90pct_recovery_median": float(np.median(rec_steps)) if rec_steps else None,
            "shift_tolerant_success_rate": float(ok_shift.sum() / valid.sum().clamp_min(1)),
            "shift_cells_of_pixel_failures_median": float(end_shift[valid & ~ok].median()) if (valid & ~ok).any()
            else None,
            "relative_error_curve_median": [float(v) / empty for v in rc[:, valid].median(dim=1).values],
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
    y = seed(1)
    frames, done = [y], 0
    for s in (10, 20, 30, 40, 60, 100):
        y, _ = grow(model, y, s - done, target, every=1000)
        done = s
        frames.append(y)
    filmstrip(frames, out / "growth.png")

    res = {"checkpoint": a.ckpt, "target": a.target, "growth": growth, "regeneration": regen}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"growth": growth, "regen": {k: {kk: v[kk] for kk in v if "curve" not in kk}
                                                  for k, v in regen.items()}}, indent=1))


if __name__ == "__main__":
    main()
