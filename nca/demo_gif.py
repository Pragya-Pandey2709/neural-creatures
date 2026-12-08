"""Renders the README demo GIF: the four species growing from one cell each,
losing half their body, and regrowing it. Every frame is the trained network
stepping in PyTorch; nothing is drawn by hand."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .evaluate import Conditioned
from .export import load, load_genomes
from .model import seed_state

BG = np.array([0.035, 0.045, 0.075])


def tile(x: torch.Tensor) -> np.ndarray:
    rgba = x[0, :4].clamp(0, 1).permute(1, 2, 0).numpy()
    return rgba[..., :3] + BG * (1 - rgba[..., 3:4])


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/demo.gif"))
    ap.add_argument("--grow", type=int, default=160)
    ap.add_argument("--heal", type=int, default=240)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--scale", type=int, default=5)
    args = ap.parse_args()

    torch.manual_seed(0)
    model = load(args.model).eval()
    genomes = load_genomes(args.model)
    grid = 48
    # Each species loses a different half, so the GIF shows four kinds of amputation.
    cuts = [(slice(None), slice(grid // 2, None)), (slice(grid // 2, None), slice(None)),
            (slice(None), slice(None, grid // 2)), (slice(None, grid // 2), slice(None))]
    names = list(genomes)[:4]
    steppers = [Conditioned(model, torch.tensor(genomes[n]).reshape(1, -1)) for n in names]
    states = [seed_state(1, grid, model.channels) for _ in names]

    frames = []
    for s in range(args.grow + args.heal):
        if s == args.grow:
            for x, (ys, xs) in zip(states, cuts):
                x[:, :, ys, xs] = 0
        states = [f(x) for f, x in zip(steppers, states)]
        if s % args.every == 0 or s == args.grow:
            tiles = [np.pad(tile(x), ((1, 1), (1, 1), (0, 0)), constant_values=0.01) for x in states]
            img = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
            im = Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))
            frames.append(im.resize((im.width * args.scale, im.height * args.scale), Image.Resampling.BICUBIC))
    # Hold the grown and healed bodies for a moment.
    durations = [40] * len(frames)
    durations[args.grow // args.every] = 900
    durations[-1] = 1500
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{args.out}: {len(frames)} frames, species {names}")


if __name__ == "__main__":
    main()
