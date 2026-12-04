"""Genome evolution (milestone 4), measured offline.

The same algorithm as web/js/evolve.js, run headlessly so the README can
report real numbers: does selection on a trait actually change the trait
over generations, compared with picking parents at random?

Algorithm (per generation):
  1. grow every individual from one seed cell for GROW_STEPS steps;
  2. score a trait on the grown body;
  3. keep the best 2 (elitism), breed 4 children from them by uniform
     gene-wise crossover plus Gaussian mutation (sigma per gene).
The control picks the 2 parents at random instead of by score.

Traits (must match web/js/traits.js):
  size        living cells (alpha > 0.1)
  symmetry    1 - |alpha - mirrored alpha| / |alpha|, mirrored left-right
  redness     mean over living cells of r - (g + b) / 2 (unpremultiplied colour, clipped to [0, 1])
  elongation  bounding-box height / width of living cells
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .export import load, load_genomes
from .model import seed_state

POP, ELITE, GROW_STEPS = 6, 2, 200
TRAITS = ("size", "symmetry", "redness", "elongation")


def trait(x: torch.Tensor, name: str) -> torch.Tensor:
    """x: (B, CH, H, W) grown states -> (B,) trait values."""
    a = x[:, 3].clamp(0, 1)
    alive = a > 0.1
    n = alive.float().sum(dim=(1, 2))
    if name == "size":
        return n
    if name == "symmetry":
        return 1 - (a - a.flip(-1)).abs().sum(dim=(1, 2)) / a.sum(dim=(1, 2)).clamp_min(1e-6)
    if name == "redness":
        rgb = (x[:, :3].clamp(0, 1) / a[:, None].clamp_min(0.1)).clamp(0, 1)  # unpremultiplied, in [0, 1]
        red = rgb[:, 0] - (rgb[:, 1] + rgb[:, 2]) / 2
        return (red * alive).sum(dim=(1, 2)) / n.clamp_min(1)
    if name == "elongation":
        out = []
        for m in alive:
            ys, xs = torch.nonzero(m, as_tuple=True)
            out.append(float((ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)) if len(ys) else 0.0)
        return torch.tensor(out, device=x.device)
    raise ValueError(name)


def breed(a: np.ndarray, b: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Uniform crossover (each gene from either parent) + Gaussian mutation."""
    child = np.where(rng.random(a.shape) < 0.5, a, b)
    return child + rng.normal(0, sigma, a.shape)


@torch.no_grad()
def grow(model, genomes: np.ndarray, grid: int, dev) -> torch.Tensor:
    g = torch.tensor(genomes, dtype=torch.float32, device=dev)
    x = seed_state(len(genomes), grid, device=dev)
    for _ in range(GROW_STEPS):
        x = model(x, None, g)
    return x


def run(model, start: np.ndarray, name: str, gens: int, sigma: float, select: bool, seed: int, grid: int, dev):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pop = start.copy()
    hist = []
    for _ in range(gens + 1):
        score = trait(grow(model, pop, grid, dev), name).cpu().numpy()
        hist.append({"best": float(score.max()), "mean": float(score.mean())})
        order = np.argsort(-score) if select else rng.permutation(len(pop))
        parents = pop[order[:ELITE]]
        kids = [breed(parents[0], parents[1], sigma, rng) for _ in range(POP - ELITE)]
        pop = np.concatenate([parents, np.stack(kids)])
    return hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/creatures/model.pt")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/evolution.json")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = load(Path(a.ckpt)).to(dev)
    sp = load_genomes(Path(a.ckpt))
    names = list(sp)
    # Starting population: the 4 trained species plus 2 first-generation hybrids.
    base = np.array([sp[n] for n in names], dtype=np.float32)
    start = np.concatenate([base, (base[[0]] + base[[1]]) / 2, (base[[2]] + base[[3]]) / 2])

    res = {"pop": POP, "elite": ELITE, "grow_steps": GROW_STEPS, "gens": a.gens, "sigma": a.sigma,
           "start_population": names + [f"{names[0]}x{names[1]}", f"{names[2]}x{names[3]}"], "traits": {}}
    for t in TRAITS:
        res["traits"][t] = {}
        for mode in ("selection", "random"):
            runs = [run(model, start, t, a.gens, a.sigma, mode == "selection", s, a.grid, dev) for s in range(a.seeds)]
            res["traits"][t][mode] = runs
            g0 = np.mean([r[0]["best"] for r in runs])
            gN = np.mean([r[-1]["best"] for r in runs])
            print(f"{t:11s} {mode:9s} best gen0 {g0:8.3f} -> gen{a.gens} {gN:8.3f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
