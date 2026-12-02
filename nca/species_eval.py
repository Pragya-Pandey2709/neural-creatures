"""Genome-model checks that span species (milestone 2).

- Confusion matrix: grow each species from its genome and measure its relative
  error against every target. A working genome puts the lowest error on the
  diagonal.
- Genome interpolation: grow creatures from genomes on the straight line
  between two species, to see what the rule does between them (filmstrip).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .evaluate import filmstrip, mse
from .export import load, load_genomes
from .model import seed_state
from .targets import padded_target


@torch.no_grad()
def grow_genome(model, g: torch.Tensor, n: int, grid: int, steps: int, dev) -> torch.Tensor:
    x = seed_state(n, grid, device=dev)
    gg = g.expand(n, -1)
    for _ in range(steps):
        x = model(x, None, gg)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/creatures/model.pt")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="results/creatures")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load(Path(a.ckpt)).to(dev)
    genomes = {k: torch.tensor(v, device=dev)[None] for k, v in load_genomes(Path(a.ckpt)).items()}
    names = list(genomes)
    targets = {k: torch.from_numpy(padded_target(k, a.grid, a.size)).to(dev)[None] for k in names}
    empty = {k: float((t**2).mean()) for k, t in targets.items()}

    confusion, grown = {}, {}
    for i in names:
        x = grow_genome(model, genomes[i], a.n, a.grid, a.steps, dev)
        grown[i] = x[:1]
        confusion[i] = {j: float(mse(x, targets[j]).median()) / empty[j] for j in names}
    filmstrip([grown[k] for k in names], out / "species.png")

    # Interpolation strips between consecutive species pairs (7 points incl. ends).
    for i, j in zip(names, names[1:] + names[:1]):
        frames = []
        for t in torch.linspace(0, 1, 7):
            g = (1 - t) * genomes[i] + t * genomes[j]
            frames.append(grow_genome(model, g, 1, a.grid, a.steps, dev))
        filmstrip(frames, out / f"interp_{i}_{j}.png")

    res = {"steps": a.steps, "n": a.n, "relative_error_median[grown_as][vs_target]": confusion,
           "genome_distances": {i: {j: float((genomes[i] - genomes[j]).norm()) for j in names} for i in names}}
    (out / "species.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(confusion, indent=1))


if __name__ == "__main__":
    main()
