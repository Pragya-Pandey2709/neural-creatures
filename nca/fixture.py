"""Golden fixture for the shader-vs-PyTorch parity test.

Writes web/test/fixture/<case>/{model.json,model.bin,fixture.json,fixture.bin}
for four cases: "plain" (no genome), "genome" (8-number genome input),
"plastic" (Hebbian synapses) and "static" (same net, plasticity off): a
model, a starting state, and the PyTorch states after a few steps using the
same hash-based stochastic mask as the shader (plastic cases, on a 24x24
grid, also store the plastic synapses after the last snapshot). The browser/Node test runs the
WGSL engine from the same start and compares.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .export import export, load, load_genomes
from .model import NCA, hash_fire_mask
from .plastic import PlasticNCA

SNAPSHOTS = [1, 8, 32, 64]
SEED = 1234


GENOME_DIM = 8


def random_model(seed: int = 0, genome_dim: int = 0) -> NCA:
    torch.manual_seed(seed)
    m = NCA(genome_dim=genome_dim)
    torch.nn.init.normal_(m.w2.weight, std=0.02)
    return m.eval()


def start_state(grid: int, seed: int = 0) -> torch.Tensor:
    """A blob of random living cells: exercises alive masking at its edges."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 16, grid, grid, generator=g) * 2 - 1
    yy, xx = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    r = ((yy - grid / 2) ** 2 + (xx - grid / 2.3) ** 2).sqrt()
    x[:, 3] = torch.rand(grid, grid, generator=g)
    return x * (r < grid / 3).float()


@torch.no_grad()
def reference_run(model: NCA, x: torch.Tensor, steps: int, seed: int, start_step: int = 0,
                  genome: torch.Tensor | None = None, p: torch.Tensor | None = None):
    """Hash-masked rollout. Returns x, or (x, p) for a PlasticNCA."""
    _, _, h, w = x.shape
    for s in range(start_step, start_step + steps):
        mask = hash_fire_mask(h, w, s, seed, model.fire_rate)
        if isinstance(model, PlasticNCA):
            x, p = model(x, mask, genome, p)
        else:
            x = model(x, mask, genome)
    return (x, p) if isinstance(model, PlasticNCA) else x


def random_plastic(plastic: bool, seed: int = 2, decay: bool = False) -> PlasticNCA:
    torch.manual_seed(seed)
    m = PlasticNCA(plastic=plastic, decay=decay)
    torch.nn.init.normal_(m.w2.weight, std=0.05)
    with torch.no_grad():
        # Plasticity strong enough to matter within 64 steps, but not chaotic:
        # with much larger rules the rollout amplifies float32 rounding
        # exponentially and no two implementations can agree.
        m.abcd.normal_(0, 0.2)
        m.eta.fill_(-2.0)
        if decay:
            m.lam.uniform_(-3.0, -1.0)  # strong enough decay to matter in 64 steps
    return m.eval()


def to_hwc(x: torch.Tensor) -> np.ndarray:
    return x[0].permute(1, 2, 0).contiguous().numpy().astype("<f4")


def write_case(out: Path, model: NCA, grid: int, genome: torch.Tensor | None, trained: bool) -> None:
    extra = {"test_genome": genome[0].tolist()} if genome is not None else None
    export(model, out, "model", grid, extra)
    x, p = start_state(grid), None
    frames, done = [to_hwc(x)], 0
    for s in SNAPSHOTS:
        y = reference_run(model, x, s - done, SEED, start_step=done, genome=genome, p=p)
        x, p = y if isinstance(model, PlasticNCA) else (y, None)
        done = s
        frames.append(to_hwc(x))
    if p is not None:  # plastic synapses after the last snapshot: [H][W][CH][K]
        frames.append(p[0].contiguous().numpy().astype("<f4"))
    (out / "fixture.bin").write_bytes(np.concatenate([f.ravel() for f in frames]).tobytes())
    (out / "fixture.json").write_text(json.dumps({"grid": grid, "seed": SEED, "snapshots": SNAPSHOTS,
                                                  "trained": trained}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="use trained weights for the plain case")
    ap.add_argument("--genome-ckpt", default=None, help="trained genome model for the 'creatures' case")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--out", default="web/test/fixture")
    a = ap.parse_args()
    out = Path(a.out)
    plain = load(Path(a.ckpt)) if a.ckpt else random_model()
    write_case(out / "plain", plain, a.grid, None, bool(a.ckpt))
    g = torch.Generator().manual_seed(5)
    genome = torch.randn(1, GENOME_DIM, generator=g)
    write_case(out / "genome", random_model(1, GENOME_DIM), a.grid, genome, False)
    if a.genome_ckpt:
        # The shipped multi-species model, driven by its trained axolotl genome.
        sp = load_genomes(Path(a.genome_ckpt))
        write_case(out / "creatures", load(Path(a.genome_ckpt)), a.grid, torch.tensor([sp["axolotl"]]), True)
    # Plastic cases on a smaller grid: 256 synapses per cell make fixtures large.
    write_case(out / "plastic", random_plastic(True), 24, None, False)
    write_case(out / "static", random_plastic(False), 24, None, False)
    write_case(out / "homeostatic", random_plastic(True, decay=True), 24, None, False)
    print(f"wrote fixtures to {out}")


if __name__ == "__main__":
    main()
