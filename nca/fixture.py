"""Golden fixture for the shader-vs-PyTorch parity test.

Writes web/test/fixture/{model.json,model.bin,fixture.json,fixture.bin}:
a model, a starting state, and the PyTorch states after a few steps using the
same hash-based stochastic mask as the shader. The browser/Node test runs the
WGSL engine from the same start and compares.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .export import export, load
from .model import NCA, hash_fire_mask

SNAPSHOTS = [1, 8, 32, 64]
SEED = 1234


def random_model(seed: int = 0) -> NCA:
    torch.manual_seed(seed)
    m = NCA()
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
def reference_run(model: NCA, x: torch.Tensor, steps: int, seed: int, start_step: int = 0) -> torch.Tensor:
    _, _, h, w = x.shape
    for s in range(start_step, start_step + steps):
        x = model(x, hash_fire_mask(h, w, s, seed, model.fire_rate))
    return x


def to_hwc(x: torch.Tensor) -> np.ndarray:
    return x[0].permute(1, 2, 0).contiguous().numpy().astype("<f4")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="use trained weights instead of random ones")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--out", default="web/test/fixture")
    a = ap.parse_args()
    out = Path(a.out)
    model = load(Path(a.ckpt)) if a.ckpt else random_model()
    export(model, out, "model", a.grid)
    x = start_state(a.grid)
    frames, done = [to_hwc(x)], 0
    for s in SNAPSHOTS:
        x = reference_run(model, x, s - done, SEED, start_step=done)
        done = s
        frames.append(to_hwc(x))
    (out / "fixture.bin").write_bytes(np.concatenate([f.ravel() for f in frames]).tobytes())
    (out / "fixture.json").write_text(json.dumps({"grid": a.grid, "seed": SEED, "snapshots": SNAPSHOTS,
                                                  "trained": bool(a.ckpt)}))
    print(f"wrote fixture to {out}")


if __name__ == "__main__":
    main()
