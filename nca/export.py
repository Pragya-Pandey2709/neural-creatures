"""Export trained weights for the browser: <name>.json (metadata) + <name>.bin.

The .bin is little-endian float32: w1 [HID][CH*NF + G], b1 [HID], w2 [CH][HID],
which is the layout web/nca.wgsl indexes. Plastic models (web/nca_plastic.wgsl)
store w1, b1, wz [K][HID], w2 [CH][K], hebb [5][CH][K] instead. Species genomes (if any) go in the
JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import ALIVE_THRESHOLD, CHANNELS, FILTERS, FIRE_RATE, N_FILTERS, NCA
from .plastic import PlasticNCA


def export(model: NCA, out_dir: Path, name: str, grid: int, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {
        "w1": model.w1.weight.detach().cpu().numpy(),
        "b1": model.w1.bias.detach().cpu().numpy(),
    }
    arch = "nca"
    if isinstance(model, PlasticNCA):
        arch = ("homeostatic" if model.decay else "plastic") if model.plastic else "static"
        parts["wz"] = model.wz.weight.detach().cpu().numpy()  # [K][HID]
        parts["w2"] = model.w2.weight.detach().cpu().numpy()  # [CH][K]
        # hebb = [A, B, C, D, sigmoid(eta)] (+ sigmoid(lambda) for homeostatic), each [CH][K]
        rows = [model.abcd, torch.sigmoid(model.eta)[None]]
        if model.decay:
            rows.append(torch.sigmoid(model.lam)[None])
        parts["hebb"] = torch.cat(rows).detach().cpu().numpy()
    else:
        parts["w2"] = model.w2.weight.detach().cpu().numpy()  # [CH][HID]
    offsets, chunks, pos = {}, [], 0
    for k, v in parts.items():
        flat = np.ascontiguousarray(v, dtype="<f4").ravel()
        offsets[k] = [pos, pos + flat.size]
        pos += flat.size
        chunks.append(flat)
    (out_dir / f"{name}.bin").write_bytes(np.concatenate(chunks).tobytes())
    meta = {
        "name": name,
        "channels": model.channels,
        "hidden": model.hidden,
        "genome_dim": model.genome_dim,
        "arch": arch,
        "k": getattr(model, "k", 0),
        "n_filters": N_FILTERS,
        "filters": FILTERS.tolist(),
        "fire_rate": model.fire_rate,
        "alive_threshold": ALIVE_THRESHOLD,
        "grid": grid,
        "offsets": offsets,
        "n_params": int(pos),
        **(extra or {}),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1))


def load(path: Path, arch: str | None = None) -> NCA:
    """Load a state dict; the architecture is inferred (plastic vs static must be given)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    genome_dim = sd["w1.weight"].shape[1] - CHANNELS * N_FILTERS
    hidden = sd["w1.weight"].shape[0]
    if "abcd" in sd:
        m = PlasticNCA(CHANNELS, hidden, FIRE_RATE, genome_dim=genome_dim, plastic=arch != "static",
                       decay="lam" in sd)
    else:
        m = NCA(CHANNELS, hidden, FIRE_RATE, genome_dim=genome_dim)
    m.load_state_dict(sd)
    return m.eval()


def load_genomes(model_path: Path) -> dict | None:
    """Species genomes saved next to model.pt by multi-creature training."""
    p = model_path.parent / "genomes.pt"
    if not p.exists():
        return None
    g = torch.load(p, map_location="cpu", weights_only=True)
    return {n: v.tolist() for n, v in zip(g["names"], g["genomes"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/axolotl/model.pt")
    ap.add_argument("--name", default="axolotl")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--out", default="web/models")
    ap.add_argument("--arch", default=None, help="'static' for a plastic-architecture control run")
    a = ap.parse_args()
    genomes = load_genomes(Path(a.ckpt))
    export(load(Path(a.ckpt), a.arch), Path(a.out), a.name, a.grid, {"genomes": genomes} if genomes else None)
    print(f"wrote {a.out}/{a.name}.json/.bin")


if __name__ == "__main__":
    main()
