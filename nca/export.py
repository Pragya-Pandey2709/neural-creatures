"""Export trained weights for the browser: <name>.json (metadata) + <name>.bin.

The .bin is little-endian float32: w1 [HID][CH*NF], b1 [HID], w2 [CH][HID],
which is the layout web/nca.wgsl indexes. Also writes a seed-grown preview of
the target so the page can show "goal vs live" without Python.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import ALIVE_THRESHOLD, CHANNELS, FILTERS, FIRE_RATE, HIDDEN, N_FILTERS, NCA


def export(model: NCA, out_dir: Path, name: str, grid: int, extra: dict | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {
        "w1": model.w1.weight.detach().cpu().numpy(),
        "b1": model.w1.bias.detach().cpu().numpy(),
        "w2": model.w2.weight.detach().cpu().numpy(),
    }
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


def load(path: Path) -> NCA:
    m = NCA(CHANNELS, HIDDEN, FIRE_RATE)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/axolotl/model.pt")
    ap.add_argument("--name", default="axolotl")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--out", default="web/models")
    a = ap.parse_args()
    export(load(Path(a.ckpt)), Path(a.out), a.name, a.grid)
    print(f"wrote {a.out}/{a.name}.json/.bin")


if __name__ == "__main__":
    main()
