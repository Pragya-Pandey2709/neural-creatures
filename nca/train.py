"""Train a growing, persistent, regenerating NCA (Mordvintsev et al. 2020 recipe).

Recipe:
- sample-pool training: grown states go back into a pool, so the rule learns to
  keep a finished creature stable rather than only to reach it once;
- the worst sample in each batch is reset to a seed (keeps growth from scratch);
- the best few are damaged with random circular cuts (teaches regeneration);
- per-parameter gradient normalisation (stabilises long unrolls).

Resumable: re-running with the same --out continues from the last checkpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from .model import NCA, seed_state
from .targets import padded_target


def circle_damage(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Zero a random disc in each sample (paper: radius 0.1-0.4 of the canvas)."""
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij"
    )
    c = torch.rand(b, 2, generator=gen) * 1.0 - 0.5
    r = torch.rand(b, generator=gen) * 0.3 + 0.1
    c, r = c.to(x.device), r.to(x.device)
    d2 = (xx[None] - c[:, 0, None, None]) ** 2 + (yy[None] - c[:, 1, None, None]) ** 2
    keep = (d2 > r[:, None, None] ** 2).to(x.dtype)
    return x * keep[:, None]


def run(model: NCA, x: torch.Tensor, steps: int, grad_ckpt: bool) -> torch.Tensor:
    for _ in range(steps):
        mask = (torch.rand_like(x[:, :1]) < model.fire_rate).to(x.dtype)
        x = checkpoint(model, x, mask, use_reentrant=False) if grad_ckpt else model(x, mask)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="axolotl")
    ap.add_argument("--out", default="checkpoints/axolotl")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--size", type=int, default=32, help="target creature size in cells")
    ap.add_argument("--min-steps", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=72)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pool", type=int, default=1024)
    ap.add_argument("--damage", type=int, default=3, help="samples per batch damaged")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute activations (saves RAM)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)

    target = torch.from_numpy(padded_target(args.target, args.grid, args.size)).to(dev)[None]
    model = NCA().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [args.iters // 3], 0.1)
    pool = seed_state(args.pool, args.grid)  # pool lives on CPU (~270 MB)
    start, log = 0, []

    ck = out / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        pool = s["pool"].float()
        start, log = s["iter"], s["log"]
        gen.set_state(s["gen"])
        np_rng.bit_generator.state = s["np_rng"]
        torch.set_rng_state(s["torch_rng"])
        print(f"resumed at iter {start}")

    def save(i: int) -> None:
        tmp = out / "ckpt.pt.tmp"
        torch.save(
            {
                "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "pool": pool.half(), "iter": i, "log": log, "gen": gen.get_state(),
                "np_rng": np_rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "args": vars(args),
            },
            tmp,
        )
        tmp.replace(ck)
        torch.save(model.state_dict(), out / "model.pt")
        (out / "log.json").write_text(json.dumps(log))

    t0 = time.time()
    for i in range(start, args.iters):
        idx = np_rng.choice(args.pool, args.batch, replace=False)
        x = pool[idx].to(dev)
        with torch.no_grad():
            per = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = per.argsort(descending=True).cpu()
        idx, x = idx[order.numpy()], x[order.to(dev)]
        x[:1] = seed_state(1, args.grid, device=dev)
        if args.damage:
            x[-args.damage :] = circle_damage(x[-args.damage :], gen)

        steps = int(np_rng.integers(args.min_steps, args.max_steps + 1))
        x = run(model, x, steps, grad_ckpt=args.grad_ckpt)
        loss = ((x[:, :4] - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.grad /= p.grad.norm() + 1e-8
        opt.step()
        sched.step()
        pool[idx] = x.detach().cpu()

        log.append(loss.item())
        if i % 50 == 0 or i == args.iters - 1:
            el = time.time() - t0
            print(f"iter {i:5d} loss {loss.item():.5f} log10 {np.log10(loss.item()):.2f} "
                  f"{el / (i - start + 1):.2f}s/it", flush=True)
        if (i + 1) % args.save_every == 0 or i == args.iters - 1:
            save(i + 1)
    print("done")


if __name__ == "__main__":
    main()
