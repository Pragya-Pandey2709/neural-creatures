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
from .plastic import PlasticNCA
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


def run(model: NCA, x: torch.Tensor, steps: int, grad_ckpt: bool, genome: torch.Tensor | None = None,
        p: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unroll `steps` updates. `p` carries plastic synapses for PlasticNCA (else None)."""
    plastic = isinstance(model, PlasticNCA)
    for _ in range(steps):
        mask = (torch.rand_like(x[:, :1]) < model.fire_rate).to(x.dtype)
        a = (x, mask, genome, p) if plastic else (x, mask, genome)
        y = checkpoint(model, *a, use_reentrant=False) if grad_ckpt else model(*a)
        x, p = y if plastic else (y, None)
    return x, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="axolotl", help="comma-separated creature names")
    ap.add_argument("--arch", default="nca", choices=["nca", "plastic", "static", "homeostatic"],
                    help="nca = milestone-1 rule; plastic = Hebbian synapses; static = same net, plasticity off; "
                         "homeostatic = plastic with a learned per-synapse decay")
    ap.add_argument("--genome-dim", type=int, default=0, help="0 = single creature, no genome")
    ap.add_argument("--genome-noise", type=float, default=0.0,
                    help="std of noise added to genomes in training, so nearby genomes stay viable")
    ap.add_argument("--out", default="checkpoints/axolotl")
    ap.add_argument("--grid", type=int, default=48)
    ap.add_argument("--size", type=int, default=32, help="target creature size in cells")
    ap.add_argument("--min-steps", type=int, default=48)
    ap.add_argument("--max-steps", type=int, default=72)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128, help="hidden units of the per-cell MLP")
    ap.add_argument("--stratify", action="store_true",
                    help="equal number of samples per species in every batch (multi-species runs)")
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

    names = args.targets.split(",")
    targets = torch.from_numpy(np.stack([padded_target(n, args.grid, args.size) for n in names])).to(dev)
    if args.arch == "nca":
        model = NCA(hidden=args.hidden, genome_dim=args.genome_dim).to(dev)
    else:
        model = PlasticNCA(genome_dim=args.genome_dim, plastic=args.arch != "static",
                           decay=args.arch == "homeostatic").to(dev)
    params = [q for n, q in model.named_parameters()
              if args.arch != "static" or n not in ("abcd", "eta")]  # unused when plasticity is off
    genomes = None
    if args.genome_dim:
        # One learned genome per species, trained jointly with the shared rule.
        genomes = torch.nn.Parameter(torch.randn(len(names), args.genome_dim, device=dev) * 0.5)
        params.append(genomes)
    opt = torch.optim.Adam(params, lr=args.lr)
    # Each pool slot belongs to one species for the whole run.
    species = torch.arange(args.pool) % len(names)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [args.iters // 3], 0.1)
    pool = seed_state(args.pool, args.grid)  # pool lives on CPU (~270 MB)
    # Plastic synapses are part of each pooled creature's state (fp16 to save RAM).
    pool_p = (torch.zeros(args.pool, args.grid, args.grid, model.channels, model.k, dtype=torch.float16)
              if args.arch in ("plastic", "homeostatic") else None)
    start, log = 0, []

    ck = out / "ckpt.pt"
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        if genomes is not None:
            genomes.data.copy_(s["genomes"].to(dev))
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        pool = s["pool"].float()
        if pool_p is not None:
            pool_p = s["pool_p"]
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
                "genomes": None if genomes is None else genomes.detach().cpu(), "names": names,
                "pool": pool.half(), "pool_p": pool_p, "iter": i, "log": log, "gen": gen.get_state(),
                "np_rng": np_rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "args": vars(args),
            },
            tmp,
        )
        tmp.replace(ck)
        torch.save(model.state_dict(), out / "model.pt")
        if genomes is not None:
            torch.save({"names": names, "genomes": genomes.detach().cpu()}, out / "genomes.pt")
        (out / "log.json").write_text(json.dumps(log))

    t0 = time.time()
    for i in range(start, args.iters):
        if args.stratify:
            # batch/len(names) slots from each species' share of the pool (slot i belongs to species i % n).
            per = args.batch // len(names)
            idx = np.concatenate([np_rng.choice(np.arange(k, args.pool, len(names)), per, replace=False)
                                  for k in range(len(names))])
        else:
            idx = np_rng.choice(args.pool, args.batch, replace=False)
        x = pool[idx].to(dev)
        target = targets[species[idx].to(dev)]
        with torch.no_grad():
            per = ((x[:, :4] - target) ** 2).mean(dim=(1, 2, 3))
            order = per.argsort(descending=True).cpu()
        idx, x, target = idx[order.numpy()], x[order.to(dev)], target[order.to(dev)]
        g = None
        if genomes is not None:
            g = genomes[species[idx].to(dev)]
            if args.genome_noise:
                g = g + torch.randn_like(g) * args.genome_noise
        x[:1] = seed_state(1, args.grid, device=dev)
        if args.damage:
            x[-args.damage :] = circle_damage(x[-args.damage :], gen)
        p = None
        if pool_p is not None:
            p = pool_p[idx].to(dev).float()
            p[:1] = 0
            p = p * (x.abs().sum(1) > 0)[..., None, None]  # wounded or empty cells lose their synapses

        steps = int(np_rng.integers(args.min_steps, args.max_steps + 1))
        x, p = run(model, x, steps, grad_ckpt=args.grad_ckpt, genome=g, p=p)
        loss = ((x[:, :4] - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        for q in params:
            q.grad /= q.grad.norm() + 1e-8
        opt.step()
        sched.step()
        pool[idx] = x.detach().cpu()
        if pool_p is not None:
            pool_p[idx] = p.detach().half().cpu()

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
