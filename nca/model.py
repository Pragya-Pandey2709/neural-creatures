"""Growing neural cellular automaton (after Mordvintsev et al. 2020, Distill).

Every cell holds CHANNELS numbers: RGBA (what you see) plus hidden "morphogen"
channels. Each step a cell senses its 3x3 neighbourhood through a fixed filter
bank, a tiny shared MLP proposes a change, a random half of cells apply it,
and cells with no living neighbour are cleared.

The browser shader (web/nca.wgsl) implements exactly this function; keep the
two in sync (tests/test_parity_fixture.py and web/test/parity.mjs check it).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CHANNELS = 16
HIDDEN = 128
ALPHA = 3  # index of the alpha channel
ALIVE_THRESHOLD = 0.1
FIRE_RATE = 0.5

# Fixed perception filters: identity, Sobel x, Sobel y, Laplacian.
# Sobel = chemical gradient (which way does a morphogen increase?);
# Laplacian = diffusion term (how different am I from my neighbours?).
_IDENTITY = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
_SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
_SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
_LAPLACE = [[1, 2, 1], [2, -12, 2], [1, 2, 1]]
FILTERS = np.array(
    [
        _IDENTITY,
        np.array(_SOBEL_X) / 8.0,
        np.array(_SOBEL_Y) / 8.0,
        np.array(_LAPLACE) / 16.0,
    ],
    dtype=np.float32,
)
N_FILTERS = len(FILTERS)


def pcg_hash(v: np.ndarray | int) -> np.ndarray:
    """32-bit PCG hash, bit-identical to `pcg` in web/nca.wgsl."""
    v = np.asarray(v, dtype=np.uint64) & 0xFFFFFFFF
    state = (v * 747796405 + 2891336453) & 0xFFFFFFFF
    word = (((state >> ((state >> 28) + 4)) ^ state) * 277803737) & 0xFFFFFFFF
    return ((word >> 22) ^ word) & 0xFFFFFFFF


def hash_fire_mask(h: int, w: int, step: int, seed: int, fire_rate: float = FIRE_RATE) -> torch.Tensor:
    """Deterministic stochastic-update mask, identical to the shader's.

    Training uses torch.rand instead; this exists so browser and Python can be
    compared step for step.
    """
    idx = np.arange(h * w, dtype=np.uint64)
    r = pcg_hash(seed + pcg_hash(step + pcg_hash(idx)))
    threshold = np.uint64(int(fire_rate * 4294967296.0))
    return torch.from_numpy((r < threshold).astype(np.float32).reshape(1, 1, h, w))


class NCA(nn.Module):
    def __init__(self, channels: int = CHANNELS, hidden: int = HIDDEN, fire_rate: float = FIRE_RATE,
                 genome_dim: int = 0):
        super().__init__()
        self.channels = channels
        # Every cell carries the same genome vector, appended to its perception
        # (like DNA: identical in every cell, read differently by context).
        self.genome_dim = genome_dim
        self.hidden = hidden
        self.fire_rate = fire_rate
        filt = torch.from_numpy(FILTERS)  # (F, 3, 3)
        # Depthwise kernel ordered (channel, filter) so perception[c*F + f].
        kernel = filt[None].repeat(channels, 1, 1, 1).reshape(channels * N_FILTERS, 1, 3, 3)
        self.register_buffer("kernel", kernel)
        # Per-cell MLP as Linear layers on channels-last tensors (same maths as
        # 1x1 convs, but about 2x faster to backpropagate on Apple MPS).
        self.w1 = nn.Linear(channels * N_FILTERS + genome_dim, hidden)
        self.w2 = nn.Linear(hidden, channels, bias=False)
        # "Do nothing" initial behaviour: training starts from a stable rule.
        nn.init.zeros_(self.w2.weight)

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.kernel, padding=1, groups=self.channels)

    @staticmethod
    def alive(x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x[:, ALPHA : ALPHA + 1], 3, stride=1, padding=1) > ALIVE_THRESHOLD

    def forward(self, x: torch.Tensor, fire_mask: torch.Tensor | None = None,
                genome: torch.Tensor | None = None) -> torch.Tensor:
        pre = self.alive(x)
        p = self.perceive(x).permute(0, 2, 3, 1)
        if self.genome_dim:
            b, h, w, _ = p.shape
            p = torch.cat([p, genome[:, None, None, :].expand(b, h, w, self.genome_dim)], dim=-1)
        dx = self.w2(F.relu(self.w1(p))).permute(0, 3, 1, 2)
        if fire_mask is None:
            fire_mask = (torch.rand_like(x[:, :1]) < self.fire_rate).to(x.dtype)
        x = x + dx * fire_mask
        post = self.alive(x)
        return x * (pre & post).to(x.dtype)


def seed_state(batch: int, size: int, channels: int = CHANNELS, device: str | torch.device = "cpu") -> torch.Tensor:
    """One living cell in the centre: alpha and all hidden channels set to 1."""
    x = torch.zeros(batch, channels, size, size, device=device)
    x[:, ALPHA:, size // 2, size // 2] = 1.0
    return x


def to_rgba(x: torch.Tensor) -> torch.Tensor:
    return x[:, :4].clamp(0, 1)
