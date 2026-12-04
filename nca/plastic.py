"""Hebbian-plastic NCA: every cell owns a small matrix of lifetime-plastic synapses.

In the spirit of Najarro & Risi 2020: what is learned is not only fixed weights
but a *plasticity rule*. Each plastic synapse (i <- j) has its own coefficients
(A, B, C, D, eta), and during the creature's life it changes as

    P_ij += eta_ij * (A_ij * post_i * pre_j + B_ij * pre_j + C_ij * post_i + D_ij)

("ABCD" generalised Hebbian rule). The plastic matrix is cell state: it starts
at zero in a newborn cell, changes with that cell's own activity, and is lost
when the cell dies or is cut away.

Cell update (per cell):
    h   = relu(W1 [perception, genome] + b1)        fixed, 128 units
    pre = tanh(Wz h)                                fixed, K = 16 units
    dx  = (W2 + P_cell) pre                         P_cell is plastic, 16 x K
    P_cell <- clip(P_cell + Hebbian(post = tanh(dx), pre), -PCLIP, PCLIP)
    (homeostatic variant: P_cell <- clip((1 - lambda) P_cell + Hebbian, ...))

The non-plastic control is the *same* network with the Hebbian update switched
off (P stays 0), so the comparison isolates plasticity, not network size.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .model import CHANNELS, FIRE_RATE, HIDDEN, NCA

K = 16  # presynaptic units feeding the plastic layer
PCLIP = 1.0


class PlasticNCA(NCA):
    def __init__(self, channels: int = CHANNELS, hidden: int = HIDDEN, fire_rate: float = FIRE_RATE,
                 genome_dim: int = 0, plastic: bool = True, k: int = K, decay: bool = False):
        super().__init__(channels, hidden, fire_rate, genome_dim)
        self.k = k
        self.plastic = plastic
        self.wz = nn.Linear(hidden, k, bias=False)
        self.w2 = nn.Linear(k, channels, bias=False)
        nn.init.zeros_(self.w2.weight)
        # Per-synapse plasticity coefficients, small at start so training begins near-static.
        self.abcd = nn.Parameter(torch.randn(4, channels, k) * 0.01)
        self.eta = nn.Parameter(torch.full((channels, k), -3.0))  # passed through sigmoid -> ~0.05
        # Homeostatic variant: each synapse also relaxes toward 0 at a learned
        # rate lambda (sigmoid(-5) ~ 0.007 per firing at start), so potentiation
        # has a resting point instead of running into the clip.
        self.decay = decay
        if decay:
            self.lam = nn.Parameter(torch.full((channels, k), -5.0))

    @property
    def n_plastic(self) -> int:
        return self.channels * self.k

    def forward(self, x: torch.Tensor, fire_mask: torch.Tensor | None = None,
                genome: torch.Tensor | None = None, p: torch.Tensor | None = None):
        """x: (B, CH, H, W) visible+hidden state; p: (B, H, W, CH, K) plastic synapses."""
        b, _, hh, ww = x.shape
        if p is None:
            p = x.new_zeros(b, hh, ww, self.channels, self.k)
        pre_alive = self.alive(x)
        per = self.perceive(x).permute(0, 2, 3, 1)
        if self.genome_dim:
            per = torch.cat([per, genome[:, None, None, :].expand(b, hh, ww, self.genome_dim)], dim=-1)
        z = torch.tanh(self.wz(F.relu(self.w1(per))))  # (B,H,W,K)
        dx = self.w2(z) + torch.einsum("bhwck,bhwk->bhwc", p, z)
        if fire_mask is None:
            fire_mask = (torch.rand_like(x[:, :1]) < self.fire_rate).to(x.dtype)
        fm = fire_mask.permute(0, 2, 3, 1)  # (B,H,W,1)
        if self.plastic:
            post = torch.tanh(dx)
            a, bb, c, d = self.abcd
            dp = (a * post[..., :, None] * z[..., None, :] + bb * z[..., None, :] + c * post[..., :, None] + d)
            # Only cells that fired this step learn (same clock as their state update).
            if self.decay:
                p = p * (1 - torch.sigmoid(self.lam) * fm[..., None])
            p = (p + torch.sigmoid(self.eta) * dp * fm[..., None]).clamp(-PCLIP, PCLIP)
        x = x + dx.permute(0, 3, 1, 2) * fire_mask
        life = (pre_alive & self.alive(x)).to(x.dtype)
        return x * life, p * life.permute(0, 2, 3, 1)[..., None]


def param_count(m: nn.Module) -> int:
    return sum(t.numel() for t in m.parameters())

