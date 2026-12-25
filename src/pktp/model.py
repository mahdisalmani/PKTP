"""Training the quality map Q_theta(h) = theta^T h + theta_0.

`fit_joint`  maximizes the surrogate likelihood of a question's WHOLE outcome pattern (PKTP).
`fit_probe`  is ordinary per-rollout logistic regression (the Linear Probe baseline).

Both take standardized representations. The random streams are always drawn on the CPU, so a
seed gives the same initialization and batches on any device.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pktp.selection import pktp_order
from pktp.surrogate import log_prob


def unit(h: torch.Tensor) -> torch.Tensor:
    """Rows scaled to unit length, in double precision. These are the h_i of the correlation
    term H^T f, so the Gram matrix below holds cosine similarities."""
    h = h.double()
    return h / h.norm(dim=-1, keepdim=True)


def cosine_gram(h: torch.Tensor) -> torch.Tensor:
    directions = unit(h)
    return directions @ directions.transpose(-1, -2)


def fit_joint(h, y, *, surrogate="moment", epochs=20, batch=64, lr=1e-3, weight_decay=1e-4,
              grad_clip=1.0, seed=0) -> nn.Linear:
    """PKTP's quality map. h : [M, N, d] standardized;   y : [M, N] in {0, 1}."""
    torch.manual_seed(seed)
    net = nn.Linear(h.shape[-1], 1).to(h.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    shuffle = np.random.default_rng(seed)
    outcomes = 2.0 * y.double() - 1.0
    gram = torch.cat([cosine_gram(part) for part in h.split(batch)])      # fixed, so cache it
    for _ in range(epochs):
        permutation = torch.as_tensor(shuffle.permutation(len(h)), device=h.device)
        for index in permutation.split(batch):
            q = net(h[index]).squeeze(-1).double()
            loss = -log_prob(q, gram[index], outcomes[index], surrogate).mean() / h.shape[1]
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            optimizer.step()
    return net.eval()


def fit_probe(h, y, *, epochs=5, batch=4096, lr=1e-3, weight_decay=1.0, seed=0) -> nn.Linear:
    """The Linear Probe: class-balanced logistic regression on individual rollouts."""
    torch.manual_seed(seed)
    h, y = h.reshape(-1, h.shape[-1]), y.reshape(-1).float()
    net = nn.Linear(h.shape[-1], 1).to(h.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    rate = y.mean().clamp(1e-6, 1 - 1e-6)
    weight = torch.where(y > 0.5, 1.0 / rate, 1.0 / (1.0 - rate))
    for _ in range(epochs):
        for index in torch.randperm(len(h)).to(h.device).split(batch):
            loss = F.binary_cross_entropy_with_logits(net(h[index]).squeeze(-1), y[index],
                                                      weight=weight[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval()


@dataclass
class QualityModel:
    """A trained PKTP pruner: standardizer + quality map. This is the class to use on your own
    model; the cross-validation driver calls the functions above directly."""

    net: nn.Linear
    mean: torch.Tensor
    std: torch.Tensor
    surrogate: str = "moment"

    @classmethod
    def fit(cls, H, y, *, surrogate="moment", device=None, **options) -> QualityModel:
        """H : [M, N, d] representations of N partial rollouts for each of M questions;
        y : [M, N] whether each rollout, once completed, was correct."""
        H = torch.as_tensor(H, dtype=torch.float32, device=device)
        y = torch.as_tensor(y, device=H.device)
        if H.ndim != 3 or y.shape != H.shape[:2]:
            raise ValueError(f"expected H [M, N, d] and y [M, N], got {tuple(H.shape)} "
                             f"and {tuple(y.shape)}")
        mean, std = H.flatten(0, 1).mean(0), H.flatten(0, 1).std(0).clamp_min(1e-6)
        net = fit_joint((H - mean) / std, y, surrogate=surrogate, **options)
        return cls(net, mean, std, surrogate)

    @torch.no_grad()
    def quality(self, H) -> torch.Tensor:
        """q_i = Q_theta(h_i) for H of shape [..., N, d]."""
        H = torch.as_tensor(H, dtype=torch.float32, device=self.mean.device)
        return self.net((H - self.mean) / self.std).squeeze(-1).double()

    @torch.no_grad()
    def select(self, H, k: int) -> torch.Tensor:
        """Which rollouts to keep, best first. H : [N, d] -> [k], or [P, N, d] -> [P, k].
        Picks are nested, so `order[:4]` is the k = 4 answer."""
        H = torch.as_tensor(H, dtype=torch.float32, device=self.mean.device)
        pools = H if H.ndim == 3 else H[None]
        gram = cosine_gram((pools - self.mean) / self.std)
        order = pktp_order(self.quality(pools), gram, k, self.surrogate)
        return order if H.ndim == 3 else order[0]

    def save(self, path) -> None:
        torch.save({"net": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "surrogate": self.surrogate}, path)

    @classmethod
    def load(cls, path, device="cpu") -> QualityModel:
        state = torch.load(path, map_location=device, weights_only=True)
        net = nn.Linear(len(state["mean"]), 1).to(device)
        net.load_state_dict(state["net"])
        return cls(net.eval(), state["mean"], state["std"], state["surrogate"])
