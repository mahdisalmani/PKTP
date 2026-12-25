"""Pruning policies. Each returns a pick ORDER, so one call answers every budget k:
the kept set for k is `order[..., :k]`.

All functions are batched over leading problem dimensions and run on whatever device the
inputs live on.
"""
from __future__ import annotations

import torch

from pktp.surrogate import quadratic


def linear_probe_order(q: torch.Tensor, k: int) -> torch.Tensor:
    """Pure exploitation: the k highest quality scores. Ties break by rollout index."""
    return torch.argsort(-q, dim=-1, stable=True)[..., :k]


def pktp_order(q: torch.Tensor, gram: torch.Tensor, k: int,
               surrogate: str = "moment") -> torch.Tensor:
    """Greedy minimization of log L~(S), the surrogate probability that all kept rollouts fail.

    q : [P, N] qualities;   gram : [P, N, N] with h_i^T h_j.   Returns [P, k].

    Instead of the d x d inverse Omega_S = (I + Sigma_S)^{-1} we carry its action on the pool,
    K = H^T Omega_S H and u = H^T Omega_S b_S. Adding j is a rank-one update of both
    (Appendix A.2), so the whole pass costs O(k N^2) once the Gram matrix is known.
    """
    log_scale, slope, curv = quadratic(q, -1.0, gram.diagonal(dim1=-2, dim2=-1), surrogate)
    problems, n = q.shape
    rows = torch.arange(problems, device=q.device)
    K, u = gram.clone(), torch.zeros_like(q)
    taken = torch.zeros_like(q, dtype=torch.bool)
    order = torch.empty(problems, min(k, n), dtype=torch.long, device=q.device)

    for step in range(min(k, n)):
        r = K.diagonal(dim1=-2, dim2=-1)
        grow = 1.0 + curv * r
        delta = (log_scale - 0.5 * torch.log(grow)
                 + (2.0 * slope * u + slope**2 * r - curv * u**2) / (2.0 * grow))
        j = delta.masked_fill(taken, float("inf")).argmin(-1)
        order[:, step], taken[rows, j] = j, True

        k_j = K[rows, :, j]                                              # h_i^T Omega h_j
        gain = (curv[rows, j] / grow[rows, j]).unsqueeze(-1)
        u_j = (u[rows, j] + slope[rows, j] * r[rows, j]).unsqueeze(-1)   # h_j^T Omega b_new
        u = u + slope[rows, j].unsqueeze(-1) * k_j - gain * u_j * k_j
        K = K - gain.unsqueeze(-1) * k_j.unsqueeze(-1) * k_j.unsqueeze(-2)
    return order


def repexp_order(gram: torch.Tensor, k: int, first: torch.Tensor,
                 tau: float = 1.0) -> torch.Tensor:
    """Pure exploration: RepExp (Tuyls et al. 2025, Algorithm 1).

    Repeatedly add argmax_j h_j^T (tau I + sum_{i in S} h_i h_i^T)^{-1} h_j.

    gram  : [P, N, N];   first : [P] the (random) first pick.   Returns [P, k].
    """
    problems, n = gram.shape[:2]
    rows = torch.arange(problems, device=gram.device)
    K = gram / tau
    taken = torch.zeros(problems, n, dtype=torch.bool, device=gram.device)
    order = torch.empty(problems, min(k, n), dtype=torch.long, device=gram.device)
    j = first
    for step in range(min(k, n)):
        if step:
            j = K.diagonal(dim1=-2, dim2=-1).masked_fill(taken, -float("inf")).argmax(-1)
        order[:, step], taken[rows, j] = j, True
        k_j = K[rows, :, j]
        K = K - (k_j.unsqueeze(-1) * k_j.unsqueeze(-2)) / (1.0 + k_j[rows, j])[:, None, None]
    return order
