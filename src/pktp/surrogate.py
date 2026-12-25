"""The closed-form surrogate of the joint outcome likelihood.

Model (Eq. 4 of the paper), for the N partial rollouts of one question:

    Z = q + H^T f + m,    f ~ N(0, I_d),  m ~ N(0, I_N),    rollout i is correct iff Z_i >= 0

so, given the shared factor f, outcomes are independent, and

    Pr[C = c | H] = E_f[ prod_i Phi(c_i (q_i + h_i^T f)) ].                              (Eq. 5)

Replacing each factor by the exponential of a quadratic in h_i^T f,

    Phi(c_i (q_i + h_i^T f)) ~= exp(log_scale_i + slope_i h_i^T f - curvature_i (h_i^T f)^2 / 2),

makes the expectation a Gaussian integral:

    log Pr~ = sum_i log_scale_i - 1/2 log det(I + Sigma) + 1/2 b^T (I + Sigma)^{-1} b,
    Sigma = sum_i curvature_i h_i h_i^T,      b = sum_i slope_i h_i.

Everything downstream (training and selection) only sees (log_scale, slope, curvature). Two
choices of the quadratic are implemented:

"moment"   Match the mass, mean and variance of each factor under the prior on h_i^T f. It is
           exact for a single rollout and for orthogonal h_i. THIS PRODUCED THE PAPER'S TABLES.
"taylor"   Second-order Taylor expansion of log Phi at h_i^T f = 0:
           log_scale = log Phi(c q), slope = c lambda, curvature = kappa.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

SURROGATES = ("moment", "taylor")
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


class Quadratic(NamedTuple):
    """Per-rollout coefficients of the log-quadratic replacing Phi(c_i (q_i + h_i^T f))."""

    log_scale: torch.Tensor
    slope: torch.Tensor
    curvature: torch.Tensor


def _hazard(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """log Phi(x) and phi(x) / Phi(x), stable for very negative x."""
    log_cdf = torch.special.log_ndtr(x)
    return log_cdf, torch.exp(-0.5 * x * x - _LOG_SQRT_2PI - log_cdf)


def quadratic(q, c, sq_norm, surrogate: str = "moment") -> Quadratic:
    """Coefficients for qualities `q`, outcomes `c` in {-1, +1} and `sq_norm` = ||h_i||^2.

    Elementwise, so any batch shape works. Selection uses c = -1 throughout (all kept fail).
    """
    if surrogate == "taylor":
        log_cdf, lam = _hazard(c * q)
        kappa = (lam * (lam + c * q)).clamp(1e-8, 1.0 - 1e-8)
        return Quadratic(log_cdf, c * lam, kappa)
    if surrogate == "moment":
        s = torch.sqrt(1.0 + sq_norm)                     # sd of h_i^T f + m_i
        log_cdf, lam = _hazard(c * q / s)                 # log_cdf is the exact marginal
        kappa = (lam * (lam + c * q / s)).clamp(1e-8, 1.0 - 1e-8)
        shrink = 1.0 + (1.0 - kappa) * sq_norm
        log_scale = (log_cdf + torch.log(s) - 0.5 * torch.log(shrink)
                     - lam * lam * sq_norm / (2.0 * shrink))
        return Quadratic(log_scale, c * lam * s / shrink, kappa / shrink)
    raise ValueError(f"unknown surrogate {surrogate!r}; choose from {SURROGATES}")


def log_prob(q, gram, c, surrogate: str = "moment") -> torch.Tensor:
    """log Pr~[C = c | H] for a batch of pools.

    q, c : [..., N];   gram : [..., N, N] with gram_ij = h_i^T h_j.   Returns [...].

    Uses the N x N form of the determinant and inverse (Sylvester / Woodbury), so the cost does
    not depend on d.
    """
    log_scale, slope, curvature = quadratic(q, c, gram.diagonal(dim1=-2, dim2=-1), surrogate)
    root = torch.sqrt(curvature)
    eye = torch.eye(q.shape[-1], dtype=q.dtype, device=q.device)
    chol = torch.linalg.cholesky(eye + root.unsqueeze(-1) * gram * root.unsqueeze(-2))
    log_det = 2.0 * torch.log(chol.diagonal(dim1=-2, dim2=-1)).sum(-1)
    gram_slope = (gram @ slope.unsqueeze(-1)).squeeze(-1)
    white = torch.linalg.solve_triangular(chol, (root * gram_slope).unsqueeze(-1), upper=False)
    quad = (slope * gram_slope).sum(-1) - (white.squeeze(-1) ** 2).sum(-1)
    return log_scale.sum(-1) - 0.5 * log_det + 0.5 * quad
