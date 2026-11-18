"""Directions on the sphere of radius sqrt(d), for Monte Carlo sphere averages.

All samplers return an (s, d) tensor whose rows have norm exactly sqrt(d), are deterministic
given `seed`, and have the *prefix property*: the first k rows drawn with s_max are the same
rows you get with s = k (k even for the antithetic samplers). So one s_max run serves every s.

    iid               u = sqrt(d) g/|g|, g ~ N(0, I)                 (paper baseline)
    antithetic        u1, -u1, u2, -u2, ...                          (cancels odd parts)
    orthogonal        rows of sqrt(d) Q, G = QR, sign-fixed (Haar)   (exactly orthogonal)
    ortho_antithetic  q1, -q1, q2, -q2, ...                          (both)
"""

from __future__ import annotations

import math

import torch

SAMPLERS = ("iid", "antithetic", "orthogonal", "ortho_antithetic")


def _gauss_rows(n: int, d: int, gen: torch.Generator) -> torch.Tensor:
    # Drawn row by row, so the first k rows do not depend on n (prefix property).
    return torch.randn(n, d, generator=gen, dtype=torch.float64)


def _iid(n: int, d: int, gen: torch.Generator) -> torch.Tensor:
    g = _gauss_rows(n, d, gen)
    return g / g.norm(dim=1, keepdim=True) * math.sqrt(d)


def _orthogonal(n: int, d: int, gen: torch.Generator) -> torch.Tensor:
    blocks, left = [], n
    while left > 0:
        k = min(left, d)
        g = _gauss_rows(k, d, gen).T  # (d, k); column j = row j of the stream
        q, r = torch.linalg.qr(g, mode="reduced")
        q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)  # makes Q Haar-distributed
        blocks.append(q.T * math.sqrt(d))
        left -= k
    return torch.cat(blocks, 0)


def _pairs(base: torch.Tensor, s: int) -> torch.Tensor:
    return torch.stack([base, -base], 1).reshape(-1, base.shape[1])[:s]


def sample_directions(
    kind: str,
    s: int,
    d: int,
    seed: int,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if kind not in SAMPLERS:
        raise ValueError(f"unknown sampler {kind!r}; choose from {SAMPLERS}")
    gen = torch.Generator().manual_seed(int(seed))
    if kind == "iid":
        u = _iid(s, d, gen)
    elif kind == "antithetic":
        u = _pairs(_iid(math.ceil(s / 2), d, gen), s)
    elif kind == "orthogonal":
        u = _orthogonal(s, d, gen)
    else:
        u = _pairs(_orthogonal(math.ceil(s / 2), d, gen), s)
    return u.to(device=device, dtype=dtype)
