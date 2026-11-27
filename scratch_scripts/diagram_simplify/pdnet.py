"""PD-code graph network: value of a knot diagram = predicted Reidemeister-move distance to a smaller diagram.

Representation (own implementation): nodes are crossings; a PD tuple (a, b, c, d) has four slots (0..3); every edge label
joins two slots, giving an edge typed by the ordered slot pair (16 types); node input is the crossing sign.
"""
import numpy as np
import torch
import torch.nn as nn

NMAX, NTYPE, DMAX = 16, 16, 10


def pd_arrays(pd, nmax=NMAX):
    n = len(pd)
    ends = {}
    for c, t in enumerate(pd):
        for s, lab in enumerate(t):
            ends.setdefault(lab, []).append((c, s))
    A = np.zeros((NTYPE, nmax, nmax), np.uint8)
    for lab, e in ends.items():
        if len(e) != 2:
            continue
        (c1, s1), (c2, s2) = e
        A[s1 * 4 + s2, c1, c2] += 1
        A[s2 * 4 + s1, c2, c1] += 1
    sign = np.zeros(nmax, np.int64)
    for c, (i, j, k, l) in enumerate(pd):
        sign[c] = 2 if (l - j) % (2 * n) == 1 else 1
    return sign, A


class ValueNet(nn.Module):
    def __init__(self, hidden=64, layers=5):
        super().__init__()
        self.emb = nn.Embedding(3, hidden)
        self.self_lin = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.edge_lin = nn.ModuleList([nn.Linear(hidden, hidden * NTYPE, bias=False) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.hidden = hidden
        self.layers = layers

    def forward(self, sign, A, glob):
        mask = (sign > 0).float().unsqueeze(-1)
        h = self.emb(sign) * mask
        B, N, H = h.shape
        for sl, el, nm in zip(self.self_lin, self.edge_lin, self.norm):
            m = el(h).view(B, N, NTYPE, H)
            msg = torch.einsum("btij,bjth->bih", A, m)
            h = nm(torch.relu(sl(h) + msg) + h) * mask
        mean = h.sum(1) / mask.sum(1).clamp(min=1)
        mx = (h - 1e4 * (1 - mask)).max(1).values
        return self.head(torch.cat([mean, mx, glob], dim=1)).squeeze(-1)


def batch_from_pds(pds, n0):
    arrs = [pd_arrays(p) for p in pds]
    sign = torch.from_numpy(np.stack([a[0] for a in arrs]))
    A = torch.from_numpy(np.stack([a[1] for a in arrs]).astype(np.float32))
    glob = torch.tensor([[(len(p) - n0) / 2.0, n0 / 10.0] for p in pds], dtype=torch.float32)
    return sign, A, glob
