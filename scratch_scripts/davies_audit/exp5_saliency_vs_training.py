"""Exp 5: is the Nature saliency ranking (three cusp features) an artefact of stopping early?

Usage: python -I -u exp5_saliency_vs_training.py <knot_theory_invariants.csv> <out.json> <seed> [threads]

Train the paper-style network (3x300 sigmoid, Adam 1e-3, batch 64, cross-entropy over 14 signature classes,
correct output size) on a GROUPED split WITHOUT early stopping for 60,000 steps (about 21 epochs of the
182k-row training set; the released notebook stops after about 700 steps). At 16 checkpoints record
  - validation and test accuracy,
  - the notebook's saliency: mean over training rows of |d loss / d x_i| for standardised inputs, divided by its max,
  - permutation importance: drop in validation accuracy when one feature is shuffled.
Feature names are the CSV column names (the notebook's display names for Re/Im of the meridional translation are swapped).
"""
import sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

csv, out_path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)

df = pd.read_csv(csv, index_col=0)
feat17 = [c for c in df.columns if c != "signature"]
X = df[feat17].to_numpy(dtype=np.float64)
y = ((df["signature"].to_numpy() + 12) // 2).astype(np.int64)      # 14 classes
gid = df.groupby(feat17, sort=False).ngroup().to_numpy()
idx = np.arange(len(df))
tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(idx, groups=gid))
v, t = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1000).split(rest, groups=gid[rest]))
va, te = rest[v], rest[t]
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
Z = ((X - mu) / sd).astype(np.float32)
Zt, yt = torch.from_numpy(Z), torch.from_numpy(y)

torch.manual_seed(seed)
net = nn.Sequential(nn.Linear(17, 300), nn.Sigmoid(), nn.Linear(300, 300), nn.Sigmoid(),
                    nn.Linear(300, 300), nn.Sigmoid(), nn.Linear(300, 14))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
lossf = nn.CrossEntropyLoss()
rng = np.random.default_rng(seed)
sal_rows = rng.choice(tr, size=20000, replace=False)
perm_rows = rng.choice(va, size=min(10000, len(va)), replace=False)
checkpoints = [50, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 8000, 12000, 20000, 35000, 60000]


def acc(rows):
    with torch.no_grad():
        return float((net(Zt[rows]).argmax(1) == yt[rows]).float().mean())


def saliency():
    xs = Zt[sal_rows].clone().requires_grad_(True)
    loss = nn.functional.cross_entropy(net(xs), yt[sal_rows], reduction="sum")
    g, = torch.autograd.grad(loss, xs)
    s = g.abs().mean(0).numpy()
    return (s / s.max()).tolist()


def permutation_importance():
    base = acc(perm_rows)
    out = []
    g = torch.Generator().manual_seed(seed)
    for j in range(17):
        xs = Zt[perm_rows].clone()
        xs[:, j] = xs[torch.randperm(len(xs), generator=g), j]
        with torch.no_grad():
            out.append(base - float((net(xs).argmax(1) == yt[perm_rows]).float().mean()))
    return out


GROUPS = {"cusp3": ["longitudinal_translation", "meridinal_translation_real", "meridinal_translation_imag"],
          "short geodesic+inj": ["short_geodesic_real_part", "short_geodesic_imag_part", "injectivity_radius"],
          "torsion": ["hyperbolic_adjoint_torsion_degree", "hyperbolic_torsion_degree"],
          "volume": ["volume"], "Chern-Simons": ["chern_simons"], "cusp volume": ["cusp_volume"],
          "symmetry": [c for c in feat17 if c.startswith("Symmetry")]}


def group_permutation_importance():
    """Shuffle all features of a group JOINTLY (same row permutation) and report the validation-accuracy drop."""
    base = acc(perm_rows)
    out, g = {}, torch.Generator().manual_seed(seed + 7)
    for name, cols in GROUPS.items():
        j = [feat17.index(c) for c in cols]
        xs = Zt[perm_rows].clone()
        xs[:, j] = xs[torch.randperm(len(xs), generator=g)][:, j]
        with torch.no_grad():
            out[name] = base - float((net(xs).argmax(1) == yt[perm_rows]).float().mean())
    return out


rows, t0, step = [], time.time(), 0
Ztr, ytr = Zt[tr], yt[tr]
while step < checkpoints[-1]:
    net.train()
    b = torch.randint(0, len(Ztr), (64,))
    opt.zero_grad()
    lossf(net(Ztr[b]), ytr[b]).backward()
    opt.step()
    step += 1
    if step in checkpoints:
        net.eval()
        rec = {"seed": seed, "step": step, "val_acc": acc(va), "test_acc": acc(te),
               "saliency": saliency(), "perm_importance": permutation_importance(), "group_perm_importance": group_permutation_importance(), "features": feat17}
        rows.append(rec)
        top3 = [feat17[i] for i in np.argsort(rec["saliency"])[::-1][:3]]
        print(f"[{time.time()-t0:5.0f}s] seed {seed} step {step:6d} val={rec['val_acc']:.4f} test={rec['test_acc']:.4f} top3(saliency)={top3}", flush=True)
        json.dump(rows, open(out_path, "w"))
