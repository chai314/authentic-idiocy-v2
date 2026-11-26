"""Exp 6: which feature groups carry information for the MLP? (add-one-group and drop-one-group controls)

Usage: python -I -u exp6_group_ablation_mlp.py <knot_theory_invariants.csv> <out.json> <seed> [threads]

Same paper-style network as exp 1 (3x300 sigmoid, Adam 1e-3, batch 64, best-parameter early stopping on the
validation loss, up to 40 epochs) on grouped splits. Feature sets:
  add one group to the 3 cusp features:   cusp3, +short geodesic (Re, Im, injectivity radius), +torsion degrees,
                                          +volume, +Chern-Simons, +cusp volume
  drop one group from all 17:             all17, -short geodesic, -torsion, -volume
Test accuracy is reported with every row counted (weighted) and with every distinct feature vector counted once.
This is the information-based check to compare with the attribution rankings of exp 5.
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
y = ((df["signature"].to_numpy() + 12) // 2).astype(np.int64)
gid = df.groupby(feat17, sort=False).ngroup().to_numpy()
cusp3 = ["longitudinal_translation", "meridinal_translation_real", "meridinal_translation_imag"]
G = {"short geodesic+inj": ["short_geodesic_real_part", "short_geodesic_imag_part", "injectivity_radius"],
     "torsion": ["hyperbolic_adjoint_torsion_degree", "hyperbolic_torsion_degree"],
     "volume": ["volume"], "Chern-Simons": ["chern_simons"], "cusp volume": ["cusp_volume"]}
sets = {"cusp3": cusp3}
for k in ("short geodesic+inj", "torsion", "volume", "Chern-Simons", "cusp volume"):
    sets[f"cusp3 + {k}"] = cusp3 + G[k]
sets["all17"] = feat17
for k in ("short geodesic+inj", "torsion", "volume"):
    sets[f"all17 - {k}"] = [c for c in feat17 if c not in G[k]]

idx = np.arange(len(df))
tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(idx, groups=gid))
v, t = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1000).split(rest, groups=gid[rest]))
va, te = rest[v], rest[t]


def train(Xtr, ytr, Xva, yva, max_epochs=40, patience=5, bs=64):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = nn.Sequential(nn.Linear(d, 300), nn.Sigmoid(), nn.Linear(300, 300), nn.Sigmoid(),
                        nn.Linear(300, 300), nn.Sigmoid(), nn.Linear(300, 14))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    xt, yt, xv, yv = map(torch.from_numpy, (Xtr, ytr, Xva, yva))
    best, state, bad, g = np.inf, None, 0, torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(net(xt[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(xv), yv).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net, ep + 1


rows, t0 = [], time.time()
for name, cols in sets.items():
    X = df[cols].to_numpy(dtype=np.float64)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Z = ((X - mu) / sd).astype(np.float32)
    net, ep = train(Z[tr], y[tr], Z[va], y[va])
    with torch.no_grad():
        p = net(torch.from_numpy(Z[te])).argmax(1).numpy()
    ok = p == y[te]
    rec = {"seed": seed, "set": name, "n_features": len(cols), "epochs": ep, "acc": float(ok.mean()),
           "acc_unique": float(pd.Series(ok).groupby(gid[te]).mean().mean())}
    rows.append(rec)
    print(f"[{time.time()-t0:5.0f}s] seed {seed} {name:28s} acc={rec['acc']:.4f} once-each={rec['acc_unique']:.4f} epochs={ep}", flush=True)
    json.dump(rows, open(out_path, "w"))
