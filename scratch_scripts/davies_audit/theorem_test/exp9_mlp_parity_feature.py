"""Exp 9: exp 8 with the paper-style network (3x300 sigmoid, Adam 1e-3, batch 64, cross-entropy over signature classes).

Usage: python -I -u exp9_mlp_parity_feature.py <knots_table_theorem_test.csv.gz> <out.json> <seed> [threads]

Random 70/15/15 split over knots (all distinct), best-parameter early stopping on validation loss (patience 6, <= 60 epochs).
Feature sets: BASE (lambda, Re mu, Im mu, volume, Re/Im of shortest geodesic < 1.5 plus a 'none below 1.5' flag),
+ odd-gated theorem sums S_odd(t), + ungated sums S_all(t), + parity-shuffled sums (control), t in {0.3, 0.5, 1.0, 1.5}.
Metric: exactly-right signature class on the test third, overall / unenriched generators / knots with an odd geodesic < 0.5.
"""
import sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

csv, out_path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
df = pd.read_csv(csv)
n = len(df)
rng = np.random.default_rng(12345)          # same shuffled-parity labels for every seed

sig = df.signature.to_numpy().astype(int)
cls = (sig - sig.min()) // 2
ncls = int(cls.max()) + 1
L = np.stack([df[f"g{k}_re"] for k in range(1, 6)], 1).astype(float)
LK = np.stack([df[f"g{k}_linking"] for k in range(1, 6)], 1).astype(float)
KA = np.stack([df[f"g{k}_kappa"] for k in range(1, 6)], 1).astype(float)
valid = ~np.isnan(L)
odd = valid & (np.abs(np.nan_to_num(LK)) % 2 == 1)
TS = (0.3, 0.5, 1.0, 1.5)
none = (~valid[:, 0]).astype(float)
BASE = np.column_stack([df.lambda_, df.mu_re, df.mu_im, df.volume, np.where(valid[:, 0], L[:, 0], 1.5),
                        np.where(valid[:, 0], df.g1_im.fillna(0), 0.0), none])


def sums(par):
    return np.column_stack([np.where(valid & (L < t) & par, np.nan_to_num(KA), 0.0).sum(1) for t in TS])


par_sh = odd.copy()
for i in range(n):
    idx = np.where(valid[i])[0]
    if len(idx) > 1:
        par_sh[i, idx] = rng.permutation(odd[i, idx])
SETS = {"A base": BASE, "B base+odd-gated sums": np.hstack([BASE, sums(odd)]),
        "C base+ungated sums": np.hstack([BASE, sums(valid)]), "D base+parity-shuffled sums": np.hstack([BASE, sums(par_sh)])}
strata = {"all knots": np.ones(n, bool), "unenriched (uniform+reduced)": df["mode"].isin(["uniform", "reduced"]).to_numpy(),
          "has odd geodesic < 0.5": (odd & (L < 0.5)).any(1)}

perm = np.random.default_rng(seed).permutation(n)
ntr, nva = int(0.7 * n), int(0.15 * n)
tr, va, te = perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:]


def train(X, bs=64, max_epochs=60, patience=6):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Z = torch.from_numpy(((X - mu) / sd).astype(np.float32))
    y = torch.from_numpy(cls.astype(np.int64))
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], 300), nn.Sigmoid(), nn.Linear(300, 300), nn.Sigmoid(),
                        nn.Linear(300, 300), nn.Sigmoid(), nn.Linear(300, ncls))
    opt, lossf = torch.optim.Adam(net.parameters(), lr=1e-3), nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    best, state, bad = np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        p = torch.from_numpy(tr)[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(p), bs):
            b = p[i:i + bs]
            opt.zero_grad(); lossf(net(Z[b]), y[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(Z[va]), y[va]).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        return (net(Z[te]).argmax(1).numpy() == cls[te]), ep + 1


rows, t0 = [], time.time()
for name, X in SETS.items():
    ok, ep = train(X)
    rec = {"seed": seed, "set": name, "epochs": ep}
    for sname, mask in strata.items():
        rec[sname] = float(ok[mask[te]].mean()); rec[sname + " n"] = int(mask[te].sum())
    rows.append(rec)
    print(f"[{time.time()-t0:4.0f}s] seed {seed} {name:30s} all={rec['all knots']:.4f} unenr={rec['unenriched (uniform+reduced)']:.4f} odd<0.5={rec['has odd geodesic < 0.5']:.4f} epochs={ep}", flush=True)
    json.dump(rows, open(out_path, "w"))
