"""Exp 4: mirror symmetry. Does building in sigma(mirror K) = -sigma(K) help, and how badly does a plain net violate it?

Usage: python -I -u exp4_mirror.py <knot_theory_invariants.csv> <out.json> <seed> [threads]

Mirror action tau on the 17 features (verified from the data: mirror partners with exactly negated signature
exist for 22,774 of 70,842 distinct rows): negate  meridinal_translation_real, chern_simons,
short_geodesic_imag_part ; all other features unchanged.
Classes: signature in {-14,...,14}, index c = (sigma + 14)/2 in 0..14, mirror maps c -> 14 - c.
Models (identical 3x300 sigmoid body, Adam 1e-3, batch 64, early stopping on validation loss, best params):
  plain : logits(x) = g(x)
  aug   : plain, trained on the training set plus its mirror images (labels negated)
  odd   : logits(x) = g(x) + rev(g(tau x))     (exactly mirror-equivariant by construction)
Training-set sizes: fractions of the training GROUPS (distinct feature vectors); validation set is full-size and
augmented identically for every model, test set is the original (un-augmented) grouped test split.
Metrics: test accuracy; oddness violation = fraction of test rows with pred(tau x) != 14 - pred(x) (class indices).
"""
import sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

csv, out_path, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
NC = 15

df = pd.read_csv(csv, index_col=0)
feat17 = [c for c in df.columns if c != "signature"]
flip_cols = [feat17.index(c) for c in ("meridinal_translation_real", "chern_simons", "short_geodesic_imag_part")]
X = df[feat17].to_numpy(dtype=np.float64)
sig = df["signature"].to_numpy()
cls = ((sig + 14) // 2).astype(np.int64)
gid = df.groupby(feat17, sort=False).ngroup().to_numpy()


def tau(A):
    B = A.copy()
    B[:, flip_cols] *= -1
    return B


idx = np.arange(len(df))
tr, rest = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(idx, groups=gid))
va_r, te_r = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1000).split(rest, groups=gid[rest]))
va, te = rest[va_r], rest[te_r]

# standardise with statistics of the mirror-symmetrised training set (so tau acts as exact negation of 3 coordinates)
sym = np.vstack([X[tr], tau(X[tr])])
mu, sd = sym.mean(0), sym.std(0) + 1e-8
Z = lambda A: ((A - mu) / sd).astype(np.float32)


class Body(nn.Module):
    def __init__(self, odd):
        super().__init__()
        self.odd = odd
        self.g = nn.Sequential(nn.Linear(17, 300), nn.Sigmoid(), nn.Linear(300, 300), nn.Sigmoid(),
                               nn.Linear(300, 300), nn.Sigmoid(), nn.Linear(300, NC))

    def forward(self, x, xt):
        out = self.g(x)
        if self.odd:
            out = out + torch.flip(self.g(xt), dims=[1])      # rev(g(tau x))
        return out


def fit(model_name, Xtr, ytr, Xva, yva, seed, max_epochs=40, patience=5, bs=64):
    torch.manual_seed(seed)
    net = Body(model_name == "odd")
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    if model_name == "aug":
        Xtr, ytr = np.vstack([Xtr, tau(Xtr)]), np.concatenate([ytr, 14 - ytr])
    Xva_a, yva_a = np.vstack([Xva, tau(Xva)]), np.concatenate([yva, 14 - yva])      # same validation for all models
    xt, yt = torch.from_numpy(Z(Xtr)), torch.from_numpy(ytr)
    xtt = torch.from_numpy(Z(tau(Xtr)))
    xv, xvt, yv = torch.from_numpy(Z(Xva_a)), torch.from_numpy(Z(tau(Xva_a))), torch.from_numpy(yva_a)
    best, state, bad, g = np.inf, None, 0, torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(net(xt[b], xtt[b]), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(xv, xvt), yv).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net


def predict(net, A):
    with torch.no_grad():
        return net(torch.from_numpy(Z(A)), torch.from_numpy(Z(tau(A)))).argmax(1).numpy()


groups_tr = np.unique(gid[tr])
rows, t0 = [], time.time()
for frac in (0.05, 0.10, 0.25, 1.0):
    rng = np.random.default_rng(seed * 100 + int(frac * 100))
    keep = set(rng.choice(groups_tr, size=max(2, int(frac * len(groups_tr))), replace=False)) if frac < 1 else set(groups_tr)
    sub = np.array([i for i in tr if gid[i] in keep])
    for m in ("plain", "aug", "odd"):
        net = fit(m, X[sub], cls[sub], X[va], cls[va], seed)
        p, pt = predict(net, X[te]), predict(net, tau(X[te]))
        rec = {"seed": seed, "frac": frac, "model": m, "n_train_rows": int(len(sub)),
               "n_train_groups": len(keep),
               "acc": float(np.mean(p == cls[te])),
               "acc_on_mirrored_test": float(np.mean(pt == 14 - cls[te])),
               "oddness_violation": float(np.mean(pt != 14 - p)),
               # same metrics with every DISTINCT test feature vector counted once (no multiplicity weighting)
               "acc_unique": float(pd.Series(p == cls[te]).groupby(gid[te]).mean().mean()),
               "oddness_violation_unique": float(pd.Series(pt != 14 - p).groupby(gid[te]).mean().mean())}
        rows.append(rec)
        print(f"[{time.time()-t0:5.0f}s] seed {seed} frac {frac:4.2f} {m:5s} acc_unique={rec['acc_unique']:.4f} acc={rec['acc']:.4f} mirrored-test acc={rec['acc_on_mirrored_test']:.4f} violation={rec['oddness_violation']:.4f}", flush=True)
        json.dump(rows, open(out_path, "w"), indent=1)
