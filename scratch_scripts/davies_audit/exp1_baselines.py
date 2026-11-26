"""Exp 1: does the paper-style MLP add anything beyond a calibrated rule on the natural slope?

Usage: python -I -u exp1_baselines.py <knot_theory_invariants.csv> <out.json> <n_seeds>

Protocols
  group : 75/12.5/12.5 split BY DISTINCT FEATURE VECTOR (no duplicate can leak)
  row   : 75/12.5/12.5 random split by row (what the released notebook does)
Models
  MLP17, MLP3, MLP17+slope, MLPslope : 3x300 sigmoid, Adam 1e-3, batch 64, early stopping on
                                       validation loss, best parameters restored
  rule1 : sigma_hat = even_round(a * slope), a fitted on the training split
  rule2 : sigma_hat = even_round(a * slope + b), a, b fitted on the training split
Features are standardised with TRAIN statistics only. Test sets are never used for fitting.
"""
import sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit

torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 4)
csv, out_path, n_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
# optional argv[4]: comma-separated jobs like "group:2,row:0" (run only these); argv[5]: torch threads
jobset = None if len(sys.argv) <= 4 or sys.argv[4] == "all" else {
    (j.split(":")[0], int(j.split(":")[1])) for j in sys.argv[4].split(",")}

df = pd.read_csv(csv, index_col=0)
feat17 = [c for c in df.columns if c != "signature"]
feat3 = ["longitudinal_translation", "meridinal_translation_real", "meridinal_translation_imag"]
sig = df["signature"].to_numpy()
y = ((sig + 12) // 2).astype(np.int64)          # classes 0..13  <->  signature -12..14
n_classes = int(y.max()) + 1
lam = df["longitudinal_translation"].to_numpy()
mre = df["meridinal_translation_real"].to_numpy()
mim = df["meridinal_translation_imag"].to_numpy()
slope = lam * mre / (mre ** 2 + mim ** 2)       # Re(lambda / mu)
gid = df.groupby(feat17, sort=False).ngroup().to_numpy()
print(f"rows={len(df)} distinct={len(np.unique(gid))} classes={n_classes}", flush=True)


def even_round(v):
    return 2 * np.round(v / 2.0)


def metrics(pred_sig, true_sig):
    return {"acc": float(np.mean(pred_sig == true_sig)),
            "acc_pm2": float(np.mean(np.abs(pred_sig - true_sig) <= 2))}


def make_split(protocol, seed):
    idx = np.arange(len(df))
    if protocol == "group":
        g1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        tr, rest = next(g1.split(idx, groups=gid))
        g2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1000)
        v, t = next(g2.split(rest, groups=gid[rest]))
        return tr, rest[v], rest[t]
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(df))
    a, b = int(0.75 * len(df)), int(0.875 * len(df))
    return p[:a], p[a:b], p[b:]


def fit_rules(tr):
    sl, tg = slope[tr], sig[tr]
    best1 = max(((np.mean(even_round(a * sl) == tg), a) for a in np.linspace(0.30, 0.60, 301)))
    best2 = (-1, None, None)
    for a in np.linspace(max(0.30, best1[1] - 0.04), best1[1] + 0.04, 81):
        for b in np.linspace(-1.0, 1.0, 41):
            acc = np.mean(even_round(a * sl + b) == tg)
            if acc > best2[0]:
                best2 = (acc, a, b)
    return best1[1], (best2[1], best2[2])


def train_mlp(Xtr, ytr, Xva, yva, seed, max_epochs=40, patience=5, bs=64):
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = nn.Sequential(nn.Linear(d, 300), nn.Sigmoid(), nn.Linear(300, 300), nn.Sigmoid(),
                        nn.Linear(300, 300), nn.Sigmoid(), nn.Linear(300, n_classes))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, bad, ep_run = np.inf, None, 0, 0
    g = torch.Generator().manual_seed(seed)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(net(Xtr_t[b]), ytr_t[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(Xva_t), yva_t).item()
        ep_run = ep + 1
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep_run


def feats(name):
    if name == "MLP17":
        return df[feat17].to_numpy()
    if name == "MLP3":
        return df[feat3].to_numpy()
    if name == "MLP17+slope":
        return np.column_stack([df[feat17].to_numpy(), slope])
    if name == "MLPslope":
        return slope[:, None]
    raise ValueError(name)


results = []
t0 = time.time()
plan = [("group", ["MLP17", "MLP3", "MLP17+slope", "MLPslope"]), ("row", ["MLP17", "MLP3"])]
for protocol, models in plan:
    for seed in range(n_seeds):
        if jobset is not None and (protocol, seed) not in jobset:
            continue
        tr, va, te = make_split(protocol, seed)
        a1, (a2, b2) = fit_rules(tr)
        rec = {"protocol": protocol, "seed": seed, "n_train": len(tr), "n_test": len(te)}
        rec["rule1"] = metrics(even_round(a1 * slope[te]), sig[te]); rec["rule1"]["a"] = float(a1)
        rec["rule2"] = metrics(even_round(a2 * slope[te] + b2), sig[te]); rec["rule2"].update(a=float(a2), b=float(b2))
        rec["rule0_uncalibrated"] = metrics(even_round(slope[te] / 2.0), sig[te])
        if protocol == "row":
            trg = set(gid[tr])
            dup = np.array([g in trg for g in gid[te]])
            rec["frac_test_with_train_duplicate"] = float(dup.mean())
        for m in models:
            X = feats(m)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
            Xn = ((X - mu) / sd).astype(np.float32)
            net, ep = train_mlp(Xn[tr], y[tr], Xn[va], y[va], seed)
            with torch.no_grad():
                pred = net(torch.from_numpy(Xn[te])).argmax(1).numpy() * 2 - 12
            rec[m] = metrics(pred, sig[te]); rec[m]["epochs"] = ep
            if protocol == "row" and m == "MLP17":
                rec[m]["acc_test_rows_with_dup"] = float(np.mean(pred[dup] == sig[te][dup]))
                rec[m]["acc_test_rows_without_dup"] = float(np.mean(pred[~dup] == sig[te][~dup]))
                rec[m]["n_without_dup"] = int((~dup).sum())
        results.append(rec)
        print(f"[{time.time()-t0:6.0f}s] {protocol} seed {seed}: " +
              "  ".join(f"{k}={rec[k]['acc']:.4f}" for k in ["rule0_uncalibrated", "rule1", "rule2"] + models), flush=True)
        json.dump(results, open(out_path, "w"), indent=1)

if jobset is not None:
    sys.exit(0)  # partial run: merge outputs with summarize_exp1.py
# summary with paired differences against rule1 (calibrated, 1 parameter)
print("\n=== SUMMARY (test accuracy, mean +/- sd over seeds) ===")
for protocol, models in plan:
    rs = [r for r in results if r["protocol"] == protocol]
    for k in ["rule0_uncalibrated", "rule1", "rule2"] + models:
        v = np.array([r[k]["acc"] for r in rs])
        line = f"{protocol:5s} {k:20s} {v.mean():.4f} +/- {v.std(ddof=1):.4f}"
        if k.startswith("MLP"):
            d = v - np.array([r["rule1"]["acc"] for r in rs])
            se = d.std(ddof=1) / np.sqrt(len(d))
            line += f"   diff vs rule1 = {d.mean():+.4f} (se {se:.4f}, n={len(d)})"
        print(line)
rs = [r for r in results if r["protocol"] == "row"]
print("row protocol: fraction of test rows with train duplicate =", np.mean([r["frac_test_with_train_duplicate"] for r in rs]).round(4))
print("row protocol MLP17 acc on test rows WITH dup   =", np.mean([r["MLP17"]["acc_test_rows_with_dup"] for r in rs]).round(4))
print("row protocol MLP17 acc on test rows WITHOUT dup =", np.mean([r["MLP17"]["acc_test_rows_without_dup"] for r in rs]).round(4))
