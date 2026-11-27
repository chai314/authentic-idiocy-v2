"""Follow-up analyses for the hidden-reducibility classifier (all models trained on levels <= 12 only).

Usage: python -I -u classifier_analysis.py <surv_le12.txt> <surv_13.txt> <surv_14.txt> <out.json> [epochs] [seeds] [n14]
For knot-unseen test diagrams of level 13 and a sample of level 14 it reports AUC / AP for
  classical + faces (HGB), graph network plain, graph network augmented + orbit averaging, and the rank average of the augmented network and the HGB,
overall, on NON-ALTERNATING diagrams only (a diagram with Jones span = crossing number is alternating and, if reduced, minimal by Kauffman-Murasugi-
Thistlethwaite; the census 'minimal' class contains such trivially recognisable diagrams), and stratified by Turaev genus of the diagram (0, 1, 2, >=3).
"""
import sys, json, time, random
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, torch
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from pdnet import ValueNet, pd_arrays
from features import features
from classical_features import state_features, jones_span_dev
from symmetry_eval_lib import variants

f12, f13, f14, out = sys.argv[1:5]
epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 8; nseeds = int(sys.argv[6]) if len(sys.argv) > 6 else 2; n14 = int(sys.argv[7]) if len(sys.argv) > 7 else 60000
torch.set_num_threads(4); rng = random.Random(0)


def load(path, keep=None):
    pds, lab, n, kid = [], [], [], []
    for j, line in enumerate(open(path)):
        if keep is not None and j not in keep: continue
        t = line.split(); nn = int(t[2]); v = list(map(int, t[4:4 + 4 * nn]))
        pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(nn)]); lab.append(int(t[0])); n.append(nn); kid.append(t[3])
    return pds, np.array(lab), np.array(n), np.array(kid)


A = load(f12)
knots = np.unique(A[3]); r0 = np.random.default_rng(0); r0.shuffle(knots)
val = set(knots[:len(knots) // 7].tolist()); isval = np.array([k in val for k in A[3]]); tr = np.where(~isval)[0]
train_knots = set(A[3][tr].tolist())
tests = {}
B = load(f13); idx = np.array([i for i in range(len(B[0])) if B[3][i] not in train_knots]); tests["level 13"] = tuple(([B[0][i] for i in idx], B[1][idx], B[2][idx], B[3][idx]))
ids14 = [line.split()[3] for line in open(f14)]; un = np.array([j for j, k in enumerate(ids14) if k not in train_knots])
keep = set(np.random.default_rng(1).choice(un, size=min(n14, len(un)), replace=False).tolist()); T14 = load(f14, keep); tests["level 14"] = T14
print({k: (len(v[0]), round(float(v[1].mean()), 3)) for k, v in tests.items()}, flush=True)


def hand(pds):
    rows, tur, alt = [], [], []
    for p in pds:
        f = state_features(p); jd = jones_span_dev(p)
        rows.append(list(features(p, len(p))[1:]) + [f["sA"], f["sB"], min(f["sA"], f["sB"]), max(f["sA"], f["sB"]), f["adA"] + f["adB"], f["adA"] * f["adB"], f["turaev"], jd])
        tur.append(f["turaev"]); alt.append(int(abs(jd) < 1e-9))
    return np.nan_to_num(np.array(rows, float), nan=-9.0), np.array(tur), np.array(alt)


HA, _, _ = hand([A[0][i] for i in tr])
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(HA, A[1][tr])


def tens(pds):
    arr = [pd_arrays(p) for p in pds]
    return torch.from_numpy(np.stack([a[0] for a in arr])), torch.from_numpy(np.stack([a[1] for a in arr]).astype(np.float32))


def glob(ns): return torch.tensor([[0.0, n / 10] for n in ns], dtype=torch.float32)


def predict(net, pds, ns):
    net.eval(); ps = []
    for i in range(0, len(pds), 4096):
        S, Am = tens(pds[i:i + 4096])
        with torch.no_grad(): ps.append(torch.sigmoid(net(S, Am.float(), glob(ns[i:i + 4096]))))
    return torch.cat(ps).numpy()


def train(pds, ys, ns, seed):
    S, Am = tens(pds); G = glob(ns); y = torch.tensor(ys, dtype=torch.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    net = ValueNet(64); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(pds) // 256 + 1))
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(pds))
        for i in range(0, len(perm), 256):
            b = torch.from_numpy(perm[i:i + 256])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(S[b], Am[b].float(), G[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


tr_pds = [A[0][i] for i in tr]; tr_y, tr_n = A[1][tr], A[2][tr]
aug_pds, aug_y, aug_n = [], [], []
for p, y, n in zip(tr_pds, tr_y, tr_n):
    for k, q in variants(p, rng, ["mirror", "r3", "mirror+r3"]).items(): aug_pds.append(q); aug_y.append(y); aug_n.append(n)
nets_plain = [train(tr_pds, tr_y, tr_n, s) for s in range(nseeds)]
nets_aug = [train(tr_pds + aug_pds, np.concatenate([tr_y, aug_y]), np.concatenate([tr_n, aug_n]), s) for s in range(nseeds)]
print("trained", flush=True)

res = {}
for name, (pds, y, ns, kid) in tests.items():
    H, tur, alt = hand(pds)
    p_h = hgb.predict_proba(H)[:, 1]
    orbit = {k: [] for k in ("mirror", "reverse", "rotate")}
    for p in pds:
        v = variants(p, rng, list(orbit))
        for k in orbit: orbit[k].append(v[k])
    P = {"classical+faces HGB": p_h}
    P["network plain (mean of seeds)"] = np.mean([predict(n_, pds, ns) for n_ in nets_plain], 0)
    P["network augmented + orbit avg (mean of seeds)"] = np.mean([np.mean([predict(n_, pds, ns)] + [predict(n_, orbit[k], ns) for k in orbit], 0) for n_ in nets_aug], 0)
    P["rank average: augmented network + HGB"] = 0.5 * rankdata(P["network augmented + orbit avg (mean of seeds)"]) / len(y) + 0.5 * rankdata(p_h) / len(y)
    strata = {"all": np.ones(len(y), bool), "non-alternating diagrams only": alt == 0, "alternating diagrams only": alt == 1,
              "Turaev genus 0": tur == 0, "Turaev genus 1": tur == 1, "Turaev genus 2": tur == 2, "Turaev genus >= 3": tur >= 3}
    res[name] = {}
    print(f"\n=== {name}: n = {len(y)}, reducible share {y.mean():.3f}; alternating-diagram share {alt.mean():.3f}", flush=True)
    for sname, m in strata.items():
        if m.sum() < 200 or len(set(y[m])) < 2: continue
        line = f"  {sname:32s} n={int(m.sum()):6d} red={y[m].mean():.2f} | " + " | ".join(f"{k.split(' (')[0][:26]:26s} {roc_auc_score(y[m], v[m]):.3f}" for k, v in P.items())
        res[name][sname] = {k: dict(auc=float(roc_auc_score(y[m], v[m])), ap=float(average_precision_score(y[m], v[m]))) for k, v in P.items()} | {"n": int(m.sum()), "reducible_share": float(y[m].mean())}
        print(line, flush=True)
    json.dump(res, open(out, "w"), indent=1)
