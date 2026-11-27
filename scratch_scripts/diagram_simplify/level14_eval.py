"""Two-level extrapolation: train on levels <= 12 (optionally + 13), test on level 14; symmetry orbit averaging (TTA).

Usage: python -I -u level14_eval.py <surv_le12.txt> <surv_13.txt> <surv_14.txt> <out.json> <train_levels 12|13> [epochs] [seeds] [n_test]
Test set: level-14 diagrams whose knot is not in the training set, a random sample of n_test (default 100000).
Models: HGB on classical (states/adequacy/Turaev/Jones span) + face features; PD-graph network plain; PD-graph network with
mirror + R3 augmentation. Each network is also evaluated with orbit averaging over {identity, mirror, reverse, rotate}
(an exactly invariant function under those three label-preserving symmetries).
"""
import sys, json, time, random
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, torch, regina
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from pdnet import ValueNet, pd_arrays
from features import features
from classical_features import state_features, jones_span_dev
from symmetry_eval_lib import variants

f12, f13, f14, out, tl = sys.argv[1:6]
tl = int(tl); epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 8; nseeds = int(sys.argv[7]) if len(sys.argv) > 7 else 2
n_test = int(sys.argv[8]) if len(sys.argv) > 8 else 100000
torch.set_num_threads(4); rng = random.Random(0)


def load(path, limit=None, keep=None):
    pds, lab, n, kid = [], [], [], []
    for j, line in enumerate(open(path)):
        if keep is not None and j not in keep: continue
        t = line.split(); nn = int(t[2])
        v = list(map(int, t[4:4 + 4 * nn])); pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(nn)])
        lab.append(int(t[0])); n.append(nn); kid.append(t[3])
    return pds, np.array(lab), np.array(n), np.array(kid)


A = load(f12)
if tl >= 13:
    B13 = load(f13)
    A = (A[0] + B13[0], np.concatenate([A[1], B13[1]]), np.concatenate([A[2], B13[2]]), np.concatenate([A[3], B13[3]]))
knots = np.unique(A[3]); r0 = np.random.default_rng(0); r0.shuffle(knots)
val_knots = set(knots[:len(knots) // 7].tolist()); isval = np.array([k in val_knots for k in A[3]])
tr, va = np.where(~isval)[0], np.where(isval)[0]
train_knots = set(A[3][tr].tolist())
# level 14: first pass to find knot-unseen indices cheaply (ids only), then sample
ids14 = [line.split()[3] for line in open(f14)]
unseen = np.array([j for j, k in enumerate(ids14) if k not in train_knots])
keep = set(np.random.default_rng(1).choice(unseen, size=min(n_test, len(unseen)), replace=False).tolist())
T = load(f14, keep=keep)
print(f"train {len(tr)} (<= level {tl}), val {len(va)}, level-14 unseen-knot sample {len(T[0])} of {len(unseen)} (reducible share {T[1].mean():.3f})", flush=True)

res = {"sizes": dict(train=len(tr), test=len(T[0]), test_reducible_share=float(T[1].mean()))}


def rep(name, p):
    r = dict(auc=float(roc_auc_score(T[1], p)), ap=float(average_precision_score(T[1], p)))
    res[name] = r; print(f"{name:42s} AUC {r['auc']:.3f}  AP {r['ap']:.3f}", flush=True); json.dump(res, open(out, "w"), indent=1)


def hand(pds):
    out_ = []
    for p in pds:
        f = state_features(p)
        out_.append(list(features(p, len(p))[1:]) + [f["sA"], f["sB"], min(f["sA"], f["sB"]), max(f["sA"], f["sB"]), f["adA"] + f["adB"], f["adA"] * f["adB"], f["turaev"], jones_span_dev(p)])
    return np.nan_to_num(np.array(out_, float), nan=-9.0)


t0 = time.time(); HA = hand(A[0]); HT = hand(T[0]); print(f"hand features in {time.time()-t0:.0f}s", flush=True)
m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(HA[tr], A[1][tr])
rep("classical+faces (HGB)", m.predict_proba(HT)[:, 1])


def tens(pds):
    arr = [pd_arrays(p) for p in pds]
    return torch.from_numpy(np.stack([a[0] for a in arr])), torch.from_numpy(np.stack([a[1] for a in arr]).astype(np.float32))


def glob(ns): return torch.tensor([[0.0, n / 10] for n in ns], dtype=torch.float32)


def predict(net, pds, ns):
    net.eval(); ps = []
    for i in range(0, len(pds), 4096):
        S, Am = tens(pds[i:i + 4096]); G = glob(ns[i:i + 4096])
        with torch.no_grad(): ps.append(torch.sigmoid(net(S, Am.float(), G)))
    return torch.cat(ps).numpy()


t0 = time.time()
orbit = {k: [] for k in ("mirror", "reverse", "rotate")}
for p in T[0]:
    v = variants(p, rng, list(orbit))
    for k in orbit: orbit[k].append(v[k])
print(f"orbit variants of the test set in {time.time()-t0:.0f}s", flush=True)
tr_pds = [A[0][i] for i in tr]; tr_y, tr_n = A[1][tr], A[2][tr]
aug_pds, aug_y, aug_n = [], [], []
for p, y, n in zip(tr_pds, tr_y, tr_n):
    for k, q in variants(p, rng, ["mirror", "r3", "mirror+r3"]).items():
        aug_pds.append(q); aug_y.append(y); aug_n.append(n)

for mode in ("plain", "aug"):
    pds = tr_pds + (aug_pds if mode == "aug" else []); ys = np.concatenate([tr_y, aug_y]) if mode == "aug" else tr_y
    ns = np.concatenate([tr_n, aug_n]) if mode == "aug" else tr_n
    S_tr, A_tr = tens(pds); G_tr = glob(ns); y_t = torch.tensor(ys, dtype=torch.float32)
    for seed in range(nseeds):
        torch.manual_seed(seed); np.random.seed(seed)
        net = ValueNet(64); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(pds) // 256 + 1))
        for ep in range(epochs):
            net.train(); perm = np.random.permutation(len(pds))
            for i in range(0, len(perm), 256):
                b = torch.from_numpy(perm[i:i + 256])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(S_tr[b], A_tr[b].float(), G_tr[b]), y_t[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        p0 = predict(net, T[0], T[2]); rep(f"graph network {mode} seed {seed}", p0)
        ps = [p0] + [predict(net, orbit[k], T[2]) for k in orbit]
        rep(f"graph network {mode} seed {seed} + orbit averaging", np.mean(ps, 0))
