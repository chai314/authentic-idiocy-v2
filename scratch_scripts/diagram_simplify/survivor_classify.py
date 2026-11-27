"""Can a model tell, from a diagram alone, whether a diagram that simplify() cannot reduce hides a smaller diagram?

Usage: python -I -u survivor_classify.py <surv_le12.txt> <surv_13.txt> <inv_le12.csv> <inv_13.csv> <out.json> [gnn_epochs] [n_seeds]
Labels are exact (census): 1 = the knot has a diagram with fewer crossings, 0 = this diagram is minimal.
Train/validate on levels 10-12 (knot-disjoint validation), test on level 13 diagrams whose knot was NOT seen in training
(out-of-distribution in crossing number). Models:
  majority         predicts the training majority class
  face-features    HGB on 40 local face/edge features (features.py, no invariants)
  graph-network    PD-graph network (pdnet.py), diagram only
  invariants       HGB on (volume, determinant, |signature|, writhe, crossings): knot-level information, a different input kind
  invariants+faces HGB on both
Reports accuracy and AUC on the OOD test set, and on level-12 held-out knots.
"""
import sys, json, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from classical_features import state_features, jones_span_dev
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from features import features
from pdnet import ValueNet, pd_arrays

f_le12, f_13, i_le12, i_13, out = sys.argv[1:6]
epochs = int(sys.argv[6]) if len(sys.argv) > 6 else 8
nseeds = int(sys.argv[7]) if len(sys.argv) > 7 else 3
torch.set_num_threads(4)


def load(path, inv_path):
    pds, lab, n, kid = [], [], [], []
    for line in open(path):
        t = line.split(); nn = int(t[2])
        v = list(map(int, t[4:4 + 4 * nn])); pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(nn)])
        lab.append(int(t[0])); n.append(nn); kid.append(t[3])
    inv = pd.concat([pd.read_csv(p) for p in inv_path.split(",")], ignore_index=True) if "," in inv_path else pd.read_csv(inv_path)
    return pds, np.array(lab), np.array(n), np.array(kid), inv


import os
A = load(f_le12, i_le12)
B = load(f_13, i_13)
TRAINMAX = int(os.environ.get("TRAINMAX", "0"))     # control: train only on levels <= TRAINMAX
SHUFFLE = os.environ.get("SHUFFLE", "0") == "1"      # control: permute the training labels
NOGLOB = os.environ.get("NOGLOB", "0") == "1"        # control: hide the crossing number from the network
if TRAINMAX:
    keep = np.where(A[2] <= TRAINMAX)[0]
    A = ([A[0][i] for i in keep], A[1][keep], A[2][keep], A[3][keep], A[4].iloc[keep].reset_index(drop=True))
# order of rows in the inverse files equals the order in the surv files (sharded files concatenated in order)
assert len(A[0]) == len(A[4]) and len(B[0]) == len(B[4]), (len(A[0]), len(A[4]), len(B[0]), len(B[4]))
t0 = time.time()
FA = np.array([features(p, len(p))[1:] for p in A[0]]); FB = np.array([features(p, len(p))[1:] for p in B[0]])   # drop 'excess'
print(f"features in {time.time()-t0:.0f}s: train-pool {FA.shape}, test-pool {FB.shape}", flush=True)
def classical(pds):
    out = []
    for p in pds:
        f = state_features(p)
        out.append([f["sA"], f["sB"], min(f["sA"], f["sB"]), max(f["sA"], f["sB"]), f["adA"] + f["adB"], f["adA"] * f["adB"], f["turaev"], jones_span_dev(p)])
    return np.nan_to_num(np.array(out, float), nan=-9.0)


t0 = time.time(); CA, CB = classical(A[0]), classical(B[0]); print(f"classical features in {time.time()-t0:.0f}s", flush=True)
IA = A[4][["volume", "det", "sig", "writhe"]].to_numpy(float); IB = B[4][["volume", "det", "sig", "writhe"]].to_numpy(float)
IA[:, 2] = np.abs(IA[:, 2]); IB[:, 2] = np.abs(IB[:, 2])
IA = np.column_stack([IA, A[2]]); IB = np.column_stack([IB, B[2]])

# knot-disjoint validation inside levels 10-12; test = level 13 diagrams whose knot is unseen in the training portion
rng = np.random.default_rng(0)
knots = np.unique(A[3]); rng.shuffle(knots)
val_knots = set(knots[:len(knots) // 7].tolist())
isval = np.array([k in val_knots for k in A[3]])
tr, va = np.where(~isval)[0], np.where(isval)[0]
train_knots = set(A[3][tr].tolist())
te_all = np.arange(len(B[0]))
te_unseen = np.array([i for i in te_all if B[3][i] not in train_knots])
print(f"train {len(tr)} (reducible {A[1][tr].mean():.3f}), val {len(va)} ({A[1][va].mean():.3f}), level-13 test: all {len(te_all)} ({B[1].mean():.3f}), knot-unseen {len(te_unseen)} ({B[1][te_unseen].mean():.3f})", flush=True)
res = {"sizes": dict(train=len(tr), val=len(va), test_all=len(te_all), test_unseen=len(te_unseen), test_unseen_reducible_share=float(B[1][te_unseen].mean()))}


def report(name, p_va, p_te):
    r = {}
    for nm, y, p in (("val_le12", A[1][va], p_va), ("test13_unseen", B[1][te_unseen], p_te)):
        r[nm] = dict(acc=float(((p > 0.5) == y).mean()), auc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
                     ap=float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"))
    res[name] = r
    print(f"{name:34s} val(le12)  acc {r['val_le12']['acc']:.3f} auc {r['val_le12']['auc']:.3f} | test level 13, unseen knots  acc {r['test13_unseen']['acc']:.3f} auc {r['test13_unseen']['auc']:.3f} AP {r['test13_unseen']['ap']:.3f}", flush=True)


maj = float(A[1][tr].mean() > 0.5)
report("majority", np.full(len(va), maj), np.full(len(te_unseen), maj))
for name, XA, XB in (("face-features (HGB)", FA, FB), ("classical: states/adequacy/Jones (HGB)", CA, CB), ("invariants (HGB)", IA, IB),
                     ("invariants+faces (HGB)", np.hstack([IA, FA]), np.hstack([IB, FB])),
                     ("classical+faces (HGB)", np.hstack([CA, FA]), np.hstack([CB, FB])),
                     ("classical+invariants+faces (HGB)", np.hstack([CA, IA, FA]), np.hstack([CB, IB, FB]))):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(XA[tr], A[1][tr])
    report(name, m.predict_proba(XA[va])[:, 1], m.predict_proba(XB[te_unseen])[:, 1])

# graph network, diagram only
def tens(pds, idx):
    arr = [pd_arrays(pds[i]) for i in idx]
    return torch.from_numpy(np.stack([a[0] for a in arr])), torch.from_numpy(np.stack([a[1] for a in arr]).astype(np.float32))

t0 = time.time()
S_tr, A_tr = tens(A[0], tr); S_va, A_va = tens(A[0], va); S_te, A_te = tens(B[0], te_unseen)
G_tr = torch.tensor([[0.0, A[2][i] / 10] for i in tr], dtype=torch.float32); G_va = torch.tensor([[0.0, A[2][i] / 10] for i in va], dtype=torch.float32)
G_te = torch.tensor([[0.0, B[2][i] / 10] for i in te_unseen], dtype=torch.float32)
y_tr = torch.tensor(A[1][tr], dtype=torch.float32)
if SHUFFLE:
    y_tr = y_tr[torch.randperm(len(y_tr), generator=torch.Generator().manual_seed(1))]
if NOGLOB:
    G_tr, G_va, G_te = torch.zeros_like(G_tr), torch.zeros_like(G_va), torch.zeros_like(G_te)
print(f"tensorised in {time.time()-t0:.0f}s", flush=True)


def predict(net, S, Am, G):
    net.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(S), 1024):
            ps.append(torch.sigmoid(net(S[i:i + 1024], Am[i:i + 1024].float(), G[i:i + 1024])))
    return torch.cat(ps).numpy()


for seed in range(nseeds):
    torch.manual_seed(seed); np.random.seed(seed)
    net = ValueNet(64)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * (len(tr) // 256 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(tr))
        for i in range(0, len(perm), 256):
            b = torch.from_numpy(perm[i:i + 256])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(S_tr[b], A_tr[b].float(), G_tr[b]), y_tr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    report(f"graph-network seed {seed}", predict(net, S_va, A_va, G_va), predict(net, S_te, A_te, G_te))
json.dump(res, open(out, "w"), indent=1)
