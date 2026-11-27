"""Label-invariance of the reducibility classifier, and invariance-by-augmentation.

Usage: python -I -u symmetry_eval.py <surv_le12.txt> <surv_13.txt> <out.json> [epochs] [seeds]
The label 'this diagram has more crossings than its knot needs' depends only on the knot and the crossing count, so it is
exactly invariant under: mirroring (Regina reflect), reversing orientation, rotating the diagram, and Reidemeister-3 moves
(the crossing count is unchanged). Reidemeister-2 moves change the crossing count, hence change the label, and are not used.
Two training modes are compared (same architecture, data and schedule; only the augmentation differs):
  plain  : the original training diagrams
  aug    : each training diagram + 3 label-preserving variants (mirror, random R3 walk of 1-4 moves, mirror + R3 walk)
Evaluation on level-13 diagrams of knots unseen in training: AUC / AP, and on a 10,000-diagram sample the prediction change
|p(D) - p(T D)| and the share of threshold flips under each transformation T.
"""
import sys, json, time, random
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import numpy as np, torch
import regina
from sklearn.metrics import roc_auc_score, average_precision_score
from pdnet import ValueNet, pd_arrays

f_le12, f_13, out = sys.argv[1:4]
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
nseeds = int(sys.argv[5]) if len(sys.argv) > 5 else 3
torch.set_num_threads(4)
rng = random.Random(0)


def load(path):
    pds, lab, n, kid = [], [], [], []
    for line in open(path):
        t = line.split(); nn = int(t[2])
        v = list(map(int, t[4:4 + 4 * nn])); pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(nn)])
        lab.append(int(t[0])); n.append(nn); kid.append(t[3])
    return pds, np.array(lab), np.array(n), np.array(kid)


def r3_walk(L, steps, r):
    L = regina.Link(L)
    for _ in range(steps):
        moves = [(c, s) for c in range(L.size()) for s in (0, 1) if L.hasR3(L.crossing(c), s)]
        if not moves:
            break
        c, s = r.choice(moves)
        L.r3(L.crossing(c), s)
    return L


def variants(pd, r, kinds):
    L = regina.Link.fromPD([tuple(t) for t in pd])
    outv = {}
    for k in kinds:
        M = regina.Link(L)
        if k == "mirror": M.reflect()
        elif k == "reverse": M.reverse()
        elif k == "rotate": M.rotate()
        elif k == "r3": M = r3_walk(M, r.randint(1, 4), r)
        elif k == "mirror+r3": M.reflect(); M = r3_walk(M, r.randint(1, 4), r)
        outv[k] = [tuple(t) for t in M.pdData()]
    return outv


A, B = load(f_le12), load(f_13)
knots = np.unique(A[3]); r0 = np.random.default_rng(0); r0.shuffle(knots)
val_knots = set(knots[:len(knots) // 7].tolist())
isval = np.array([k in val_knots for k in A[3]])
tr, va = np.where(~isval)[0], np.where(isval)[0]
train_knots = set(A[3][tr].tolist())
te = np.array([i for i in range(len(B[0])) if B[3][i] not in train_knots])
print(f"train {len(tr)}, val {len(va)}, test (level 13, unseen knots) {len(te)}", flush=True)


def tens(pds):
    arr = [pd_arrays(p) for p in pds]
    return torch.from_numpy(np.stack([a[0] for a in arr])), torch.from_numpy(np.stack([a[1] for a in arr]).astype(np.float32))


def glob(ns):
    return torch.tensor([[0.0, n / 10] for n in ns], dtype=torch.float32)


def predict(net, pds, ns):
    S, Am = tens(pds); G = glob(ns); net.eval(); ps = []
    with torch.no_grad():
        for i in range(0, len(S), 1024):
            ps.append(torch.sigmoid(net(S[i:i + 1024], Am[i:i + 1024].float(), G[i:i + 1024])))
    return torch.cat(ps).numpy()


# sanity: mirror swaps A/B state structure; Jones span unchanged
from classical_features import state_features, jones_span_dev
for i in range(5):
    p = A[0][i]; v = variants(p, rng, ["mirror", "reverse", "rotate", "r3"])
    f0 = state_features(p)
    assert jones_span_dev(p) == jones_span_dev(v["mirror"]) == jones_span_dev(v["r3"]), "Jones span changed under a label-preserving move"
    assert len(v["r3"]) == len(p) and len(v["mirror"]) == len(p)
print("sanity checks passed (crossing count and Jones span preserved under mirror / R3)", flush=True)

t0 = time.time()
tr_pds = [A[0][i] for i in tr]; tr_y = A[1][tr]; tr_n = A[2][tr]
aug_pds, aug_y, aug_n = [], [], []
for p, y, n in zip(tr_pds, tr_y, tr_n):
    for k, q in variants(p, rng, ["mirror", "r3", "mirror+r3"]).items():
        aug_pds.append(q); aug_y.append(y); aug_n.append(n)
print(f"built {len(aug_pds)} augmented training diagrams in {time.time()-t0:.0f}s", flush=True)

# 10k-diagram sample for invariance diagnostics
samp = np.random.default_rng(1).choice(te, size=min(10000, len(te)), replace=False)
t0 = time.time(); diag_vars = {k: [] for k in ("mirror", "reverse", "rotate", "r3")}
for i in samp:
    v = variants(B[0][i], rng, list(diag_vars))
    for k in diag_vars: diag_vars[k].append(v[k])
print(f"built diagnostic variants in {time.time()-t0:.0f}s", flush=True)

res = {}
test_pds = [B[0][i] for i in te]; test_y = B[1][te]; test_n = B[2][te]
for mode in ("plain", "aug"):
    pds = tr_pds + (aug_pds if mode == "aug" else []); ys = np.concatenate([tr_y, np.array(aug_y)]) if mode == "aug" else tr_y
    ns = np.concatenate([tr_n, np.array(aug_n)]) if mode == "aug" else tr_n
    S_tr, A_tr = tens(pds); G_tr = glob(ns); y_t = torch.tensor(ys, dtype=torch.float32)
    for seed in range(nseeds):
        torch.manual_seed(seed); np.random.seed(seed)
        net = ValueNet(64); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        steps = epochs * (len(pds) // 256 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
        for ep in range(epochs):
            net.train(); perm = np.random.permutation(len(pds))
            for i in range(0, len(perm), 256):
                b = torch.from_numpy(perm[i:i + 256])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(S_tr[b], A_tr[b].float(), G_tr[b]), y_t[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        p = predict(net, test_pds, test_n)
        r = dict(auc=float(roc_auc_score(test_y, p)), ap=float(average_precision_score(test_y, p)))
        p0 = predict(net, [B[0][i] for i in samp], B[2][samp])
        for k, vs in diag_vars.items():
            pk = predict(net, vs, B[2][samp])
            r[f"mean|dp| {k}"] = float(np.abs(p0 - pk).mean()); r[f"flip {k}"] = float(((p0 > 0.5) != (pk > 0.5)).mean())
        res[f"{mode} seed {seed}"] = r
        print(f"{mode:5s} seed {seed}: AUC {r['auc']:.3f} AP {r['ap']:.3f} | mean|dp| mirror {r['mean|dp| mirror']:.3f} reverse {r['mean|dp| reverse']:.3f} rotate {r['mean|dp| rotate']:.3f} R3 {r['mean|dp| r3']:.3f} | flips mirror {r['flip mirror']:.3f} R3 {r['flip r3']:.3f}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
