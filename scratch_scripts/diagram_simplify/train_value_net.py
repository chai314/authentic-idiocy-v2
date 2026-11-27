"""Imitation learning of the exact move-distance (exhaustive-BFS expert) with the PD-graph network.

Usage: python -I -u train_value_net.py <out.pt> <epochs> <expert_labels.txt> [more label files...]
Label line: startid n0 dist size pd...  (dist = exact distance, inside the explored graph, to a diagram with fewer crossings).
Validation: 10% of START diagrams held out entirely (no state of a validation start is seen in training).
"""
import sys, time
import numpy as np
import torch
from scipy.stats import spearmanr
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pdnet import ValueNet, pd_arrays, DMAX

out, epochs, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
import os
SEED = int(os.environ.get('SEED', '0'))
torch.manual_seed(SEED); np.random.seed(SEED)
pds, n0s, dist, sid = [], [], [], []
for f in files:
    for line in open(f):
        t = line.split()
        sid.append(int(t[0])); n0s.append(int(t[1])); dist.append(int(t[2])); sz = int(t[3])
        v = list(map(int, t[4:4 + 4 * sz]))
        pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(sz)])
n0s, dist, sid = np.array(n0s), np.array(dist), np.array(sid)
starts = np.unique(sid); rng = np.random.default_rng(0); rng.shuffle(starts)   # validation starts fixed across seeds
val_starts = set(starts[:max(1, len(starts) // 10)].tolist())
isval = np.array([s in val_starts for s in sid])
tr, va = np.where(~isval)[0], np.where(isval)[0]
print(f"{len(pds)} states from {len(starts)} starts; train {len(tr)}, val {len(va)}; dist histogram {np.bincount(np.minimum(dist, DMAX))}", flush=True)
t0 = time.time()
arrs = [pd_arrays(p) for p in pds]
SIGN = torch.from_numpy(np.stack([a[0] for a in arrs]))
AA = torch.from_numpy(np.stack([a[1] for a in arrs]))
GLOB = torch.tensor([[(len(p) - n) / 2.0, n / 10.0] for p, n in zip(pds, n0s)], dtype=torch.float32)
del arrs
y_all = torch.tensor(np.minimum(dist, DMAX), dtype=torch.float32)
print(f"tensorised in {time.time()-t0:.0f}s", flush=True)
torch.set_num_threads(4)
net = ValueNet(64)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
bs = 256
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(tr) // bs + 1))


def run(idx, train):
    net.train(train); tot, cnt, preds = 0.0, 0, []
    order = np.random.permutation(idx) if train else idx
    for i in range(0, len(order), bs):
        b = torch.from_numpy(order[i:i + bs])
        with torch.set_grad_enabled(train):
            p = net(SIGN[b], AA[b].float(), GLOB[b])
            loss = torch.nn.functional.smooth_l1_loss(p, y_all[b])
        if train:
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item() * len(b); cnt += len(b); preds.append(p.detach())
    return tot / cnt, torch.cat(preds).numpy()


for ep in range(epochs):
    t0 = time.time()
    trl, _ = run(tr, True)
    vl, vp = run(va, False)
    yv = y_all[va].numpy()
    print(f"epoch {ep+1}/{epochs} train {trl:.3f} val {vl:.3f} val MAE {np.abs(vp-yv).mean():.2f} Spearman {spearmanr(vp, yv)[0]:.3f} ({time.time()-t0:.0f}s)", flush=True)
torch.save({"state": net.state_dict(), "hidden": 64}, out)
print("saved", out)
