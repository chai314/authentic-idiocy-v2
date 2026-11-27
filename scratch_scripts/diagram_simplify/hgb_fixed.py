"""Classical + faces HGB baseline on the SAME fixed held-out-knot test sets as classifier_cloud.py scale2 (identical seeds and construction).
Usage: python -I -u hgb_fixed.py <data_dir> <out.json> [seeds]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import classifier_cloud as C
from sklearn.ensemble import HistGradientBoostingClassifier

d, out = sys.argv[1], sys.argv[2]; seeds = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
data = C.Data(d); A = data.A; d13 = C.load(f"{d}/surv_13.txt.gz"); p14 = f"{d}/surv_14.txt.gz"; ids14 = np.array([l.split()[3] for l in C.opn(p14)])
allk = np.unique(np.concatenate([A[3], d13[3], ids14])); H = set(allk[np.random.default_rng(123).permutation(len(allk))[:len(allk) // 5]].tolist())
inH = lambda arr: np.array([k in H for k in arr]); iA, i13, i14 = inH(A[3]), inH(d13[3]), inH(ids14); ntest, extra14 = 40000, 150000
rng = np.random.default_rng(5)
t13 = rng.choice(np.where(i13)[0], size=min(ntest, int(i13.sum())), replace=False); T13 = C.subset(d13, t13)
t14 = rng.choice(np.where(i14)[0], size=min(ntest, int(i14.sum())), replace=False); T14 = C.load(p14, keep=set(t14.tolist()))
tr14 = rng.choice(np.where(~i14)[0], size=min(extra14, int((~i14).sum())), replace=False); D14 = C.load(p14, keep=set(tr14.tolist()))
R = data.tests["R15"]; allset = set(allk.tolist()); keepR = np.array([i for i in range(len(R[0])) if R[3][i] in H or R[3][i] not in allset]); TR = C.subset(R, keepR)
tests = {"L13": T13, "L14": T14, "R15": TR}; print({k: (len(v[0]), round(float(v[1].mean()), 3)) for k, v in tests.items()}, flush=True)
P12 = C.subset(A, np.where(~iA)[0]); P13 = (P12[0] + [d13[0][i] for i in np.where(~i13)[0]], np.concatenate([P12[1], d13[1][~i13]]))
P14 = (P13[0] + D14[0], np.concatenate([P13[1], D14[1]])); pools = {"12": P12, "13": P13, "14": P14}
HT = {k: C.hand(v[0]) for k, v in tests.items()}; res = {}
for lv, sz in [("12", 2000), ("12", 5000), ("12", 10000), ("12", 18264), ("13", 40000), ("13", 117814), ("14", 267814)]:
    Pp = pools[lv]; Hp = C.hand(Pp[0]) if (lv, "H") not in res else None
    cache = globals().setdefault("_HC", {})
    if lv not in cache: cache[lv] = C.hand(Pp[0])
    for seed in seeds:
        sub = np.random.default_rng(seed).choice(len(Pp[0]), size=min(sz, len(Pp[0])), replace=False)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(cache[lv][sub], Pp[1][sub])
        r = {t: C.metrics(tests[t][1], m.predict_proba(HT[t])[:, 1]) for t in tests}; res[f"levels<={lv} size={len(sub)} seed={seed}"] = r
        print(lv, len(sub), seed, {t: round(v["auc"], 3) for t, v in r.items()}, flush=True); json.dump(res, open(out, "w"), indent=1)
