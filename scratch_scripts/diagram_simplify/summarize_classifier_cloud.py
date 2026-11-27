"""Tabulate the cloud experiments of classifier_cloud.py.

Usage: python -I -u summarize_classifier_cloud.py <dir with lc_s*.json depth_s*.json width_s0.json probe.json hiding.json gate.json r3tta.json seeds_s*.json>
(any subset of files may be present; QUICK-mode files named q_<exp>.json are also accepted by passing --quick).
"""
import sys, os, json, glob, re
import numpy as np

quick = "--quick" in sys.argv
d = [a for a in sys.argv[1:] if not a.startswith("--")][0]


def files(pat):
    return sorted(glob.glob(os.path.join(d, ("q_" if quick else "") + pat)))


def auc(x):
    return None if x is None else x.get("auc")


print("== learning curves: AUC (knot-unseen), network vs classical+faces HGB, by training-set size (mean over seeds)")
rows = {}
for f in files("lc*.json"):
    for k, v in json.load(open(f)).items():
        m = re.match(r"(levels<=1[23]) size=(\d+) seed=(\d+)", k)
        if not m: continue
        key = (m.group(1), int(m.group(2)))
        for t in ("L13", "L14", "R15"):
            if t in v and auc(v[t]) is not None: rows.setdefault(key, {}).setdefault("net " + t, []).append(auc(v[t]))
            if t + "_hgb" in v and auc(v[t + "_hgb"]) is not None: rows.setdefault(key, {}).setdefault("hgb " + t, []).append(auc(v[t + "_hgb"]))
for key in sorted(rows, key=lambda k: (k[0], k[1])):
    print(f"  {key[0]:12s} n_train={key[1]:6d} | " + " | ".join(f"{c}: {np.mean(v):.3f}" for c, v in sorted(rows[key].items())) + f"  (seeds: {len(next(iter(rows[key].values())))})")

print("\n== depth / width ablation: AUC by configuration (mean over seeds)")
cfg = {}
for f in files("depth*.json") + files("width*.json"):
    for k, v in json.load(open(f)).items():
        m = re.match(r"layers=(\d+) hidden=(\d+) seed=(\d+)", k)
        if not m: continue
        c = (int(m.group(1)), int(m.group(2)))
        cfg.setdefault(c, {"params": v["params"]})
        for t in ("L13", "L14", "R15"):
            if t in v and auc(v[t]) is not None: cfg[c].setdefault(t, []).append(auc(v[t]))
for c in sorted(cfg):
    print(f"  layers={c[0]} hidden={c[1]:3d} params={cfg[c]['params']:7d} | " + " | ".join(f"{t}: {np.mean(cfg[c][t]):.3f}" for t in ("L13", "L14", "R15") if t in cfg[c]))

for f in files("probe.json"):
    print("\n== probes of the pooled embedding (trained vs random-init network; R2 for numeric targets, AUC for flags)")
    for tgt, r in json.load(open(f)).items():
        print(f"  {tgt:24s} " + " | ".join(f"{n}: {v['value']:.3f} ({v['metric']})" for n, v in r.items()))

for f in files("hiding.json"):
    r = json.load(open(f)); print("\n== depth of hiding (train <= 11, test level-12 reducible diagrams of unseen knots)")
    print({k: v for k, v in r.items() if k != "by_depth"})
    for dep, v in r.get("by_depth", {}).items(): print(f"  smaller diagram found at BFS depth {dep}: n={v['n']}, mean p={v['mean_p']:.3f}, median p={v['median_p']:.3f}")

for f in files("gate.json"):
    r = json.load(open(f)); print("\n== gate: search cost (random-priority search expansions) to reach a fraction of all certifiable diagrams")
    print({k: v for k, v in r.items() if k != "curves"})
    for name, c in r["curves"].items(): print(f"  {name:32s} " + ", ".join(f"{k}: {v:,.0f}" if "cost" in k else f"{k}: {v:.3f}" for k, v in c.items()))

for f in files("r3tta.json"):
    print("\n== test-time averaging on level-14 knot-unseen diagrams")
    for k, v in json.load(open(f)).items(): print(f"  {k:36s} AUC {v['auc']:.3f}  AP {v['ap']:.3f}")

S = {}
for f in files("seeds*.json"):
    for sk, v in json.load(open(f)).items():
        for cond, r in v.items():
            for t, m in r.items():
                if m.get("auc") is not None: S.setdefault(cond, {}).setdefault(t, []).append((m["auc"], m["ap"]))
if S:
    print("\n== headline numbers over seeds: mean +- sd (AUC | AP)")
    for cond, r in S.items():
        print(f"  {cond:20s} " + " | ".join(f"{t}: {np.mean([a for a, _ in v]):.3f}+-{np.std([a for a, _ in v]):.3f} | {np.mean([b for _, b in v]):.3f}" for t, v in r.items() if not t.endswith("_hgb")))
        hg = {t: v for t, v in r.items() if t.endswith("_hgb")}
        if hg: print(f"  {'(classical+faces HGB)':20s} " + " | ".join(f"{t[:-4]}: {np.mean([a for a, _ in v]):.3f} | {np.mean([b for _, b in v]):.3f}" for t, v in hg.items()))
