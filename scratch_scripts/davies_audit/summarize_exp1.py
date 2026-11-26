"""Merge exp1*.json files and print mean +/- sd and paired differences against the calibrated rule.

Usage: python -I summarize_exp1.py <dir containing exp1*.json>
"""
import sys, glob, json
import numpy as np

results = []
for p in sorted(glob.glob(sys.argv[1].rstrip("/") + "/exp1*.json")):
    results += json.load(open(p))
seen, uniq = set(), []
for r in results:                       # drop accidental duplicates (same protocol+seed)
    k = (r["protocol"], r["seed"])
    if k not in seen:
        seen.add(k); uniq.append(r)
results = uniq
print("jobs:", sorted((r["protocol"], r["seed"]) for r in results))

t95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
for protocol in ("group", "row"):
    rs = [r for r in results if r["protocol"] == protocol]
    if not rs:
        continue
    print(f"\n=== protocol: {protocol}  (n seeds = {len(rs)}) ===")
    keys = ["rule0_uncalibrated", "rule1", "rule2"] + [k for k in rs[0] if k.startswith("MLP") and isinstance(rs[0][k], dict)]
    base = np.array([r["rule1"]["acc"] for r in rs])
    for k in keys:
        v = np.array([r[k]["acc"] for r in rs])
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        line = f"  {k:20s} acc {v.mean():.4f} +/- {sd:.4f}"
        if "acc_pm2" in rs[0][k]:
            line += f"   within +-2: {np.mean([r[k]['acc_pm2'] for r in rs]):.4f}"
        if k.startswith("MLP") and len(v) > 1:
            d = v - base
            half = t95.get(len(d) - 1, 2.0) * d.std(ddof=1) / np.sqrt(len(d))
            line += f"   diff vs rule1 {d.mean():+.4f} (95% CI +-{half:.4f})"
        print(line)
    if protocol == "row":
        print("  fraction of test rows with a training duplicate:",
              np.round(np.mean([r["frac_test_with_train_duplicate"] for r in rs]), 4))
        print("  MLP17 acc on test rows WITH duplicate   :",
              np.round(np.mean([r["MLP17"]["acc_test_rows_with_dup"] for r in rs]), 4))
        print("  MLP17 acc on test rows WITHOUT duplicate:",
              np.round(np.mean([r["MLP17"]["acc_test_rows_without_dup"] for r in rs]), 4),
              "(n per seed ~", int(np.mean([r["MLP17"]["n_without_dup"] for r in rs])), ")")
