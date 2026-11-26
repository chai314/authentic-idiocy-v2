"""Summarise exp6: python -I summarize_exp6.py <dir with exp6_s*.json>"""
import sys, glob, json
import numpy as np
rows = [r for p in sorted(glob.glob(sys.argv[1].rstrip("/") + "/exp6_s*.json")) for r in json.load(open(p))]
seeds = sorted({r["seed"] for r in rows})
sets = []
for r in rows:
    if r["set"] not in sets:
        sets.append(r["set"])
by = {(r["set"], r["seed"]): r for r in rows}
full = [s for s in seeds if all((n, s) in by for n in sets)]
print("seeds with all sets finished:", full)
t = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36}
def ci(d):
    h = t.get(len(d) - 1, 2.0) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return f"{d.mean():+6.2f} +-{h:4.2f}"
for key, label in (("acc", "weighted"), ("acc_unique", "once-each")):
    print(f"\n=== test accuracy, {label} (mean over {len(full)} seeds, pts); diff vs reference with 95% interval ===")
    ref_add, ref_drop = "cusp3", "all17"
    for n in sets:
        a = np.array([by[(n, s)][key] for s in full]) * 100
        ref = ref_add if n.startswith("cusp3") else ref_drop
        d = a - np.array([by[(ref, s)][key] for s in full]) * 100
        extra = "" if n in (ref_add, ref_drop) else f"   vs {ref}: {ci(d)}"
        print(f"  {n:28s} {a.mean():6.2f} +- {a.std(ddof=1) if len(a)>1 else float('nan'):4.2f}{extra}")
