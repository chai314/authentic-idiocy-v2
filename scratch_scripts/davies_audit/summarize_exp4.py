"""Summarise exp4 mirror results: python -I summarize_exp4.py <dir with exp4_s*.json>"""
import sys, glob, json
import numpy as np
rows = [r for p in sorted(glob.glob(sys.argv[1].rstrip("/") + "/" + (sys.argv[2] if len(sys.argv) > 2 else "exp4_s") + "*.json")) for r in json.load(open(p))]
seeds = sorted({r["seed"] for r in rows})
print("seeds:", seeds)
print(f"{'train frac':>10} {'rows':>7} | {'model':5s} {'acc mean+-sd':>14} {'diff vs plain (paired)':>26} {'oddness violation':>19}")
for frac in sorted({r["frac"] for r in rows}):
    base = {r["seed"]: r["acc"] for r in rows if r["frac"] == frac and r["model"] == "plain"}
    n = int(np.mean([r["n_train_rows"] for r in rows if r["frac"] == frac and r["model"] == "plain"]))
    for m in ("plain", "aug", "odd"):
        rs = sorted([r for r in rows if r["frac"] == frac and r["model"] == m], key=lambda r: r["seed"])
        a = np.array([r["acc"] for r in rs]); v = np.array([r["oddness_violation"] for r in rs])
        au = np.array([r.get("acc_unique", np.nan) for r in rs])
        d = np.array([r["acc"] - base[r["seed"]] for r in rs])
        ds = f"{d.mean()*100:+.2f} pts (min {d.min()*100:+.2f}, max {d.max()*100:+.2f})" if m != "plain" else ""
        print(f"{frac:10.2f} {n:7d} | {m:5s} {a.mean()*100:6.2f} +- {a.std(ddof=1)*100:4.2f} {ds:>26} {v.mean()*100:9.2f}%   (once-each weighting: acc {np.nanmean(au)*100:6.2f})")
