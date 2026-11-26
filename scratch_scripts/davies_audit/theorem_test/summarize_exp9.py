"""Summarise exp 9: paired differences (points) against the base feature set, mean over seeds with a 95% t-interval.

Usage: python -I summarize_exp9.py <dir with s*.json>
"""
import sys, json, glob
import numpy as np
from scipy import stats

runs = {}
for f in sorted(glob.glob(sys.argv[1] + "/s*.json")):
    rows = json.load(open(f))
    if len({r["set"] for r in rows}) == 4:           # only seeds with every set finished
        runs[rows[0]["seed"]] = {r["set"]: r for r in rows}
seeds = sorted(runs)
print(f"seeds finished: {seeds}")
for stratum in ("all knots", "unenriched (uniform+reduced)", "has odd geodesic < 0.5"):
    print(f"\n=== {stratum}: exactly-right share (%) and paired difference vs base (points) ===")
    base = np.array([runs[s]["A base"][stratum] for s in seeds]) * 100
    for name in ("A base", "B base+odd-gated sums", "C base+ungated sums", "D base+parity-shuffled sums"):
        v = np.array([runs[s][name][stratum] for s in seeds]) * 100
        d = v - base
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        print(f"  {name:30s} {v.mean():6.2f} +- {v.std(ddof=1):4.2f}   diff {d.mean():+5.2f} +-{h:4.2f}")
