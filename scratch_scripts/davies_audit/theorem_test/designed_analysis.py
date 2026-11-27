"""Analyse the designed twist experiment: signature residual r = sigma - slope/2 against the theorem's -kappa(tw), by linking number l.

Usage: python -I -u designed_analysis.py <designed.csv>
Selection: the shortest geodesic is shorter than 0.5 and has |linking number| = l (so it is the axis of the designed twist region).
Prints per l: n, OLS slope of r on -kappa with a bootstrap interval, and the mean r by sign of tw_p and by |p| (to see growth vs saturation),
for even l the step size c_l = mean(r | p > 0) and mean(r | p < 0).
"""
import sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1])
print(f"{len(d)} designed knots; shortest geodesic < 0.5 and |lk| = l:")
d["ok"] = (d.g_len < 0.5) & (d.g_lk.abs() == d.l)
print(d.groupby("l").agg(total=("ok", "size"), axis_short=("ok", "sum")).T.to_string())
d = d[d.ok & d.kappa.notna()].copy()
rng = np.random.default_rng(0)
print("\nl | parity | n | slope of r on -kappa [95% CI] | intercept | corr")
for l, g in d.groupby("l"):
    if len(g) < 30 or g.kappa.nunique() < 2: print(f"{l} | too few ({len(g)})"); continue
    x = -g.kappa.to_numpy(float); y = g.r.to_numpy(float); A = np.vstack([x, np.ones_like(x)]).T
    b, a = np.linalg.lstsq(A, y, rcond=None)[0]
    bs = [np.linalg.lstsq(A[i], y[i], rcond=None)[0][0] for i in (rng.integers(0, len(x), len(x)) for _ in range(300))]
    print(f"{l} | {'odd' if l % 2 else 'even'} | {len(g)} | {b:+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] | {a:+.3f} | {np.corrcoef(x, y)[0, 1]:+.3f}")
print("\nmean r by l and tw_p (p even; theorem predicts r = -kappa for odd l):")
for l, g in d.groupby("l"):
    t = g.groupby("tw_p").agg(n=("r", "size"), mean_r=("r", "mean"), sd=("r", "std"), minus_kappa=("kappa", lambda k: -k.iloc[0]))
    t = t[t.n >= 8]
    if len(t): print(f"\n  l = {l}"); print(t.round(2).to_string())
print("\nsign-split means of r (even l: a step function of sign(p) would show as +c / -c):")
print(d.assign(sgn=np.sign(d.tw_p)).groupby(["l", "sgn"]).agg(n=("r", "size"), mean_r=("r", "mean"), sd=("r", "std")).round(2).to_string())
