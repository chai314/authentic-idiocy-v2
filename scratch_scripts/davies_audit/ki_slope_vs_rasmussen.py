"""Does geometry know about the Rasmussen invariant s beyond the signature?  (KnotInfo knots up to 13 crossings.)

Usage: python -I -u ki_slope_vs_rasmussen.py <ki_geom.csv>
Input columns: name, volume, lam, mu_re, mu_im, slope, cs, g1_re, g1_im, ..., sym_order, signature, rasmussen_invariant,
ozsvath_szabo_tau_invariant, alternating, quasi_alternating (KnotInfo conventions: s(3_1)=2, sigma(3_1)=-2, so s ~ -sigma).
Steps: (1) sign-calibrate slope against the signature; (2) compare how well slope/2 tracks sigma and tracks -s;
(3) the defect delta = s + sigma (0 for alternating/quasi-alternating): is the sign of (slope/2 - sigma) related to delta?
(4) can geometry predict delta, beyond crossing number and sigma? (grouped 5-fold CV, AUC and R^2).
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score

df = pd.read_csv(sys.argv[1])
for c in ("signature", "rasmussen_invariant", "ozsvath_szabo_tau_invariant"):
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["n"] = df["name"].str.extract(r"^(\d+)")[0].astype(int)
df["alt"] = df["alternating"].astype(str).str.strip().eq("Y")
df["qa"] = df["quasi_alternating"].astype(str).str.strip().eq("Y")
df = df.dropna(subset=["signature", "rasmussen_invariant", "slope"]).copy()
print(f"{len(df)} hyperbolic knots with slope, signature and s; by crossing number {df.groupby('n').size().to_dict()}")
sgn = np.sign(np.corrcoef(df.slope, df.signature)[0, 1])
df["slope_c"] = sgn * df.slope
print(f"sign calibration: corr(slope, sigma) = {np.corrcoef(df.slope, df.signature)[0,1]:+.4f}  (slope multiplied by {sgn:+.0f})")
df["delta"] = df.rasmussen_invariant + df.signature          # 0 when s = -sigma
print("defect delta = s + sigma:", df.delta.value_counts().sort_index().to_dict())
print("share delta != 0: all %.3f | alternating %.3f | quasi-alternating non-alt %.3f | other non-alt %.3f" % (
    (df.delta != 0).mean(), (df[df.alt].delta != 0).mean(), (df[df.qa & ~df.alt].delta != 0).mean(), (df[~df.qa & ~df.alt].delta != 0).mean()))

print("\n(2) how well does slope/2 track sigma and -s?")
for name, sub in (("all", df), ("alternating", df[df.alt]), ("non-alternating", df[~df.alt]), ("delta != 0", df[df.delta != 0])):
    a = (sub.slope_c / 2 - sub.signature).abs().mean(); b = (sub.slope_c / 2 + sub.rasmussen_invariant).abs().mean()
    ra = np.corrcoef(sub.slope_c, sub.signature)[0, 1]; rb = np.corrcoef(sub.slope_c, -sub.rasmussen_invariant)[0, 1]
    print(f"  {name:16s} n={len(sub):5d}  MAE vs sigma {a:.3f}  MAE vs -s {b:.3f}   corr(slope,sigma) {ra:.3f}  corr(slope,-s) {rb:.3f}")

print("\n(3) among delta != 0 knots: does slope/2 sit nearer sigma or nearer -s?")
sub = df[df.delta != 0]
near_s = ((sub.slope_c / 2 + sub.rasmussen_invariant).abs() < (sub.slope_c / 2 - sub.signature).abs())
print(f"  closer to -s in {near_s.mean():.3f} of {len(sub)} knots (0.5 = no preference)")
gap = sub.slope_c / 2 - sub.signature
print(f"  corr(delta, slope/2 - sigma) = {np.corrcoef(sub.delta, gap)[0,1]:+.3f} on delta != 0 knots; on all knots {np.corrcoef(df.delta, df.slope_c/2 - df.signature)[0,1]:+.3f}")

print("\n(4) can geometry predict the defect beyond crossing number, sigma and alternation flags?")
geo = ["volume", "lam", "mu_re", "mu_im", "slope_c", "cs", "g1_re", "g1_im", "g2_re", "g2_im", "sym_order"]
base = ["n", "signature"]
nonalt = df[~df.alt].copy()
for target_name, y in (("delta != 0", (nonalt.delta != 0).astype(int)),):
    for fs_name, cols in (("n + sigma", base), ("n + sigma + geometry", base + geo), ("n + sigma + geometry + (slope/2 - sigma)", base + geo + ["gap"])):
        nonalt["gap"] = nonalt.slope_c / 2 - nonalt.signature
        aucs = []
        for rep in range(3):
            oof = np.zeros(len(nonalt))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(nonalt, y):
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06).fit(nonalt.iloc[tr][cols], y.iloc[tr])
                oof[te] = m.predict_proba(nonalt.iloc[te][cols])[:, 1]
            aucs.append(roc_auc_score(y, oof))
        print(f"  non-alternating, target {target_name}: {fs_name:42s} AUC {np.mean(aucs):.3f} +- {np.std(aucs):.3f}  (n={len(nonalt)}, positives {int(y.sum())})")
