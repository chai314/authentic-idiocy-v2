"""Which inputs predict the Rasmussen-signature defect (s + sigma != 0) among non-alternating KnotInfo knots?

Usage: python -I -u ki_defect_ablation.py <ki_geom.csv>   (must run in an environment with database_knotinfo, pandas, sklearn)
Feature sets are compared by cross-validated AUC (3 repeats of stratified 5-fold over knots). Also: single-feature AUC,
and the same comparison restricted to 13-crossing knots and to knots up to 12 crossings (no table-level confound).
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

G = pd.read_csv(sys.argv[1])
rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])
num = ["determinant", "three_genus", "braid_index", "bridge_index", "arf_invariant", "turaev_genus"]
K = K[["name"] + num].copy()
for c in num:
    K[c] = pd.to_numeric(K[c], errors="coerce")
df = G.merge(K, on="name", how="left")
for c in ("signature", "rasmussen_invariant"):
    df[c] = pd.to_numeric(df[c], errors="coerce")
df["n"] = df["name"].str.extract(r"^(\d+)")[0].astype(int)
df = df.dropna(subset=["signature", "rasmussen_invariant", "slope"])
df["alt"] = df["alternating"].astype(str).str.strip().eq("Y")
df["slope_c"] = df.slope
df["gap"] = df.slope_c / 2 - df.signature
df["vol_per_n"] = df.volume / df.n
d = df[~df.alt].copy()
d["y"] = ((d.rasmussen_invariant + d.signature) != 0).astype(int)
print(f"non-alternating knots {len(d)}, positives {d.y.sum()} ({d.y.mean():.3f}); coverage of classical columns:",
      {c: round(float(d[c].notna().mean()), 2) for c in num})

CUSP, SHORT = ["lam", "mu_re", "mu_im", "slope_c"], ["g1_re", "g1_im", "g2_re", "g2_im"]
SETS = {
    "n + sigma": ["n", "signature"],
    "n + sigma + determinant": ["n", "signature", "determinant"],
    "n + sigma + det + 3-genus + braid idx + bridge idx": ["n", "signature", "determinant", "three_genus", "braid_index", "bridge_index"],
    "n + sigma + volume": ["n", "signature", "volume"],
    "n + sigma + cusp (lambda, mu, slope)": ["n", "signature"] + CUSP,
    "n + sigma + short geodesics": ["n", "signature"] + SHORT,
    "n + sigma + Chern-Simons": ["n", "signature", "cs"],
    "n + sigma + symmetry order": ["n", "signature", "sym_order"],
    "n + sigma + all geometry": ["n", "signature", "volume", "cs", "sym_order"] + CUSP + SHORT,
    "n + sigma + classical + all geometry": ["n", "signature", "determinant", "three_genus", "braid_index", "bridge_index", "volume", "cs", "sym_order"] + CUSP + SHORT,
}


def cv_auc(frame, cols, reps=3):
    kept = [c for c in cols if frame[c].notna().mean() >= 0.5]
    dropped = [c for c in cols if c not in kept]
    if dropped:
        print(f"    (skipping columns with < 50% coverage here: {dropped})")
    cols = kept
    out = []
    for r in range(reps):
        oof = np.zeros(len(frame))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(frame, frame.y):
            m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05).fit(frame.iloc[tr][cols], frame.y.iloc[tr])
            oof[te] = m.predict_proba(frame.iloc[te][cols])[:, 1]
        out.append(roc_auc_score(frame.y, oof))
    return np.mean(out), np.std(out)


for label, frame in (("all non-alternating knots", d), ("only <= 12 crossings", d[d.n <= 12]), ("only 13 crossings", d[d.n == 13])):
    print(f"\n== {label}: n={len(frame)}, positives={frame.y.sum()}")
    for name, cols in SETS.items():
        a, s = cv_auc(frame, cols)
        print(f"  {name:55s} AUC {a:.3f} +- {s:.3f}")

print("\n== single-feature AUC (non-alternating, sign-free: max(AUC, 1-AUC)), within crossing number 13")
f13 = d[d.n == 13]
for c in ["signature", "determinant", "three_genus", "braid_index", "volume", "vol_per_n", "cs", "sym_order", "lam", "mu_re", "mu_im", "slope_c", "gap", "g1_re", "g1_im", "g2_re", "cusp_vol"]:
    if c not in f13: continue
    v = f13[[c, "y"]].dropna()
    if len(v) < 50 or v.y.nunique() < 2:
        print(f"  {c:10s} skipped (n={len(v)})"); continue
    a = roc_auc_score(v.y, v[c]); print(f"  {c:10s} {max(a, 1 - a):.3f}  (n={len(v)})")
