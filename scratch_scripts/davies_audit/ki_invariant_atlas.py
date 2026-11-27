"""Atlas probe: which knot invariants does hyperbolic geometry predict, beyond what the crossing number already says?

Usage: python -I -u ki_invariant_atlas.py <ki_geom.csv>   (needs database_knotinfo, pandas, sklearn)
For every KnotInfo target with enough labels (hyperbolic knots <= 13 crossings) compare cross-validated skill of
  baseline   crossing number only
  geometry   volume, cusp (lambda, mu, slope), Chern-Simons, short geodesics, symmetry order  (NO crossing number)
  both       baseline + geometry
Numeric targets: R^2 (5-fold CV, 3 repeats). Binary targets: AUC. Knot-level folds. The point is the GAP between 'both' and
'baseline' (what geometry adds) and between 'geometry' and 'baseline' (what geometry alone knows).
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score, roc_auc_score

G = pd.read_csv(sys.argv[1])
rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])
numeric = ["signature", "rasmussen_invariant", "ozsvath_szabo_tau_invariant", "three_genus", "smooth_four_genus", "braid_index",
           "bridge_index", "unknotting_number", "determinant", "turaev_genus", "arf_invariant", "crosscap_number", "crossing_number"]
binary = ["alternating", "quasi_alternating", "fibered", "positive", "strongly_quasipositive", "quasipositive", "ribbon", "adequate", "l_space"]
K = K[["name"] + numeric[:-1] + binary].copy()
for c in numeric[:-1]:
    K[c] = pd.to_numeric(K[c], errors="coerce")
df = G[["name", "volume", "lam", "mu_re", "mu_im", "slope", "cs", "g1_re", "g1_im", "g2_re", "g2_im", "sym_order"]].merge(K, on="name", how="left")
df["n"] = df["name"].str.extract(r"^(\d+)")[0].astype(int)
df["crossing_number"] = df["n"]
GEO = ["volume", "lam", "mu_re", "mu_im", "slope", "cs", "g1_re", "g1_im", "g2_re", "g2_im", "sym_order"]
print(f"{len(df)} hyperbolic knots; crossing counts {df.n.value_counts().sort_index().to_dict()}\n")


def cv(X, y, task, reps=3):
    scores = []
    for r in range(reps):
        oof = np.zeros(len(y))
        splitter = StratifiedKFold(5, shuffle=True, random_state=r).split(X, y) if task == "bin" else KFold(5, shuffle=True, random_state=r).split(X)
        for tr, te in splitter:
            if task == "bin":
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06).fit(X.iloc[tr], y.iloc[tr]); oof[te] = m.predict_proba(X.iloc[te])[:, 1]
            else:
                m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06).fit(X.iloc[tr], y.iloc[tr]); oof[te] = m.predict(X.iloc[te])
        scores.append(roc_auc_score(y, oof) if task == "bin" else r2_score(y, oof))
    return float(np.mean(scores))


out = []
for t in numeric + binary:
    task = "bin" if t in binary else "num"
    d = df.copy()
    if task == "bin":
        d[t] = d[t].astype(str).str.strip().map({"Y": 1, "N": 0})
    d = d.dropna(subset=[t])
    if len(d) < 1500 or d[t].nunique() < 2 or (task == "bin" and min(d[t].mean(), 1 - d[t].mean()) < 0.03):
        out.append((t, task, len(d), None, None, None)); continue
    if t == "crossing_number":
        base = None
    y = d[t].astype(float)
    b = cv(d[["n"]], y, task) if t != "crossing_number" else np.nan
    g = cv(d[GEO], y, task)
    both = cv(d[["n"] + GEO], y, task) if t != "crossing_number" else np.nan
    out.append((t, task, len(d), b, g, both))
    print(f"{t:28s} {task} n={len(d):5d}  crossing-number only {b:6.3f} | geometry only {g:6.3f} | both {both:6.3f} | geometry adds {both-b:+.3f}", flush=True)
for t, task, n, b, g, both in out:
    if b is None: print(f"{t:28s} skipped (labels {n})")
