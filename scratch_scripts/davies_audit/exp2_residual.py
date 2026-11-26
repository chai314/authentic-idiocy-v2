"""Exp 2: which feature groups explain the residual 2*sigma - slope beyond the natural slope?

Usage: python -I -u exp2_residual.py <knot_theory_invariants.csv> <out.json> <n_seeds>

For each grouped split (no duplicate leakage) and each feature set we fit a gradient-boosted
REGRESSOR for r = 2*sigma - slope on the training groups, then predict
sigma_hat = even_round((slope + r_hat) / 2) on the test groups. We report
 - R^2 of r on the test set,
 - the accuracy of sigma_hat,
 - for reference: rule1 (a*slope rounded to even) and the 17-feature network from exp1.
Feature sets: cusp3 = (longitudinal, Re mu, Im mu); cusp3 + one extra group; all 17.
"""
import sys, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score

csv, out_path, n_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])
df = pd.read_csv(csv, index_col=0)
feat17 = [c for c in df.columns if c != "signature"]
sig = df["signature"].to_numpy()
lam = df["longitudinal_translation"].to_numpy()
mre = df["meridinal_translation_real"].to_numpy()
mim = df["meridinal_translation_imag"].to_numpy()
slope = lam * mre / (mre ** 2 + mim ** 2)
resid = 2 * sig - slope
gid = df.groupby(feat17, sort=False).ngroup().to_numpy()

cusp3 = ["longitudinal_translation", "meridinal_translation_real", "meridinal_translation_imag"]
groups = {
    "short_geodesic+inj": ["short_geodesic_real_part", "short_geodesic_imag_part", "injectivity_radius"],
    "torsion_degrees": ["hyperbolic_adjoint_torsion_degree", "hyperbolic_torsion_degree"],
    "chern_simons": ["chern_simons"],
    "cusp_volume": ["cusp_volume"],
    "volume": ["volume"],
    "symmetry": [c for c in feat17 if c.startswith("Symmetry")],
}
sets = {"cusp3 only": cusp3}
for k, v in groups.items():
    sets[f"cusp3 + {k}"] = cusp3 + v
sets["non-cusp 14 only"] = [c for c in feat17 if c not in cusp3]
sets["all 17"] = feat17


def even_round(v):
    return 2 * np.round(v / 2.0)


rows = []
for seed in range(n_seeds):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(df, groups=gid))
    a = max((np.mean(even_round(a_ * slope[tr]) == sig[tr]), a_) for a_ in np.linspace(0.3, 0.6, 301))[1]
    rec = {"seed": seed, "rule1": float(np.mean(even_round(a * slope[te]) == sig[te])),
           "var_resid_test": float(np.var(resid[te]))}
    for name, cols in sets.items():
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=seed)
        m.fit(df.iloc[tr][cols], resid[tr])
        rh = m.predict(df.iloc[te][cols])
        pred = even_round((slope[te] + rh) / 2.0)
        rec[name] = {"r2_resid": float(r2_score(resid[te], rh)), "acc": float(np.mean(pred == sig[te]))}
    rows.append(rec)
    print(f"seed {seed}: rule1={rec['rule1']:.4f}  " + "  ".join(f"[{k}] R2={rec[k]['r2_resid']:.3f} acc={rec[k]['acc']:.4f}" for k in sets), flush=True)
    json.dump(rows, open(out_path, "w"), indent=1)

print("\n=== SUMMARY over", n_seeds, "grouped splits (mean +/- sd) ===")
print(f"{'rule1 (calibrated slope)':34s} acc {np.mean([r['rule1'] for r in rows]):.4f} +/- {np.std([r['rule1'] for r in rows], ddof=1):.4f}")
for name in sets:
    r2 = np.array([r[name]["r2_resid"] for r in rows]); ac = np.array([r[name]["acc"] for r in rows])
    print(f"{name:34s} R2(resid) {r2.mean():+.3f} +/- {r2.std(ddof=1):.3f}   acc {ac.mean():.4f} +/- {ac.std(ddof=1):.4f}")
