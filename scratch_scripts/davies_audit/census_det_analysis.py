"""Complete-census test: does cusp geometry predict the determinant (and alternation) beyond volume, and does it extrapolate in crossing number?

Usage: python -I -u census_det_analysis.py <dir with census_nonalt_{11,12,13,14}.csv> <dir with surv_{11..14}.txt>
Knot set: every hyperbolic prime knot with crossing number 11..14 (Burton's census counts; the extraction takes one minimal diagram per
knot id, label 0 of the survivor files). Alternating flag: Jones span of the minimal diagram equals its crossing number
(Menasco-Thistlethwaite / Kauffman-Murasugi). Features: volume, lambda, |mu_x|, mu_y (cusp translations of the knot's own meridian and
longitude). Targets: log det (R^2), alternating (AUC). Splits: knot-level 5-fold CV inside each level, and extrapolation (train 11-13, test 14).
Needs regina, pandas, sklearn.
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diagram_simplify"))
from classical_features import jones_span_dev
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import r2_score, roc_auc_score

cdir, sdir = sys.argv[1], sys.argv[2]
LEVELS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "11,12,13,14").split(",")]
TOP = max(LEVELS)
frames = []
for n in LEVELS:
    G = pd.read_csv(os.path.join(cdir, f"census_nonalt_{n}.csv"))
    first = {}
    for line in open(os.path.join(sdir, f"surv_{n}.txt")):
        t = line.split()
        if t[0] == "0" and t[3] not in first:
            nn = int(t[2]); v = list(map(int, t[4:4 + 4 * nn])); first[t[3]] = [tuple(v[4 * i:4 * i + 4]) for i in range(nn)]
    G["jdev"] = [jones_span_dev(first[k]) for k in G.knot_id]
    G["alt"] = (G.jdev.abs() < 1e-9).astype(int)
    frames.append(G)
D = pd.concat(frames, ignore_index=True)
D = D[D.det > 0].copy(); D["logdet"] = np.log(D.det); D["abs_mu_re"] = D.mu_re.abs()
print(D.groupby("n").agg(knots=("alt", "size"), alternating=("alt", "sum")).T.to_string())
print("(published counts: alternating 367/1288/4878/19536, non-alternating 185/888/5110/27436 at 11/12/13/14)\n")
SETS = {"volume": ["volume"], "volume + cusp (lam,|mu_x|,mu_y)": ["volume", "lam", "abs_mu_re", "mu_im"]}
mkr = lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06)
mkc = lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06)


def cv_r2(sub, cols):
    return r2_score(sub.logdet, cross_val_predict(mkr(), sub[cols], sub.logdet, cv=KFold(5, shuffle=True, random_state=0)))


print("== log det: knot-level 5-fold CV R^2 inside each stratum")
for lab, sub in (("level 11-14 all", D), ("alternating", D[D.alt == 1]), ("non-alternating", D[D.alt == 0])):
    print(f"  {lab:18s} n={len(sub):6d} | " + " | ".join(f"{k}: {cv_r2(sub, c):.3f}" for k, c in SETS.items()))
for n in LEVELS:
    sub = D[(D.n == n) & (D.alt == 0)]
    print(f"  non-alt, level {n:2d}   n={len(sub):6d} | " + " | ".join(f"{k}: {cv_r2(sub, c):.3f}" for k, c in SETS.items()))

print(f"\n== extrapolation: train on levels {LEVELS[0]}-{TOP-1}, test on level {TOP} (R^2 of log det)")
tr, te = D[D.n < TOP], D[D.n == TOP]
for lab, mt, me in (("all knots", tr, te), ("non-alternating", tr[tr.alt == 0], te[te.alt == 0]), ("alternating", tr[tr.alt == 1], te[te.alt == 1])):
    print(f"  {lab:16s} train {len(mt):5d} test {len(me):6d} | " + " | ".join(f"{k}: {r2_score(me.logdet, mkr().fit(mt[c], mt.logdet).predict(me[c])):.3f}" for k, c in SETS.items()))

print("\n== alternating vs non-alternating: AUC (CV inside all levels) and extrapolation (train below top level -> top level)")
for k, c in SETS.items():
    cvauc = roc_auc_score(D.alt, cross_val_predict(mkc(), D[c], D.alt, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1])
    ex = roc_auc_score(te.alt, mkc().fit(tr[c], tr.alt).predict_proba(te[c])[:, 1])
    print(f"  {k:36s} CV AUC {cvauc:.3f} | extrapolate to top level AUC {ex:.3f}")
