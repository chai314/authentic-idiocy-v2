"""Independent check of claims about the DeepMind knot-signature CSV.

Usage: python -I verify_davies.py <csv_path> <mode>
  mode = fast  : duplicates, slope rule, gradient boosting (grouped splits, 5 seeds)
  mode = mlp   : 3x300 sigmoid MLP (paper-like) on 17 and 3 features (grouped splits, 2 seeds)
"""
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

path, mode = sys.argv[1], sys.argv[2]
df = pd.read_csv(path, index_col=0)
y = df["signature"].to_numpy()
X = df.drop(columns=["signature"])
feat17 = list(X.columns)
feat3 = ["longitudinal_translation", "meridinal_translation_real", "meridinal_translation_imag"]

# natural slope = Re(lambda / mu), mu = re + i*im
lam = df["longitudinal_translation"].to_numpy()
mre = df["meridinal_translation_real"].to_numpy()
mim = df["meridinal_translation_imag"].to_numpy()
slope = lam * mre / (mre**2 + mim**2)

# group id = identical 17-feature vector
gid = X.groupby(feat17, sort=False).ngroup().to_numpy()
ngroups = len(np.unique(gid))
print(f"rows={len(df)}  distinct feature vectors={ngroups}  classes={sorted(set(y))}")
# label consistency among duplicates
cons = pd.DataFrame({"g": gid, "y": y}).groupby("g")["y"].nunique()
print(f"groups with >1 distinct signature: {(cons > 1).sum()}")
print(f"signature parity: all even = {bool((y % 2 == 0).all())}")
print(f"corr(slope, 2*sig) = {np.corrcoef(slope, 2*y)[0,1]:.4f}  corr(slope, sig) = {np.corrcoef(slope, y)[0,1]:.4f}")

# row-level duplicate leakage under a notebook-like 75/12.5/12.5 random row split
rng = np.random.default_rng(2)
perm = rng.permutation(len(df))
ntr = int(0.75 * len(df)); nte_start = int(0.875 * len(df))
tr, te = perm[:ntr], perm[nte_start:]
trg = set(gid[tr])
print(f"row-level split: {np.mean([g in trg for g in gid[te]]):.3f} of test rows have an exact duplicate in train")


def even_round(v):
    return 2 * np.round(v / 2.0)


def acc(pred, true):
    return float(np.mean(pred == true))


def fit_scale(sl, yy):
    best_a, best = None, -1
    for a in np.linspace(0.30, 0.60, 301):
        s = acc(even_round(a * sl), yy)
        if s > best:
            best_a, best = a, s
    return best_a, best


def splits(seed):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    return next(gss.split(X, y, groups=gid))


if mode == "fast":
    res = {"slope/2 (uncalibrated)": [], "a*slope calibrated": [], "HGB 17 feat": [], "HGB 3 feat": [], "a": []}
    for seed in range(3):
        tri, tei = splits(seed)
        res["slope/2 (uncalibrated)"].append(acc(even_round(slope[tei] / 2.0), y[tei]))
        a, _ = fit_scale(slope[tri], y[tri])
        res["a"].append(a)
        res["a*slope calibrated"].append(acc(even_round(a * slope[tei]), y[tei]))
        for name, cols in (("HGB 17 feat", feat17), ("HGB 3 feat", feat3)):
            m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.15, early_stopping=False, random_state=seed)
            m.fit(X.iloc[tri][cols], y[tri])
            res[name].append(acc(m.predict(X.iloc[tei][cols]), y[tei]))
    print("\nGrouped (duplicate-free) split, 75/25, 3 seeds:")
    for k, v in res.items():
        print(f"  {k:26s} mean={np.mean(v):.4f}  sd={np.std(v):.4f}  runs={[round(x,4) for x in v]}")
else:
    for seed in range(2):
        tri, tei = splits(seed)
        for name, cols in (("MLP 17 feat", feat17), ("MLP 3 feat", feat3)):
            sc = StandardScaler().fit(X.iloc[tri][cols])  # train statistics only
            m = MLPClassifier(hidden_layer_sizes=(300, 300, 300), activation="logistic",
                              solver="adam", learning_rate_init=1e-3, batch_size=64,
                              early_stopping=True, validation_fraction=0.1667,
                              n_iter_no_change=10, max_iter=60, random_state=seed)
            m.fit(sc.transform(X.iloc[tri][cols]), y[tri])
            p = m.predict(sc.transform(X.iloc[tei][cols]))
            print(f"seed {seed}  {name}: test acc = {acc(p, y[tei]):.4f}  (epochs run={m.n_iter_})", flush=True)
