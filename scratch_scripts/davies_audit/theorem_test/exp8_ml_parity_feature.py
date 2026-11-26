"""Exp 8: does linking-number parity add information that the released file's features cannot see?

Usage: python -I -u exp8_ml_parity_feature.py <knots_table_theorem_test.csv.gz> <out.json> [repeats]

Data: the 21,119 fresh SnapPy knots of exp 7 (all distinct up to mirror image, so no duplicate leakage).
Model: HistGradientBoostingRegressor on the residual y = sigma - slope/2 (as in exp 2), prediction rounded to the
nearest EVEN integer (signature of a knot is even), 5-fold cross-validation over knots, `repeats` repetitions.
Feature sets (every set contains BASE = lambda, Re mu, Im mu, volume, Re/Im of the shortest geodesic < 1.5, i.e. the
released file's information that is computable on fresh knots):
  A  BASE
  B  BASE + odd-gated theorem sum  S_odd(t)  = sum over geodesics with len < t and ODD linking number of kappa(tw),  t in {0.3,0.5,1.0,1.5}
  C  BASE + ungated sum            S_all(t)  (same, ignoring linking numbers: a feature the released file could in principle provide)
  D  BASE + parity-shuffled sum: S_odd(t) with parity labels permuted among each knot's geodesics (control)
  E  BASE + kappa of the shortest geodesic only (no parity, no sum)  [the heuristic of exp 3]
  F  BASE + kappa permuted across knots, odd-gated (control: right marginal, wrong link to the knot)
  G  BASE + per-geodesic (len, linking parity, kappa) for the 5 shortest geodesics (upper bound for this information)
Metrics: exactly-right share (rounded prediction == sigma) and MAE of sigma, overall and on strata:
  all knots, unenriched generators (uniform + reduced words), knots with an odd geodesic < 0.5.
Paired differences with bootstrap intervals over knots are computed against A, averaged over repeats.
"""
import sys, json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

csv, out_path = sys.argv[1], sys.argv[2]
repeats = int(sys.argv[3]) if len(sys.argv) > 3 else 3
df = pd.read_csv(csv)
n = len(df)
rng = np.random.default_rng(0)

sig = df.signature.to_numpy().astype(float)
s2 = df.slope.to_numpy() / 2
y = sig - s2
L = np.stack([df[f"g{k}_re"] for k in range(1, 6)], 1).astype(float)
LK = np.stack([df[f"g{k}_linking"] for k in range(1, 6)], 1).astype(float)
KA = np.stack([df[f"g{k}_kappa"] for k in range(1, 6)], 1).astype(float)
valid = ~np.isnan(L)
odd = valid & (np.abs(np.nan_to_num(LK)) % 2 == 1)
ok_cnt = df.n_geodesics_lt_1p5.to_numpy() <= 5

BASE = np.column_stack([df.lambda_, df.mu_re, df.mu_im, df.volume, L[:, 0], df.g1_im.astype(float)])
TS = (0.3, 0.5, 1.0, 1.5)


def sums(par):
    cols = []
    for t in TS:
        sel = valid & (L < t) & par
        cols.append(np.where(sel, np.nan_to_num(KA), 0.0).sum(1))
    return np.column_stack(cols)


S_odd, S_all = sums(odd), sums(valid)
# parity shuffled within each knot among its stored geodesics
par_sh = odd.copy()
for i in range(n):
    idx = np.where(valid[i])[0]
    if len(idx) > 1:
        par_sh[i, idx] = rng.permutation(odd[i, idx])
S_shuf = sums(par_sh)
# kappa permuted across knots (odd-gated), keeping which geodesics are odd/short but scrambling kappa values
perm_ka = KA.copy()
flat = np.where(valid.ravel())[0]
vals = perm_ka.ravel()[flat].copy(); rng.shuffle(vals); tmp = perm_ka.ravel(); tmp[flat] = vals; perm_ka = tmp.reshape(KA.shape)
S_perm = np.column_stack([np.where(valid & (L < t) & odd, np.nan_to_num(perm_ka), 0.0).sum(1) for t in TS])
k1 = np.where(valid[:, 0], KA[:, 0], np.nan)[:, None]
G_feat = np.column_stack([np.column_stack([L[:, k], odd[:, k].astype(float) * valid[:, k] + np.where(valid[:, k], 0, np.nan), KA[:, k]]) for k in range(5)])

SETS = {"A base": BASE, "B base+odd-gated sums": np.hstack([BASE, S_odd]), "C base+ungated sums": np.hstack([BASE, S_all]),
        "D base+parity-shuffled sums": np.hstack([BASE, S_shuf]), "E base+kappa(shortest)": np.hstack([BASE, k1]),
        "F base+kappa-permuted odd sums": np.hstack([BASE, S_perm]), "G base+per-geodesic (len,parity,kappa)": np.hstack([BASE, G_feat])}

strata = {"all knots": np.ones(n, bool),
          "unenriched (uniform+reduced)": df["mode"].isin(["uniform", "reduced"]).to_numpy(),
          "has odd geodesic < 0.5": (odd & (L < 0.5)).any(1)}


def even_round(v):
    return np.round(v / 2.0) * 2.0


oof = {k: np.zeros((repeats, n)) for k in SETS}
for r in range(repeats):
    for tr, te in KFold(5, shuffle=True, random_state=100 + r).split(np.arange(n)):
        for name, X in SETS.items():
            m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=r)
            m.fit(X[tr], y[tr])
            oof[name][r, te] = m.predict(X[te])
    print(f"repeat {r} done", flush=True)

res = {}
for sname, mask in strata.items():
    res[sname] = {"n": int(mask.sum())}
    exact, mae = {}, {}
    for name in SETS:
        pred = s2 + oof[name]                       # (repeats, n)
        exact[name] = (even_round(pred) == sig).astype(float)   # (repeats, n)
        mae[name] = np.abs(pred - sig)
    for name in SETS:
        d_ex = (exact[name] - exact["A base"])[:, mask].mean(0)  # per-knot, mean over repeats
        d_mae = (mae[name] - mae["A base"])[:, mask].mean(0)
        idx = np.where(mask)[0]
        bs_ex = [d_ex[rng.integers(0, len(d_ex), len(d_ex))].mean() for _ in range(500)]
        bs_mae = [d_mae[rng.integers(0, len(d_mae), len(d_mae))].mean() for _ in range(500)]
        res[sname][name] = {"exact": float(exact[name][:, mask].mean()), "mae": float(mae[name][:, mask].mean()),
                            "d_exact": float(d_ex.mean()), "d_exact_ci": [float(np.percentile(bs_ex, 2.5)), float(np.percentile(bs_ex, 97.5))],
                            "d_mae": float(d_mae.mean()), "d_mae_ci": [float(np.percentile(bs_mae, 2.5)), float(np.percentile(bs_mae, 97.5))]}
        print(f"{sname:30s} {name:40s} exact={res[sname][name]['exact']:.4f} d_exact={d_ex.mean():+.4f} [{np.percentile(bs_ex,2.5):+.4f},{np.percentile(bs_ex,97.5):+.4f}]"
              f"  mae={res[sname][name]['mae']:.3f} d_mae={d_mae.mean():+.3f}", flush=True)
json.dump(res, open(out_path, "w"), indent=1)
