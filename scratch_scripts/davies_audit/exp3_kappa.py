"""Exp 3: does the theorem's signature correction kappa(tw(gamma)) explain the short-geodesic gain?

Usage: python -I -u exp3_kappa.py <knot_theory_invariants.csv> <out.json> <n_seeds>

Definitions are taken from Davies, Juhasz, Lackenby, Tomasev (arXiv 2111.15323):
  Def. 1.2  twisting parameter tw(g) = (p, q): coprime integers, p even, q odd and >= 0,
            minimising |cl(g) * p + 2*pi*i*q|; ties -> lexicographically smallest.
            cl(g) is the complex length with Im in (-pi, pi].
  Def. 4.2  kappa(p, q) by the stated recursion, extended by kappa(-p, q) = kappa(p, -q) = -kappa(p, q).
  Thm 1.3   sigma(K) differs from slope(K)/2 - sum_{g in OddGeo(eps/2)} kappa(tw(g)) by <= c4 * vol(K).
Caveat: OddGeo needs the LINKING NUMBER of each short geodesic with K, which the released CSV does
not contain, and eps/2 is far below the length of the shortest geodesic of most knots. We therefore
use kappa~ = kappa(tw(shortest geodesic)) as a heuristic feature, with NO parity gating.
"""
import sys, json
from math import gcd
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score

csv, out_path, n_seeds = sys.argv[1], sys.argv[2], int(sys.argv[3])


def kappa(p, q):
    if p == 0 or q == 0:
        return 0
    if p < 0:
        return -kappa(-p, q)
    if q < 0:
        return -kappa(p, -q)
    if p < q:
        return kappa(q, p)                                   # rule (6)
    if p > 2 * q:
        return kappa(p - 2 * q, q) - (1 if q % 2 == 1 else 0)   # rules (1), (2)
    if p == 2 * q:
        return -1                                            # rule (3)
    if p == q:
        raise ValueError("p == q cannot occur for coprime (even, odd) pairs")
    return -kappa(q, 2 * q - p) - (1 if q % 2 == 1 else 2)   # rules (4), (5)


# sanity: sigma(T(p,q)) = -pq/2 - kappa(p,q); T(3,4) = 8_19 has |signature| 6, T(2,3) trefoil |sigma| 2
assert -(4 * 3) / 2 - kappa(4, 3) == -6, kappa(4, 3)
assert -(2 * 3) / 2 - kappa(2, 3) == -2, kappa(2, 3)       # (2,3): p<q -> kappa(3,2) = -kappa(2,1)-2 = -1 ; -3+1 = -2
assert -(2 * 5) / 2 - kappa(2, 5) == -4, kappa(2, 5)       # T(2,5): |sigma| = 4

df = pd.read_csv(csv, index_col=0)
feat17 = [c for c in df.columns if c != "signature"]
sig = df["signature"].to_numpy()
lam = df["longitudinal_translation"].to_numpy()
mre = df["meridinal_translation_real"].to_numpy()
mim = df["meridinal_translation_imag"].to_numpy()
slope = lam * mre / (mre ** 2 + mim ** 2)
resid = 2 * sig - slope
gid = df.groupby(feat17, sort=False).ngroup().to_numpy()

# twisting parameter of the shortest geodesic, computed once per distinct feature vector
re_cl = df["short_geodesic_real_part"].to_numpy()
im_cl = df["short_geodesic_imag_part"].to_numpy()
im_cl = ((im_cl + np.pi) % (2 * np.pi)) - np.pi            # wrap to [-pi, pi)
cands = [(p, q) for p in range(-60, 61, 2) for q in range(1, 22, 2) if gcd(abs(p), q) == 1]
cp = np.array([c[0] for c in cands], float); cq = np.array([c[1] for c in cands], float)
ckap = np.array([kappa(p, q) for p, q in cands], float)
first = pd.Series(np.arange(len(df))).groupby(gid).first().to_numpy()   # one row per group
tw_idx = np.empty(len(df), dtype=np.int64)
cl = re_cl[first] + 1j * im_cl[first]
best = np.empty(len(first), dtype=np.int64)
for s in range(0, len(first), 4000):
    v = np.abs(cl[s:s + 4000, None] * cp[None, :] + 2j * np.pi * cq[None, :])
    best[s:s + 4000] = v.argmin(1)                          # first minimum = lexicographically smallest
tw_idx[:] = best[gid]
ktilde = ckap[tw_idx]
tw_p, tw_q = cp[tw_idx], cq[tw_idx]
print(f"distinct vectors={len(first)}  tw=(0,1) share of rows={np.mean((tw_p==0)):.3f}")
vals, cnts = np.unique(np.column_stack([tw_p, tw_q, ktilde]), axis=0, return_counts=True)
top = np.argsort(-cnts)[:8]
print("most common (p,q,kappa):", [(tuple(vals[i].astype(int)), int(cnts[i])) for i in top])

# theorem-style target: sigma - slope/2  should be ~ -sum kappa  (up to c4*vol)
tgt = sig - slope / 2
print(f"corr(sigma - slope/2, -kappa~) all rows = {np.corrcoef(tgt, -ktilde)[0,1]:+.4f}   (+kappa~: {np.corrcoef(tgt, ktilde)[0,1]:+.4f})")
qs = np.quantile(re_cl, [0, .1, .25, .5, .75, 1.0])
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (re_cl >= lo) & (re_cl <= hi)
    c = np.corrcoef(tgt[m], -ktilde[m])[0, 1] if ktilde[m].std() > 0 else float("nan")
    print(f"  Re(cl) in [{lo:.2f},{hi:.2f}]  n={m.sum():6d}  corr(sigma-slope/2, -kappa~)={c:+.3f}  mean|kappa~|={np.abs(ktilde[m]).mean():.2f}")

cusp3 = ["longitudinal_translation", "meridinal_translation_real", "meridinal_translation_imag"]
rawgeo = ["short_geodesic_real_part", "short_geodesic_imag_part", "injectivity_radius"]
X = df[feat17].copy()
X["kappa_tilde"] = ktilde
X["tw_p"] = tw_p; X["tw_q"] = tw_q
rng0 = np.random.default_rng(0)


def even_round(v):
    return 2 * np.round(v / 2.0)


sets = {
    "cusp3": cusp3,
    "cusp3 + kappa~": cusp3 + ["kappa_tilde"],
    "cusp3 + kappa~ shuffled (control)": cusp3 + ["kappa_shuf"],
    "cusp3 + (tw_p, tw_q, kappa~)": cusp3 + ["tw_p", "tw_q", "kappa_tilde"],
    "cusp3 + raw short geodesic (Re, Im, inj)": cusp3 + rawgeo,
    "cusp3 + raw + kappa~": cusp3 + rawgeo + ["kappa_tilde"],
}
rows = []
for seed in range(n_seeds):
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(df, groups=gid))
    X["kappa_shuf"] = np.random.default_rng(seed).permutation(ktilde)   # breaks the link to the geodesic
    rec = {"seed": seed}
    for name, cols in sets.items():
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=seed)
        m.fit(X.iloc[tr][cols], resid[tr])
        rh = m.predict(X.iloc[te][cols])
        rec[name] = {"r2_resid": float(r2_score(resid[te], rh)),
                     "acc": float(np.mean(even_round((slope[te] + rh) / 2.0) == sig[te]))}
    rows.append(rec)
    print(f"seed {seed} " + " | ".join(f"{k}: R2={rec[k]['r2_resid']:.3f} acc={rec[k]['acc']:.4f}" for k in sets), flush=True)
    json.dump(rows, open(out_path, "w"), indent=1)

print("\n=== SUMMARY (5 grouped splits, mean +/- sd) ===")
for name in sets:
    r2 = np.array([r[name]["r2_resid"] for r in rows]); ac = np.array([r[name]["acc"] for r in rows])
    print(f"{name:42s} R2(resid) {r2.mean():+.3f} +/- {r2.std(ddof=1):.3f}   acc {ac.mean():.4f} +/- {ac.std(ddof=1):.4f}")
