"""Independent re-check of the theorem-test headline numbers from the compact table (usage: python -I recheck_theorem_table.py knots_table_theorem_test.csv.gz)."""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
rng = np.random.default_rng(0)


def kappa(p, q):  # same recursion as exp3_kappa.py (Def 4.2 of 2111.15323)
    if p == 0 or q == 0: return 0
    if p < 0: return -kappa(-p, q)
    if q < 0: return -kappa(p, -q)
    if p < q: return kappa(q, p)
    if p > 2 * q: return kappa(p - 2 * q, q) - (1 if q % 2 == 1 else 0)
    if p == 2 * q: return -1
    if p == q: raise ValueError
    return -kappa(q, 2 * q - p) - (1 if q % 2 == 1 else 2)


# 1. stored kappa vs recomputed from stored (p,q)
bad = n = 0
for k in range(1, 6):
    s = df[[f"g{k}_tw_p", f"g{k}_tw_q", f"g{k}_kappa"]].dropna()
    for p, q, kap in s.itertuples(index=False):
        n += 1
        try:
            bad += kappa(int(p), int(q)) != int(kap)
        except ValueError:
            bad += 1
print(f"kappa check: {bad} mismatches of {n}")

# 2. basic calibration
print("corr(slope, sigma) =", round(df.slope.corr(df.signature), 4), " MAE(sigma - slope/2) =", round((df.signature - df.slope / 2).abs().mean(), 3))
base_err = df.signature - df.slope / 2

L = np.stack([df[f"g{k}_re"].to_numpy() for k in range(1, 6)], 1)
LK = np.stack([df[f"g{k}_linking"].to_numpy() for k in range(1, 6)], 1)
KA = np.stack([df[f"g{k}_kappa"].to_numpy() for k in range(1, 6)], 1)
ok_cnt = df.n_geodesics_lt_1p5.to_numpy() <= 5   # all geodesics shorter than 1.5 are stored


def predictor(t, mode="odd", sign=1.0, perm=False):
    mask = (L < t) & ~np.isnan(L)
    odd = (np.abs(LK) % 2 == 1)
    if mode == "odd": sel = mask & odd
    elif mode == "even": sel = mask & ~odd
    elif mode == "all": sel = mask
    if perm:   # shuffle parity labels within each knot among its geodesics shorter than t
        sel = np.zeros_like(mask)
        for i in range(len(df)):
            idx = np.where(mask[i])[0]
            if len(idx):
                par = odd[i, idx].copy(); rng.shuffle(par); sel[i, idx] = par
    corr = np.nansum(np.where(sel, KA, 0.0), 1)
    return df.slope.to_numpy() / 2 - sign * corr


def report(name, rows, t):
    sig = df.signature.to_numpy()
    base = np.abs(sig - df.slope.to_numpy() / 2)
    out = [f"{name:34s} t={t:<5}"]
    for mode, kw in [("theorem (odd)", dict(mode="odd")), ("flipped sign", dict(mode="odd", sign=-1.0)),
                     ("even only", dict(mode="even")), ("all parities", dict(mode="all")), ("shuffled parity", dict(mode="odd", perm=True))]:
        pred = predictor(t, **kw)
        err = np.abs(sig - pred)
        d = (err - base)[rows]
        # exact-right share: even_round(pred) == sig
        er = np.round(pred / 2) * 2
        ex = ((er == sig).astype(float) - (np.round(df.slope.to_numpy() / 4) * 2 == sig).astype(float))[rows]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(300)]
        out.append(f"   {mode:15s} dMAE={d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]  dExact={ex.mean():+.3f}  n={rows.sum()}")
    print("\n".join(out))


odd_short = lambda t: (((L < t) & (np.abs(LK) % 2 == 1)).any(1)) & ok_cnt
any_short = lambda t: (((L < t)).any(1)) & ok_cnt
for t in (0.05, 0.3, 0.5):
    report("enriched: odd geodesic < t", odd_short(t), t)
mode = df["mode"].astype(str)
print("modes:", mode.value_counts().to_dict())

print("\n=== parity test: knots with BOTH parities among geodesics < t (this is where parity can matter) ===")
odd = (np.abs(LK) % 2 == 1)
sig = df.signature.to_numpy(); s2 = df.slope.to_numpy() / 2
base = np.abs(sig - s2)
for t in (0.3, 0.5, 0.75, 1.0):
    m = (L < t) & ~np.isnan(L)
    both = (m & odd).any(1) & (m & ~odd).any(1) & ok_cnt
    res = {}
    for name, kw in [("odd-gated", dict(mode="odd")), ("all (ungated)", dict(mode="all")), ("even-gated", dict(mode="even"))]:
        res[name] = (np.abs(sig - predictor(t, **kw)) - base)[both].mean()
    sh = np.mean([(np.abs(sig - predictor(t, mode="odd", perm=True)) - base)[both].mean() for _ in range(20)])
    print(f"t={t:<5} n={both.sum():5d}  dMAE odd-gated={res['odd-gated']:+.3f}  ungated={res['all (ungated)']:+.3f}  even-gated={res['even-gated']:+.3f}  shuffled-parity(20 draws)={sh:+.3f}")

print("\n=== typical knots (uniform + reduced generators) ===")
un = mode.isin(["uniform", "reduced"]).to_numpy() & ok_cnt
print("n unenriched =", un.sum(), " share with odd geodesic < 0.5:", round((((L < 0.5) & odd).any(1) & un).sum() / un.sum(), 4))
for t in (0.3, 0.5, 0.75, 1.0, 1.5):
    r = []
    for name, kw in [("odd-gated", dict(mode="odd")), ("ungated", dict(mode="all"))]:
        d = (np.abs(sig - predictor(t, **kw)) - base)[un]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(300)]
        ex = ((np.round(predictor(t, **kw) / 2) * 2 == sig).astype(float) - (np.round(s2 / 2) * 2 == sig).astype(float))[un].mean()
        r.append(f"{name}: dMAE={d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] dExact={ex:+.3f}")
    print(f"t={t:<5}  " + "  |  ".join(r))
