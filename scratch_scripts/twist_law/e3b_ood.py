"""E3b: out-of-distribution test of the parity features.  Train on census levels <= 13, test on level 14 (non-alternating),
with bootstrap CIs for the R^2 gain of the parity-split features over (a) the base model, (b) the parity-blind total, (c) a global parity shuffle.

Usage: python -I -u e3b_ood.py "<glob of jsonl>" [tau]
"""
import sys, json, glob
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

tau = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
rows = []
for f in sorted(glob.glob(sys.argv[1])):
    for line in open(f):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("geo") is not None and not r['alt']: rows.append(r)
rng = np.random.default_rng(1)
allpar = [x[2] for r in rows for x in r['geo']]
perm = list(rng.permutation(len(allpar))); par_sh = {}; k = 0
for ri, r in enumerate(rows):
    for j, x in enumerate(r['geo']): par_sh[(ri, j)] = allpar[perm[k]]; k += 1


def build(shuffle=False):
    B = []; F = []
    for ri, r in enumerate(rows):
        B.append([r['volume'], r['lam'] * r['mu_im'], np.log(r['lam'] * r['mu_im']), r['lam'], r['mu_im'], abs(r['mu_re'])])  # NB: no crossing number
        se = so = 0.0
        for j, x in enumerate(r['geo']):
            if x[0] >= tau: break
            lk = par_sh[(ri, j)] if shuffle else x[2]; w = np.log(tau / x[0])
            if lk % 2 == 0: se += w
            else: so += w
        F.append([se, so])
    return np.array(B), np.array(F)


B, F = build(); _, Fs = build(True)
y = np.log(np.array([r['det'] for r in rows], float)); lev = np.array([r['n'] for r in rows])
tr, te = lev <= 13, lev == 14
print(f"non-alt rows: {len(rows)}; train (<=13): {tr.sum()}, test (14): {te.sum()}; tau={tau}; base features exclude crossing number")


def fit_pred(X, model):
    m = LinearRegression() if model == "ols" else HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0)
    m.fit(X[tr], y[tr]); return m.predict(X[te])


def r2(yt, p): return 1 - ((yt - p) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()


variants = {"base": B, "+even only": np.hstack([B, F[:, :1]]), "+odd only": np.hstack([B, F[:, 1:]]), "+parity-split (even,odd)": np.hstack([B, F]),
            "+parity-blind total": np.hstack([B, F.sum(1, keepdims=True)]), "+global parity shuffle": np.hstack([B, Fs])}
yt = y[te]; n = len(yt)
for model in ("ols", "hgb"):
    P = {k: fit_pred(X, model) for k, X in variants.items()}
    print(f"\n[{model}] test R^2 on level-14 non-alternating knots (trained on levels <= 13)")
    for k, p in P.items(): print(f"   {k:28s} {r2(yt, p):.3f}")
    bs = {"split - base": [], "split - blind": [], "split - shuffle": []}
    for _ in range(1000):
        i = rng.integers(0, n, n)
        a = r2(yt[i], P["+parity-split (even,odd)"][i])
        bs["split - base"].append(a - r2(yt[i], P["base"][i])); bs["split - blind"].append(a - r2(yt[i], P["+parity-blind total"][i]))
        bs["split - shuffle"].append(a - r2(yt[i], P["+global parity shuffle"][i]))
    for k, v in bs.items(): print(f"   delta R^2 {k:16s} = {np.mean(v):+.3f}  95% CI [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]")
m = LinearRegression().fit(variants["+parity-split (even,odd)"][tr], y[tr]); print("\nOLS coefficients on (even, odd):", m.coef_[-2:].round(3))
