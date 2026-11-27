"""E3 analysis: does the parity of the linking number of short geodesics predict the determinant of census knots?

Prediction (from the twisting law): a short geodesic of length l with EVEN linking number (0 included) with K multiplies det
by about c * l^(-1/2); an ODD one does not (it feeds the signature instead, Davies et al.).
  => in  log det = f(volume, cusp) + b_e * S_even + b_o * S_odd,  S = sum over short geodesics of log(tau / l),
     expect b_e ~ 0.5 (per log(1/l)), b_o ~ 0.
Usage: python -I -u e3_analysis.py <glob of jsonl files>
"""
import sys, json, glob
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

rows = []
for f in sorted(glob.glob(sys.argv[1])):
    for line in open(f):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("geo") is not None: rows.append(r)
print("rows with geodesic data:", len(rows), "| non-alt:", sum(1 for r in rows if not r['alt']))
rng = np.random.default_rng(0)

TAUS = [0.6, 0.9, 1.2, 1.5]


GLOBAL_PARITY = None


def feats(r, shuffle_parity=False):
    g = [x for x in r['geo']]
    base = [r['volume'], r['lam'] * r['mu_im'], np.log(r['lam'] * r['mu_im']), r['lam'], r['mu_im'], abs(r['mu_re']), r['n']]
    f = {}
    for tau in TAUS:
        se = so = ne = no = 0.0; ze = 0.0
        lks = [x[2] for x in g if x[0] < tau]
        if shuffle_parity and lks: lks = [GLOBAL_PARITY[(r['i'], j)] for j in range(len(lks))]
        ls = [x[0] for x in g if x[0] < tau]
        for l, lk in zip(ls, lks):
            w = np.log(tau / l)
            if lk % 2 == 0:
                se += w; ne += 1
                if lk == 0: ze += w
            else:
                so += w; no += 1
        f[tau] = (se, so, ne, no, ze)
    return base, f


def make_global_shuffle():
    keys = []; vals = []
    for r in rows:
        for j, x in enumerate(r['geo']):
            keys.append((r['i'], j)); vals.append(x[2])
    perm = rng.permutation(len(vals))
    return {k: vals[p] for k, p in zip(keys, perm)}


def table(shuffle=False):
    B = []; F = {t: [] for t in TAUS}
    for r in rows:
        b, f = feats(r, shuffle); B.append(b)
        for t in TAUS: F[t].append(f[t])
    return np.array(B), {t: np.array(v) for t, v in F.items()}


GLOBAL_PARITY = make_global_shuffle()
y = np.log(np.array([r['det'] for r in rows], float))
nonalt = np.array([not r['alt'] for r in rows])
B, F = table(); Bs, Fs = table(shuffle=True)


def cv_r2(X, y, model="ols", mask=None, seed=0):
    idx = np.where(mask)[0] if mask is not None else np.arange(len(y))
    pred = np.zeros(len(idx))
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(idx):
        m = LinearRegression() if model == "ols" else HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06)
        m.fit(X[idx[tr]], y[idx[tr]]); pred[te] = m.predict(X[idx[te]])
    yy = y[idx]
    return 1 - ((yy - pred) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()


for name, mask in (("non-alternating", nonalt), ("alternating", ~nonalt), ("all", np.ones(len(y), bool))):
    print(f"\n=== {name} (n={mask.sum()}) : 5-fold CV R^2 of log det ===")
    for model in ("ols", "hgb"):
        if model == "hgb" and name != "non-alternating": continue
        r0 = cv_r2(B, y, model, mask)
        line = f"{model}: base {r0:.3f}"
        for tau in (TAUS if model == "ols" else (1.2, 1.5)):
            Xe = np.hstack([B, F[tau][:, :2]])                       # S_even, S_odd
            Xc = np.hstack([B, F[tau]])                              # + counts and the lk=0 part
            Xs = np.hstack([B, Fs[tau][:, :2]])                      # globally parity-shuffled placebo
            Xt = np.hstack([B, (F[tau][:, 0] + F[tau][:, 1])[:, None]])  # parity-blind: total short-geodesic weight
            Xe1 = np.hstack([B, F[tau][:, :1]]); Xo1 = np.hstack([B, F[tau][:, 1:2]])
            line += f" | tau={tau}: +even {cv_r2(Xe1, y, model, mask):.3f} +odd {cv_r2(Xo1, y, model, mask):.3f} +both {cv_r2(Xe, y, model, mask):.3f} +all {cv_r2(Xc, y, model, mask):.3f} total(parity-blind) {cv_r2(Xt, y, model, mask):.3f} shuffled(global) {cv_r2(Xs, y, model, mask):.3f}"
        print(line)

print("\n=== OLS coefficients (non-alternating; prediction: b_even ~ 0.5, b_odd ~ 0) ===")
for tau in TAUS:
    X = np.hstack([B, F[tau][:, :2]])[nonalt]; m = LinearRegression().fit(X, y[nonalt])
    res = y[nonalt] - m.predict(X); n, k = X.shape; s2 = (res ** 2).sum() / (n - k - 1)
    Xd = np.hstack([np.ones((n, 1)), X]); cov = s2 * np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(cov))
    print(f"tau={tau}: b_even = {m.coef_[-2]:.3f} +- {se[-2]:.3f}   b_odd = {m.coef_[-1]:.3f} +- {se[-1]:.3f}   (share of knots with an even short geodesic: {(F[tau][nonalt][:,2]>0).mean():.3f}, odd: {(F[tau][nonalt][:,3]>0).mean():.3f})")

print("\n=== subset with at least one short geodesic (tau=1.2) ===")
sub = nonalt & ((F[1.2][:, 2] + F[1.2][:, 3]) > 0)
print("n =", sub.sum(), "| base", round(cv_r2(B, y, 'ols', sub), 3), "| +both", round(cv_r2(np.hstack([B, F[1.2][:, :2]]), y, 'ols', sub), 3), "| shuffled", round(cv_r2(np.hstack([B, Fs[1.2][:, :2]]), y, 'ols', sub), 3))
