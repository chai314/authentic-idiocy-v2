"""E3d: oracle round-2 diagnosis of E3 -- baseline leakage.  Under twisting |lambda| grows like l^2 |k| |mu|, so features |lambda|, cusp volume and
log cusp volume already 'predict' det growth; for odd lk (det bounded) the parity feature must then cancel that => negative odd coefficient.
Test: lambda-free baseline [volume, |mu|, Im mu, |Re mu|] (twist-stable under filling), geodesic classes lk=0 / odd / even!=0 (weights log(tau/length)).
Prediction (deep regime): beta_odd ~ 0, beta_lk0 ~ beta_even!=0 ~ 0.5.  Report OLS coefficients (with SEs), CV R^2 and the OOD split (train<=13, test 14).
Usage: python -I -u e3d_lambda_free.py "<glob>"
"""
import sys, json, glob
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

rows = []
for f in sorted(glob.glob(sys.argv[1])):
    for line in open(f):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("geo") is not None and not r['alt']: rows.append(r)
y = np.log(np.array([r['det'] for r in rows], float)); lev = np.array([r['n'] for r in rows])
print("non-alternating rows:", len(rows))


def feats(tau, lam_free=True, with_n=False):
    X = []; G = []
    for r in rows:
        mu = np.hypot(r['mu_re'], r['mu_im'])
        b = [r['volume'], mu, r['mu_im'], abs(r['mu_re'])] if lam_free else [r['volume'], r['lam'] * r['mu_im'], np.log(r['lam'] * r['mu_im']), r['lam'], r['mu_im'], abs(r['mu_re'])]
        if with_n: b.append(r['n'])
        s0 = so = se = 0.0
        for x in r['geo']:
            if x[0] >= tau: break
            w = np.log(tau / x[0]); lk = x[2]
            if lk == 0: s0 += w
            elif lk % 2: so += w
            else: se += w
        X.append(b); G.append([s0, so, se])
    return np.array(X), np.array(G)


def cv(A, mask=None):
    idx = np.arange(len(y)); pred = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(idx):
        pred[te] = LinearRegression().fit(A[tr], y[tr]).predict(A[te])
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def coef_se(A):
    A1 = np.hstack([np.ones((len(y), 1)), A]); beta, *_ = np.linalg.lstsq(A1, y, rcond=None)
    res = y - A1 @ beta; s2 = (res ** 2).sum() / (len(y) - A1.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(A1.T @ A1)))
    return beta[1:], se[1:]


for lam_free, with_n in ((False, True), (True, False), (True, True)):
    name = ("lambda-INCLUDED baseline" if not lam_free else "lambda-FREE baseline") + (" + crossing number" if with_n else "")
    print(f"\n=== {name} ===")
    for tau in (0.9, 1.2, 1.5):
        X, G = feats(tau, lam_free, with_n); A = np.hstack([X, G])
        b, se = coef_se(A)
        r0 = cv(X); r1 = cv(A)
        tr, te = lev <= 13, lev == 14
        m0 = LinearRegression().fit(X[tr], y[tr]); m1 = LinearRegression().fit(A[tr], y[tr])
        def r2(m, B): p = m.predict(B[te]); return 1 - ((y[te] - p) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
        print(f"tau={tau}: CV R^2 base {r0:.3f} -> +classes {r1:.3f} | OOD(14) base {r2(m0, X):.3f} -> {r2(m1, A):.3f} | beta(lk=0) {b[-3]:+.3f}+-{se[-3]:.3f}  beta(odd) {b[-2]:+.3f}+-{se[-2]:.3f}  beta(even!=0) {b[-1]:+.3f}+-{se[-1]:.3f}")
