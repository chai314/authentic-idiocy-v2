"""E3c: transfer from census knots to designed twist families.
Train log det ~ [base + parity-split short-geodesic features] on census non-alternating knots (E3 extraction),
test on K_m = closure(base * FT_l^(eps m)) (random hyperbolic bases, l=2..6, m=3..14, both twist directions).
Reports test R^2 for base / parity-split / parity-blind / global-shuffle, overall and for even-l and odd-l families separately.
Usage: python -I -u e3c_transfer.py "<census jsonl glob>" <n_families> <seed> <out.json> [tau]
"""
import sys, json, glob, random
import numpy as np
import snappy
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist, is_knot, torsion_table
from e3_features import geo_from_manifold
from e2_core_length import positive
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

glob_pat, nfam, seed, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
tau = float(sys.argv[5]) if len(sys.argv) > 5 else 1.5
rng = random.Random(seed)
fams = []
while len(fams) < nfam:
    l = rng.choice([2, 3, 4, 5, 6]); n = rng.choice([max(l, 4), max(l, 5), max(l, 6)])
    base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 4, n + 9))]
    if is_knot(base, n): fams.append((base, n, l, rng.choice([1, -1])))
test = []
for fi, (base, n, l, eps) in enumerate(fams):
    T, _, _ = torsion_table(base, n, l, eps, 2, 14)
    for m in range(3, 11):
        Lk = snappy.Link(braid_closure=base + full_twist(l, eps) * m); M = Lk.exterior()
        M.simplify()
        if not positive(M) or float(M.volume()) < 2.0: continue
        try: tr = M.cusp_translations()[0]; mu, lam = complex(tr[0]), complex(tr[1])
        except Exception: continue
        try: geo, st = geo_from_manifold(M, 1.5)
        except Exception: continue
        if geo is None: continue
        test.append({"fam": fi, "l": l, "eps": eps, "m": m, "det": int(round(T[m])), "volume": float(M.volume()), "lam": abs(lam), "mu_im": abs(mu.imag), "mu_re": mu.real, "geo": geo})
json.dump(test, open(outp, "w"))
print("test knots:", len(test), "families:", len(set(t['fam'] for t in test)))

rows = []
for f in sorted(glob.glob(glob_pat)):
    for line in open(f):
        r = json.loads(line)
        if r.get("status") == "ok" and r.get("geo") is not None and not r['alt']: rows.append(r)
allpar = np.array([x[2] for r in rows for x in r['geo']]); prm = np.random.default_rng(3).permutation(len(allpar))


def feat(r, shuffled=None):
    cv = r['lam'] * r['mu_im']
    b = [r['volume'], cv, np.log(cv), r['lam'], r['mu_im'], abs(r['mu_re'])]
    se = so = 0.0
    for j, x in enumerate(r['geo']):
        if x[0] >= tau: break
        lk = x[2] if shuffled is None else shuffled[j]
        w = np.log(tau / x[0]); (se if lk % 2 == 0 else so).__class__
        if lk % 2 == 0: se += w
        else: so += w
    return b, [se, so]


Xtr = []; k = 0; Xtr_sh = []
for r in rows:
    sh = [allpar[prm[k + j]] for j in range(len(r['geo']))]; k += len(r['geo'])
    b, f = feat(r); _, fs = feat(r, sh); Xtr.append((b, f, fs))
Btr = np.array([x[0] for x in Xtr]); Ftr = np.array([x[1] for x in Xtr]); Fstr = np.array([x[2] for x in Xtr]); ytr = np.log([r['det'] for r in rows])
tsh = np.array([x[2] for r in rows for x in r['geo']]); trng = np.random.default_rng(9)
Tb = []; Tf = []; Tfs = []
for t in test:
    b, f = feat(t); sh = list(trng.choice(allpar, size=len(t['geo']))); _, fs = feat(t, sh); Tb.append(b); Tf.append(f); Tfs.append(fs)
Tb = np.array(Tb); Tf = np.array(Tf); Tfs = np.array(Tfs); yt = np.log([max(t['det'], 1) for t in test])
ev = np.array([t['l'] % 2 == 0 for t in test])


def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


for model in ("ols", "hgb"):
    mk = (lambda: LinearRegression()) if model == "ols" else (lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0))
    vs = {"base": (Btr, Tb), "+parity-split": (np.hstack([Btr, Ftr]), np.hstack([Tb, Tf])), "+parity-blind": (np.hstack([Btr, Ftr.sum(1, keepdims=True)]), np.hstack([Tb, Tf.sum(1, keepdims=True)])),
          "+global shuffle": (np.hstack([Btr, Fstr]), np.hstack([Tb, Tfs]))}
    print(f"\n[{model}] test R^2 on twist-family knots (trained on census non-alt only)")
    for k, (A, T) in vs.items():
        m = mk().fit(A, ytr); p = m.predict(T)
        print(f"   {k:16s} all {r2(yt, p):6.3f} | even-l families {r2(yt[ev], p[ev]):6.3f} | odd-l families {r2(yt[~ev], p[~ev]):6.3f}")
