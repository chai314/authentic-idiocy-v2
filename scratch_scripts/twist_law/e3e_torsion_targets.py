"""E3e: cyclic-branched-cover torsion targets for the census sample, via Fox calculus on the knot-group presentation.
For p in {2,3,4,5}: T_p = prod_{omega^p=1, omega != 1} |Delta(omega)|  (= |H_1(Sigma_p)| when finite).
Validation: T_2 must equal the determinant in the census table for every knot.
Then regress log T_p on twist-stable geometry + short-geodesic features split by g = gcd(p, lk) (lk = 0 -> g = p):
   deep-regime prediction: coefficient of the class g is proportional to (g - 1)/2 per log(1/length).
Usage: python -I -u e3e_torsion_targets.py gen "<jsonl glob>" <out.json>   |   fit <out.json> "<jsonl glob>"
"""
import sys, json, glob, math, cmath
import numpy as np
HERE = __file__.rsplit('/', 1)[0]
sys.path.insert(0, HERE); sys.path.insert(0, HERE + '/../davies_audit/theorem_test')

PS = [2, 3, 4, 5]


def alexander_abs_values(M):
    from tk_common import abelianisation_vector
    G = M.fundamental_group()
    ng = len(G.generators()); rels = G.relators(as_int_list=True)
    a = abelianisation_vector(ng, rels)
    out = {}
    for p in PS:
        T = 1.0
        for k in range(1, p):
            w = cmath.exp(2j * math.pi * k / p)
            j = next((j for j in range(ng) if abs(w ** a[j] - 1) > 1e-9), None)
            if j is None: return None
            A = np.zeros((len(rels), ng), complex)
            for ri, r in enumerate(rels):
                pref = 0
                for letter in r:
                    i = abs(letter) - 1
                    if letter > 0: A[ri, i] += w ** pref; pref += a[i]
                    else: A[ri, i] -= w ** (pref - a[i]); pref -= a[i]
            cols = [c for c in range(ng) if c != j]
            if len(rels) != ng - 1: return None
            d = np.linalg.det(A[:, cols]) * (w - 1) / (w ** a[j] - 1)
            T *= abs(d)
        out[p] = T
    return out


def gen(pat, outp):
    import regina, snappy
    res = {}
    n = bad = 0
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            r = json.loads(line)
            if r.get('status') != 'ok' or r.get('geo') is None or r['alt']: continue
            tri = regina.Triangulation3.fromIsoSig(r['knot_id'][2:])
            M = snappy.Manifold(tri.snapPea())
            try: t = alexander_abs_values(M)
            except Exception: t = None
            n += 1
            if t is None: bad += 1; continue
            res[r['knot_id']] = {"T": {str(p): t[p] for p in PS}, "det": r['det']}
    json.dump(res, open(outp, "w"))
    ok = sum(1 for v in res.values() if abs(v["T"]["2"] - v["det"]) < 1e-6 * max(1, v["det"]))
    print(f"knots {n}, failed {bad}, T_2 == det for {ok}/{len(res)}")


def fit(path, pat):
    from sklearn.linear_model import LinearRegression
    T = json.load(open(path)); rows = []
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            r = json.loads(line)
            if r.get('status') == 'ok' and r.get('geo') is not None and not r['alt'] and r['knot_id'] in T: rows.append(r)
    lev = np.array([r['n'] for r in rows]); print("rows:", len(rows))
    for p in (2, 3, 4):
        y = np.log(np.array([max(T[r['knot_id']]["T"][str(p)], 1.0) for r in rows]))
        for tau in (1.2, 1.5):
            X = []; G = []
            gs = sorted(set(math.gcd(p, k) for k in range(0, 4 * p) if True)) if False else list(range(1, p + 1)) if p == 2 else ([1, 3] if p == 3 else [1, 2, 4])
            for r in rows:
                mu = math.hypot(r['mu_re'], r['mu_im'])
                X.append([r['volume'], mu, r['mu_im'], abs(r['mu_re'])])
                s = {g: 0.0 for g in gs}
                for x in r['geo']:
                    if x[0] >= tau: break
                    lk = x[2]; g = p if lk == 0 else math.gcd(p, abs(lk))
                    s[g] += math.log(tau / x[0])
                G.append([s[g] for g in gs])
            X = np.array(X); G = np.array(G); A = np.hstack([X, G])
            A1 = np.hstack([np.ones((len(y), 1)), A]); beta, *_ = np.linalg.lstsq(A1, y, rcond=None)
            res = y - A1 @ beta; s2 = (res ** 2).sum() / (len(y) - A1.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(A1.T @ A1)))
            tr, te = lev <= 13, lev == 14
            m0 = LinearRegression().fit(X[tr], y[tr]); m1 = LinearRegression().fit(A[tr], y[tr])
            def r2(m, B): p_ = m.predict(B[te]); return 1 - ((y[te] - p_) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum()
            coef = {g: (beta[1 + X.shape[1] + i], se[1 + X.shape[1] + i]) for i, g in enumerate(gs)}
            print(f"p={p} tau={tau}: OOD(14) R^2 base {r2(m0, X):.3f} -> +gcd classes {r2(m1, A):.3f} | " + " ".join(f"g={g}: {c:+.3f}+-{s_:.3f}" for g, (c, s_) in coef.items()))


if __name__ == "__main__":
    if sys.argv[1] == "gen": gen(sys.argv[2], sys.argv[3])
    else: fit(sys.argv[2], sys.argv[3])
