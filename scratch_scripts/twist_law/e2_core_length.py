"""E2: geometry of twist families.  Does  det(K_m) * sqrt(core length)  converge to  B * sqrt(2 pi) / NL ?

L = K u C (C = axis of the twist, lk(K,C) = l), K_m = L(1, +-m)-filled along C.
  B  = lim (det(K_m) - det(K_{m-1}))       (affine growth of the determinant, even l)
  NL = |lambda_C| / sqrt(Area(cusp C))     (normalised longitude length of C in S^3 - L, scale free)
Neumann-Zagier: core length of the filled cusp ~ 2 pi Area / |slope|^2, |slope| ~ m |lambda_C|,
so det * sqrt(len) -> B sqrt(2 pi)/NL.   We test (i) len_m vs 2 pi A / |mu + s m lambda|^2 and (ii) the limit.

Usage: python -I -u e2_core_length.py <n_families> <seed> <out.json> <l list, e.g. 2,4,6> [M]
"""
import sys, json, math, random
import numpy as np
import snappy
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist, is_knot, torsion_table


def delta(l): return list(range(1, l + 1)) + list(range(l, 0, -1))


def positive(M, tries=60):
    for _ in range(tries):
        if M.solution_type().startswith('all tetrahedra positively'): return True
        M.randomize()
    return False


def build(rng, n, l):
    for _ in range(400):
        base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 4, n + 9))]
        if not is_knot(base, n): continue
        w = [(1 if g > 0 else -1) * (abs(g) + 1) for g in base] + delta(l)
        L = snappy.Link(braid_closure=w); E = L.exterior()
        if not positive(E) or float(E.volume()) < 2.0: continue
        ci = min(range(len(L.link_components)), key=lambda i: len(L.link_components[i]))
        return base, L, E, ci
    return None


def volume(M):
    return float(M.volume()) if positive(M) else None


def core_len(M, ci):
    """Core length of the filled cusp.  For filling slope (1, q) the dual curve is the longitude, whose holonomy is the complex
    core length (validated against length_spectrum: identical to 10 digits)."""
    h = M.cusp_info()[ci]['holonomies']
    return abs(complex(h[1]).real)


def one_family(rng, n, l, M_max):
    b = build(rng, n, l)
    if b is None: return None
    base, L, E, ci = b
    # twist sign: find s,eps with fill(1, s*m) == K_m (eps = +1) by volume
    m0 = 3
    Kp = snappy.Link(braid_closure=base + full_twist(l, 1) * m0).exterior(); vKp = volume(Kp)
    if vKp is None or vKp < 1: return None
    s_plus = None
    for s in (1, -1):
        Mf = E.copy(); Mf.dehn_fill((1, s * m0), ci)
        v = volume(Mf)
        if v is not None and abs(v - vKp) < 1e-6: s_plus = s
    if s_plus is None: return None
    tr = E.cusp_translations()[ci]
    mu_t, lam_t = complex(tr[0]), complex(tr[1])
    A = abs((mu_t.conjugate() * lam_t).imag)
    shape = complex(E.cusp_info()[ci]['shape'])
    rec = {"base": base, "n": n, "l": l, "volL": float(E.volume()), "A": A, "abs_lam": abs(lam_t), "NL": abs(lam_t) / math.sqrt(A),
           "shape_check": abs(shape - (lam_t / mu_t).conjugate()), "s_plus": s_plus, "by_eps": {}}
    for eps in (1, -1):
        s = s_plus * eps
        T, _, _ = torsion_table(base, n, l, eps, 2, M_max)
        det = [int(round(x)) for x in T]
        rows = []
        for m in range(3, M_max + 1):
            Mf = E.copy(); Mf.dehn_fill((1, s * m), ci)
            try:
                if not positive(Mf): continue
                ell = core_len(Mf, ci)
            except Exception:
                continue
            slope_len = abs(mu_t + s * m * lam_t)
            rows.append({"m": m, "det": det[m], "len": ell, "len_pred_NZ": 2 * math.pi * A / slope_len ** 2})
        # B from the tail of the determinant sequence
        d = det[-8:]; diffs = [d[i + 1] - d[i] for i in range(len(d) - 1)]
        B = abs(diffs[-1]) if len(set(diffs)) == 1 else None
        rec["by_eps"][str(eps)] = {"det_tail": d, "B": B, "rows": rows}
    return rec


def analyse(rec):
    out = []
    for eps, v in rec["by_eps"].items():
        rows = v["rows"]; B = v["B"]
        if B is None or B == 0 or len(rows) < 8: continue
        m = np.array([r["m"] for r in rows], float)
        c = np.array([r["det"] * math.sqrt(r["len"]) for r in rows])
        # fit c = c0 + a/m + b/m^2 on the upper half
        sel = m >= max(8, m.max() / 3)
        X = np.vstack([np.ones(sel.sum()), 1 / m[sel], 1 / m[sel] ** 2]).T
        coef = np.linalg.lstsq(X, c[sel], rcond=None)[0]
        pred = B * math.sqrt(2 * math.pi) / rec["NL"]
        nz = np.array([r["len"] / r["len_pred_NZ"] for r in rows])
        out.append({"eps": int(eps), "l": rec["l"], "B": B, "c_inf_fit": float(coef[0]), "c_pred": pred, "rel_err": float(abs(coef[0] - pred) / pred),
                    "c_last": float(c[-1]), "rel_err_last": float(abs(c[-1] - pred) / pred), "NZ_ratio_last": float(nz[-1]), "NZ_ratio_m8": float(nz[sel][0])})
    return out


if __name__ == "__main__":
    nfam, seed, outp, ls = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
    M_max = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    rng = random.Random(seed); recs = []; res = []; tries = 0
    while len(recs) < nfam and tries < nfam * 6:
        tries += 1
        l = rng.choice(ls); n = rng.choice([max(l, 4), max(l, 5), max(l, 6)])
        r = one_family(rng, n, l, M_max)
        if r is None: continue
        recs.append(r); a = analyse(r); res += a
        print(len(recs), f"l={l} NL={r['NL']:.3f}", [(x['eps'], x['B'], round(x['rel_err'], 4), round(x['rel_err_last'], 3), round(x['NZ_ratio_last'], 4)) for x in a], flush=True)
        json.dump({"records": recs, "analysis": res}, open(outp, "w"))
    if res:
        e = np.array([x["rel_err"] for x in res]); print(f"\nfamilies analysed: {len(res)}; fit rel. error of limit: median {np.median(e):.4f}, max {e.max():.4f}; >1%: {(e>0.01).sum()}, >5%: {(e>0.05).sum()}")
        z = np.array([x["NZ_ratio_last"] for x in res]); print(f"Neumann-Zagier ratio len/len_pred at m=Mmax: median {np.median(z):.4f}, range [{z.min():.4f}, {z.max():.4f}]")
