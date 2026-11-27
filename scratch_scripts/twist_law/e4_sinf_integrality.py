"""E4: is s_inf = Re(lambda_K / mu_K) of the K cusp of S^3 - (K u C) an integer?
(K_m slope + eps*l^2*m -> s_inf as m -> infinity.)  Controls: (a) random 2-component links with no twist-axis structure;
(b) the same quantity for the C cusp.  Also checks that the SnapPy longitude of the K cusp is the Seifert longitude
(lk(longitude, K) = 0) by comparing with the actual slopes of K_m.

Usage: python -I -u e4_sinf_integrality.py <n_families> <seed> <out.json> <l list>
"""
import sys, json, math, random
import numpy as np
import snappy
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist, is_knot
from e2_core_length import build, positive


def kcusp_shape(E, ci):
    k = 1 - ci
    sh = complex(E.cusp_info()[k]['shape'])
    return sh


def slope_of(braid):
    Lk = snappy.Link(braid_closure=braid); M = Lk.exterior()
    if not positive(M): return None
    tr = M.cusp_translations()[0]
    return (complex(tr[1]) / complex(tr[0])).real


if __name__ == "__main__":
    nfam, seed, outp, ls = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
    rng = random.Random(seed); out = []
    while len(out) < nfam:
        l = rng.choice(ls); n = rng.choice([max(l, 4), max(l, 5), max(l, 6)])
        b = build(rng, n, l)
        if b is None: continue
        base, L, E, ci = b
        sh = kcusp_shape(E, ci)
        rec = {"l": l, "n": n, "base": base, "s_inf": sh.real, "im": sh.imag, "frac": abs(sh.real - round(sh.real)), "volL": float(E.volume())}
        # actual slopes of K_m for a large m (eps = +1 and -1), to check slope + eps l^2 m -> s_inf up to sign conventions
        for eps in (1, -1):
            m = 40
            sl = slope_of(base + full_twist(l, eps) * m)
            rec[f"slope_m40_eps{eps}"] = sl
            rec[f"resid_eps{eps}"] = None if sl is None else sl + eps * l * l * m
        out.append(rec)
        print(len(out), f"l={l} s_inf={sh.real:.5f} frac={rec['frac']:.5f} resid(+)={rec['resid_eps1']} resid(-)={rec['resid_eps-1']}", flush=True)
        json.dump(out, open(outp, "w"))
    fr = np.array([r["frac"] for r in out])
    print("fraction of |s_inf - nearest integer| < 0.01:", float((fr < 0.01).mean()), "median frac", float(np.median(fr)))
