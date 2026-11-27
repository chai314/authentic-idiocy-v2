"""Geometry + determinant for every non-alternating prime knot of the census at a given level (complete, no sampling).
Usage: python -I -u census_nonalt_geom.py <surv_n.txt> <out.csv>   (rows with label 0 = minimal diagram of a knot with c = n)"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, snappy, spherogram
from multiprocessing import Pool
def one(args):
    kid, n, pd_ = args
    try:
        L = spherogram.Link(pd_); M = L.exterior()
        for _ in range(25):
            if M.solution_type() == "all tetrahedra positively oriented": break
            M.randomize()
        else: return None
        mer = lon = None
        for kw in ({}, {"bits_prec": 100}):
            try: mer, lon = M.cusp_translations(**kw)[0]; break
            except Exception: pass
        if mer is None: return None
        mer, lon = complex(mer), complex(lon)
        S = np.array(L.seifert_matrix(), float); det = abs(round(float(np.linalg.det(S + S.T))))
        return dict(knot_id=kid, n=n, volume=float(M.volume()), lam=lon.real, mu_re=mer.real, mu_im=mer.imag, slope=(lon / mer).real, det=det)
    except Exception:
        return None
if __name__ == "__main__":
    seen, jobs = set(), []
    for line in open(sys.argv[1]):
        t = line.split()
        if t[0] != "0" or t[3] in seen: continue
        seen.add(t[3]); n = int(t[2]); v = list(map(int, t[4:4 + 4 * n]))
        jobs.append((t[3], n, [tuple(v[4 * i:4 * i + 4]) for i in range(n)]))
    with Pool(4) as p: res = [r for r in p.map(one, jobs, chunksize=40) if r]
    pd.DataFrame(res).to_csv(sys.argv[2], index=False); print(sys.argv[1], "knots", len(jobs), "ok", len(res))
