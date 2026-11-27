"""Cheap knot invariants for labelled survivor diagrams (stage 1; needs snappy + spherogram + numpy).

Usage: python -I -u survivor_invariants.py <surv_n.txt> <out.csv>
Line format of the input: label k n knot_id pd...     Output: one row per input line with
volume (from the census id, a property of the KNOT), determinant and signature from the Seifert matrix of the DIAGRAM,
writhe, crossings.  Volume is the only column that needs the snapcanon id.
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import snappy, spherogram

src, out = sys.argv[1], sys.argv[2]
rows = []
vol_cache = {}
for line in open(src):
    t = line.split()
    lab, k, n, idv = int(t[0]), int(t[1]), int(t[2]), t[3]
    v = list(map(int, t[4:4 + 4 * n])); pd = [tuple(v[4 * i:4 * i + 4]) for i in range(n)]
    if idv not in vol_cache:
        try: vol_cache[idv] = float(snappy.Manifold(idv[2:]).volume())
        except Exception: vol_cache[idv] = np.nan
    det = sig = np.nan
    try:
        L = spherogram.Link(pd)
        S = np.array(L.seifert_matrix(), float)
        H = S + S.T
        ev = np.linalg.eigvalsh(H)
        sig = int(np.sum(ev > 1e-9) - np.sum(ev < -1e-9))
        det = abs(round(float(np.linalg.det(H))))
    except Exception:
        pass
    wr = sum(1 if (l - j) % (2 * n) == 1 else -1 for (i, j, kk, l) in pd)
    rows.append((lab, k, n, idv, vol_cache[idv], det, sig, wr))
import pandas as pd_
pd_.DataFrame(rows, columns=["label", "k", "n", "knot_id", "volume", "det", "sig", "writhe"]).to_csv(out, index=False)
print("wrote", len(rows), "rows;", sum(np.isnan(r[4]) for r in rows), "missing volume;", sum(np.isnan(r[5]) for r in rows), "missing det")
