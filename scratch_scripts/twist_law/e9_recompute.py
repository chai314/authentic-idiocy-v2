"""Recompute the E9 errors from the saved records with the corrected sign (pred = -sigma0_raw + 2*sgn*chi - s_inf/2)."""
import sys, json
import numpy as np
d = json.load(open(sys.argv[1])); rows = []
for r in d:
    chi = {int(k): v for k, v in r['chi'].items()}
    for key, v in r['obs'].items():
        sgn, m = map(int, key.split('_'))
        pred = -r['sigma0_raw'] + 2 * sgn * chi[sgn] - r['sinf'] / 2
        rows.append((m, abs(v['r_obs'] - pred), r['l'], r['B'] == 0, chi[sgn]))
print(len(d), "families")
for m in (16, 24):
    e = np.array([x[1] for x in rows if x[0] == m])
    print(f"m={m}: {len(e)} (family, direction) cases; |obs-pred| median {np.median(e):.4f}, 90% {np.quantile(e,.9):.4f}, max {e.max():.4f}; >0.1: {(e>0.1).sum()}, >0.02: {(e>0.02).sum()}")
print("cases with a step (chi=1) at m=24:", sum(1 for x in rows if x[4] == 1 and x[0] == 24), "; cases with B=0:", sum(1 for x in rows if x[3] and x[0] == 24))
for l in (2, 4, 6):
    e = [x[1] for x in rows if x[0] == 24 and x[2] == l]; print(f"l = {l}: {len(e)} cases, max error at m=24: {max(e):.4f}")
