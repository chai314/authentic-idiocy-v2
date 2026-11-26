"""Summarise exp5: python -I summarize_exp5.py <dir with exp5_s*.json>"""
import sys, glob, json
import numpy as np

runs = {}
for p in sorted(glob.glob(sys.argv[1].rstrip("/") + "/exp5_s*.json")):
    recs = json.load(open(p))
    if recs:
        runs[recs[0]["seed"]] = {r["step"]: r for r in recs}
seeds = sorted(runs)
steps = sorted(set.intersection(*[set(r) for r in runs.values()]))
feat = runs[seeds[0]][steps[0]]["features"]
short = {"meridinal_translation_real": "Re(mu)", "meridinal_translation_imag": "Im(mu)", "longitudinal_translation": "lambda",
         "short_geodesic_real_part": "Re(geod)", "short_geodesic_imag_part": "Im(geod)", "injectivity_radius": "inj",
         "hyperbolic_torsion_degree": "torsion", "hyperbolic_adjoint_torsion_degree": "adj_tors", "chern_simons": "CS",
         "cusp_volume": "cusp_vol", "volume": "vol"}
name = lambda f: short.get(f, f.replace("Symmetry_", "Sym_"))
cusp = {feat.index(c) for c in ("meridinal_translation_real", "meridinal_translation_imag", "longitudinal_translation")}
print("seeds:", seeds, "| checkpoints:", len(steps))


def ranks(v):
    return np.argsort(np.argsort(v)).astype(float)


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])


fin = steps[-1]
print(f"\n{'step':>6} {'val acc':>8} | {'top-3 = cusp3':>13} {'mean sal. cusp3':>16} {'max sal. of others':>19} {'Spearman vs final':>18} | top-5 features by mean saliency")
for s in steps:
    va = np.mean([runs[k][s]["val_acc"] for k in seeds])
    sal = np.array([runs[k][s]["saliency"] for k in seeds])
    top3 = [set(np.argsort(r)[::-1][:3]) == cusp for r in sal]
    others = [j for j in range(17) if j not in cusp]
    sp = np.mean([spearman(runs[k][s]["saliency"], runs[k][fin]["saliency"]) for k in seeds])
    m = sal.mean(0)
    top5 = ", ".join(f"{name(feat[j])} {m[j]:.2f}" for j in np.argsort(m)[::-1][:5])
    print(f"{s:6d} {va:8.4f} | {np.mean(top3):13.2f} {np.mean([m[j] for j in cusp]):16.2f} {m[others].max():19.2f} {sp:18.2f} | {top5}")

print("\nPermutation importance (drop in val accuracy when the feature is shuffled), mean over seeds; top 6 per checkpoint")
for s in [700, 3000, 12000, fin]:
    if s in steps:
        pi = np.array([runs[k][s]["perm_importance"] for k in seeds]).mean(0)
        print(f"  step {s:6d}: " + ", ".join(f"{name(feat[j])} {pi[j]:.3f}" for j in np.argsort(pi)[::-1][:6]))
