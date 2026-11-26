import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1], index_col=0)
feat = [c for c in df.columns if c != "signature"]
d = df.drop_duplicates(subset=feat).reset_index(drop=True)
neg = ["meridinal_translation_real", "chern_simons", "short_geodesic_imag_part"]
def key(frame):
    return list(map(tuple, frame[feat].to_numpy(dtype=np.float64)))
base = dict(zip(key(d), d["signature"]))
def test(neg_cols, label):
    m = d.copy()
    for c in neg_cols: m[c] = -m[c]
    hits = agree = 0
    for k, s in zip(key(m), d["signature"]):
        if k in base:   # exact float match
            hits += 1; agree += (base[k] == -s)
    print(f"{label:62s} mirror partner present: {hits/len(d):6.3f} ({hits}/{len(d)})   signature negated in {agree}/{hits}")
test(neg, "negate Re(mu), Chern-Simons, Im(short geodesic)")
test(["meridinal_translation_real", "chern_simons"], "negate Re(mu), Chern-Simons only")
test(["meridinal_translation_real", "short_geodesic_imag_part"], "negate Re(mu), Im(short geodesic) only")
test(["chern_simons", "short_geodesic_imag_part"], "negate Chern-Simons, Im(short geodesic) only")
test(["meridinal_translation_imag", "chern_simons", "short_geodesic_imag_part"], "negate Im(mu) instead of Re(mu) (control)")
print("self-mirror rows (x == tau x):", int(((d[neg[0]]==0)&(d[neg[1]]==0)&(d[neg[2]]==0)).sum()))
print("Re(mu) mean/std %.4f/%.4f, CS mean/std %.4f/%.4f, Im(cl) mean/std %.4f/%.4f" % (d[neg[0]].mean(), d[neg[0]].std(), d[neg[1]].mean(), d[neg[1]].std(), d[neg[2]].mean(), d[neg[2]].std()))
