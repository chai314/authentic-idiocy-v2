import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1], index_col=0)
sig = df["signature"].to_numpy()
lam = df["longitudinal_translation"].to_numpy()
a = df["meridinal_translation_real"].to_numpy()   # column labelled "real"
b = df["meridinal_translation_imag"].to_numpy()   # column labelled "imag"
def report(name, mre, mim):
    slope = lam * mre / (mre**2 + mim**2)          # Re(lambda / mu), mu = mre + i*mim
    r = np.corrcoef(slope, sig)[0, 1]
    # best single scale, rounded to even integer, on all rows (descriptive only)
    best = max((np.mean(2*np.round(s*slope/2) == sig), s) for s in np.linspace(0.3, 0.6, 301))
    print(f"{name:34s} corr(slope, sigma) = {r:+.4f}   best calibrated rule acc = {best[0]:.4f} (scale {best[1]:.3f})")
report("as labelled (re=real col)", a, b)
report("swapped   (re=imag col)", b, a)
print("column summary:  'real' col mean/std = %.3f/%.3f   'imag' col mean/std = %.3f/%.3f" % (a.mean(), a.std(), b.mean(), b.std()))
