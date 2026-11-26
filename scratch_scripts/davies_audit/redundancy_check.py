"""Check the exact identity cusp_volume == longitudinal_translation * Im(meridional translation).
Usage: python -I redundancy_check.py <knot_theory_invariants.csv>"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1], index_col=0)
err = np.abs(d["cusp_volume"] - d["longitudinal_translation"] * d["meridinal_translation_imag"])
print(f"rows={len(d)}  max |cusp_volume - lambda*Im(mu)| = {err.max():.2e}  rows within 1e-4: {np.mean(err < 1e-4):.4f}")
