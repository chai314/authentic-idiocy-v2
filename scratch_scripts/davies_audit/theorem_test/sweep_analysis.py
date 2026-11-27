"""Analyse the fixed-base sweep: does r = sigma - slope/2 stabilise (even l) or drift (odd l) as the number of full twists m grows?

Usage: python -I -u sweep_analysis.py <sweep.csv>
Per l: mean r by m across bases; within-base OLS slope of r on m using rows with m >= 3 (bases with >= 3 such rows), mean +- standard error across
bases; for odd l the same slope computed separately on odd-m and even-m rows (period-2 effect); the spread of r across bases at m >= 3 (base-dependent constant).
Prediction: even l -> slope about 0; odd l -> slope about +1/2 per full twist (up to the sign convention of the twist direction; all twists here are positive).
"""
import sys
import numpy as np, pandas as pd

d = pd.read_csv(sys.argv[1])
print(f"{len(d)} rows; bases per l:", d.groupby("l").base.nunique().to_dict())
for l, g in d.groupby("l"):
    print(f"\n=== l = {l} ({'odd' if l % 2 else 'even'}) ===")
    t = g.groupby("m").agg(n=("r", "size"), mean_r=("r", "mean"), sd_r=("r", "std"), mean_len=("g_len", "mean"), share_axis=("g_lk", lambda x: np.mean(np.abs(x) == l)))
    print(t.round(2).to_string())
    for lab, sub in (("all m >= 3", g[g.m >= 3]), ("odd m >= 3", g[(g.m >= 3) & (g.m % 2 == 1)]), ("even m >= 3", g[(g.m >= 3) & (g.m % 2 == 0)])):
        slopes = []
        for b, gb in sub.groupby("base"):
            if len(gb) >= 3 and gb.m.nunique() >= 3:
                slopes.append(np.polyfit(gb.m, gb.r, 1)[0])
        if len(slopes) >= 4:
            s = np.array(slopes); print(f"  within-base slope dr/dm, {lab:12s}: {s.mean():+.3f} +- {s.std(ddof=1)/np.sqrt(len(s)):.3f} (SE) over {len(s)} bases")
    plateau = g[g.m >= 3].groupby("base").r.mean()
    if len(plateau) >= 4:
        print(f"  base-level mean of r over m >= 3: mean {plateau.mean():+.2f}, between-base SD {plateau.std():.2f} ({len(plateau)} bases)")
    # period-2 effect: difference of r between consecutive m within base (m odd minus m even neighbour)
    diffs = []
    for b, gb in g[g.m >= 2].groupby("base"):
        gb = gb.set_index("m").r
        for m in gb.index:
            if m + 1 in gb.index: diffs.append((m % 2, gb[m + 1] - gb[m]))
    if diffs:
        D = pd.DataFrame(diffs, columns=["m_parity", "dr"]).groupby("m_parity").dr.agg(["size", "mean", "std"]).round(2)
        print("  one-step change r(m+1) - r(m) by parity of m (period-2 effect shows as alternating sign):"); print(D.to_string())
