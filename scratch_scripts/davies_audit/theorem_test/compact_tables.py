"""Print compact markdown tables from analyze.py's results.json (for the write-up).
Usage: python compact_tables.py RESULTS.json"""
import sys, json

R = json.load(open(sys.argv[1]))
T = R["by_threshold"]
THR = list(T.keys())
VARS = [("a_odd_theorem", "(a) odd (theorem)"), ("b_all_ungated", "(b) ungated"), ("c_even_only", "(c) even only"),
        ("d_parity_shuffled_within_knot", "(d) parity shuffled"), ("d2_parity_random_global", "(d2) parity random"),
        ("e1_tw_permuted_across_geodesics", "(e1) tw permuted"), ("e2_tw_uniform_random_coprime", "(e2) tw random coprime"),
        ("f_sign_flipped_odd", "(f) sign flipped (odd)"), ("f2_sign_flipped_all", "(f2) sign flipped (ungated)"),
        ("g_odd_plus_even_sign_posthoc", "(g) post hoc: odd kappa + sign(kappa) even")]


def ci(v):
    return f"{v[0]:+.2f}..{v[1]:+.2f}"


print("### Theorem predictor (a), knots with >= 1 odd-linking geodesic below t")
print("| t | n qual | share of all knots | base MAE | MAE (a) | d_MAE [95% CI] | base exact | exact (a) | d_exact [95% CI] | R^2 (a) | corr (a) | beta |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
N = R["n_knots_analysed"]
for t in THR:
    r = T[t]["a_odd_theorem"]
    if "sub" not in r:
        print(f"| {t} | 0 | 0 | | | | | | | | | |")
        continue
    o = r["sub"]
    print(f"| {t} | {r['n_sub']} | {r['n_sub'] / N:.3f} | {o['base_mae']:.3f} | {o['mae']:.3f} | {o['d_mae']:+.3f} [{ci(o['d_mae_ci'])}] | {o['base_exact']:.3f} | {o['exact']:.3f} | {o['d_exact']:+.3f} [{ci(o['d_exact_ci'])}] | {o.get('r2', float('nan')):+.2f} | {o.get('corr', float('nan')):+.2f} | {o.get('beta', float('nan')):.2f} |")
print()
for which, title in (("sub", "knots with >= 1 qualifying geodesic (each variant's own subset; (e),(f),(g) use the odd subset... see n)"), ("all", "ALL analysed knots")):
    print(f"### d_MAE vs uncorrected slope/2 [95% CI], {title}")
    print("| t | " + " | ".join(l for _, l in VARS) + " |")
    print("|---|" + "---|" * len(VARS))
    for t in THR:
        cells = []
        for k, _ in VARS:
            r = T[t].get(k, {})
            if which not in r:
                cells.append("n/a")
                continue
            o = r[which]
            n = r.get("n_sub", "") if which == "sub" else N
            if k == "d_parity_shuffled_within_knot" and which == "sub":
                n = round(r.get("n_sub_mean", 0))
            cells.append(f"{o['d_mae']:+.3f} [{ci(o['d_mae_ci'])}] (n={n})")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print()
print("### d_exact (change in share exactly right after rounding to even) [95% CI], knots with >= 1 qualifying geodesic")
print("| t | " + " | ".join(l for _, l in VARS) + " |")
print("|---|" + "---|" * len(VARS))
for t in THR:
    cells = []
    for k, _ in VARS:
        r = T[t].get(k, {})
        if "sub" not in r:
            cells.append("n/a")
            continue
        o = r["sub"]
        cells.append(f"{o['d_exact']:+.3f} [{ci(o['d_exact_ci'])}]")
    print(f"| {t} | " + " | ".join(cells) + " |")
print()
print("### R^2 of y = sigma - slope/2 (prediction -sum kappa, beta fixed to 1), knots with >= 1 qualifying geodesic / all knots")
print("| t | " + " | ".join(l for _, l in VARS) + " |")
print("|---|" + "---|" * len(VARS))
for t in THR:
    cells = []
    for k, _ in VARS:
        r = T[t].get(k, {})
        if "sub" not in r:
            cells.append("n/a")
            continue
        cells.append(f"{r['sub'].get('r2', float('nan')):+.2f} / {r['all'].get('r2', float('nan')):+.3f}")
    print(f"| {t} | " + " | ".join(cells) + " |")
print()
print("### MAE / volume (the theorem's error scale is c4 * vol), knots with >= 1 odd-linking geodesic below t")
print("| t | n | baseline mean(|err|/vol) | (a) mean(|err|/vol) |")
print("|---|---|---|---|")
for t in THR:
    r = T[t]["a_odd_theorem"]
    if "sub" in r:
        print(f"| {t} | {r['n_sub']} | {r['sub']['base_mae_over_vol']:.4f} | {r['sub']['mae_over_vol']:.4f} |")
