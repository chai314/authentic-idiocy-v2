"""Analyse the generated knot table: Theorem 1.3 prediction, controls, bootstrap intervals, strata.

Usage: python -I -u analyze.py KNOTS.jsonl OUTDIR [--boot 1000] [--shuffles 20] [--seed 0]

Writes OUTDIR/results.json, OUTDIR/results.md (tables) and OUTDIR/table.csv.gz (the per-knot table).
Knot exclusions: only rows with geo_status == 'ok' (Dirichlet construction succeeded) are analysed.
Bootstrap: cluster bootstrap over mirror classes (min(isosig, mirror_isosig)). SnapPy's isometry_signature ignores orientation, so
K and its mirror image can never both be in the table and the clusters are single knots (kept for safety).
"""
import sys, os, json, argparse, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tk_common import tw, kappa

ap = argparse.ArgumentParser()
ap.add_argument("knots")
ap.add_argument("outdir")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--shuffles", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--maxrows", type=int, default=0)
ap.add_argument("--only_mode", default="", help="comma list of generator modes to keep (default: all)")
ap.add_argument("--only_batch", default="", help="comma list of input-file indices (0-based, order of the comma-separated KNOTS argument) to keep")
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
rng = np.random.default_rng(a.seed)
THRS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
out_md = []
res = {}


def P(s=""):
    print(s, flush=True)
    out_md.append(s)


# ------------------------------------------------------------------ load
raw = []
_seen = set()
n_dupe_across = 0
for _bi, fn in enumerate(a.knots.split(",")):
    with open(fn) as f:
        for line in f:
            try:
                r = json.loads(line)
            except Exception:
                continue          # truncated last line of an interrupted run
            if r["isosig"] in _seen:
                n_dupe_across += 1
                continue
            _seen.add(r["isosig"])
            r["batch"] = _bi
            raw.append(r)
if a.maxrows:
    raw = raw[: a.maxrows]
if a.only_batch:
    bs = set(int(x) for x in a.only_batch.split(","))
    raw = [r for r in raw if r["batch"] in bs]
if a.only_mode:
    ms = set(a.only_mode.split(","))
    raw = [r for r in raw if r["mode"] in ms]
df_all = pd.DataFrame([{k: v for k, v in r.items() if k != "geo"} for r in raw])
res["n_rows_total"] = len(df_all)
res["share_isosig_equals_mirror_isosig"] = float((df_all.isosig == df_all.mirror_isosig).mean())
res["n_mirror_isosig_missing"] = int(df_all.mirror_isosig.isna().sum())
res["n_duplicates_across_files_removed"] = n_dupe_across
res["volume_quantiles_all_rows"] = {str(q): float(np.quantile(df_all.volume, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95, 1.0)}
res["ncross_quantiles_all_rows"] = {str(q): float(np.quantile(df_all.ncross, q)) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)}
res["nstrands_counts"] = {int(k): int(v) for k, v in df_all.nstrands.value_counts().sort_index().items()}
_vb = pd.cut(df_all.volume, [0, 6, 9, 12, 14, 16, 18, 20.01], right=False)
res["dirichlet_fail_share_by_volume"] = {str(k): [int(len(g)), float((g.geo_status != "ok").mean())] for k, g in df_all.groupby(_vb, observed=True)}
res["dirichlet_attempts_counts"] = {str(k): int(v) for k, v in df_all.dirichlet_attempts.value_counts().sort_index().items()} if "dirichlet_attempts" in df_all else {}
res["geo_status_counts"] = df_all["geo_status"].value_counts().to_dict()
res["n_by_mode_total"] = df_all["mode"].value_counts().to_dict()
keep = [i for i, r in enumerate(raw) if r.get("geo_status") == "ok"]
raw = [raw[i] for i in keep]
df = df_all.iloc[keep].reset_index(drop=True)
N = len(df)

lam = df.lam_re.to_numpy() + 1j * df.lam_im.to_numpy()
mu = df.mu_re.to_numpy() + 1j * df.mu_im.to_numpy()
res["lambda_max_abs_imag"] = float(np.abs(lam.imag).max())
res["lambda_min_real"] = float(lam.real.min())
df["slope"] = (lam / mu).real
c_raw = float(np.corrcoef(df.slope, df.sig_raw)[0, 1])
flip = -1 if c_raw < 0 else 1
df["sigma"] = flip * df.sig_raw
res["corr_slope_sigma_raw"] = c_raw
res["signature_sign_flipped"] = bool(flip == -1)
res["corr_slope_sigma"] = float(np.corrcoef(df.slope, df.sigma)[0, 1])
sig = df.sigma.to_numpy().astype(float)
slope = df.slope.to_numpy()
y = sig - slope / 2                                   # theorem target: y ~ -sum kappa
base_err = np.abs(y)
even_round = lambda v: 2 * np.round(v / 2.0)
base_exact = (even_round(slope / 2) == sig).astype(float)
cls = df.apply(lambda r: min(r.isosig, r.mirror_isosig) if isinstance(r.mirror_isosig, str) else r.isosig, axis=1)
cls_id = pd.factorize(cls)[0]
res["n_knots_analysed"] = int(N)
res["n_mirror_classes"] = int(cls_id.max() + 1)

# ------------------------------------------------------------------ geodesics
gk, gre, gim, glk, gp, gq, gkap = [], [], [], [], [], [], []
cache = {}
for i, r in enumerate(raw):
    for g in r["geo"]:
        key = (round(g[0], 9), round(g[1], 9))
        if key not in cache:
            p, q = tw(g[0], g[1])
            cache[key] = (p, q, kappa(p, q))
        p, q, kp = cache[key]
        gk.append(i); gre.append(g[0]); gim.append(g[1]); glk.append(g[2]); gp.append(p); gq.append(q); gkap.append(kp)
# listing flags: multiplicity, orientation-preserving, topology circle, word is a proper (free) power; identical-complex-length pairs
_fl = np.array([g[3:7] for r in raw for g in r["geo"]]) if len(gk) else np.zeros((0, 4))
res["geo_flags"] = dict(n=int(len(_fl)), mult_not_1=int((_fl[:, 0] != 1).sum()), not_orientation_preserving=int((_fl[:, 1] != 1).sum()),
                        not_circle=int((_fl[:, 2] != 1).sum()), word_is_proper_power=int((_fl[:, 3] == 1).sum()))
_dup_k = 0; _dup_pairs = 0; _dup_par = 0
for r in raw:
    g_ = r["geo"]
    f_ = False
    for i_ in range(len(g_)):
        for j_ in range(i_ + 1, len(g_)):
            if abs(g_[i_][0] - g_[j_][0]) < 1e-6 and abs(g_[i_][1] - g_[j_][1]) < 1e-6:
                _dup_pairs += 1; f_ = True
                _dup_par += (abs(g_[i_][2]) % 2 != abs(g_[j_][2]) % 2)
    _dup_k += f_
res["identical_complex_length_pairs"] = dict(knots_with_such_pair=int(_dup_k), pairs=int(_dup_pairs), pairs_with_different_linking_parity=int(_dup_par))
gk = np.array(gk); gre = np.array(gre); gim = np.array(gim); glk = np.array(glk); gp = np.array(gp); gq = np.array(gq)
gkap = np.array(gkap, float)
godd = (np.abs(glk) % 2 == 1)
res["n_geodesics"] = int(len(gk))
res["frac_odd_linking"] = float(godd.mean())
res["linking_abs_counts"] = {int(k): int(v) for k, v in zip(*np.unique(np.abs(glk), return_counts=True)) if k <= 8}
res["tw_p_abs_counts_odd_re<0.5"] = {int(k): int(v) for k, v in zip(*np.unique(np.abs(gp[godd & (gre < 0.5)]), return_counts=True))}
res["lk_meridian_abs_unique"] = sorted(set(int(abs(x)) for x in df.lk_meridian))
res["lk_longitude_unique"] = sorted(set(int(x) for x in df.lk_longitude))

# per-knot shortest geodesics
INF = 9.0
shortest = np.full(N, INF); np.minimum.at(shortest, gk, gre)
shortest_odd = np.full(N, INF); np.minimum.at(shortest_odd, gk[godd], gre[godd])
shortest_even = np.full(N, INF); np.minimum.at(shortest_even, gk[~godd], gre[~godd])
df["shortest_geo"] = shortest; df["shortest_odd_geo"] = shortest_odd; df["shortest_even_geo"] = shortest_even
ngeo = np.bincount(gk, minlength=N)
df["n_geo"] = ngeo
res["share_no_geodesic_below_1.5"] = float((ngeo == 0).mean())
res["shortest_quantiles"] = {str(q): float(np.quantile(shortest[shortest < INF], q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
res["share_shortest_lt"] = {str(t_): float((shortest < t_).mean()) for t_ in (0.1, 0.3, 0.5, 1.0, 1.5)}
res["share_shortest_odd_lt"] = {str(t_): float((shortest_odd < t_).mean()) for t_ in (0.05, 0.1, 0.3, 0.5, 1.0, 1.5)}
res["n_knots_short_lt_0.3"] = int((shortest < 0.3).sum())
res["n_knots_odd_lt_0.5"] = int((shortest_odd < 0.5).sum())
res["n_knots_odd_lt_0.3"] = int((shortest_odd < 0.3).sum())
res["n_knots_even_lt_0.5"] = int((shortest_even < 0.5).sum())

# ------------------------------------------------------------------ sanity
P("## Sanity numbers (computed by analyze.py)")
P(f"- share of rows with isometry_signature == isometry_signature of the orientation-reversed manifold: {res['share_isosig_equals_mirror_isosig']:.4f} (missing mirror signature: {res['n_mirror_isosig_missing']})")
P(f"- rows written by generator: {res['n_rows_total']}; with geodesic data (analysed): {N}; mirror classes: {res['n_mirror_classes']}")
P(f"- corr(slope, raw Seifert signature) = {c_raw:+.4f} -> signature sign flipped: {res['signature_sign_flipped']}; corr(slope, sigma) = {res['corr_slope_sigma']:+.4f}")
P(f"- lambda: max |Im| = {res['lambda_max_abs_imag']:.2e}, min Re = {res['lambda_min_real']:.4f}")
P(f"- linking-number validation: |lk(meridian)| in {res['lk_meridian_abs_unique']}, lk(longitude) in {res['lk_longitude_unique']}")
P(f"- listing flags over all geodesics: {res['geo_flags']}; knots with two geodesics of identical complex length: {res['identical_complex_length_pairs']}")
P(f"- geodesics (<1.5): {res['n_geodesics']}, odd linking share {res['frac_odd_linking']:.3f}; |lk| counts {res['linking_abs_counts']}")
P(f"- shortest-geodesic Re quantiles: {res['shortest_quantiles']}; share of knots with no geodesic < 1.5: {res['share_no_geodesic_below_1.5']:.3f}")
P(f"- share of knots whose shortest geodesic is < 0.1/0.3/0.5/1.0/1.5: {res['share_shortest_lt']} (released CSV: Re quantiles 5/25/50/75/95% = 0.371/0.717/0.949/1.248/1.492; shares < 0.3, 0.5, 1.0, 1.5 = 0.030, 0.110, 0.559, 0.953)")
P(f"- share of knots with an odd-linking geodesic below 0.05/0.1/0.3/0.5/1.0/1.5: {res['share_shortest_odd_lt']}")
P(f"- volume quantiles (all generated rows, 5/25/50/75/95/100%): {res['volume_quantiles_all_rows']}; released CSV: 6.02/10.18/13.00/16.60/22.51/37.66")
P(f"- braid-diagram crossing quantiles (0/5/25/50/75/95/100%): {res['ncross_quantiles_all_rows']}; strands: {res['nstrands_counts']}")
P(f"- Dirichlet construction failure (geodesics unavailable, knot excluded) by volume bin [n, share]: {res['dirichlet_fail_share_by_volume']}")
P(f"- knots with a geodesic < 0.3: {res['n_knots_short_lt_0.3']}; with an ODD-linking geodesic < 0.5: {res['n_knots_odd_lt_0.5']} (< 0.3: {res['n_knots_odd_lt_0.3']}); EVEN-linking < 0.5: {res['n_knots_even_lt_0.5']}")
P(f"- baseline (uncorrected slope/2): mean|sigma - slope/2| = {base_err.mean():.4f}; exact after rounding to even = {base_exact.mean():.4f}")
P("")


# plausibility of the parity split: share of odd-linking geodesics by length bin, for random-word modes and enriched modes
_mode_g = df["mode"].to_numpy()[gk]
_rand_g = np.isin(_mode_g, ["uniform", "reduced"])
P("## Plausibility: share of odd-linking geodesics by real length (random-word modes vs twist-enriched modes) and |lk| histogram")
P("| Re length bin | n geodesics (random) | odd share (random) | n geodesics (enriched) | odd share (enriched) |")
P("|---|---|---|---|---|")
for lo_, hi_ in [(0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.2), (1.2, 1.5)]:
    m1 = (gre >= lo_) & (gre < hi_) & _rand_g
    m2 = (gre >= lo_) & (gre < hi_) & ~_rand_g
    P(f"| [{lo_}, {hi_}) | {int(m1.sum())} | {godd[m1].mean() if m1.sum() else float('nan'):.3f} | {int(m2.sum())} | {godd[m2].mean() if m2.sum() else float('nan'):.3f} |")
res["odd_share_by_len_random"] = {str(lo_): float(godd[(gre >= lo_) & (gre < lo_ + 0.3) & _rand_g].mean()) for lo_ in (0, 0.3, 0.6, 0.9, 1.2) if ((gre >= lo_) & (gre < lo_ + 0.3) & _rand_g).sum()}
_al = np.abs(glk)
P("|lk| histogram, random modes: " + str({int(k): int(v) for k, v in zip(*np.unique(_al[_rand_g], return_counts=True)) if k <= 10}))
P("|lk| histogram, enriched modes: " + str({int(k): int(v) for k, v in zip(*np.unique(_al[~_rand_g], return_counts=True)) if k <= 10}))
P("")

# ------------------------------------------------------------------ prediction variants
def knot_sums(mask, kap):
    """sum of kappa over geodesics selected by mask, per knot, plus count"""
    s = np.bincount(gk[mask], weights=kap[mask], minlength=N)
    c = np.bincount(gk[mask], minlength=N)
    return s, c


def boot_ci(num, den, wts):
    """cluster-bootstrap CI of sum(num)/sum(den) over mirror classes; wts: (B, C) multinomial weights"""
    C = cls_id.max() + 1
    sn = np.bincount(cls_id, weights=num, minlength=C)
    sd = np.bincount(cls_id, weights=den, minlength=C)
    bn = wts @ sn
    bd = wts @ sd
    with np.errstate(invalid="ignore", divide="ignore"):
        m = bn / bd
    m = m[np.isfinite(m)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


C = int(cls_id.max() + 1)
wts = rng.multinomial(C, np.ones(C) / C, size=a.boot).astype(float)


def evaluate(corr_sum, qual_cnt, with_ci=True):
    """corr_sum: per-knot sum kappa (prediction = slope/2 - corr_sum). Returns dict of metrics (overall and on qualifying subset)."""
    sh = slope / 2 - corr_sum
    err = np.abs(sig - sh)
    exact = (even_round(sh) == sig).astype(float)
    d_err = err - base_err
    d_ex = exact - base_exact
    sub = qual_cnt > 0
    out = {"n_sub": int(sub.sum())}
    for name, mask in (("all", np.ones(N, bool)), ("sub", sub)):
        if mask.sum() == 0:
            continue
        o = {"mae": float(err[mask].mean()), "base_mae": float(base_err[mask].mean()),
             "exact": float(exact[mask].mean()), "base_exact": float(base_exact[mask].mean()),
             "d_mae": float(d_err[mask].mean()), "d_exact": float(d_ex[mask].mean()),
             "mae_over_vol": float((err / df.volume.to_numpy())[mask].mean()), "base_mae_over_vol": float((base_err / df.volume.to_numpy())[mask].mean())}
        if with_ci:
            m = mask.astype(float)
            o["d_mae_ci"] = boot_ci(d_err * m, m, wts)
            o["d_exact_ci"] = boot_ci(d_ex * m, m, wts)
        out[name] = o
    # R^2 of y = sigma - slope/2 explained by -corr_sum (on qualifying subset and overall)
    for name, mask in (("all", np.ones(N, bool)), ("sub", sub)):
        if mask.sum() < 3:
            continue
        yy = y[mask]; pr = -corr_sum[mask]
        ss_tot = ((yy - yy.mean()) ** 2).sum()
        out.setdefault(name, {})["r2"] = float(1 - ((yy - pr) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")
        out[name]["corr"] = float(np.corrcoef(yy, pr)[0, 1]) if pr.std() > 0 else float("nan")
        if pr.std() > 0:
            out[name]["beta"] = float(np.polyfit(pr, yy, 1)[0])
    return out


# fixed random draws for controls
# (e1) tw (hence kappa) permuted across all geodesics of the dataset; (e2) uniform random coprime (p even, q odd) pairs
perm_kap = rng.permutation(gkap)
cand = [(p, q) for p in range(-40, 41, 2) for q in range(1, 22, 2) if np.gcd(abs(p), q) == 1]
cand_kap = np.array([kappa(p, q) for p, q in cand], float)
rand_kap = cand_kap[rng.integers(0, len(cand), size=len(gk))]
# knot -> list of geodesic indices (for within-knot parity shuffles)
order = np.argsort(gk, kind="stable")
starts = np.searchsorted(gk[order], np.arange(N))
ends = np.searchsorted(gk[order], np.arange(N), side="right")


def shuffled_parity():
    par = godd.copy()
    for i in np.nonzero((ends - starts) >= 2)[0]:
        idx = order[starts[i]:ends[i]]
        par[idx] = rng.permutation(par[idx])
    return par


p_odd = godd.mean()
results = {}
t0 = time.time()
for t in THRS:
    inside = gre < t
    r_t = {}
    s, c = knot_sums(inside & godd, gkap)
    r_t["a_odd_theorem"] = evaluate(s, c)
    s_odd, c_odd = s, c
    s, c = knot_sums(inside, gkap)
    r_t["b_all_ungated"] = evaluate(s, c)
    s, c = knot_sums(inside & ~godd, gkap)
    r_t["c_even_only"] = evaluate(s, c)
    # (d) within-knot parity shuffle, averaged over R shuffles (CI from the first shuffle only; means over all)
    acc = []
    for k in range(a.shuffles):
        par = shuffled_parity()
        s, c = knot_sums(inside & par, gkap)
        acc.append(evaluate(s, c, with_ci=(k == 0)))
    dsh = acc[0]
    for name in ("all", "sub"):
        if name in dsh:
            for key in ("mae", "exact", "d_mae", "d_exact", "r2", "corr"):
                vals = [x[name][key] for x in acc if name in x and key in x[name]]
                dsh[name][key + "_mean_over_shuffles"] = float(np.mean(vals))
                dsh[name][key + "_sd_over_shuffles"] = float(np.std(vals))
    dsh["n_sub_mean"] = float(np.mean([x["n_sub"] for x in acc]))
    r_t["d_parity_shuffled_within_knot"] = dsh
    # (d2) independent random parity with the global odd fraction
    par = rng.random(len(gk)) < p_odd
    s, c = knot_sums(inside & par, gkap)
    r_t["d2_parity_random_global"] = evaluate(s, c)
    # (e) tw replaced (odd-gated set kept)
    s, c = knot_sums(inside & godd, perm_kap)
    r_t["e1_tw_permuted_across_geodesics"] = evaluate(s, c)
    s, c = knot_sums(inside & godd, rand_kap)
    r_t["e2_tw_uniform_random_coprime"] = evaluate(s, c)
    # (g) EXPLORATORY, post hoc: odd-linking kappa plus sign(kappa) for even-linking geodesics
    s_o, c_o = knot_sums(inside & godd, gkap)
    s_e, c_e = knot_sums(inside & ~godd, np.sign(gkap))
    r_t["g_odd_plus_even_sign_posthoc"] = evaluate(s_o + s_e, c_o + c_e)
    # (f) sign flipped
    s, c = knot_sums(inside & godd, -gkap)
    r_t["f_sign_flipped_odd"] = evaluate(s, c)
    s, c = knot_sums(inside, -gkap)
    r_t["f2_sign_flipped_all"] = evaluate(s, c)
    results[str(t)] = r_t
    print(f"t={t} done ({time.time() - t0:.0f}s)", flush=True)
res["by_threshold"] = results

# ------------------------------------------------------------------ tables
VARS = [("a_odd_theorem", "(a) odd-linking only (theorem)"), ("b_all_ungated", "(b) all geodesics, no gating"),
        ("c_even_only", "(c) even-linking only"), ("d_parity_shuffled_within_knot", "(d) parity shuffled within knot"),
        ("d2_parity_random_global", "(d2) parity random (global odd share)"),
        ("e1_tw_permuted_across_geodesics", "(e1) tw permuted across geodesics (odd set)"),
        ("e2_tw_uniform_random_coprime", "(e2) tw = uniform random coprime pair (odd set)"),
        ("g_odd_plus_even_sign_posthoc", "(g) EXPLORATORY post hoc: odd kappa + sign(kappa) for even-linking"),
        ("f_sign_flipped_odd", "(f) sign flipped, odd-gated"), ("f2_sign_flipped_all", "(f2) sign flipped, ungated")]


def fmt_ci(v, ci, nd=4):
    return f"{v:+.{nd}f} [{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


for which, title in (("sub", "knots with >= 1 qualifying geodesic"), ("all", "all analysed knots")):
    P(f"## Paired change vs uncorrected slope/2, {title}")
    P("d_MAE = mean(|sigma - sigma_hat|) - mean(|sigma - slope/2|) on the same knots (negative = correction helps); d_exact = change in share of knots exactly right after rounding to the nearest even integer; brackets = 95% bootstrap CI over knots (clusters = mirror classes = single knots, see script header).")
    P("")
    for t in THRS:
        P(f"### t = {t}")
        P("| variant | n knots | base MAE | MAE | d_MAE [95% CI] | base exact | exact | d_exact [95% CI] | R^2 of (sigma - slope/2) | corr |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for key, label in VARS:
            r = results[str(t)][key]
            if which not in r:
                P(f"| {label} | 0 | | | | | | | | |")
                continue
            o = r[which]
            n = r["n_sub"] if which == "sub" else N
            if key == "d_parity_shuffled_within_knot" and which == "sub":
                n = round(r["n_sub_mean"])
            ci1 = o["d_mae_ci"]; ci2 = o["d_exact_ci"]
            P(f"| {label} | {n} | {o['base_mae']:.4f} | {o['mae']:.4f} | {fmt_ci(o['d_mae'], ci1)} | {o['base_exact']:.4f} | {o['exact']:.4f} | {fmt_ci(o['d_exact'], ci2)} | {o.get('r2', float('nan')):+.3f} | {o.get('corr', float('nan')):+.3f} |")
        P("")
    P("")

# shuffled parity: mean/sd across shuffles
P("## Control (d): spread over parity shuffles (mean +- sd over shuffles; subset = knots with >= 1 qualifying geodesic under the shuffled labels)")
P("| t | d_MAE mean +- sd (sub) | d_exact mean +- sd (sub) | d_MAE mean +- sd (all) |")
P("|---|---|---|---|")
for t in THRS:
    d = results[str(t)]["d_parity_shuffled_within_knot"]
    if "sub" in d:
        P(f"| {t} | {d['sub']['d_mae_mean_over_shuffles']:+.4f} +- {d['sub']['d_mae_sd_over_shuffles']:.4f} | {d['sub']['d_exact_mean_over_shuffles']:+.4f} +- {d['sub']['d_exact_sd_over_shuffles']:.4f} | {d['all']['d_mae_mean_over_shuffles']:+.5f} +- {d['all']['d_mae_sd_over_shuffles']:.5f} |")
P("")

# ------------------------------------------------------------------ direct paired comparison theorem vs controls
P("## Direct paired comparison: theorem predictor (a) minus each control, per-knot |error| difference on knots with >= 1 odd-linking geodesic below t")
P("Negative = the theorem predictor has the smaller error. Mean difference of |sigma - sigma_hat| [95% bootstrap CI]; for (d) the mean over the parity shuffles (no CI; sd over shuffles in brackets).")
P("| t | n qual | (a)-(b) ungated | (a)-(c) even-only | (a)-(d) parity shuffled | (a)-(e1) tw permuted | (a)-(e2) tw random coprime | (a)-(f) sign flipped | (a)-(g) post-hoc even-sign rule |")
P("|---|---|---|---|---|---|---|---|---|")
res["paired_vs_controls"] = {}
for t in THRS:
    inside = gre < t
    s_a, c_a = knot_sums(inside & godd, gkap)
    qual = c_a > 0
    if qual.sum() < 20:
        continue
    mm = qual.astype(float)
    ea = np.abs(sig - (slope / 2 - s_a))
    def diff(cs):
        return ea - np.abs(sig - (slope / 2 - cs))
    row = []
    out_r = {"n": int(qual.sum())}
    for name, cs in (("b", knot_sums(inside, gkap)[0]), ("c", knot_sums(inside & ~godd, gkap)[0])):
        d_ = diff(cs); ci = boot_ci(d_ * mm, mm, wts)
        row.append(f"{d_[qual].mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]"); out_r[name] = [float(d_[qual].mean()), ci[0], ci[1]]
    ds = []
    for k in range(a.shuffles):
        par = shuffled_parity()
        ds.append(diff(knot_sums(inside & par, gkap)[0])[qual].mean())
    row.append(f"{np.mean(ds):+.3f} [sd {np.std(ds):.3f}]"); out_r["d"] = [float(np.mean(ds)), float(np.std(ds))]
    cs_g = knot_sums(inside & godd, gkap)[0] + knot_sums(inside & ~godd, np.sign(gkap))[0]
    for name, cs in (("e1", knot_sums(inside & godd, perm_kap)[0]), ("e2", knot_sums(inside & godd, rand_kap)[0]), ("f", knot_sums(inside & godd, -gkap)[0]), ("g", cs_g)):
        d_ = diff(cs); ci = boot_ci(d_ * mm, mm, wts)
        row.append(f"{d_[qual].mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]"); out_r[name] = [float(d_[qual].mean()), ci[0], ci[1]]
    res["paired_vs_controls"][str(t)] = out_r
    P(f"| {t} | {int(qual.sum())} | " + " | ".join(row) + " |")
P("")

P("## Does parity gating matter? Paired comparison on ALL knots with >= 1 geodesic of ANY parity below t")
P("Mean per-knot |error| difference [95% CI]: (a) theorem (odd only) minus (b) ungated, and minus (c) even-only, and the change of each predictor vs uncorrected slope/2 on this same set. Negative (a)-(b) = gating helps.")
P("| t | n knots with any geodesic < t | share with an odd one | base MAE | (a) d_MAE vs base | (b) d_MAE vs base | (c) d_MAE vs base | (a)-(b) | (a)-(c) | (a)-(g) post hoc |")
P("|---|---|---|---|---|---|---|---|---|---|")
res["any_parity_paired"] = {}
for t in THRS:
    inside = gre < t
    s_a, c_a = knot_sums(inside & godd, gkap)
    s_b, c_b = knot_sums(inside, gkap)
    s_c, c_c = knot_sums(inside & ~godd, gkap)
    s_g = s_a + knot_sums(inside & ~godd, np.sign(gkap))[0]
    anyq = c_b > 0
    if anyq.sum() < 20:
        continue
    mm = anyq.astype(float)
    e_a = np.abs(sig - (slope / 2 - s_a)); e_b = np.abs(sig - (slope / 2 - s_b)); e_c = np.abs(sig - (slope / 2 - s_c)); e_g = np.abs(sig - (slope / 2 - s_g))
    cells = []
    for e_ in (e_a, e_b, e_c):
        d_ = e_ - base_err; ci = boot_ci(d_ * mm, mm, wts)
        cells.append(f"{d_[anyq].mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    for e1, e2 in ((e_a, e_b), (e_a, e_c), (e_a, e_g)):
        d_ = e1 - e2; ci = boot_ci(d_ * mm, mm, wts)
        cells.append(f"{d_[anyq].mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    res["any_parity_paired"][str(t)] = dict(n=int(anyq.sum()))
    P(f"| {t} | {int(anyq.sum())} | {(c_a > 0)[anyq].mean():.3f} | {base_err[anyq].mean():.3f} | " + " | ".join(cells) + " |")
P("")

# ------------------------------------------------------------------ mixed-parity subset: the cleanest test of the parity hypothesis
P("## Parity test on knots where parity matters: knots with BOTH an odd- and an even-linking geodesic below 1.5")
P("On this subset shuffling the parity labels within the knot really changes the prediction. Each row compares predictors on the same knots (paired change vs uncorrected slope/2; mean [95% CI]; d_exact = change in exact-rounding share). Only knots with >= 1 geodesic below t of the relevant kind are used for each row's subset: 'qual' = knots with >= 1 odd-linking geodesic below t.")
n_odd_k = np.bincount(gk[godd], minlength=N)
n_even_k = np.bincount(gk[~godd], minlength=N)
mixed = (n_odd_k > 0) & (n_even_k > 0)
P(f"{int(mixed.sum())} knots have both parities among their geodesics below 1.5.")
P("| t | n qual | base MAE | (a) odd (theorem) d_MAE | (c) even-only d_MAE | (b) ungated d_MAE | (d) shuffled d_MAE (mean over shuffles) | (a) d_exact | (d) d_exact |")
P("|---|---|---|---|---|---|---|---|---|")
res["mixed_parity"] = {}
for t in THRS:
    inside = gre < t
    s_odd_, c_odd_ = knot_sums(inside & godd, gkap)
    qual = mixed & (c_odd_ > 0)
    if qual.sum() < 20:
        continue
    mm = qual.astype(float)
    cells = []
    def dm(cs):
        sh = slope / 2 - cs
        e = np.abs(sig - sh) - base_err
        ex = (even_round(sh) == sig).astype(float) - base_exact
        return e, ex
    e_a, x_a = dm(s_odd_)
    e_c, _ = dm(knot_sums(inside & ~godd, gkap)[0])
    e_b, _ = dm(knot_sums(inside, gkap)[0])
    es, xs = [], []
    for k in range(a.shuffles):
        par = shuffled_parity()
        e_d, x_d = dm(knot_sums(inside & par, gkap)[0])
        es.append(e_d[qual].mean()); xs.append(x_d[qual].mean())
    ci_a = boot_ci(e_a * mm, mm, wts); ci_c = boot_ci(e_c * mm, mm, wts); ci_b = boot_ci(e_b * mm, mm, wts)
    res["mixed_parity"][str(t)] = dict(n=int(qual.sum()), a=float(e_a[qual].mean()), c=float(e_c[qual].mean()), b=float(e_b[qual].mean()), d=float(np.mean(es)), d_sd=float(np.std(es)))
    P(f"| {t} | {int(qual.sum())} | {base_err[qual].mean():.3f} | {e_a[qual].mean():+.3f} [{ci_a[0]:+.3f},{ci_a[1]:+.3f}] | {e_c[qual].mean():+.3f} [{ci_c[0]:+.3f},{ci_c[1]:+.3f}] | {e_b[qual].mean():+.3f} [{ci_b[0]:+.3f},{ci_b[1]:+.3f}] | {np.mean(es):+.3f} +- {np.std(es):.3f} | {x_a[qual].mean():+.3f} | {np.mean(xs):+.3f} +- {np.std(xs):.3f} |")
P("")

# ------------------------------------------------------------------ per-geodesic/single-geodesic diagnostics
P("## Single-geodesic diagnostic: knots whose ONLY qualifying (odd-linking, Re < 0.5) geodesic is unique")
inside = gre < 0.5
s, c = knot_sums(inside & godd, gkap)
one = c == 1
tab = pd.DataFrame({"y": y[one], "kap": s[one]})
tab["y_round_even"] = even_round(tab.y)
P(f"n = {int(one.sum())}; corr(y, -kappa) = {np.corrcoef(tab.y, -tab.kap)[0, 1]:+.3f}; corr(y, +kappa) = {np.corrcoef(tab.y, tab.kap)[0, 1]:+.3f}")
P("| kappa | n | mean y = sigma - slope/2 | median y | share with round_even(y) == -kappa rounded to even |")
P("|---|---|---|---|---|")
for k, g in tab.groupby("kap"):
    if len(g) >= 20:
        P(f"| {int(k)} | {len(g)} | {g.y.mean():+.3f} | {g.y.median():+.3f} | {np.mean(g.y_round_even == even_round(-k)):.3f} |")
P("")

# single-geodesic diagnostic for EVEN-linking geodesics (theorem says: no contribution)
P("## Single-geodesic diagnostic, EVEN-linking: knots with exactly one geodesic below 0.5 and it has EVEN linking number")
inside = gre < 0.5
_, c_all = knot_sums(inside, gkap)
s_ev, c_ev = knot_sums(inside & ~godd, gkap)
one_e = (c_all == 1) & (c_ev == 1)
te = pd.DataFrame({"y": y[one_e], "kap": s_ev[one_e], "vol": df.volume.to_numpy()[one_e]})
P(f"n = {int(one_e.sum())}; corr(y, -kappa) = {np.corrcoef(te.y, -te.kap)[0, 1]:+.3f}; mean y overall = {te.y.mean():+.3f}; mean |y| = {te.y.abs().mean():+.3f}; mean |y + kappa| (error after applying the correction anyway) = {(te.y + te.kap).abs().mean():.3f}")
P("| kappa of the (even-linking) geodesic | n | mean y = sigma - slope/2 | median y | mean abs y | mean abs (y + kappa) |")
P("|---|---|---|---|---|---|")
for k, g in te.groupby("kap"):
    if len(g) >= 15:
        P(f"| {int(k)} | {len(g)} | {g.y.mean():+.3f} | {g.y.median():+.3f} | {g.y.abs().mean():.3f} | {(g.y + g.kap).abs().mean():.3f} |")
P("")
res["single_even"] = dict(n=int(one_e.sum()), corr_y_minus_kappa=float(np.corrcoef(te.y, -te.kap)[0, 1]) if one_e.sum() > 3 else None)
res["single_odd"] = dict(n=int(one.sum()), corr_y_minus_kappa=float(np.corrcoef(tab.y, -tab.kap)[0, 1]) if one.sum() > 3 else None)

# ------------------------------------------------------------------ strata
def stratum_table(labels, order_labels, ts=(0.5, 1.5), title=""):
    P(f"## {title}")
    P("Paired change d_MAE of mean|sigma - sigma_hat| vs the uncorrected slope/2 within each stratum (mean [95% bootstrap CI]; negative = correction helps) for the odd-gated theorem predictor, the ungated predictor and the even-only predictor, plus the change in exact-rounding share for the odd-gated predictor; thresholds t = " + str(ts) + ".")
    hdr = "| stratum | n knots | base MAE | base exact | " + " | ".join(f"odd d_MAE (t={t}) | ungated d_MAE (t={t}) | even d_MAE (t={t}) | odd d_exact (t={t})" for t in ts) + " |"
    P(hdr)
    P("|---|---|---|---|" + "---|" * (4 * len(ts)))
    for lab in order_labels:
        m = (labels == lab)
        if m.sum() < 30:
            continue
        mm = m.astype(float)
        cells = []
        for t in ts:
            inside = gre < t
            for gate in ("odd", "all", "even"):
                gm = inside & (godd if gate == "odd" else (np.ones_like(godd) if gate == "all" else ~godd))
                s_, c_ = knot_sums(gm, gkap)
                sh = slope / 2 - s_
                e = np.abs(sig - sh) - base_err
                ci = boot_ci(e * mm, mm, wts)
                cells.append(f"{e[m].mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
                if gate == "odd":
                    exd = (even_round(sh) == sig).astype(float) - base_exact
                    odd_exact = f"{exd[m].mean():+.3f}"
            cells.append(odd_exact)
        P(f"| {lab} | {int(m.sum())} | {base_err[m].mean():.3f} | {base_exact[m].mean():.3f} | " + " | ".join(cells) + " |")
    P("")


bins_odd = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 100]
lab_odd = pd.cut(shortest_odd, bins_odd, right=False, labels=["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-0.75", "0.75-1.0", "1.0-1.5", "none <1.5"]).astype(str)
stratum_table(lab_odd, ["<0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.5", "0.5-0.75", "0.75-1.0", "1.0-1.5", "none <1.5"], title="Strata by length of the shortest ODD-linking geodesic")
lab_vol = pd.cut(df.volume.to_numpy(), [0, 6, 9, 12, 15, 18, 100], right=False).astype(str)
stratum_table(lab_vol, sorted(set(lab_vol), key=lambda s: float(s[1:].split(",")[0])), title="Strata by volume")
lab_mode = df["mode"].to_numpy()
stratum_table(lab_mode, sorted(set(lab_mode)), title="Strata by generator mode (uniform = unbiased random braid words; twist* = enriched for repeated twisting)")

# ------------------------------------------------------------------ comparison with heuristic kappa~ (shortest geodesic, no gating)
P("## Comparison with the ungated heuristic kappa~ = kappa(tw(shortest geodesic)) used on the released CSV")
kt = np.zeros(N)
first = np.full(N, -1)
for gi in np.argsort(gre)[::-1]:
    first[gk[gi]] = gi
has = first >= 0
kt[has] = gkap[first[has]]
corr_all = np.corrcoef(y[has], -kt[has])[0, 1]
P(f"corr(sigma - slope/2, -kappa~) over knots with a geodesic < 1.5: {corr_all:+.3f} (+kappa~: {np.corrcoef(y[has], kt[has])[0, 1]:+.3f}); n = {int(has.sum())}")
qs = np.quantile(shortest[has], [0, .1, .25, .5, .75, 1.0])
P("| shortest Re(cl) range | n | corr(y, -kappa~) | corr(y, -kappa_odd(t=1.5)) | mean abs kappa~ |")
P("|---|---|---|---|---|")
s15, c15 = knot_sums((gre < 1.5) & godd, gkap)
for lo, hi in zip(qs[:-1], qs[1:]):
    m = has & (shortest >= lo) & (shortest <= hi)
    cc = np.corrcoef(y[m], -kt[m])[0, 1] if kt[m].std() > 0 else float("nan")
    c2 = np.corrcoef(y[m], -s15[m])[0, 1] if s15[m].std() > 0 else float("nan")
    P(f"| [{lo:.2f}, {hi:.2f}] | {int(m.sum())} | {cc:+.3f} | {c2:+.3f} | {np.abs(kt[m]).mean():.2f} |")
P("")
# R^2 / exactness comparison on the whole sample, kappa~ with beta fitted vs theorem sum with beta = 1
def r2_of(pr, mask):
    yy = y[mask]; pr = pr[mask]
    return float(1 - ((yy - pr) ** 2).sum() / ((yy - yy.mean()) ** 2).sum())
allm = np.ones(N, bool)
P("| predictor of y = sigma - slope/2 | R^2 (beta = 1), all knots | R^2 (beta = 1), knots with a geodesic<1.5 | exact (round to even) | d_exact vs baseline |")
P("|---|---|---|---|---|")
for name, cs in (("-kappa~ (shortest geodesic, ungated)", kt), ("-sum kappa, odd, t=0.5", knot_sums((gre < 0.5) & godd, gkap)[0]),
                 ("-sum kappa, odd, t=1.5", s15), ("-sum kappa, all, t=1.5", knot_sums(gre < 1.5, gkap)[0])):
    sh = slope / 2 - cs
    ex = (even_round(sh) == sig).mean()
    P(f"| {name} | {r2_of(-cs, allm):+.3f} | {r2_of(-cs, has):+.3f} | {ex:.4f} | {ex - base_exact.mean():+.4f} |")
P("")

# ------------------------------------------------------------------ outputs
res["baseline"] = {"mae": float(base_err.mean()), "exact": float(base_exact.mean())}
json.dump(res, open(os.path.join(a.outdir, "results.json"), "w"), indent=1, default=str)
open(os.path.join(a.outdir, "results.md"), "w").write("\n".join(out_md))

# per-knot table (csv.gz): first 5 shortest geodesics
tab_rows = []
order_g = np.argsort(gre, kind="stable")
per_knot = [[] for _ in range(N)]
for gi in order_g:
    per_knot[gk[gi]].append(gi)
for i in range(N):
    row = dict(braid=df.braid[i], ncross=int(df.ncross[i]), nstrands=int(df.nstrands[i]), mode=df["mode"][i], volume=df.volume[i],
               signature=int(df.sigma[i]), lambda_=df.lam_re[i], mu_re=df.mu_re[i], mu_im=df.mu_im[i], slope=df.slope[i],
               isosig=df.isosig[i], n_geodesics_lt_1p5=int(ngeo[i]))
    for k in range(5):
        if k < len(per_knot[i]):
            gi = per_knot[i][k]
            row[f"g{k + 1}_re"] = gre[gi]; row[f"g{k + 1}_im"] = gim[gi]; row[f"g{k + 1}_linking"] = int(glk[gi])
            row[f"g{k + 1}_tw_p"] = int(gp[gi]); row[f"g{k + 1}_tw_q"] = int(gq[gi]); row[f"g{k + 1}_kappa"] = int(gkap[gi])
        else:
            for nm in ("re", "im", "linking", "tw_p", "tw_q", "kappa"):
                row[f"g{k + 1}_{nm}"] = np.nan
    tab_rows.append(row)
pd.DataFrame(tab_rows).to_csv(os.path.join(a.outdir, "table.csv.gz"), index=False, compression="gzip")
print("done")
