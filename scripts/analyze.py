"""CPU stage: every table from the score store. Never needs a GPU.

    python scripts/analyze.py eval  KEY [KEY ...]     # C1/C2/C5 tables, calib/<key>.json, Q2 + C3
    python scripts/analyze.py compare KEY_A KEY_B      # paired AUC difference (C2, C4)
    python scripts/analyze.py holdout-strata           # holdout AUC / FPR by real-photo size
    python scripts/analyze.py variance KEY_IID KEY_ANTI  # Q3: antithetic gain vs odd/even prediction
    python scripts/analyze.py metadata                 # Q1(i): classifier that never sees pixels
    python scripts/analyze.py summary                  # results/summary.md

Orientation (which direction means AI) comes from the method (RIGID, trained: +1) or, for the
manifold criterion, from the DEV set. The test set never chooses it. `auc_oracle` =
max(AUC, 1 - AUC) is reported separately and labelled as such.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.calibration import Calibration
from authidiocy.metrics import auc_ci, paired_auc_diff, tpr_ci
from authidiocy.store import ScoreStore

STORE = ROOT / "results" / "scores"
RES = ROOT / "results"
CAL = ROOT / "calib"
MANIFEST = ROOT / "manifests" / "main.csv"
HOLDOUT = ROOT / "manifests" / "holdout.csv"
TRAIN_POOL = ROOT / "manifests" / "train_pool.csv"
K_EMBED = 512
# Brokman et al. Table 3, transcribed from the arXiv HTML (not checked against the PDF). The 22
# rows average to the paper's printed 0.8350 / 0.4392. Its GLIDE rows are named like UnivFD's
# variants, and the paper does not say which benchmark they come from.
PAPER_C1 = {"ADM": 0.68, "BigGAN": 0.86, "GLIDE": 0.95, "Midjourney": 0.63, "SD14": 0.78,
            "SD15": 0.80, "VQDM": 0.87, "Wukong": 0.79}


# ---------------------------------------------------------------- helpers
def holdout_manifest() -> pd.DataFrame:
    """The modern holdout without images that are also in the training pool (matched by sha1)."""
    h = pd.read_csv(HOLDOUT)
    if TRAIN_POOL.exists() and "sha1" in h:
        pool = set(pd.read_csv(TRAIN_POOL, usecols=["sha1"]).sha1)
        h = h[~h.sha1.isin(pool)]
    return h


def load(key: str) -> tuple[pd.DataFrame, np.ndarray | None, dict]:
    st = ScoreStore(STORE, key)
    df = st.load().drop_duplicates("id")
    cols = ["id", "set", "label", "generator"]
    mans = [pd.read_csv(MANIFEST)[cols]]
    if HOLDOUT.exists():
        mans.append(holdout_manifest()[cols])
    man = pd.concat(mans)
    df = df.merge(man, on="id", how="inner").reset_index(drop=True)
    terms = st.terms(df) if "terms" in df else None
    return df, terms, st.config()


def aggregate(terms: np.ndarray) -> np.ndarray:
    b, d, k = (terms[..., j].mean(-1) for j in range(3))
    rk = math.sqrt(K_EMBED)
    return 1.0 + (rk * b - d + k) / (rk + 2.0)


def per_pert(terms: np.ndarray) -> np.ndarray:
    rk = math.sqrt(K_EMBED)
    return 1.0 + (rk * terms[..., 0] - terms[..., 1] + terms[..., 2]) / (rk + 2.0)


def dev_orientation(df: pd.DataFrame, s: np.ndarray) -> int:
    dv = df.set == "dev"
    if dv.sum() == 0 or df.label[dv].nunique() < 2:
        return 1
    return 1 if roc_auc_score(df.label[dv], s[dv]) >= 0.5 else -1


def orientation_for(key: str, df, s, how: str) -> tuple[int, str]:
    if how == "method" or (how == "auto" and not key.startswith("manifold")):
        return 1, "method"
    return dev_orientation(df, s), "dev"


def auc_table(y, o, gen, thr, key):
    a, lo, hi = auc_ci(y, o)
    t, tlo, thi = tpr_ci(o[y == 1], thr)
    raw = roc_auc_score(y, o)
    rows = [{"key": key, "generator": "ALL", "auc": a, "lo": lo, "hi": hi,
             "auc_oracle": max(raw, 1 - raw), "tpr_at_5fpr": t, "tpr_lo": tlo, "tpr_hi": thi,
             "fpr_test_reals": float((o[y == 0] > thr).mean()), "n_fake": int((y == 1).sum()),
             "n_real": int((y == 0).sum())}]
    for g in sorted(set(gen[y == 1])):
        msk = (y == 0) | (gen == g)
        a, lo, hi = auc_ci(y[msk], o[msk])
        t, tlo, thi = tpr_ci(o[gen == g], thr)
        rows.append({"key": key, "generator": g, "auc": a, "lo": lo, "hi": hi,
                     "auc_oracle": max(a, 1 - a), "tpr_at_5fpr": t, "tpr_lo": tlo,
                     "tpr_hi": thi, "n_fake": int((gen == g).sum()),
                     "n_real": int((y == 0).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- eval
def term_analysis(key, df, terms, out: Path):
    te, dv = (df.set == "test").to_numpy(), (df.set == "dev").to_numpy()
    y = df.label.to_numpy()
    names = ["bias", "D", "kappa"]
    means = terms.mean(1)  # (N, 3)
    rk = math.sqrt(K_EMBED)
    w = np.array([rk, -1.0, 1.0]) / (rk + 2.0)
    C = aggregate(terms)
    rows = []
    for j, nm in enumerate(names):
        o = dev_orientation(df, means[:, j])
        a, lo, hi = auc_ci(y[te], o * means[te, j])
        contrib = np.cov(w[j] * means[te, j], C[te])[0, 1] / C[te].var(ddof=1)
        keep = [i for i in range(3) if i != j]
        Cdel = 1.0 + (means[:, keep] @ w[keep])
        od = dev_orientation(df, Cdel)
        rows.append({"term": nm, "auc_alone": a, "lo": lo, "hi": hi, "orientation_dev": o,
                     "share_of_var_C": contrib,
                     "auc_C_without_term": auc_ci(y[te], od * Cdel[te])[0]})
    fit_auc, coef = None, None
    if dv.sum() > 10 and len(set(y[dv])) == 2:  # fitted weights need a dev set
        sc = StandardScaler().fit(means[dv])
        lr = LogisticRegression().fit(sc.transform(means[dv]), y[dv])
        fit_auc = auc_ci(y[te], lr.decision_function(sc.transform(means[te])))
        coef = dict(zip(names, lr.coef_[0].tolist()))
    o = dev_orientation(df, C)
    pd.DataFrame(rows).to_csv(out / "q2_terms.csv", index=False)
    (out / "q2_weights.json").write_text(json.dumps(
        {"auc_fixed_weights": auc_ci(y[te], o * C[te]), "auc_fitted_weights_dev": fit_auc,
         "fitted_coef_standardised": coef}, indent=1, default=float))

    # C3 / Q3: AUC(s) on prefixes, and the binormal prediction from B and W
    smax = terms.shape[1]
    c = o * per_pert(terms[te])  # (Nt, s) oriented per-perturbation scores
    yt = y[te]
    stat = {}
    for cls in (0, 1):
        ci = c[yt == cls]
        W = ci.var(1, ddof=1).mean()
        B = ci.mean(1).var(ddof=1) - W / smax
        stat[cls] = (ci.mean(), B, W)
    delta = stat[1][0] - stat[0][0]
    prow = []
    s_list = [s for s in (1, 2, 4, 8, 16, 32, 64) if s <= smax]
    for s in s_list:
        a, lo, hi = auc_ci(yt, c[:, :s].mean(1), n_boot=500)
        pred = stats.norm.cdf(delta / math.sqrt(stat[0][1] + stat[1][1]
                                                + (stat[0][2] + stat[1][2]) / s))
        prow.append({"s": s, "auc": a, "lo": lo, "hi": hi, "auc_binormal_pred": pred})
    pd.DataFrame(prow).to_csv(out / "c3_auc_vs_s.csv", index=False)
    (out / "q3_variances.json").write_text(json.dumps(
        {"delta": delta, "B_real": stat[0][1], "W_real": stat[0][2], "B_fake": stat[1][1],
         "W_fake": stat[1][2], "s_max": smax}, indent=1, default=float))


def cmd_eval(keys, how):
    failed = []
    for key in keys:
        try:
            eval_one(key, how)
        except Exception as e:  # noqa: BLE001  one bad key must not sink the rest...
            print(f"[{key}] eval failed: {type(e).__name__}: {e}")
            failed.append((key, f"{type(e).__name__}: {e}"))
    if failed:  # ...but the run as a whole must not look green
        print(f"\n{len(failed)} of {len(keys)} keys failed:", file=sys.stderr)
        for key, why in failed:
            print(f"  {key}: {why}", file=sys.stderr)
        raise SystemExit(1)


SUB_RE = re.compile(r"__sub(\d+)(?:__|$)")


def incomplete_subsample(key: str, df: pd.DataFrame, man: pd.DataFrame) -> str | None:
    """Message if a `__sub<N>` store lacks test fakes the subsample should contain, else None.

    N is the number of fakes per generator per set, so a generator of the main manifest's test
    set must have min(N, its test size) rows in the store. A killed run leaves fewer.
    """
    m = SUB_RE.search(key)
    if not m:
        return None
    n = int(m.group(1))
    want = man[(man.set == "test") & (man.label == 1)].groupby("generator").size()
    have = df[(df.set == "test") & (df.label == 1)].groupby("generator").size()
    short = {g: (int(have.get(g, 0)), min(n, int(c))) for g, c in want.items()
             if have.get(g, 0) < min(n, int(c))}
    if not short:
        return None
    got, need = (sum(v[i] for v in short.values()) for i in (0, 1))
    return ("incomplete sub-sampled store (per generator, have/want: "
            + ", ".join(f"{g} {h}/{w}" for g, (h, w) in sorted(short.items()))
            + f"); {got} of {need} test fakes in the short generators")


def calib_for(key: str) -> Calibration:
    f = CAL / f"{key}.json"
    return Calibration.load(f if f.exists() else CAL / f"{key.split('__holdout')[0]}.json")


def eval_one(key, how):
    df, terms, cfg = load(key)
    if df.empty:
        raise ValueError("the score store has no rows that match the manifests")
    if (df.set == "test").any():
        why = incomplete_subsample(key, df, pd.read_csv(MANIFEST))
        if why:
            print(f"[{key}] SKIPPED, {why}. Finish the extraction and rerun; "
                  "not counted as a failure.")
            return
    s = df.score.to_numpy()
    orient, src = orientation_for(key, df, s, how)
    cal = Calibration(detector=key, config=cfg,
                      scores=s[(df.set == "calib").to_numpy()].tolist(),
                      orientation=orient, orientation_source=src,
                      source="Tiny-GenImage validation, manifests/main.csv calib set")
    base = CAL / f"{key.split('__holdout')[0]}.json"
    if len(cal.scores) or "__holdout" not in key:
        # saved even without calib reals (ablation subsets): the orientation lives here
        cal.save(CAL / f"{key}.json")
        thr = cal.threshold
    elif base.exists():  # holdout: reuse the main real-only threshold and direction
        bc = Calibration.load(base)
        orient, src, thr = bc.orientation, f"{bc.orientation_source} (main)", bc.threshold
    else:
        thr = float("nan")
    te = (df.set == "test").to_numpy()
    if df.label[te].nunique() < 2:
        print(f"[{key}] no labelled test rows; calibration saved only")
        return
    out = RES / key
    out.mkdir(parents=True, exist_ok=True)
    tab = auc_table(df.label.to_numpy()[te], orient * s[te],
                    df.generator.to_numpy()[te], thr, key)
    tab["orientation"], tab["orientation_source"] = orient, src
    tab.to_csv(out / "per_generator.csv", index=False)
    if terms is not None:
        term_analysis(key, df, terms, out)
    print(f"\n[{key}] orientation {orient:+d} ({src})")
    print(tab[["generator", "auc", "lo", "hi", "auc_oracle", "tpr_at_5fpr"]]
          .round(3).to_string(index=False))


def cmd_compare(a, b):
    da, _, _ = load(a)
    db, _, _ = load(b)
    oa, ob = calib_for(a).orientation, calib_for(b).orientation
    m = da[da.set == "test"].merge(db[db.set == "test"][["id", "score"]], on="id",
                                   suffixes=("_a", "_b"))
    y, g = m.label.to_numpy(), m.generator.to_numpy()
    sa, sb = oa * m.score_a.to_numpy(), ob * m.score_b.to_numpy()
    rows = [{"generator": "ALL", **dict(zip(("diff", "lo", "hi"), paired_auc_diff(y, sa, sb)))}]
    for gg in sorted(set(g[y == 1])):
        k = (y == 0) | (g == gg)
        rows.append({"generator": gg,
                     **dict(zip(("diff", "lo", "hi"), paired_auc_diff(y[k], sa[k], sb[k])))})
    t = pd.DataFrame(rows)
    t.to_csv(RES / f"compare__{a}__vs__{b}.csv", index=False)
    print(f"AUC({a}) - AUC({b}), paired bootstrap:\n{t.round(3).to_string(index=False)}")


def cmd_variance(k_iid, k_anti):
    """Q3: measured antithetic variance ratio vs the odd/even prediction, per image."""
    di, ti, _ = load(k_iid)
    da, ta, _ = load(k_anti)
    if ti is None or ta is None or not len(di) or not len(da):
        print(f"variance: missing per-perturbation terms for {k_iid} or {k_anti}; skipped")
        return
    ci, ca = per_pert(ti), per_pert(ta)
    s = ca.shape[1] - ca.shape[1] % 2
    pairs = ca[:, :s].reshape(len(ca), s // 2, 2)
    even, odd = pairs.mean(2), (pairs[..., 0] - pairs[..., 1]) / 2
    var_iid = ci.var(1, ddof=1) / ci.shape[1]  # Var of the iid estimator of C, per image
    var_anti = even.var(1, ddof=1) / (s // 2)  # Var of the antithetic estimator at the same s
    v_e, v_o = even.var(1, ddof=1), odd.var(1, ddof=1)
    pred = 2 * v_e / (v_e + v_o)
    by = pd.DataFrame({"id": di.id, "var_iid": var_iid * ci.shape[1] / s}).merge(
        pd.DataFrame({"id": da.id, "var_anti": var_anti, "pred_ratio": pred}), on="id")
    by["ratio"] = by.var_anti / by.var_iid
    by.to_csv(RES / f"q3_antithetic__{k_anti}.csv", index=False)
    print(by[["ratio", "pred_ratio"]].median().round(3).to_string())


def cmd_fusion(k_zero, k_few):
    """C6: does fusing the zero-shot score with the few-shot probe beat the probe's own score?

    The comparison is against the RAW few-shot score (no model fitted on it). The old column
    `auc_fewshot` (a random forest on that one score) is kept for transparency: a forest on a
    single score is a worse monotone rule than the score itself, so it is not the baseline.

    Protocol A (paper-like, in-distribution): 5-fold CV over the test set; out-of-fold
    predictions of a random forest and a standardised logistic regression on both scores.
    Protocol B (leave-one-generator-out): fit the forest on reals + 7 generators, test on the
    held-out one. The same held-out rows score the raw probe, the forest and the one-score
    forest. Caveat: the few-shot probe itself was trained on all eight generators' train split,
    so B only removes the held-out generator from the *fusion* stage. Both protocols use far
    more fusion labels (about 3,000) than the paper's 1,000.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold

    dz, _, _ = load(k_zero)
    df_, _, _ = load(k_few)
    m = dz[dz.set == "test"].merge(df_[["id", "score"]], on="id", suffixes=("_z", "_f"))
    X, y, g = m[["score_z", "score_f"]].to_numpy(), m.label.to_numpy(), m.generator.to_numpy()
    raw = calib_for(k_few).orientation * X[:, 1]  # the few-shot score, oriented, no fitting

    def rf():
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0)

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression())

    def ci(suffix, y_, a_, b_):
        d, lo, hi = paired_auc_diff(y_, a_, b_)
        return {f"diff{suffix}": d, f"lo{suffix}": lo, f"hi{suffix}": hi}

    pf, pr, pl = np.zeros(len(m)), np.zeros(len(m)), np.zeros(len(m))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        pf[te] = rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pr[te] = rf().fit(X[tr, 1:], y[tr]).predict_proba(X[te, 1:])[:, 1]
        pl[te] = lr().fit(X[tr], y[tr]).decision_function(X[te])
    rows = [{"protocol": "A_cv", "generator": "ALL", "n_test": len(y),
             "auc_raw_fewshot": roc_auc_score(y, raw),
             "auc_fused": roc_auc_score(y, pf), "auc_fused_logistic": roc_auc_score(y, pl),
             "auc_fewshot": roc_auc_score(y, pr),
             **ci("_fused_vs_raw", y, pf, raw), **ci("_logistic_vs_raw", y, pl, raw),
             **ci("", y, pf, pr)}]
    reals = np.where(y == 0)[0]
    rng = np.random.default_rng(0)
    for gg in sorted(set(g[y == 1])):
        rr = rng.permutation(reals)
        r_te, r_tr = rr[: len(rr) // 4], rr[len(rr) // 4 :]
        tr = np.r_[r_tr, np.where((y == 1) & (g != gg))[0]]
        te = np.r_[r_te, np.where(g == gg)[0]]
        a_f = rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        a_r = rf().fit(X[tr, 1:], y[tr]).predict_proba(X[te, 1:])[:, 1]
        rows.append({"protocol": "B_logo", "generator": gg, "n_test": len(te),
                     "auc_raw_fewshot": roc_auc_score(y[te], raw[te]),
                     "auc_fused": roc_auc_score(y[te], a_f),
                     "auc_fused_logistic": np.nan, "auc_fewshot": roc_auc_score(y[te], a_r),
                     **ci("_fused_vs_raw", y[te], a_f, raw[te]),
                     "diff_logistic_vs_raw": np.nan, "lo_logistic_vs_raw": np.nan,
                     "hi_logistic_vs_raw": np.nan, **ci("", y[te], a_f, a_r)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / f"c6_fusion__{k_zero}__{k_few}.csv", index=False)
    print(t.round(3).to_string(index=False))


# real-photo size strata of the holdout, by long side in pixels
STRATA = {"small": lambda ls: ls <= 640, "mid": lambda ls: (ls > 640) & (ls < 1024),
          "large": lambda ls: ls >= 1024, "all": lambda ls: np.ones(len(ls), bool)}
HOLDOUT_DETECTORS = [  # (label, holdout store key); each at the regime it was evaluated in
    ("manifold (raw)", "manifold-clip_iid_s8_blip_shared__raw__holdout"),
    ("RIGID-large (raw)", "rigid-dinov2-large_lam0.05__raw__holdout"),
    ("RIGID-base (jpeg96)", "rigid-dinov2-base_lam0.05__jpeg96__holdout"),
    ("trained probe-all8 (jpeg96)", "trained-probe-all8__jpeg96__holdout")]


def strata_rows(label, key, y, o, long_side, thr):
    """One row per real-size stratum: reals of that size against ALL holdout fakes."""
    rows = []
    for name, sel in STRATA.items():
        k = (y == 1) | sel(long_side)
        yk, ok = y[k], o[k]
        n_real = int((yk == 0).sum())
        if n_real < 2 or (yk == 1).sum() < 2:
            continue
        a, lo, hi = auc_ci(yk, ok)
        fpr = float((ok[yk == 0] > thr).mean()) if not math.isnan(thr) else float("nan")
        rows.append({"detector": label, "key": key, "stratum": name, "n_real": n_real,
                     "n_fake": int((yk == 1).sum()), "auc": a, "lo": lo, "hi": hi,
                     "fpr_at_main_threshold": fpr})
    return rows


def cmd_holdout_strata():
    """Holdout AUC and FPR split by the long side of the real photos.

    Strata: small <= 640 px, mid 641-1023, large >= 1024. The fakes are mostly large and the
    reals mostly small, so the pooled holdout AUC partly measures image size. Each stratum
    compares its reals with ALL holdout fakes; FPR is the share of that stratum's reals above
    the main (Tiny-GenImage) calibration threshold. Size-only scores are included as a
    reference (log h/w: its sign was picked by looking at the holdout, so it is an upper-ish
    reference, not a detector). Holdout images that are also in the training pool are excluded
    (by sha1).
    """
    hm = holdout_manifest().set_index("id")
    rows = []
    for label, key in HOLDOUT_DETECTORS:
        df, _, _ = load(key)
        df = df[df.set == "test"]
        cal = calib_for(key)
        d = hm.loc[df.id]
        ls = np.maximum(d.width.to_numpy(), d.height.to_numpy())
        rows += strata_rows(label, key, df.label.to_numpy(), cal.orientation * df.score.to_numpy(),
                            ls, cal.threshold)
    ref = hm.loc[hm.index.isin(load(HOLDOUT_DETECTORS[0][1])[0].id)]
    w, h = ref.width.to_numpy(float), ref.height.to_numpy(float)
    ls = np.maximum(w, h)
    for label, o in (("log-pixels only", np.log(w * h)),
                     ("aspect-ratio only (log h/w)", np.log(h / w))):
        rows += strata_rows(label, "", ref.label.to_numpy(), o, ls, float("nan"))
    t = pd.DataFrame(rows)
    t.to_csv(RES / "holdout_by_real_size.csv", index=False)
    print(t.round(3).to_string(index=False))


def cmd_metadata():
    m = pd.read_csv(MANIFEST)
    X = pd.DataFrame({
        "log_w": np.log(m.width), "log_h": np.log(m.height),
        "aspect": np.log(m.width / m.height), "bpp": m.nbytes / (m.width * m.height),
        "is_jpeg": (m.format == "JPEG").astype(float), "is_png": (m.format == "PNG").astype(float),
    })
    dv, te = (m.set == "dev").to_numpy(), (m.set == "test").to_numpy()
    sc = StandardScaler().fit(X[dv])
    lr = LogisticRegression(max_iter=1000).fit(sc.transform(X[dv]), m.label[dv])
    s = lr.decision_function(sc.transform(X))
    out = RES / "metadata-baseline"
    out.mkdir(parents=True, exist_ok=True)
    tab = auc_table(m.label.to_numpy()[te], s[te], m.generator.to_numpy()[te], np.nan,
                    "metadata-baseline")
    tab.to_csv(out / "per_generator.csv", index=False)
    (out / "coef.json").write_text(json.dumps(dict(zip(X.columns, lr.coef_[0].tolist())),
                                              indent=1))
    print("Q1(i) metadata-only classifier (fit on dev, evaluated on test):")
    print(tab[["generator", "auc", "lo", "hi"]].round(3).to_string(index=False))


def cmd_summary():
    tabs = [pd.read_csv(f) for f in sorted(RES.glob("*/per_generator.csv"))]
    if not tabs:
        print("no results yet")
        return
    t = pd.concat(tabs)
    t["cell"] = t.apply(lambda r: f"{r.auc:.3f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1)
    wide = t.pivot(index="key", columns="generator", values="cell")
    cols = ["ALL"] + [c for c in wide.columns if c != "ALL"]
    ref = ("Paper reference (Brokman et al. Table 3; transcribed from the arXiv HTML; the 22 "
           "rows average to the paper's printed 0.8350 / 0.4392; its GLIDE rows may not be "
           "GenImage's): " + ", ".join(f"{k} {v}" for k, v in PAPER_C1.items()))
    intro = ("AUC [bootstrap 95% CI] on the test set. Generated by "
             "`scripts/analyze.py summary`; do not edit by hand.")
    lines = ["# Results summary", "", intro, "", wide[cols].to_markdown(), "", ref]
    for key in wide.index:
        if key.startswith("manifold"):
            sub = t[(t.key == key) & t.generator.isin(PAPER_C1)]
            if len(sub) >= 4:
                r = stats.spearmanr(sub.auc, sub.generator.map(PAPER_C1)).statistic
                lines.append(f"- `{key}`: Spearman vs paper = {r:.2f} over {len(sub)} generators")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("keys", nargs="+")
    e.add_argument("--orientation", default="auto", choices=["auto", "method", "dev"])
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    v = sub.add_parser("variance")
    v.add_argument("iid")
    v.add_argument("anti")
    fu = sub.add_parser("fusion")
    fu.add_argument("zero")
    fu.add_argument("few")
    sub.add_parser("holdout-strata")
    sub.add_parser("metadata")
    sub.add_parser("summary")
    a = p.parse_args()
    if a.cmd == "eval":
        cmd_eval(a.keys, a.orientation)
    elif a.cmd == "compare":
        cmd_compare(a.a, a.b)
    elif a.cmd == "variance":
        cmd_variance(a.iid, a.anti)
    elif a.cmd == "fusion":
        cmd_fusion(a.zero, a.few)
    elif a.cmd == "holdout-strata":
        cmd_holdout_strata()
    elif a.cmd == "metadata":
        cmd_metadata()
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
