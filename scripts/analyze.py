"""CPU stage: every table from the score store. Never needs a GPU.

    python scripts/analyze.py eval  KEY [KEY ...]     # C1/C2/C5 tables, calib/<key>.json, Q2 + C3
    python scripts/analyze.py compare KEY_A KEY_B      # paired AUC difference (C2, C4)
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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.calibration import Calibration  # noqa: E402
from authidiocy.metrics import auc_ci, paired_auc_diff, tpr_ci  # noqa: E402
from authidiocy.store import ScoreStore  # noqa: E402

STORE = ROOT / "results" / "scores"
RES = ROOT / "results"
CAL = ROOT / "calib"
MANIFEST = ROOT / "manifests" / "main.csv"
K_EMBED = 512
# Brokman et al. Table 3 as extracted by a summariser: VERIFY AGAINST THE PDF before quoting.
PAPER_C1 = {"ADM": 0.68, "BigGAN": 0.86, "GLIDE": 0.95, "Midjourney": 0.63, "SD14": 0.78,
            "SD15": 0.80, "VQDM": 0.87, "Wukong": 0.79}


# ---------------------------------------------------------------- helpers
def load(key: str) -> tuple[pd.DataFrame, np.ndarray | None, dict]:
    st = ScoreStore(STORE, key)
    df = st.load().drop_duplicates("id")
    cols = ["id", "set", "label", "generator"]
    mans = [pd.read_csv(MANIFEST)[cols]]
    if (ROOT / "manifests" / "holdout.csv").exists():
        mans.append(pd.read_csv(ROOT / "manifests" / "holdout.csv")[cols])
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
    json.dump({"auc_fixed_weights": auc_ci(y[te], o * C[te]),
               "auc_fitted_weights_dev": fit_auc,
               "fitted_coef_standardised": coef},
              open(out / "q2_weights.json", "w"), indent=1, default=float)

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
    json.dump({"delta": delta, "B_real": stat[0][1], "W_real": stat[0][2],
               "B_fake": stat[1][1], "W_fake": stat[1][2], "s_max": smax},
              open(out / "q3_variances.json", "w"), indent=1, default=float)


def cmd_eval(keys, how):
    for key in keys:
        try:
            eval_one(key, how)
        except Exception as e:  # noqa: BLE001  one bad key must not sink the rest
            print(f"[{key}] eval failed: {type(e).__name__}: {e}")


def calib_for(key: str) -> Calibration:
    f = CAL / f"{key}.json"
    return Calibration.load(f if f.exists() else CAL / f"{key.split('__holdout')[0]}.json")


def eval_one(key, how):
    if True:
        df, terms, cfg = load(key)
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
    """C6: random forest on [zero-shot C, few-shot probe score] vs the probe alone.

    Protocol A (paper-like, in-distribution): 5-fold CV over the test set.
    Protocol B (leave-one-generator-out): train the forest on reals + 7 generators, test on the
    held-out one. Caveat: the few-shot probe itself was trained on all eight generators' train
    split, so B only removes the held-out generator from the *fusion* stage.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold

    dz, _, _ = load(k_zero)
    df_, _, _ = load(k_few)
    m = dz[dz.set == "test"].merge(df_[["id", "score"]], on="id", suffixes=("_z", "_f"))
    X, y, g = m[["score_z", "score_f"]].to_numpy(), m.label.to_numpy(), m.generator.to_numpy()

    def rf():
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0)

    pf, pr = np.zeros(len(m)), np.zeros(len(m))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        pf[te] = rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pr[te] = rf().fit(X[tr, 1:], y[tr]).predict_proba(X[te, 1:])[:, 1]
    rows = [{"protocol": "A_cv", "generator": "ALL",
             **dict(zip(("diff", "lo", "hi"), paired_auc_diff(y, pf, pr))),
             "auc_fused": roc_auc_score(y, pf), "auc_fewshot": roc_auc_score(y, pr)}]
    reals = np.where(y == 0)[0]
    rng = np.random.default_rng(0)
    for gg in sorted(set(g[y == 1])):
        rr = rng.permutation(reals)
        r_te, r_tr = rr[: len(rr) // 4], rr[len(rr) // 4 :]
        tr = np.r_[r_tr, np.where((y == 1) & (g != gg))[0]]
        te = np.r_[r_te, np.where(g == gg)[0]]
        a_f = rf().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        a_r = rf().fit(X[tr, 1:], y[tr]).predict_proba(X[te, 1:])[:, 1]
        rows.append({"protocol": "B_logo", "generator": gg,
                     **dict(zip(("diff", "lo", "hi"), paired_auc_diff(y[te], a_f, a_r))),
                     "auc_fused": roc_auc_score(y[te], a_f),
                     "auc_fewshot": roc_auc_score(y[te], a_r)})
    t = pd.DataFrame(rows)
    t.to_csv(RES / f"c6_fusion__{k_zero}__{k_few}.csv", index=False)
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
    json.dump(dict(zip(X.columns, lr.coef_[0].tolist())), open(out / "coef.json", "w"),
              indent=1)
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
    lines = ["# Results summary", "", "AUC [bootstrap 95% CI] on the test set. Generated by "
             "`scripts/analyze.py summary`; do not edit by hand.", "",
             wide[cols].to_markdown(), "",
             "Paper reference (Brokman et al. Table 3, UNVERIFIED extraction): "
             + ", ".join(f"{k} {v}" for k, v in PAPER_C1.items())]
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
    elif a.cmd == "metadata":
        cmd_metadata()
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
