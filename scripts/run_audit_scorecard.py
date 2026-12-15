"""Run the General 4-Axis Null-Operator Audit Suite on all available score stores (CPU only).

Always evaluates the committed detectors in results/scores/ and results/holdout_by_real_size.csv:
  1. Brokman et al. (ICLR 2025) — SD v1.4 (full n=3,750 jpeg96 vs zero, echo, 3x random_init)
  2. Brokman et al. (ICLR 2025) — SD 2.0-base (full n=3,750 jpeg96 vs zero, random_init)
  3. RIGID-Large (DINOv2 ViT-L/14, lam=0.05)
  4. RIGID-Base (DINOv2 ViT-B/14, lam=0.05)
  5. Trained CLIP Linear Probe (probe-all8, jpeg96)

And automatically discovers and grades any completed Colab GPU suites in results/scores/:
  6. Suite A1: AEROBLADE (CVPR 2024, order-1 LPIPS-VGG2) vs structure-matched nulls
  7. Suite A2: DID (2026, order-2 LPIPS-VGG2) vs structure-matched nulls
  8. Suite B1: DIRE-Step (1-step pixel diffusion recon) vs vae_only / zero / random_init
  9. Suite B2: LaRE2-Step (1-step latent diffusion recon) vs zero / random_init
 10. Suite C1: ExactScore Antithetic Hutchinson-Laplacian (Theorem 3) vs zero / random_init
 11. Suite C2: ExactScore Multi-Scale DSM / ELBO (Theorem 3) vs zero / random_init

Outputs:
  - results/audit_scorecard/audit_cards.json
  - results/audit_scorecard/audit_scorecard.csv
  - results/audit_scorecard/audit_scorecard.md
  - results/audit_scorecard/F_audit_scorecard.png
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.audit import (
    AuditCard,
    build_audit_card,
    cards_to_markdown,
    run_calibration_audit,
    run_direction_audit,
    run_mechanism_audit,
    run_provenance_audit,
    save_audit_cards,
)
from authidiocy.store import ScoreStore

SCORES = ROOT / "results" / "scores"
OUT = ROOT / "results" / "audit_scorecard"

MAIN_MANIFEST = pd.read_csv(ROOT / "manifests" / "main.csv").set_index("id")
HOLDOUT_PATH = ROOT / "manifests" / "holdout.csv"
if HOLDOUT_PATH.exists():
    _h = pd.read_csv(HOLDOUT_PATH)
    _tp = ROOT / "manifests" / "train_pool.csv"
    if _tp.exists() and "sha1" in _h.columns:
        _train_sha = set(pd.read_csv(_tp)["sha1"])
        _h = _h[~_h["sha1"].isin(_train_sha)]
    HOLDOUT_MANIFEST = _h.set_index("id")
else:
    HOLDOUT_MANIFEST = None


def _store_exists(run_key: str) -> bool:
    d = SCORES / run_key
    return d.is_dir() and any(d.glob("part-*.parquet"))


def _load_df(run_key: str, col: str = "score", negate: bool = False) -> pd.DataFrame:
    cols = ["id", col] if col != "score" else ["id", "score"]
    df = ScoreStore(SCORES, run_key).load(columns=cols)
    df = df.drop_duplicates("id").set_index("id")
    if col != "score":
        df = df.rename(columns={col: "score"})
    if negate:
        df["score"] = -df["score"]
    return df.join(MAIN_MANIFEST[["set", "label", "generator"]], how="inner")


def _load_holdout_df(run_key: str, col: str = "score", negate: bool = False) -> pd.DataFrame | None:
    if HOLDOUT_MANIFEST is None or not _store_exists(run_key):
        return None
    cols = ["id", col] if col != "score" else ["id", "score"]
    df = ScoreStore(SCORES, run_key).load(columns=cols)
    df = df.drop_duplicates("id").set_index("id")
    if col != "score":
        df = df.rename(columns={col: "score"})
    if negate:
        df["score"] = -df["score"]
    return df.join(HOLDOUT_MANIFEST[["label", "generator", "width", "height"]], how="inner")


def _per_gen_from_df(df: pd.DataFrame) -> dict[str, float]:
    te = df[df["set"] == "test"] if "set" in df.columns else df
    reals = te[te["label"] == 0]["score"].to_numpy()
    if len(reals) == 0:
        return {}
    out: dict[str, float] = {}
    for gen, gdf in te[te["label"] == 1].groupby("generator"):
        fakes = gdf["score"].to_numpy()
        if len(fakes) == 0:
            continue
        y = np.concatenate([np.zeros(len(reals)), np.ones(len(fakes))])
        s = np.concatenate([reals, fakes])
        out[str(gen)] = float(roc_auc_score(y, s))
    return out


def _holdout_metrics_from_stores(
    main_df: pd.DataFrame, hold_df: pd.DataFrame | None, sign: float = 1.0
) -> tuple[dict[str, float | None], dict[str, float]]:
    if hold_df is None or len(hold_df) == 0:
        return {"auc_pooled": None, "auc_large": None, "fpr_pooled": None, "fpr_large": None}, {}
    h = hold_df.copy()
    h["score"] = sign * h["score"]
    y_all = h["label"].to_numpy()
    s_all = h["score"].to_numpy()
    auc_pooled = float(roc_auc_score(y_all, s_all)) if len(np.unique(y_all)) == 2 else None

    min_side = np.minimum(h["width"].to_numpy(), h["height"].to_numpy())
    large_mask = (y_all == 1) | ((y_all == 0) & (min_side >= 1024))
    auc_large = (
        float(roc_auc_score(y_all[large_mask], s_all[large_mask]))
        if len(np.unique(y_all[large_mask])) == 2
        else None
    )

    cal_scores = sign * main_df.loc[main_df["set"] == "calib", "score"].to_numpy()
    if len(cal_scores) > 0:
        tau = float(np.quantile(cal_scores, 0.95))
        reals_all = s_all[y_all == 0]
        reals_lg = s_all[(y_all == 0) & (min_side >= 1024)]
        fpr_pooled = float(np.mean(reals_all > tau)) if len(reals_all) else None
        fpr_large = float(np.mean(reals_lg > tau)) if len(reals_lg) else None
    else:
        fpr_pooled = fpr_large = None

    return {
        "auc_pooled": auc_pooled,
        "auc_large": auc_large,
        "fpr_pooled": fpr_pooled,
        "fpr_large": fpr_large,
    }, _per_gen_from_df(h)


def _load_per_gen(run_key: str) -> dict[str, float]:
    p = ROOT / "results" / run_key / "per_generator.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    out = {}
    for _, r in df.iterrows():
        g = str(r["generator"])
        if g.lower() in ("overall", "all", "mean"):
            continue
        out[g] = float(r["auc"])
    return out


def _holdout_stats(hold_df: pd.DataFrame, detector_substr: str) -> dict[str, float | None]:
    sub = hold_df[hold_df["detector"].str.contains(detector_substr, case=False, regex=False)]
    all_r = sub[sub["stratum"] == "all"]
    lg_r = sub[sub["stratum"] == "large"]
    return {
        "auc_pooled": float(all_r["auc"].iloc[0]) if len(all_r) else None,
        "auc_large": float(lg_r["auc"].iloc[0]) if len(lg_r) else None,
        "fpr_pooled": float(all_r["fpr_at_main_threshold"].iloc[0]) if len(all_r) else None,
        "fpr_large": float(lg_r["fpr_at_main_threshold"].iloc[0]) if len(lg_r) else None,
    }


def _audit_suite_family(
    *,
    detector_name: str,
    paper_ref: str,
    claimed_mechanism: str,
    real_key: str,
    null_keys: dict[str, str],
    col: str = "score",
    negate: bool = False,
    holdout_key: str | None = None,
    orient_on_dev: bool = False,
) -> AuditCard | None:
    if not _store_exists(real_key):
        return None
    try:
        real_df = _load_df(real_key, col=col, negate=negate)
    except Exception:
        return None
    if len(real_df) == 0:
        return None

    null_dfs: dict[str, pd.DataFrame] = {}
    for nk, rk in null_keys.items():
        if _store_exists(rk):
            try:
                ndf = _load_df(rk, col=col, negate=negate)
                if len(ndf) > 0:
                    null_dfs[nk] = ndf
            except Exception:
                continue

    ids = real_df.index
    for nf in null_dfs.values():
        ids = ids.intersection(nf.index)
    r_df = real_df.loc[ids]
    if r_df["set"].eq("test").sum() < 20:
        return None

    sign = 1.0
    if orient_on_dev:
        dev_df = r_df[r_df["set"] == "dev"]
        if len(dev_df) > 0 and dev_df["label"].nunique() == 2:
            sign = 1.0 if roc_auc_score(dev_df["label"], dev_df["score"]) >= 0.5 else -1.0

    y = r_df["label"].to_numpy()
    te = r_df["set"].eq("test").to_numpy()
    dev = r_df["set"].eq("dev").to_numpy()
    cal = r_df["set"].eq("calib").to_numpy()

    mech = run_mechanism_audit(
        y=y,
        s_real=sign * r_df["score"].to_numpy(),
        null_scores={k: sign * nf.loc[ids, "score"].to_numpy() for k, nf in null_dfs.items()},
        cal_mask=cal if cal.sum() >= 20 else None,
        dev_mask=dev if dev.sum() >= 20 else None,
        eval_mask=te,
        n_boot=400,
    )

    h_df = _load_holdout_df(holdout_key, col=col, negate=negate) if holdout_key else None
    h_stats, h_per_gen = _holdout_metrics_from_stores(r_df, h_df, sign=sign)
    prov = run_provenance_audit(
        auc_jpeg96=mech.auc_real,
        auc_holdout_pooled=h_stats["auc_pooled"],
        auc_holdout_size_matched=h_stats["auc_large"],
    )
    r_oriented = r_df.copy()
    r_oriented["score"] = sign * r_oriented["score"]
    direc = run_direction_audit(
        per_gen_main=_per_gen_from_df(r_oriented),
        per_gen_holdout=h_per_gen or None,
        auc_main=mech.auc_real,
        auc_holdout_size_matched=prov.auc_holdout_size_matched,
    )
    calib = run_calibration_audit(
        ood_fpr_large_reals=h_stats["fpr_large"],
        ood_fpr_pooled=h_stats["fpr_pooled"],
    )
    if mech.best_null_name and not np.isnan(mech.delta_mech):
        summary = (
            f"Main AUC {mech.auc_real:.3f} vs dev-sel null {mech.best_null_name} "
            f"({mech.best_null_auc:.3f}, Δ_mech={mech.delta_mech:+.3f}, R²={mech.max_r2_null:.2f})."
        )
    else:
        summary = f"Main AUC {mech.auc_real:.3f} (no paired null stores found)."

    return build_audit_card(
        detector_name=detector_name,
        paper_ref=paper_ref,
        claimed_mechanism=claimed_mechanism,
        mech=mech,
        prov=prov,
        direc=direc,
        calib=calib,
        summary=summary,
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-tag", default="", help="Optional suffix for Suite A/B/C keys, e.g. __sub50")
    args = ap.parse_args()
    stag = args.suite_tag

    hold_path = ROOT / "results" / "holdout_by_real_size.csv"
    hold_df = pd.read_csv(hold_path) if hold_path.exists() else pd.DataFrame()

    cards: list[AuditCard] = []

    # 1. Brokman et al. (ICLR 2025) — SD v1.4 (full n=3,750, jpeg96)
    sd14_real = _load_df("manifold-clip_iid_s8_empty_shared__jpeg96")
    sd14_null_keys = {
        "zero": "manifold-clip_iid_s8_empty_zero_shared__jpeg96",
        "echo": "manifold-clip_iid_s8_empty_echo_shared__jpeg96",
        "random_init_s0": "manifold-clip_iid_s8_empty_random_init_shared__jpeg96",
        "random_init_s1": "manifold-clip_iid_s8_empty_random_init_useed1_shared__jpeg96",
        "random_init_s2": "manifold-clip_iid_s8_empty_random_init_useed2_shared__jpeg96",
    }
    sd14_nulls = {k: _load_df(v) for k, v in sd14_null_keys.items()}
    ids = sd14_real.index
    for nf in sd14_nulls.values():
        ids = ids.intersection(nf.index)
    r_df = sd14_real.loc[ids]
    y = r_df["label"].to_numpy()
    te = r_df["set"].eq("test").to_numpy()
    dev = r_df["set"].eq("dev").to_numpy()
    cal = r_df["set"].eq("calib").to_numpy()

    mech_sd14 = run_mechanism_audit(
        y=y,
        s_real=r_df["score"].to_numpy(),
        null_scores={k: nf.loc[ids, "score"].to_numpy() for k, nf in sd14_nulls.items()},
        cal_mask=cal,
        dev_mask=dev,
        eval_mask=te,
        n_boot=400,
    )
    h_man = _holdout_stats(hold_df, "manifold")
    prov_sd14 = run_provenance_audit(
        auc_raw=0.739,
        auc_jpeg96=mech_sd14.auc_real,
        auc_holdout_pooled=h_man["auc_pooled"],
        auc_holdout_size_matched=h_man["auc_large"],
    )
    dir_sd14 = run_direction_audit(
        per_gen_main=_load_per_gen("manifold-clip_iid_s8_empty_shared__jpeg96"),
        per_gen_holdout=_load_per_gen("manifold-clip_iid_s8_blip_shared__raw__holdout"),
        auc_main=mech_sd14.auc_real,
        auc_holdout_size_matched=prov_sd14.auc_holdout_size_matched,
    )
    cal_sd14 = run_calibration_audit(
        ood_fpr_large_reals=h_man["fpr_large"],
        ood_fpr_pooled=h_man["fpr_pooled"],
    )
    cards.append(
        build_audit_card(
            detector_name="Manifold-Bias (SD v1.4)",
            paper_ref="Brokman et al., ICLR 2025",
            claimed_mechanism="Diffusion UNet score-manifold curvature & bias",
            mech=mech_sd14,
            prov=prov_sd14,
            direc=dir_sd14,
            calib=cal_sd14,
            summary="Every null UNet (zero, echo, 3x random_init) beats pretrained UNet (p_Holm < 1e-12); inverts on 2024–26 OpenFake.",
        )
    )

    # 2. Brokman et al. (ICLR 2025) — SD 2.0-base (full n=3,750, jpeg96)
    sd2_real = _load_df("manifold-clip_iid_s8_empty_stable-diffusion-2-base_shared__jpeg96")
    sd2_nulls = {
        "zero": _load_df("manifold-clip_iid_s8_empty_stable-diffusion-2-base_zero_shared__jpeg96"),
        "random_init": _load_df("manifold-clip_iid_s8_empty_stable-diffusion-2-base_random_init_shared__jpeg96"),
    }
    ids2 = sd2_real.index
    for nf in sd2_nulls.values():
        ids2 = ids2.intersection(nf.index)
    r2 = sd2_real.loc[ids2]
    mech_sd2 = run_mechanism_audit(
        y=r2["label"].to_numpy(),
        s_real=r2["score"].to_numpy(),
        null_scores={k: nf.loc[ids2, "score"].to_numpy() for k, nf in sd2_nulls.items()},
        cal_mask=r2["set"].eq("calib").to_numpy(),
        dev_mask=r2["set"].eq("dev").to_numpy(),
        eval_mask=r2["set"].eq("test").to_numpy(),
        n_boot=400,
    )
    prov_sd2 = run_provenance_audit(auc_jpeg96=mech_sd2.auc_real)
    dir_sd2 = run_direction_audit(
        per_gen_main=_load_per_gen("manifold-clip_iid_s8_empty_stable-diffusion-2-base_shared__jpeg96"),
        auc_main=mech_sd2.auc_real,
    )
    cal_sd2 = run_calibration_audit()
    cards.append(
        build_audit_card(
            detector_name="Manifold-Bias (SD 2.0-base)",
            paper_ref="Brokman et al., ICLR 2025",
            claimed_mechanism="Diffusion UNet score-manifold curvature & bias",
            mech=mech_sd2,
            prov=prov_sd2,
            direc=dir_sd2,
            calib=cal_sd2,
            summary="Replicates SD v1.4 failure on independent backbone: zero (+0.053) and random_init (+0.056) beat real UNet.",
        )
    )

    # 3. RIGID-Large (DINOv2 ViT-L/14, lam=0.05)
    rig_l = _load_df("rigid-dinov2-large_lam0.05__jpeg96")
    dev_l = rig_l[rig_l["set"] == "dev"]
    sgn_l = 1.0 if roc_auc_score(dev_l["label"], dev_l["score"]) >= 0.5 else -1.0
    mech_rig_l = run_mechanism_audit(
        y=rig_l["label"].to_numpy(),
        s_real=sgn_l * rig_l["score"].to_numpy(),
        null_scores={},
        eval_mask=rig_l["set"].eq("test").to_numpy(),
        n_boot=400,
    )
    h_rig_l = _holdout_stats(hold_df, "RIGID-large")
    prov_rig_l = run_provenance_audit(
        auc_raw=0.851,
        auc_jpeg96=mech_rig_l.auc_real,
        auc_res256=0.812,
        auc_holdout_pooled=h_rig_l["auc_pooled"],
        auc_holdout_size_matched=h_rig_l["auc_large"],
    )
    dir_rig_l = run_direction_audit(
        per_gen_main=_load_per_gen("rigid-dinov2-large_lam0.05__jpeg96"),
        auc_main=mech_rig_l.auc_real,
        auc_holdout_size_matched=prov_rig_l.auc_holdout_size_matched,
    )
    cal_rig_l = run_calibration_audit(
        ood_fpr_large_reals=h_rig_l["fpr_large"],
        ood_fpr_pooled=h_rig_l["fpr_pooled"],
    )
    cards.append(
        build_audit_card(
            detector_name="RIGID (DINOv2-Large)",
            paper_ref="He et al., 2024",
            claimed_mechanism="DINOv2 noise-perturbation robustness asymmetry",
            mech=mech_rig_l,
            prov=prov_rig_l,
            direc=dir_rig_l,
            calib=cal_rig_l,
            summary="Strong on GenImage (0.833), but pooled holdout (0.773) collapses to 0.536 on size-matched ≥1024px reals with 35% FPR.",
        )
    )

    # 4. RIGID-Base (DINOv2 ViT-B/14, lam=0.05)
    if _store_exists("rigid-dinov2-base_lam0.05__jpeg96"):
        rig_b = _load_df("rigid-dinov2-base_lam0.05__jpeg96")
        dev_b = rig_b[rig_b["set"] == "dev"]
        sgn_b = 1.0 if roc_auc_score(dev_b["label"], dev_b["score"]) >= 0.5 else -1.0
        mech_rig_b = run_mechanism_audit(
            y=rig_b["label"].to_numpy(),
            s_real=sgn_b * rig_b["score"].to_numpy(),
            null_scores={},
            eval_mask=rig_b["set"].eq("test").to_numpy(),
            n_boot=400,
        )
        h_rig_b = _holdout_stats(hold_df, "RIGID-base")
        prov_rig_b = run_provenance_audit(
            auc_jpeg96=mech_rig_b.auc_real,
            auc_holdout_pooled=h_rig_b["auc_pooled"],
            auc_holdout_size_matched=h_rig_b["auc_large"],
        )
        dir_rig_b = run_direction_audit(
            per_gen_main=_load_per_gen("rigid-dinov2-base_lam0.05__jpeg96"),
            auc_main=mech_rig_b.auc_real,
            auc_holdout_size_matched=prov_rig_b.auc_holdout_size_matched,
        )
        cal_rig_b = run_calibration_audit(
            ood_fpr_large_reals=h_rig_b["fpr_large"],
            ood_fpr_pooled=h_rig_b["fpr_pooled"],
        )
        cards.append(
            build_audit_card(
                detector_name="RIGID (DINOv2-Base)",
                paper_ref="He et al., 2024",
                claimed_mechanism="DINOv2 noise-perturbation robustness asymmetry",
                mech=mech_rig_b,
                prov=prov_rig_b,
                direc=dir_rig_b,
                calib=cal_rig_b,
                summary=(
                    f"Mirrors RIGID-Large: {mech_rig_b.auc_real:.3f} on GenImage, collapsing to "
                    f"{h_rig_b['auc_large']:.3f} on size-matched ≥1024px reals with "
                    f"{100.0 * h_rig_b['fpr_large']:.1f}% FPR."
                ),
            )
        )

    # 5. Trained CLIP Linear Probe (probe-all8, jpeg96)
    prb = _load_df("trained-probe-all8__jpeg96")
    mech_prb = run_mechanism_audit(
        y=prb["label"].to_numpy(),
        s_real=prb["score"].to_numpy(),
        null_scores={},
        eval_mask=prb["set"].eq("test").to_numpy(),
        n_boot=400,
    )
    h_prb = _holdout_stats(hold_df, "probe-all8")
    prov_prb = run_provenance_audit(
        auc_jpeg96=mech_prb.auc_real,
        auc_holdout_pooled=h_prb["auc_pooled"],
        auc_holdout_size_matched=h_prb["auc_large"],
    )
    dir_prb = run_direction_audit(
        per_gen_main=_load_per_gen("trained-probe-all8__jpeg96"),
        per_gen_holdout=_load_per_gen("trained-probe-all8__jpeg96__holdout"),
        auc_main=mech_prb.auc_real,
        auc_holdout_size_matched=prov_prb.auc_holdout_size_matched,
    )
    cal_prb = run_calibration_audit(
        ood_fpr_large_reals=h_prb["fpr_large"],
        ood_fpr_pooled=h_prb["fpr_pooled"],
    )
    cards.append(
        build_audit_card(
            detector_name="CLIP Probe (trained, all-7)",
            paper_ref="Ojha et al. / Ours",
            claimed_mechanism="Supervised linear boundary in frozen CLIP ViT-L/14",
            mech=mech_prb,
            prov=prov_prb,
            direc=dir_prb,
            calib=cal_prb,
            summary="0.978 in-distribution, but 512px centre-crop confounds holdout: 0.812 pooled collapses to 0.511 on ≥1024px reals (90% FPR).",
        )
    )

    # 6–11. Optional Colab GPU Suites (automatically included whenever stores are present)
    aero_o1_real = f"aeroblade-o1_real_vae_lpips_vgg2__jpeg96{stag}"
    aero_o2_real = f"aeroblade-o2_real_vae_lpips_vgg2__jpeg96{stag}"
    if _store_exists(aero_o1_real):
        c = _audit_suite_family(
            detector_name="AEROBLADE (SD1.4 VAE, o=1)",
            paper_ref="Ricker et al., CVPR 2024",
            claimed_mechanism="LDM VAE 1st-order LPIPS-VGG2 reconstruction error",
            real_key=aero_o1_real,
            null_keys={
                "random_init_vae": f"aeroblade-o1_random_init_vae_lpips_vgg2__jpeg96{stag}",
                "gaussian_blur": f"aeroblade-o1_gaussian_blur_lpips_vgg2_sig1.5__jpeg96{stag}",
                "bicubic_8x": f"aeroblade-o1_bicubic_8x_lpips_vgg2_f8__jpeg96{stag}",
                "jpeg_roundtrip": f"aeroblade-o1_jpeg_roundtrip_lpips_vgg2_q75__jpeg96{stag}",
            },
            holdout_key=f"{aero_o1_real}__holdout",
        )
        if c:
            cards.append(c)
    elif _store_exists(aero_o2_real):
        c = _audit_suite_family(
            detector_name="AEROBLADE (SD1.4 VAE, o=1)",
            paper_ref="Ricker et al., CVPR 2024",
            claimed_mechanism="LDM VAE 1st-order LPIPS-VGG2 reconstruction error",
            real_key=aero_o2_real,
            null_keys={
                "random_init_vae": f"aeroblade-o2_random_init_vae_lpips_vgg2__jpeg96{stag}",
                "gaussian_blur": f"aeroblade-o2_gaussian_blur_lpips_vgg2_sig1.5__jpeg96{stag}",
                "bicubic_8x": f"aeroblade-o2_bicubic_8x_lpips_vgg2_f8__jpeg96{stag}",
                "jpeg_roundtrip": f"aeroblade-o2_jpeg_roundtrip_lpips_vgg2_q75__jpeg96{stag}",
            },
            col="d1",
            negate=True,
            holdout_key=f"{aero_o2_real}__holdout",
        )
        if c:
            cards.append(c)

    if _store_exists(aero_o2_real):
        c = _audit_suite_family(
            detector_name="DID (SD1.4 VAE, o=2)",
            paper_ref="DID, 2026",
            claimed_mechanism="LDM VAE 2nd-order Difference-in-Difference reconstruction",
            real_key=aero_o2_real,
            null_keys={
                "random_init_vae": f"aeroblade-o2_random_init_vae_lpips_vgg2__jpeg96{stag}",
                "gaussian_blur": f"aeroblade-o2_gaussian_blur_lpips_vgg2_sig1.5__jpeg96{stag}",
                "bicubic_8x": f"aeroblade-o2_bicubic_8x_lpips_vgg2_f8__jpeg96{stag}",
                "jpeg_roundtrip": f"aeroblade-o2_jpeg_roundtrip_lpips_vgg2_q75__jpeg96{stag}",
            },
            holdout_key=f"{aero_o2_real}__holdout",
        )
        if c:
            cards.append(c)

    dire_real = f"dire-pixel_t0.05_s4_real__jpeg96{stag}"
    if _store_exists(dire_real):
        c = _audit_suite_family(
            detector_name="DIRE-Step (Pixel, t=0.05)",
            paper_ref="Wang et al. / LaRE² family",
            claimed_mechanism="Single-step UNet pixel-space diffusion reconstruction",
            real_key=dire_real,
            null_keys={
                "vae_only": f"dire-pixel_t0.05_s4_vae_only__jpeg96{stag}",
                "zero": f"dire-pixel_t0.05_s4_zero__jpeg96{stag}",
                "random_init": f"dire-pixel_t0.05_s4_random_init__jpeg96{stag}",
            },
            holdout_key=f"{dire_real}__holdout",
        )
        if c:
            cards.append(c)
        c_lat = _audit_suite_family(
            detector_name="LaRE²-Step (Latent, t=0.05)",
            paper_ref="Luo et al., CVPR 2024 family",
            claimed_mechanism="Single-step UNet latent-space Tweedie reconstruction",
            real_key=dire_real,
            null_keys={
                "zero": f"dire-pixel_t0.05_s4_zero__jpeg96{stag}",
                "random_init": f"dire-pixel_t0.05_s4_random_init__jpeg96{stag}",
            },
            col="latent_err",
            negate=True,
            holdout_key=f"{dire_real}__holdout",
        )
        if c_lat:
            cards.append(c_lat)

    for exact_s in (8, 4, 2):
        exact_real = f"exactscore-laplacian_anti_t0.01-0.05-0.2_s{exact_s}_real__jpeg96{stag}"
        if not _store_exists(exact_real):
            continue
        c_lap = _audit_suite_family(
            detector_name=f"ExactScore Laplacian (Thm 3, s={exact_s})",
            paper_ref="Ours (Theorem 3)",
            claimed_mechanism="Exact latent spherical antithetic Hutchinson-Laplacian",
            real_key=exact_real,
            null_keys={
                "zero": f"exactscore-laplacian_anti_t0.01-0.05-0.2_s{exact_s}_zero__jpeg96{stag}",
                "random_init": f"exactscore-laplacian_anti_t0.01-0.05-0.2_s{exact_s}_random_init__jpeg96{stag}",
            },
            holdout_key=f"{exact_real}__holdout",
            orient_on_dev=True,
        )
        if c_lap:
            cards.append(c_lap)
        c_elbo = _audit_suite_family(
            detector_name=f"ExactScore DSM/ELBO (Thm 3, s={exact_s})",
            paper_ref="Ours (Theorem 3)",
            claimed_mechanism="Exact multi-scale latent denoising score-matching residual",
            real_key=exact_real,
            null_keys={
                "zero": f"exactscore-laplacian_anti_t0.01-0.05-0.2_s{exact_s}_zero__jpeg96{stag}",
                "random_init": f"exactscore-laplacian_anti_t0.01-0.05-0.2_s{exact_s}_random_init__jpeg96{stag}",
            },
            col="elbo_dsm_mean",
            negate=True,
            holdout_key=f"{exact_real}__holdout",
            orient_on_dev=True,
        )
        if c_elbo:
            cards.append(c_elbo)
        break

    ddim20_real = f"ddim20-dire__jpeg96{stag}"
    if _store_exists(ddim20_real) and _store_exists(f"ddim20-vae-only__jpeg96{stag}"):
        c_d20 = _audit_suite_family(
            detector_name="LDM-DIRE-20Step (SD1.4 scalar L1)",
            paper_ref="Wang et al. (LDM zero-shot)",
            claimed_mechanism="Zero-shot 20-step SD1.4 latent DDIM inversion + recon (scalar pixel L1)",
            real_key=ddim20_real,
            null_keys={"vae_only": f"ddim20-vae-only__jpeg96{stag}"},
            holdout_key=f"{ddim20_real}__holdout",
        )
        if c_d20:
            cards.append(c_d20)

    sc_real = f"speccross-sdxl-real__jpeg96{stag}"
    sc_rand = f"speccross-sdxl-rand__jpeg96{stag}"
    if _store_exists(sc_real) and _store_exists(sc_rand):
        c_sc_raw = _audit_suite_family(
            detector_name="SpecCross-SDXL (Raw, Thms 5-6)",
            paper_ref="Ours (Theorems 5-6)",
            claimed_mechanism="Native 1024px 2D-FFT score-residual slope + same-VAE cross-backbone disagreement",
            real_key=sc_real,
            null_keys={"random_init": sc_rand},
            holdout_key=f"{sc_real}__holdout",
        )
        if c_sc_raw:
            cards.append(c_sc_raw)
        c_sc_perp = _audit_suite_family(
            detector_name="SpecCross-SDXL (S_perp, Thms 4-6)",
            paper_ref="Ours (Theorems 4-6)",
            claimed_mechanism="Real-only null-residualized native 1024px SpecCross-SDXL",
            real_key=sc_real,
            null_keys={"random_init": sc_rand},
            col="score_perp",
            holdout_key=f"{sc_real}__holdout",
        )
        if c_sc_perp:
            cards.append(c_sc_perp)

    save_audit_cards(cards, OUT)
    print(cards_to_markdown(cards))

    # Plot summary figure
    fig_w = max(9.5, 1.85 * len(cards))
    fig, ax = plt.subplots(figsize=(fig_w, 4.4), dpi=160)
    names = [c.detector_name + f"\n(Grade: {c.grade})" for c in cards]
    x = np.arange(len(cards))
    w = 0.25
    main_aucs = [c.mechanism.auc_real for c in cards]
    null_aucs = [c.mechanism.best_null_auc if not np.isnan(c.mechanism.best_null_auc) else 0.0 for c in cards]
    hold_aucs = [c.provenance.auc_holdout_size_matched or 0.0 for c in cards]

    ax.bar(x - w, main_aucs, width=w, label="Main AUC (GenImage jpeg96)", color="#2563eb")
    ax.bar(x, null_aucs, width=w, label="Best Null-Operator AUC", color="#f59e0b")
    ax.bar(x + w, hold_aucs, width=w, label="Size-Matched Holdout (≥1024px)", color="#dc2626")
    ax.axhline(0.5, color="gray", ls=":", lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("AUROC")
    ax.set_title("Null-Operator & Confounder Audit Scorecard")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "F_audit_scorecard.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
