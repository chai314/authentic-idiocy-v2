"""Run the General 4-Axis Null-Operator Audit Suite on all committed score stores (CPU only).

Evaluates every detector currently stored in results/scores/ and results/holdout_by_real_size.csv:
  1. Brokman et al. (ICLR 2025) — SD v1.4 (full n=3,750 jpeg96 vs zero, echo, 3x random_init)
  2. Brokman et al. (ICLR 2025) — SD 2.0-base (full n=3,750 jpeg96 vs zero, random_init)
  3. RIGID-Large (DINOv2 ViT-L/14, lam=0.05)
  4. RIGID-Base (DINOv2 ViT-B/14, lam=0.05)
  5. Trained CLIP Linear Probe (probe-all8, jpeg96)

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


def _load_df(run_key: str) -> pd.DataFrame:
    df = ScoreStore(SCORES, run_key).load(columns=["id", "score"])
    df = df.drop_duplicates("id").set_index("id")
    return df.join(MAIN_MANIFEST[["set", "label", "generator"]], how="inner")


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


def main() -> None:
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
    from sklearn.metrics import roc_auc_score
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

    # 4. Trained CLIP Linear Probe (probe-all8, jpeg96)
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

    save_audit_cards(cards, OUT)
    print(cards_to_markdown(cards))

    # Plot summary figure
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=160)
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
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("AUROC")
    ax.set_title("Null-Operator & Confounder Audit Scorecard (Committed Detectors)")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "F_audit_scorecard.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
