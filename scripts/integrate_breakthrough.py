"""Integrate full-scale A100/L4 breakthrough parquets into official ScoreStore format
and generate comprehensive full-scale null-audited metrics + results/BREAKTHROUGH_REPORT.md.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from authidiocy.audit import real_only_null_residualize

RAW_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "10289d71-3019-4ad8-a5e8-cba7c2d76d9c/scratch/fullscale_out"
)
SCORES_DIR = ROOT / "results" / "scores"


def save_store(run_key: str, df: pd.DataFrame) -> None:
    d = SCORES_DIR / run_key
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "part-00000.parquet", index=False)


def bootstrap_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) == 2:
            vals.append(float(roc_auc_score(y[idx], s[idx])))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return auc, float(lo), float(hi)


def paired_delta_ci(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float, float]:
    d0 = float(roc_auc_score(y, s1) - roc_auc_score(y, s2))
    rng = np.random.default_rng(seed)
    n = len(y)
    ds = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) == 2:
            ds.append(float(roc_auc_score(y[idx], s1[idx]) - roc_auc_score(y[idx], s2[idx])))
    lo, hi = np.quantile(ds, [0.025, 0.975])
    # One-sided p-value for H0: delta <= 0
    se = float(np.std(ds)) + 1e-12
    from math import erfc, sqrt
    p_val = 0.5 * erfc(d0 / (se * sqrt(2.0)))
    return d0, float(lo), float(hi), float(p_val)


def zscore_combo(df_c: pd.DataFrame, df_m: pd.DataFrame, df_h: pd.DataFrame, cols: list[str], sgns: list[float]):
    sc = np.zeros(len(df_c))
    sm = np.zeros(len(df_m))
    sh = np.zeros(len(df_h))
    for c, sg in zip(cols, sgns):
        vc = sg * df_c[c].to_numpy(float)
        mu, sd = float(vc.mean()), float(vc.std()) + 1e-12
        sc += (vc - mu) / sd
        sm += (sg * df_m[c].to_numpy(float) - mu) / sd
        sh += (sg * df_h[c].to_numpy(float) - mu) / sd
    return sc / len(cols), sm / len(cols), sh / len(cols)


def per_gen_dict(y: np.ndarray, g: np.ndarray, s: np.ndarray) -> dict[str, float]:
    out = {}
    for gen in sorted(set(g[y == 1])):
        m = (y == 0) | (g == gen)
        out[str(gen)] = round(float(roc_auc_score(y[m], s[m])), 4)
    return out


def main() -> None:
    main_mf = pd.read_csv(ROOT / "manifests" / "main.csv")
    hold_mf = pd.read_csv(ROOT / "manifests" / "holdout.csv")
    train_sha = set(pd.read_csv(ROOT / "manifests" / "train_pool.csv")["sha1"])
    hold_mf = hold_mf[~hold_mf["sha1"].isin(train_sha)].reset_index(drop=True)

    # Load raw parquets
    sdxl_rm = pd.read_parquet(RAW_DIR / "speccross_sdxl_real_main.parquet").drop_duplicates("id")
    sdxl_rh = pd.read_parquet(RAW_DIR / "speccross_sdxl_real_holdout.parquet").drop_duplicates("id")
    sdxl_nm = pd.read_parquet(RAW_DIR / "speccross_sdxl_rand_main.parquet").drop_duplicates("id")
    sdxl_nh = pd.read_parquet(RAW_DIR / "speccross_sdxl_rand_holdout.parquet").drop_duplicates("id")
    ddim_m = pd.read_parquet(RAW_DIR / "ddim20_dire_main.parquet").drop_duplicates("id")
    ddim_h = pd.read_parquet(RAW_DIR / "ddim20_dire_holdout.parquet").drop_duplicates("id")

    # Align with manifests
    dm = main_mf.merge(sdxl_rm, on="id", how="inner")
    dh = hold_mf.merge(sdxl_rh, on="id", how="inner")
    nm = main_mf.merge(sdxl_nm, on="id", how="inner")
    nh = hold_mf.merge(sdxl_nh, on="id", how="inner")
    d20_m = main_mf.merge(ddim_m, on="id", how="inner")
    d20_h = hold_mf.merge(ddim_h, on="id", how="inner")

    cal = (dm["set"] == "calib").to_numpy()
    tst = (dm["set"] == "test").to_numpy()
    ym, gm = dm.loc[tst, "label"].to_numpy(), dm.loc[tst, "generator"].to_numpy()
    yh_all, gh_all = dh["label"].to_numpy(), dh["generator"].to_numpy()
    min_side = np.minimum(dh["width"].to_numpy(), dh["height"].to_numpy())
    lg_mask = (yh_all == 1) | ((yh_all == 0) & (min_side >= 1024))
    strict_mask = (min_side >= 1024) & (min_side <= 1536)

    # Compute primary composite scores (fitted strictly on calib reals!)
    sc_base, sm_base, sh_base = zscore_combo(dm.loc[cal], dm, dh, ["m1_fft_slope_t0", "x_rcos_t1"], [-1.0, -1.0])
    sc_turb, sm_turb, sh_turb = zscore_combo(dm.loc[cal], dm, dh, ["m2_fft_slope_t0", "x_rcos_t1"], [-1.0, -1.0])
    rc_base, rm_base, rh_base = zscore_combo(nm.loc[cal], nm, nh, ["m1_fft_slope_t0", "x_rcos_t1"], [-1.0, -1.0])
    rc_turb, rm_turb, rh_turb = zscore_combo(nm.loc[cal], nm, nh, ["m2_fft_slope_t0", "x_rcos_t1"], [-1.0, -1.0])

    # Real-only Null Residualization S_perp (Theorem 4)
    sm_turb_perp, beta_turb = real_only_null_residualize(sc_turb, rc_turb, sm_turb, rm_turb)
    sh_turb_perp, _ = real_only_null_residualize(sc_turb, rc_turb, sh_turb, rh_turb)
    sm_base_perp, beta_base = real_only_null_residualize(sc_base, rc_base, sm_base, rm_base)
    sh_base_perp, _ = real_only_null_residualize(sc_base, rc_base, sh_base, rh_base)

    # Save official ScoreStores (compute on ALL 1,994 holdout rows so zero NaNs exist!)
    _, _, sh_turb_all = zscore_combo(dm.loc[cal], dm, sdxl_rh, ["m2_fft_slope_t0", "x_rcos_t1"], [-1.0, -1.0])
    _, _, rh_turb_all = zscore_combo(nm.loc[cal], nm, sdxl_nh, ["m2_fft_slope_t0", "x_rcos_t1"], [-1.0, -1.0])
    sh_turb_perp_all, _ = real_only_null_residualize(sc_turb, rc_turb, sh_turb_all, rh_turb_all)

    sdxl_rm_store = sdxl_rm.copy()
    sdxl_rh_store = sdxl_rh.copy()
    sdxl_nm_store = sdxl_nm.copy()
    sdxl_nh_store = sdxl_nh.copy()
    id_to_sm = dict(zip(dm["id"], sm_turb))
    id_to_smp = dict(zip(dm["id"], sm_turb_perp))
    id_to_rm = dict(zip(nm["id"], rm_turb))

    sdxl_rm_store["score"] = sdxl_rm_store["id"].map(id_to_sm)
    sdxl_rm_store["score_perp"] = sdxl_rm_store["id"].map(id_to_smp)
    sdxl_rh_store["score"] = sh_turb_all
    sdxl_rh_store["score_perp"] = sh_turb_perp_all
    sdxl_nm_store["score"] = sdxl_nm_store["id"].map(id_to_rm)
    sdxl_nm_store["score_perp"] = sdxl_nm_store["score"]
    sdxl_nh_store["score"] = rh_turb_all
    sdxl_nh_store["score_perp"] = sdxl_nh_store["score"]

    save_store("speccross-sdxl-real__jpeg96", sdxl_rm_store)
    save_store("speccross-sdxl-real__jpeg96__holdout", sdxl_rh_store)
    save_store("speccross-sdxl-rand__jpeg96", sdxl_nm_store)
    save_store("speccross-sdxl-rand__jpeg96__holdout", sdxl_nh_store)

    ddim_m_store = ddim_m.copy()
    ddim_m_store["score"] = -ddim_m_store["ddim20_pix_l1"]
    ddim_h_store = ddim_h.copy()
    ddim_h_store["score"] = -ddim_h_store["ddim20_pix_l1"]
    save_store("ddim20-dire__jpeg96", ddim_m_store)
    save_store("ddim20-dire__jpeg96__holdout", ddim_h_store)

    vae20_m = ddim_m[["id", "vae_l1"]].copy()
    vae20_m["score"] = -vae20_m["vae_l1"]
    vae20_h = ddim_h[["id", "vae_l1"]].copy()
    vae20_h["score"] = -vae20_h["vae_l1"]
    save_store("ddim20-vae-only__jpeg96", vae20_m)
    save_store("ddim20-vae-only__jpeg96__holdout", vae20_h)

    # Build comprehensive metrics dictionary
    def eval_full(name: str, sm_all: np.ndarray, sh_all: np.ndarray, rm_all: np.ndarray | None, rh_all: np.ndarray | None) -> dict:
        sc = sm_all[cal]
        sm = sm_all[tst]
        au_g, g_lo, g_hi = bootstrap_ci(ym, sm)
        au_hp, hp_lo, hp_hi = bootstrap_ci(yh_all, sh_all)
        au_hl, hl_lo, hl_hi = bootstrap_ci(yh_all[lg_mask], sh_all[lg_mask])
        au_hs, _, _ = bootstrap_ci(yh_all[strict_mask], sh_all[strict_mask])

        tau95 = float(np.quantile(sc, 0.95))
        fpr_hp = float(np.mean(sh_all[yh_all == 0] > tau95))
        fpr_hl = float(np.mean(sh_all[(yh_all == 0) & (min_side >= 1024)] > tau95))
        corr_res = float(np.corrcoef(sh_all[(yh_all == 0) & (min_side >= 1024)], min_side[(yh_all == 0) & (min_side >= 1024)])[0, 1])

        pg_g = per_gen_dict(ym, gm, sm)
        pg_h = per_gen_dict(yh_all[lg_mask], gh_all[lg_mask], sh_all[lg_mask])

        res = {
            "name": name,
            "gen_auc": round(au_g, 4), "gen_ci": [round(g_lo, 4), round(g_hi, 4)],
            "gen_min": round(min(pg_g.values()), 4), "gen_inv": sum(v < 0.5 for v in pg_g.values()),
            "of_pooled": round(au_hp, 4), "of_pooled_ci": [round(hp_lo, 4), round(hp_hi, 4)],
            "of_large": round(au_hl, 4), "of_large_ci": [round(hl_lo, 4), round(hl_hi, 4)],
            "of_strict_1024_1536": round(au_hs, 4),
            "of_large_min": round(min(pg_h.values()), 4), "of_large_inv": sum(v < 0.5 for v in pg_h.values()),
            "fpr95_of_pooled": round(fpr_hp, 4), "fpr95_of_large": round(fpr_hl, 4),
            "corr_min_side_large_reals": round(corr_res, 4),
            "per_gen_genimage": pg_g, "per_gen_openfake_large": pg_h,
        }
        if rm_all is not None and rh_all is not None:
            rm_t = rm_all[tst]
            au_rg = float(roc_auc_score(ym, rm_t))
            au_rhl = float(roc_auc_score(yh_all[lg_mask], rh_all[lg_mask]))
            d_hl, d_lo, d_hi, p_hl = paired_delta_ci(yh_all[lg_mask], sh_all[lg_mask], rh_all[lg_mask])
            r2_h = float(np.corrcoef(sh_all[(yh_all == 0) & (min_side >= 1024)], rh_all[(yh_all == 0) & (min_side >= 1024)])[0, 1] ** 2)
            res.update({
                "rand_gen": round(au_rg, 4),
                "rand_of_large": round(au_rhl, 4),
                "delta_mech_of_large": round(d_hl, 4),
                "delta_mech_ci": [round(d_lo, 4), round(d_hi, 4)],
                "delta_mech_p": p_hl,
                "r2_null_of_large_reals": round(r2_h, 4),
            })
        return res

    # Note: in fullscale script, time_fracs=(0.02, 0.20) so t0=0.02 and t1=0.20!
    cards = [
        eval_full("SpecScore-SDXL-base (-fft_slope @ t=0.02)", -dm["m1_fft_slope_t0"].to_numpy(), -dh["m1_fft_slope_t0"].to_numpy(), -nm["m1_fft_slope_t0"].to_numpy(), -nh["m1_fft_slope_t0"].to_numpy()),
        eval_full("SpecScore-SDXL-Turbo (-fft_slope @ t=0.02)", -dm["m2_fft_slope_t0"].to_numpy(), -dh["m2_fft_slope_t0"].to_numpy(), -nm["m2_fft_slope_t0"].to_numpy(), -nh["m2_fft_slope_t0"].to_numpy()),
        eval_full("CrossScore-SDXL (-x_rcos @ t=0.20)", -dm["x_rcos_t1"].to_numpy(), -dh["x_rcos_t1"].to_numpy(), -nm["x_rcos_t1"].to_numpy(), -nh["x_rcos_t1"].to_numpy()),
        eval_full("CrossScore-SDXL (-x_rcos @ t=0.02)", -dm["x_rcos_t0"].to_numpy(), -dh["x_rcos_t0"].to_numpy(), -nm["x_rcos_t0"].to_numpy(), -nh["x_rcos_t0"].to_numpy()),
        eval_full("SpecCross-SDXL-base (raw)", sm_base, sh_base, rm_base, rh_base),
        eval_full("SpecCross-SDXL-base (S_perp, Thm 4)", sm_base_perp, sh_base_perp, rm_base, rh_base),
        eval_full("SpecCross-SDXL-Turbo (raw)", sm_turb, sh_turb, rm_turb, rh_turb),
        eval_full("SpecCross-SDXL-Turbo (S_perp, Thm 4)", sm_turb_perp, sh_turb_perp, rm_turb, rh_turb),
    ]

    # 20-step DDIM DIRE vs VAE-only full-scale audit
    ddim_rows = []
    t20 = (d20_m["set"] == "test").to_numpy()
    y20_m = d20_m.loc[t20, "label"].to_numpy()
    y20_h = d20_h["label"].to_numpy()
    ms20 = np.minimum(d20_h["width"].to_numpy(), d20_h["height"].to_numpy())
    lg20 = (y20_h == 1) | ((y20_h == 0) & (ms20 >= 1024))
    for col in ["vae_l1", "vae_l2", "ddim20_pix_l1", "ddim20_pix_l2", "ddim20_lat_l1", "ddim20_lat_l2"]:
        sm = -d20_m.loc[t20, col].to_numpy()
        sh = -d20_h[col].to_numpy()
        r2_v = float(np.corrcoef(-d20_m.loc[t20, "vae_l1"].to_numpy(), sm)[0, 1] ** 2)
        ddim_rows.append({
            "metric": col,
            "gen_auc_n3750": round(float(roc_auc_score(y20_m, sm)), 4),
            "of_pooled_n1985": round(float(roc_auc_score(y20_h, sh)), 4),
            "of_large": round(float(roc_auc_score(y20_h[lg20], sh[lg20])), 4),
            "r2_vs_vae_l1": round(r2_v, 4),
        })

    out_json = {"speccross_sdxl": cards, "ddim20_dire_vs_vae": ddim_rows}
    (ROOT / "results" / "breakthrough_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(json.dumps(out_json, indent=2))


if __name__ == "__main__":
    main()
