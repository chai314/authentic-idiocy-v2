"""General Null-Operator & Confounder Audit Suite for Training-Free AI Image Detectors.

Grades any detector S(x; T_theta, phi) on four falsifiable axes with strict split
hygiene (disjoint cal/dev/eval, dev-selected null comparisons eliminating post-hoc
max-over-K selection bias, Holm-Bonferroni step-down multiple-testing correction,
and leak-free out-of-sample / cross-fitted Real-Only Null-Residualization):

  Axis 1 — Mechanism Attribution: does the claimed learned operator T_theta beat
           structure-matched null operators (zero, random_init, echo, blur, bicubic,
           vae_only), and does any signal survive real-only null-residualization?
  Axis 2 — Provenance & Size Invariance: does AUC survive unified JPEG re-encoding
           and size-matched stratification on modern holdout images?
  Axis 3 — Direction & Era Stability: does dev-calibrated score orientation stay
           consistent across generator families and across eras (2022–23 -> 2024–26)?
  Axis 4 — Calibration Transfer: does a 5%-FPR real-only threshold hold on OOD /
           high-resolution real photographs?

See docs/THEORY.md for complete proofs of Theorems 1–4.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .metrics import _strat_idx, auc_ci

STATUS_SCORE = {"PASS": 2, "PARTIAL": 1, "FAIL": 0}


@dataclass
class NullComparison:
    null_name: str
    sign_used: float
    auc_null: float
    auc_null_lo: float
    auc_null_hi: float
    diff_real_minus_null: float
    diff_lo: float
    diff_hi: float
    se_diff: float
    p_raw_two_sided: float
    p_holm_two_sided: float
    r2_with_real: float


@dataclass
class MechanismAudit:
    status: str  # PASS | PARTIAL | FAIL | NA
    auc_real: float
    auc_real_lo: float
    auc_real_hi: float
    best_null_name: str
    best_null_auc: float
    delta_mech: float  # AUC(real) - max_test(AUC(nulls))
    delta_mech_lo: float
    delta_mech_hi: float
    max_r2_null: float
    dev_selected_null_name: str | None = None
    dev_selected_delta_mech: float | None = None
    dev_selected_delta_lo: float | None = None
    dev_selected_delta_hi: float | None = None
    min_p_holm: float | None = None
    residualized_auc: float | None = None
    residualized_auc_lo: float | None = None
    residualized_auc_hi: float | None = None
    residualized_dev_oriented_auc: float | None = None
    residualized_mode: str | None = None  # "disjoint_calib" | "cross_fitted_5fold"
    comparisons: list[NullComparison] = field(default_factory=list)


@dataclass
class ProvenanceAudit:
    status: str  # PASS | PARTIAL | FAIL | NA
    auc_raw: float | None = None
    auc_jpeg96: float | None = None
    auc_res256: float | None = None
    delta_fmt: float | None = None  # |raw - jpeg96|
    auc_holdout_pooled: float | None = None
    auc_holdout_size_matched: float | None = None
    delta_size: float | None = None  # pooled - size_matched


@dataclass
class DirectionAudit:
    status: str  # PASS | PARTIAL | FAIL | NA
    n_gens_main: int = 0
    n_inverted_main: int = 0
    n_gens_holdout: int = 0
    n_inverted_holdout: int = 0
    era_inversion: bool = False
    min_gen_auc: float | None = None
    max_gen_auc: float | None = None


@dataclass
class CalibrationAudit:
    status: str  # PASS | PARTIAL | FAIL | NA
    target_fpr: float = 0.05
    ood_fpr_pooled: float | None = None
    ood_fpr_large_reals: float | None = None
    fpr_inflation_ratio: float | None = None


@dataclass
class AuditCard:
    detector_name: str
    paper_ref: str
    claimed_mechanism: str
    mechanism: MechanismAudit
    provenance: ProvenanceAudit
    direction: DirectionAudit
    calibration: CalibrationAudit
    grade: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def real_only_null_residualize(
    s_real_cal: np.ndarray,
    nulls_cal: np.ndarray,
    s_real_eval: np.ndarray,
    nulls_eval: np.ndarray,
    ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit OLS/ridge on disjoint real calibration photos only and return S_perp(x).

    Implements Theorem 4 (docs/THEORY.md):
      S_perp(x) = S(x) - beta_0 - beta^T n(x),
    uniquely minimax-optimal against adversarial era/confounder shifts and fitted
    strictly on real photographs (zero generated images observed).
    """
    s_cal = np.asarray(s_real_cal, dtype=float)
    X_cal = np.asarray(nulls_cal, dtype=float)
    if X_cal.ndim == 1:
        X_cal = X_cal[:, None]
    X_eval = np.asarray(nulls_eval, dtype=float)
    if X_eval.ndim == 1:
        X_eval = X_eval[:, None]

    n_cal, p = X_cal.shape
    X_cal_aug = np.column_stack([np.ones(n_cal), X_cal])
    X_eval_aug = np.column_stack([np.ones(X_eval.shape[0]), X_eval])

    reg = np.eye(p + 1) * ridge
    reg[0, 0] = 0.0  # never penalize intercept
    beta = np.linalg.solve(X_cal_aug.T @ X_cal_aug + reg, X_cal_aug.T @ s_cal)
    s_perp = np.asarray(s_real_eval, dtype=float) - X_eval_aug @ beta
    return s_perp, beta


def cross_fitted_real_only_residualize(
    y_eval: np.ndarray,
    s_eval: np.ndarray,
    nulls_eval: np.ndarray,
    n_folds: int = 5,
    ridge: float = 1e-6,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold real-only residualization when no separate calibration split exists.

    Guarantees zero in-sample overfitting on real evaluation images:
      - Real images in fold k are residualized using beta^(-k) fitted on real images in folds != k.
      - Fake images are residualized using the ensemble mean 1/K sum_k beta^(-k) (never used in fitting).
    """
    y_ev = np.asarray(y_eval, dtype=int)
    s_ev = np.asarray(s_eval, dtype=float)
    X_ev = np.asarray(nulls_eval, dtype=float)
    if X_ev.ndim == 1:
        X_ev = X_ev[:, None]

    real_idx = np.where(y_ev == 0)[0]
    fake_idx = np.where(y_ev == 1)[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(real_idx)
    folds = np.array_split(perm, min(n_folds, len(real_idx)))

    s_perp = np.empty_like(s_ev, dtype=float)
    betas = []
    for fold_idx in folds:
        train_reals = np.setdiff1d(real_idx, fold_idx, assume_unique=True)
        sp_fold, beta_k = real_only_null_residualize(
            s_ev[train_reals], X_ev[train_reals], s_ev[fold_idx], X_ev[fold_idx], ridge=ridge
        )
        s_perp[fold_idx] = sp_fold
        betas.append(beta_k)

    beta_mean = np.mean(np.stack(betas, axis=0), axis=0)
    if len(fake_idx) > 0:
        X_fake_aug = np.column_stack([np.ones(len(fake_idx)), X_ev[fake_idx]])
        s_perp[fake_idx] = s_ev[fake_idx] - X_fake_aug @ beta_mean
    return s_perp


def mondrian_conformal_real_only_calibrate(
    s_real_fit: np.ndarray,
    nulls_real_fit: np.ndarray,
    s_real_conf: np.ndarray,
    nulls_real_conf: np.ndarray,
    groups_real_conf: np.ndarray,
    s_eval: np.ndarray,
    nulls_eval: np.ndarray,
    groups_eval: np.ndarray,
    alpha: float = 0.05,
    ridge_mean: float = 1e-2,
    ridge_var: float = 1e-1,
) -> tuple[np.ndarray, np.ndarray, dict[Any, float]]:
    """Heteroscedastic Real-Only Null-Residualization + Mondrian Split-Conformal Thresholds.

    Implements Theorem 4(d) (docs/THEORY.md):
      1. Fits location model mu(n) and log-variance model log sigma^2(n) strictly on disjoint
         real split D_{cal,1} (`s_real_fit`, zero fake images observed).
      2. Computes standardized score S_tilde_perp(x) = (S(x) - mu(n(x))) / sigma(n(x)).
      3. Computes exact finite-sample Mondrian split-conformal order-statistic thresholds
         tau_{1-alpha}(g) = Z_{(ceil((1 - alpha)*(n_{2,g} + 1)))}^{(g)} on disjoint real
         split D_{cal,2} (`s_real_conf`), guaranteeing P(S_tilde_perp(X) > tau(g) | g) <= alpha.

    Returns:
      z_eval: standardized residualized scores on eval set
      tau_eval: per-example Mondrian conformal threshold matched to `groups_eval`
      group_thresholds: dict mapping each group key g -> tau_{1-alpha}(g)
    """
    X_fit = np.asarray(nulls_real_fit, dtype=float)
    if X_fit.ndim == 1:
        X_fit = X_fit[:, None]
    X_conf = np.asarray(nulls_real_conf, dtype=float)
    if X_conf.ndim == 1:
        X_conf = X_conf[:, None]
    X_ev = np.asarray(nulls_eval, dtype=float)
    if X_ev.ndim == 1:
        X_ev = X_ev[:, None]

    sp_fit, beta = real_only_null_residualize(
        s_real_fit, X_fit, s_real_fit, X_fit, ridge=ridge_mean
    )
    _, gamma = real_only_null_residualize(
        np.log(sp_fit ** 2 + 1e-6), X_fit, np.zeros(1), X_fit[:1], ridge=ridge_var
    )

    def _standardize(s_arr: np.ndarray, X_arr: np.ndarray) -> np.ndarray:
        X_aug = np.column_stack([np.ones(len(X_arr)), X_arr])
        sp = np.asarray(s_arr, dtype=float) - X_aug @ beta
        scale = np.exp(0.5 * np.clip(X_aug @ gamma, -8.0, 8.0))
        return sp / scale

    z_conf = _standardize(s_real_conf, X_conf)
    z_eval = _standardize(s_eval, X_ev)

    g_conf = np.asarray(groups_real_conf)
    g_eval = np.asarray(groups_eval)

    # Global split-conformal fallback if an unseen group appears at eval time
    z_all_sorted = np.sort(z_conf)
    k_all = int(np.ceil((1.0 - alpha) * (len(z_all_sorted) + 1)))
    global_tau = float(z_all_sorted[k_all - 1]) if k_all <= len(z_all_sorted) else float("inf")

    group_thresholds: dict[Any, float] = {}
    for g in np.unique(g_conf):
        zg = np.sort(z_conf[g_conf == g])
        n_g = len(zg)
        k_g = int(np.ceil((1.0 - alpha) * (n_g + 1)))
        group_thresholds[g.item() if hasattr(g, "item") else g] = (
            float(zg[k_g - 1]) if k_g <= n_g else float("inf")
        )

    tau_eval = np.array(
        [
            group_thresholds.get(g.item() if hasattr(g, "item") else g, global_tau)
            for g in g_eval
        ],
        dtype=float,
    )
    return z_eval, tau_eval, group_thresholds


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down family-wise error rate adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def _paired_diff_with_se(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float, float, float]:
    d = float(roc_auc_score(y, s_a) - roc_auc_score(y, s_b))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        i = _strat_idx(y, rng)
        boots[b] = roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    se = float(np.std(boots, ddof=1)) if n_boot > 1 else 0.0
    z = abs(d) / max(se, 1e-12)
    p_two = float(2.0 * norm.sf(z))
    return d, float(lo), float(hi), se, p_two


def run_mechanism_audit(
    y: np.ndarray,
    s_real: np.ndarray,
    null_scores: dict[str, np.ndarray],
    cal_mask: np.ndarray | None = None,
    dev_mask: np.ndarray | None = None,
    eval_mask: np.ndarray | None = None,
    orient_nulls_on_dev: bool = False,
    n_boot: int = 1000,
    seed: int = 0,
) -> MechanismAudit:
    """Axis 1: Compare detector against structure-matched null operators with zero leakage."""
    y = np.asarray(y, dtype=int)
    s_real = np.asarray(s_real, dtype=float)
    if eval_mask is None:
        eval_mask = np.ones(len(y), dtype=bool)
    else:
        eval_mask = np.asarray(eval_mask, dtype=bool)

    if cal_mask is not None:
        cal_mask = np.asarray(cal_mask, dtype=bool)
        if np.any(cal_mask & eval_mask):
            raise ValueError("cal_mask and eval_mask must be strictly disjoint to prevent data leakage.")
    if dev_mask is not None:
        dev_mask = np.asarray(dev_mask, dtype=bool)
        if np.any(dev_mask & eval_mask):
            raise ValueError("dev_mask and eval_mask must be strictly disjoint to prevent data leakage.")

    y_ev, sr_ev = y[eval_mask], s_real[eval_mask]
    auc_r, r_lo, r_hi = auc_ci(y_ev, sr_ev, n_boot=n_boot, seed=seed)

    if not null_scores:
        return MechanismAudit(
            status="NA",
            auc_real=auc_r,
            auc_real_lo=r_lo,
            auc_real_hi=r_hi,
            best_null_name="none",
            best_null_auc=float("nan"),
            delta_mech=float("nan"),
            delta_mech_lo=float("nan"),
            delta_mech_hi=float("nan"),
            max_r2_null=float("nan"),
        )

    has_dev = dev_mask is not None and (y[dev_mask] == 0).sum() > 0 and (y[dev_mask] == 1).sum() > 0
    dev_aucs: dict[str, float] = {}
    oriented_nulls: dict[str, tuple[float, np.ndarray]] = {}

    for name, s_null_raw in null_scores.items():
        sn_all = np.asarray(s_null_raw, dtype=float)
        sgn = 1.0
        if orient_nulls_on_dev:
            if not has_dev:
                raise ValueError("orient_nulls_on_dev=True requires a non-empty dev_mask with both classes.")
            sgn = 1.0 if roc_auc_score(y[dev_mask], sn_all[dev_mask]) >= 0.5 else -1.0
        sn_oriented = sgn * sn_all
        oriented_nulls[name] = (sgn, sn_oriented)
        if has_dev:
            dev_aucs[name] = float(roc_auc_score(y[dev_mask], sn_oriented[dev_mask]))

    raw_comps = []
    raw_ps = []
    for idx_k, (name, (sgn, sn_oriented)) in enumerate(oriented_nulls.items()):
        sn = sn_oriented[eval_mask]
        a_n, n_lo, n_hi = auc_ci(y_ev, sn, n_boot=n_boot, seed=seed + idx_k)
        d, d_lo, d_hi, se, p_two = _paired_diff_with_se(
            y_ev, sr_ev, sn, n_boot=n_boot, seed=seed + idx_k
        )
        if np.std(sr_ev) > 1e-12 and np.std(sn) > 1e-12:
            r = float(np.corrcoef(sr_ev, sn)[0, 1])
            r2 = r * r
        else:
            r2 = 0.0
        raw_comps.append((name, sgn, a_n, n_lo, n_hi, d, d_lo, d_hi, se, p_two, r2))
        raw_ps.append(p_two)

    adj_ps = holm_bonferroni(raw_ps)
    comps: list[NullComparison] = [
        NullComparison(
            null_name=c[0],
            sign_used=c[1],
            auc_null=c[2],
            auc_null_lo=c[3],
            auc_null_hi=c[4],
            diff_real_minus_null=c[5],
            diff_lo=c[6],
            diff_hi=c[7],
            se_diff=c[8],
            p_raw_two_sided=c[9],
            p_holm_two_sided=p_h,
            r2_with_real=c[10],
        )
        for c, p_h in zip(raw_comps, adj_ps)
    ]

    best_null = max(comps, key=lambda c: c.auc_null)
    max_r2 = max(c.r2_with_real for c in comps)
    min_p_holm = min(adj_ps) if adj_ps else None

    # Selection-bias-free dev-selected null comparison (Definition 2.1)
    dev_sel_name = dev_sel_d = dev_sel_lo = dev_sel_hi = None
    if has_dev and dev_aucs:
        dev_sel_name = max(dev_aucs, key=dev_aucs.get)
        sel_comp = next(c for c in comps if c.null_name == dev_sel_name)
        dev_sel_d = sel_comp.diff_real_minus_null
        dev_sel_lo = sel_comp.diff_lo
        dev_sel_hi = sel_comp.diff_hi

    # Leak-free Real-Only Null-Residualization (Theorem 4)
    res_auc = res_lo = res_hi = res_dev_oriented_auc = res_mode = None
    null_mat_all = np.column_stack([v[1] for v in oriented_nulls.values()])
    min_reals = max(20, len(oriented_nulls) + 5)

    if cal_mask is not None and (cal_mask & (y == 0)).sum() >= min_reals:
        cal_reals = cal_mask & (y == 0)
        s_perp_ev, beta = real_only_null_residualize(
            s_real[cal_reals], null_mat_all[cal_reals], sr_ev, null_mat_all[eval_mask]
        )
        res_auc, res_lo, res_hi = auc_ci(y_ev, s_perp_ev, n_boot=n_boot, seed=seed)
        res_mode = "disjoint_calib"
        if has_dev:
            X_dev_aug = np.column_stack([np.ones(dev_mask.sum()), null_mat_all[dev_mask]])
            s_perp_dev = s_real[dev_mask] - X_dev_aug @ beta
            sgn_perp = 1.0 if roc_auc_score(y[dev_mask], s_perp_dev) >= 0.5 else -1.0
            res_dev_oriented_auc = float(roc_auc_score(y_ev, sgn_perp * s_perp_ev))
    elif (eval_mask & (y == 0)).sum() >= min_reals:
        s_perp_ev = cross_fitted_real_only_residualize(
            y_ev, sr_ev, null_mat_all[eval_mask], n_folds=5, seed=seed
        )
        res_auc, res_lo, res_hi = auc_ci(y_ev, s_perp_ev, n_boot=n_boot, seed=seed)
        res_mode = "cross_fitted_5fold"

    # Primary decision uses dev-selected null when available (zero selection bias), else best_null
    primary_diff = dev_sel_d if dev_sel_d is not None else best_null.diff_real_minus_null
    primary_lo = dev_sel_lo if dev_sel_lo is not None else best_null.diff_lo

    if primary_diff <= 0.0:
        status = "FAIL"
    elif primary_lo > 0.0 and auc_r >= 0.65 and max_r2 <= 0.70:
        status = "PASS"
    else:
        status = "PARTIAL"

    return MechanismAudit(
        status=status,
        auc_real=auc_r,
        auc_real_lo=r_lo,
        auc_real_hi=r_hi,
        best_null_name=best_null.null_name,
        best_null_auc=best_null.auc_null,
        delta_mech=best_null.diff_real_minus_null,
        delta_mech_lo=best_null.diff_lo,
        delta_mech_hi=best_null.diff_hi,
        max_r2_null=max_r2,
        dev_selected_null_name=dev_sel_name,
        dev_selected_delta_mech=dev_sel_d,
        dev_selected_delta_lo=dev_sel_lo,
        dev_selected_delta_hi=dev_sel_hi,
        min_p_holm=min_p_holm,
        residualized_auc=res_auc,
        residualized_auc_lo=res_lo,
        residualized_auc_hi=res_hi,
        residualized_dev_oriented_auc=res_dev_oriented_auc,
        residualized_mode=res_mode,
        comparisons=comps,
    )


def run_provenance_audit(
    auc_raw: float | None = None,
    auc_jpeg96: float | None = None,
    auc_res256: float | None = None,
    auc_holdout_pooled: float | None = None,
    auc_holdout_size_matched: float | None = None,
) -> ProvenanceAudit:
    """Axis 2: Evaluate format-control sensitivity and holdout size confounding."""
    delta_fmt = (
        abs(auc_raw - auc_jpeg96)
        if (auc_raw is not None and auc_jpeg96 is not None)
        else None
    )
    delta_size = (
        (auc_holdout_pooled - auc_holdout_size_matched)
        if (auc_holdout_pooled is not None and auc_holdout_size_matched is not None)
        else None
    )

    if delta_fmt is None and auc_holdout_size_matched is None:
        status = "NA"
    else:
        fmt_fail = delta_fmt is not None and delta_fmt > 0.08
        size_fail = (
            (delta_size is not None and delta_size > 0.15)
            or (auc_holdout_size_matched is not None and auc_holdout_size_matched < 0.58)
        )
        fmt_pass = delta_fmt is None or delta_fmt <= 0.05
        size_pass = (
            (delta_size is None or delta_size <= 0.10)
            and (auc_holdout_size_matched is None or auc_holdout_size_matched >= 0.65)
        )
        if fmt_fail or size_fail:
            status = "FAIL"
        elif fmt_pass and size_pass:
            status = "PASS"
        else:
            status = "PARTIAL"

    return ProvenanceAudit(
        status=status,
        auc_raw=auc_raw,
        auc_jpeg96=auc_jpeg96,
        auc_res256=auc_res256,
        delta_fmt=delta_fmt,
        auc_holdout_pooled=auc_holdout_pooled,
        auc_holdout_size_matched=auc_holdout_size_matched,
        delta_size=delta_size,
    )


def run_direction_audit(
    per_gen_main: dict[str, float] | None = None,
    per_gen_holdout: dict[str, float] | None = None,
    auc_main: float | None = None,
    auc_holdout_size_matched: float | None = None,
) -> DirectionAudit:
    """Axis 3: Evaluate score-direction stability across generator families and eras."""
    per_gen_main = per_gen_main or {}
    per_gen_holdout = per_gen_holdout or {}
    all_vals = list(per_gen_main.values()) + list(per_gen_holdout.values())
    if not all_vals and auc_holdout_size_matched is None:
        return DirectionAudit(status="NA")

    inv_main = sum(1 for v in per_gen_main.values() if v < 0.50)
    inv_hold = sum(1 for v in per_gen_holdout.values() if v < 0.50)
    era_inv = (
        auc_main is not None
        and auc_holdout_size_matched is not None
        and auc_main > 0.55
        and auc_holdout_size_matched < 0.45
    )

    n_hold = len(per_gen_holdout)
    inv_rate_hold = inv_hold / n_hold if n_hold > 0 else 0.0
    if era_inv or inv_rate_hold > 0.25 or inv_main > 1:
        status = "FAIL"
    elif inv_main == 0 and inv_rate_hold <= 0.10:
        status = "PASS"
    else:
        status = "PARTIAL"

    return DirectionAudit(
        status=status,
        n_gens_main=len(per_gen_main),
        n_inverted_main=inv_main,
        n_gens_holdout=n_hold,
        n_inverted_holdout=inv_hold,
        era_inversion=era_inv,
        min_gen_auc=min(all_vals) if all_vals else None,
        max_gen_auc=max(all_vals) if all_vals else None,
    )


def run_calibration_audit(
    ood_fpr_large_reals: float | None = None,
    ood_fpr_pooled: float | None = None,
    target_fpr: float = 0.05,
) -> CalibrationAudit:
    """Axis 4: Evaluate real-only 5%-FPR threshold transfer to modern high-res reals."""
    if ood_fpr_large_reals is None:
        return CalibrationAudit(
            status="NA", target_fpr=target_fpr, ood_fpr_pooled=ood_fpr_pooled
        )
    ratio = ood_fpr_large_reals / max(target_fpr, 1e-6)
    if ood_fpr_large_reals <= 0.10:
        status = "PASS"
    elif ood_fpr_large_reals <= 0.20:
        status = "PARTIAL"
    else:
        status = "FAIL"
    return CalibrationAudit(
        status=status,
        target_fpr=target_fpr,
        ood_fpr_pooled=ood_fpr_pooled,
        ood_fpr_large_reals=ood_fpr_large_reals,
        fpr_inflation_ratio=ratio,
    )


def compute_grade(
    mech: MechanismAudit,
    prov: ProvenanceAudit,
    direc: DirectionAudit,
    calib: CalibrationAudit,
) -> str:
    """Compute composite A–F audit grade with hard cap on Mechanism Attribution failure."""
    statuses = [mech.status, prov.status, direc.status, calib.status]
    scored = [STATUS_SCORE[s] for s in statuses if s in STATUS_SCORE]
    if not scored:
        return "NA"
    frac = sum(scored) / (2.0 * len(scored))

    if frac >= 0.875:
        grade = "A"
    elif frac >= 0.68:
        grade = "B"
    elif frac >= 0.45:
        grade = "C"
    elif frac >= 0.25:
        grade = "D"
    else:
        grade = "F"

    if mech.status == "FAIL":
        if prov.status == "FAIL" or direc.status == "FAIL":
            return "F"
        return "D"
    return grade


def build_audit_card(
    detector_name: str,
    paper_ref: str,
    claimed_mechanism: str,
    mech: MechanismAudit,
    prov: ProvenanceAudit,
    direc: DirectionAudit,
    calib: CalibrationAudit,
    summary: str = "",
) -> AuditCard:
    grade = compute_grade(mech, prov, direc, calib)
    return AuditCard(
        detector_name=detector_name,
        paper_ref=paper_ref,
        claimed_mechanism=claimed_mechanism,
        mechanism=mech,
        provenance=prov,
        direction=direc,
        calibration=calib,
        grade=grade,
        summary=summary,
    )


def cards_to_dataframe(cards: list[AuditCard]) -> pd.DataFrame:
    rows = []
    for c in cards:
        m, p, d, cal = c.mechanism, c.provenance, c.direction, c.calibration
        disp_null_name = m.dev_selected_null_name or m.best_null_name
        disp_null_auc = m.best_null_auc
        if m.dev_selected_null_name is not None:
            for comp in m.comparisons:
                if comp.null_name == m.dev_selected_null_name:
                    disp_null_auc = comp.auc_null
                    break
        rows.append(
            {
                "detector": c.detector_name,
                "paper": c.paper_ref,
                "grade": c.grade,
                "auc_main": round(m.auc_real, 3) if not np.isnan(m.auc_real) else np.nan,
                "best_null": disp_null_name,
                "auc_best_null": (
                    round(disp_null_auc, 3) if not np.isnan(disp_null_auc) else np.nan
                ),
                "delta_mech_dev_sel": (
                    round(m.dev_selected_delta_mech, 3)
                    if m.dev_selected_delta_mech is not None
                    else (round(m.delta_mech, 3) if not np.isnan(m.delta_mech) else np.nan)
                ),
                "p_holm": (
                    float(f"{m.min_p_holm:.2e}") if m.min_p_holm is not None else np.nan
                ),
                "r2_null": (
                    round(m.max_r2_null, 3) if not np.isnan(m.max_r2_null) else np.nan
                ),
                "auc_resid": (
                    round(m.residualized_auc, 3)
                    if m.residualized_auc is not None
                    else np.nan
                ),
                "auc_resid_dev_oriented": (
                    round(m.residualized_dev_oriented_auc, 3)
                    if m.residualized_dev_oriented_auc is not None
                    else np.nan
                ),
                "axis1_mech": m.status,
                "auc_holdout_matched": (
                    round(p.auc_holdout_size_matched, 3)
                    if p.auc_holdout_size_matched is not None
                    else np.nan
                ),
                "delta_size": (
                    round(p.delta_size, 3) if p.delta_size is not None else np.nan
                ),
                "axis2_prov": p.status,
                "era_inversion": d.era_inversion,
                "axis3_dir": d.status,
                "ood_fpr_large": (
                    round(cal.ood_fpr_large_reals, 3)
                    if cal.ood_fpr_large_reals is not None
                    else np.nan
                ),
                "axis4_calib": cal.status,
            }
        )
    return pd.DataFrame(rows)


def cards_to_markdown(cards: list[AuditCard]) -> str:
    df = cards_to_dataframe(cards)
    headers = [
        "Detector",
        "Paper",
        "Grade",
        "Main AUC",
        "Dev-Sel Null (AUC)",
        "Δ_mech (Dev-Sel)",
        "p_Holm",
        "R²_null",
        "Resid S_⊥ (+ / Dev-±)",
        "Holdout (≥1024px)",
        "OOD FPR@5%",
        "Axes (M/P/D/C)",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for c, (_, r) in zip(cards, df.iterrows()):
        null_str = (
            f"{r['best_null']} ({r['auc_best_null']:.3f})"
            if pd.notna(r["auc_best_null"])
            else "—"
        )
        d_str = f"{r['delta_mech_dev_sel']:+.3f}" if pd.notna(r["delta_mech_dev_sel"]) else "—"
        p_str = f"{r['p_holm']:.1e}" if pd.notna(r["p_holm"]) else "—"
        r2_str = f"{r['r2_null']:.3f}" if pd.notna(r["r2_null"]) else "—"
        if pd.notna(r["auc_resid"]):
            if pd.notna(r["auc_resid_dev_oriented"]):
                res_str = f"{r['auc_resid']:.3f} / {r['auc_resid_dev_oriented']:.3f}"
            else:
                res_str = f"{r['auc_resid']:.3f}"
        else:
            res_str = "—"
        hm_str = (
            f"{r['auc_holdout_matched']:.3f}"
            if pd.notna(r["auc_holdout_matched"])
            else "—"
        )
        fpr_str = (
            f"{100 * r['ood_fpr_large']:.1f}%"
            if pd.notna(r["ood_fpr_large"])
            else "—"
        )
        _badge = {"PASS": "P", "PARTIAL": "~", "FAIL": "F", "NA": "N"}
        axes = "/".join(
            [
                _badge.get(c.mechanism.status, "?"),
                _badge.get(c.provenance.status, "?"),
                _badge.get(c.direction.status, "?"),
                _badge.get(c.calibration.status, "?"),
            ]
        )
        auc_str = f"{r['auc_main']:.3f}" if pd.notna(r["auc_main"]) else "—"
        lines.append(
            f"| {r['detector']} | {r['paper']} | **{r['grade']}** | {auc_str} | "
            f"{null_str} | {d_str} | {p_str} | {r2_str} | {res_str} | {hm_str} | {fpr_str} | {axes} |"
        )
    return "\n".join(lines) + "\n"


def save_audit_cards(cards: list[AuditCard], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_cards.json").write_text(
        json.dumps([c.to_dict() for c in cards], indent=2)
    )
    cards_to_dataframe(cards).to_csv(out_dir / "audit_scorecard.csv", index=False)
    (out_dir / "audit_scorecard.md").write_text(cards_to_markdown(cards))
