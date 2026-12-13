"""Unit tests for the General Audit Suite, statistical hygiene, and exact mathematical identities."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from sklearn.metrics import roc_auc_score
import torch

from authidiocy.audit import (
    build_audit_card,
    cards_to_markdown,
    cross_fitted_real_only_residualize,
    holm_bonferroni,
    real_only_null_residualize,
    run_calibration_audit,
    run_direction_audit,
    run_mechanism_audit,
    run_provenance_audit,
)
from authidiocy.detectors.aeroblade import AeroBladeDetector
from authidiocy.detectors.dire_step import DiffusionReconDetector
from authidiocy.detectors.exact_score import ExactScoreDetector


def _fake_images(n: int = 3, size: int = 64) -> list[Image.Image]:
    rng = np.random.default_rng(42)
    return [
        Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))
        for _ in range(n)
    ]


class _DummyVAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(scaling_factor=0.18215)
        self.conv = torch.nn.Conv2d(3, 4, 1)

    @classmethod
    def from_config(cls, config):
        return cls()

    def encode(self, x):
        z = torch.nn.functional.avg_pool2d(x, 8)
        z = z.repeat(1, 2, 1, 1)[:, :4]
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z, sample=lambda: z))

    def decode(self, z, return_dict=False):
        x = torch.nn.functional.interpolate(z[:, :3], scale_factor=8, mode="bilinear", align_corners=False)
        return (x,)


class _LinearScoreUNet(torch.nn.Module):
    def __init__(self, scale: float = 2.0):
        super().__init__()
        self.config = SimpleNamespace(scale=scale)
        self.scale = scale

    @classmethod
    def from_config(cls, config):
        return cls(scale=getattr(config, "scale", 1.0))

    def forward(self, zt, t, encoder_hidden_states=None):
        return SimpleNamespace(sample=self.scale * zt)


class _DummyScheduler:
    def __init__(self):
        self.config = SimpleNamespace(num_train_timesteps=1000)
        self.alphas_cumprod = torch.linspace(0.999, 0.01, 1000)


def _dummy_components(scale: float = 2.0) -> dict:
    return {
        "vae": _DummyVAE(),
        "unet": _LinearScoreUNet(scale=scale),
        "scheduler": _DummyScheduler(),
        "encode_text": lambda prompts: torch.zeros(len(prompts), 77, 16),
    }


def test_audit_mechanism_fail_caps_grade():
    rng = np.random.default_rng(0)
    y = np.array([0] * 100 + [1] * 100)
    s_null = np.where(y == 1, rng.normal(1.2, 0.5, 200), rng.normal(0.0, 0.5, 200))
    s_real = s_null + rng.normal(0.0, 0.4, 200)

    mech = run_mechanism_audit(y, s_real, {"zero": s_null}, n_boot=200)
    assert mech.status == "FAIL"
    assert mech.delta_mech < 0.0
    assert mech.residualized_mode == "cross_fitted_5fold"

    prov = run_provenance_audit(auc_raw=0.80, auc_jpeg96=0.79, auc_holdout_pooled=0.80, auc_holdout_size_matched=0.75)
    direc = run_direction_audit(per_gen_main={"g1": 0.8}, per_gen_holdout={"h1": 0.75}, auc_main=0.8, auc_holdout_size_matched=0.75)
    calib = run_calibration_audit(ood_fpr_large_reals=0.06)
    card = build_audit_card("TestDet", "Test 2026", "Fake mech", mech, prov, direc, calib)
    assert card.grade == "D"
    md = cards_to_markdown([card])
    assert "TestDet" in md and "**D**" in md


def test_strict_split_disjointness_guard():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    overlap_cal = np.array([True, True, False, False])
    eval_mask = np.array([False, True, True, True])
    with pytest.raises(ValueError, match="strictly disjoint"):
        run_mechanism_audit(y, s, {"zero": s}, cal_mask=overlap_cal, eval_mask=eval_mask, n_boot=50)
    with pytest.raises(ValueError, match="strictly disjoint"):
        run_mechanism_audit(y, s, {"zero": s}, dev_mask=overlap_cal, eval_mask=eval_mask, n_boot=50)


def test_holm_bonferroni_exact_step_down():
    raw = [0.01, 0.04, 0.03, 0.20]
    adj = holm_bonferroni(raw)
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> max(0.09,0.08)=0.09, 0.20*1=0.20
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])


def test_dev_selected_null_eliminates_selection_bias():
    rng = np.random.default_rng(7)
    # 100 cal reals, 200 dev, 400 eval
    y = np.concatenate([np.zeros(100, int), np.repeat([0, 1], 100), np.repeat([0, 1], 200)])
    cal = np.arange(len(y)) < 100
    dev = (np.arange(len(y)) >= 100) & (np.arange(len(y)) < 300)
    ev = np.arange(len(y)) >= 300

    s_null_strong = y * 1.2 + rng.normal(0, 0.5, len(y))
    s_null_weak = y * 0.2 + rng.normal(0, 0.5, len(y))
    s_real = s_null_strong - 0.3 * y + rng.normal(0, 0.3, len(y))

    mech = run_mechanism_audit(
        y, s_real, {"strong_null": s_null_strong, "weak_null": s_null_weak},
        cal_mask=cal, dev_mask=dev, eval_mask=ev, n_boot=200
    )
    assert mech.dev_selected_null_name == "strong_null"
    assert mech.dev_selected_delta_mech < 0.0
    assert mech.residualized_mode == "disjoint_calib"
    assert mech.min_p_holm < 0.05


def test_real_only_and_cross_fitted_null_residualize():
    rng = np.random.default_rng(1)
    c_cal = rng.normal(0, 1, 300)
    s_cal = -2.0 * c_cal + rng.normal(0, 0.2, 300)

    y = np.array([0] * 200 + [1] * 200)
    c_ev = np.where(y == 1, rng.normal(1.5, 1.0, 400), rng.normal(0.0, 1.0, 400))
    m_ev = np.where(y == 1, rng.normal(1.0, 0.2, 400), rng.normal(0.0, 0.2, 400))
    s_ev = -2.0 * c_ev + m_ev

    s_perp, beta = real_only_null_residualize(s_cal, c_cal, s_ev, c_ev)
    assert abs(beta[1] - (-2.0)) < 0.1
    assert roc_auc_score(y, s_ev) < 0.35
    assert roc_auc_score(y, s_perp) > 0.95

    # Cross-fitted without any separate calibration set must also recover > 0.95 leak-free
    s_cf = cross_fitted_real_only_residualize(y, s_ev, c_ev, n_folds=5, seed=0)
    assert roc_auc_score(y, s_cf) > 0.95


@pytest.mark.parametrize("op_mode", ["real_vae", "random_init_vae", "gaussian_blur", "bicubic_8x", "jpeg_roundtrip"])
@pytest.mark.parametrize("order", [1, 2])
def test_aeroblade_all_null_modes_and_orders(op_mode, order):
    imgs = _fake_images(2, size=64)
    comps = {"vae": _DummyVAE()} if "vae" in op_mode else {}
    det = AeroBladeDetector(
        op_mode=op_mode,
        metric="l2",
        order=order,
        resolution=64,
        device="cpu",
        components=comps,
    )
    out = det.score_batch(imgs)
    assert out.score.shape == (2,)
    assert np.all(np.isfinite(out.score))
    assert "d1" in out.extras
    if order == 2:
        assert "d2" in out.extras and "did_pixel_l2" in out.extras


@pytest.mark.parametrize("unet_mode", ["real", "zero", "echo", "random_init", "vae_only"])
def test_dire_step_all_modes(unet_mode):
    imgs = _fake_images(2, size=64)
    det = DiffusionReconDetector(
        unet_mode=unet_mode,
        space="pixel",
        s=2,
        resolution=64,
        device="cpu",
        components=_dummy_components(),
    )
    out = det.score_batch(imgs, seed=0)
    assert out.score.shape == (2,)
    assert np.all(np.isfinite(out.score))
    if unet_mode in ("echo", "vae_only"):
        assert np.allclose(out.extras["latent_err"], 0.0, atol=1e-5)


def test_exact_score_lemma31_zero_variance_on_isotropic_score():
    """Lemma 3.1: For isotropic linear score eps(z) = k * z (J = k I_d),
    ||J - (tr J / d) I_d||_F^2 == 0, so spherical antithetic estimator must recover
    -k / sigma_t EXACTLY with ZERO Monte Carlo variance across seeds even at s=1!"""
    imgs = _fake_images(2, size=64)
    k = 0.25
    det = ExactScoreDetector(
        unet_mode="real",
        score_head="laplacian_anti",
        time_fracs=(0.05,),
        s=1,
        rho_scale=0.3,
        resolution=64,
        device="cpu",
        components=_dummy_components(scale=k),
    )
    out0 = det.score_batch(imgs, seed=0)
    out1 = det.score_batch(imgs, seed=999)
    t_idx = int(round(0.05 * 1000))
    sig = float(np.sqrt(1.0 - float(det.scheduler.alphas_cumprod[t_idx])))
    expected_lap = -k / sig
    assert np.allclose(out0.extras["laplacian_anti"][:, 0], expected_lap, rtol=1e-4)
    assert np.allclose(out0.extras["laplacian_anti"], out1.extras["laplacian_anti"], atol=1e-5)
    # By contrast, one-sided estimator at s=1 varies across seeds because z0 != 0!
    assert not np.allclose(out0.extras["laplacian_onesided"], out1.extras["laplacian_onesided"], atol=1e-3)


def test_mondrian_conformal_exact_finite_sample_fpr():
    """Theorem 4(d): Under heavy-tailed Laplace heteroscedastic confounding across 2 strata,
    expected group-conditional FPR on held-out reals must stay <= alpha = 0.05 in every group."""
    from authidiocy.audit import mondrian_conformal_real_only_calibrate

    fprs_low, fprs_high = [], []
    for sd in range(40):
        rng = np.random.default_rng(sd)
        # 200 fit reals, 200 conf reals, 400 test reals across low_res (n<0) and high_res (n>=0)
        n_all = rng.uniform(-2.0, 2.0, 800)
        g_all = np.where(n_all < 0.0, "low", "high")
        # Nonlinear + heteroscedastic heavy-tailed real score!
        scale = np.exp(0.6 * n_all)
        s_all = 2.5 * n_all + scale * rng.laplace(0.0, 1.0, 800)

        z_ev, tau_ev, _ = mondrian_conformal_real_only_calibrate(
            s_all[:200], n_all[:200],
            s_all[200:400], n_all[200:400], g_all[200:400],
            s_all[400:], n_all[400:], g_all[400:],
            alpha=0.05,
        )
        g_ev = g_all[400:]
        fprs_low.append((z_ev[g_ev == "low"] > tau_ev[g_ev == "low"]).mean())
        fprs_high.append((z_ev[g_ev == "high"] > tau_ev[g_ev == "high"]).mean())

    # Finite-sample expectation is bracketed in [alpha - 1/(n_g+1), alpha] ~ [0.04, 0.05]
    assert 0.03 <= float(np.mean(fprs_low)) <= 0.06
    assert 0.03 <= float(np.mean(fprs_high)) <= 0.06

