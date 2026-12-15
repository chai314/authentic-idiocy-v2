import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from authidiocy.calibration import Calibration  # noqa: E402
from authidiocy.data import assign_sets  # noqa: E402
from authidiocy.metrics import auc_ci, paired_auc_diff  # noqa: E402
from authidiocy.preprocess import REGIMES, prepare  # noqa: E402
from authidiocy.sphere import SAMPLERS, sample_directions  # noqa: E402
from authidiocy.store import ScoreStore  # noqa: E402


def _img(w=640, h=480, seed=0):
    a = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return Image.fromarray(a)


# ---------------------------------------------------------------- sphere
@pytest.mark.parametrize("kind", SAMPLERS)
def test_norms_and_determinism(kind):
    d = 300
    u = sample_directions(kind, 10, d, seed=3, dtype=torch.float64)
    assert torch.allclose(u.norm(dim=1), torch.full((10,), math.sqrt(d), dtype=torch.float64))
    assert torch.equal(u, sample_directions(kind, 10, d, seed=3, dtype=torch.float64))


@pytest.mark.parametrize("kind", SAMPLERS)
def test_prefix_property(kind):
    big = sample_directions(kind, 16, 200, seed=1, dtype=torch.float64)
    small = sample_directions(kind, 8, 200, seed=1, dtype=torch.float64)
    assert torch.allclose(big[:8], small, atol=1e-10)


def test_orthogonal_is_orthogonal():
    u = sample_directions("orthogonal", 32, 500, seed=0, dtype=torch.float64)
    assert torch.allclose(u @ u.T / 500, torch.eye(32, dtype=torch.float64), atol=1e-5)


@pytest.mark.parametrize("kind", ["iid", "orthogonal"])
def test_marginal_ks(kind):
    d, n = 8, 4000
    xs = torch.cat([sample_directions(kind, 1, d, seed=i, dtype=torch.float64)[:, 0]
                    for i in range(n)]) / math.sqrt(d)
    a = (d - 1) / 2
    assert stats.kstest(((xs.numpy() + 1) / 2), stats.beta(a, a).cdf).pvalue > 0.01


# ---------------------------------------------------------------- preprocess
def test_regimes():
    big = _img(900, 700)
    assert prepare(big, "raw").size == (900, 700)
    assert prepare(big, "jpeg96").size == (512, 512)
    assert min(prepare(big, "jpeg96_res256").size) == 256
    assert prepare(_img(300, 200), "jpeg96").size == (300, 200)  # never upsamples
    a, b = prepare(big, "jpeg96"), prepare(big, "jpeg96")
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert set(REGIMES) == {"raw", "jpeg96", "jpeg96_res256"}


@pytest.mark.parametrize("c", ["jpeg75", "jpeg50", "blur3", "down0.5"])
def test_corruptions(c):
    out = prepare(_img(200, 200), "jpeg96", c)
    assert out.size == ((100, 100) if c == "down0.5" else (200, 200))


# ---------------------------------------------------------------- data / store
def test_assign_sets_disjoint_and_dedup():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(3000):
        lab = int(i % 2)
        rows.append({"id": f"validation/{i}", "label": lab,
                     "generator": "Real" if lab == 0 else f"G{i % 3}",
                     "sha1": f"h{i if i != 7 else 5}"})
    m = assign_sets(pd.DataFrame(rows), sizes={"calib_real": 100, "dev_real": 50,
                                               "dev_per_gen": 10, "test_real": 200,
                                               "test_per_gen": 40})
    assert m.id.is_unique and m.sha1.is_unique
    assert (m[m.set == "calib"].label == 0).all() and (m.set == "calib").sum() == 100
    assert (m[(m.set == "test") & (m.label == 1)].groupby("generator").size() == 40).all()
    del rng


def test_store_resume_and_terms(tmp_path):
    st = ScoreStore(tmp_path, "k", {"a": 1})
    st.add("x/1", 0, 0.5, np.ones((4, 3)))
    st.add("x/2", 1, 0.7, np.zeros((4, 3)))
    st.flush()
    st2 = ScoreStore(tmp_path, "k", {"a": 1})
    assert st2.done_ids() == {"x/1", "x/2"}
    assert st2.terms().shape == (2, 4, 3)
    with pytest.raises(ValueError):
        ScoreStore(tmp_path, "k", {"a": 2})


# ---------------------------------------------------------------- metrics / calibration
def test_auc_ci_and_paired():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    s = y + rng.normal(0, 1.2, 400)
    auc, lo, hi = auc_ci(y, s, n_boot=300)
    assert auc == pytest.approx(roc_auc_score(y, s)) and lo < auc < hi
    d, dlo, dhi = paired_auc_diff(y, s, s + rng.normal(0, 3, 400), n_boot=300)
    assert dlo < d < dhi and d > 0


def test_calibration_size_alpha(tmp_path):
    rng = np.random.default_rng(0)
    cal = Calibration("x", {}, rng.normal(size=2000).tolist())
    fpr = np.mean([cal.flagged(v) for v in rng.normal(size=20000)])
    assert abs(fpr - 0.05) < 0.01
    cal.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json").threshold == pytest.approx(cal.threshold)
    flipped = Calibration("x", {}, cal.scores, orientation=-1)
    assert flipped.flagged(-10.0) and not flipped.flagged(10.0)


# ---------------------------------------------------------------- RIGID (tiny DINOv2)
def _tiny_rigid(lam):
    from transformers import BitImageProcessor, Dinov2Config, Dinov2Model

    from authidiocy.detectors.rigid import Rigid

    torch.manual_seed(0)
    cfg = Dinov2Config(image_size=28, patch_size=14, hidden_size=32, num_hidden_layers=2,
                       num_attention_heads=2, intermediate_size=64)
    proc = BitImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 28, "width": 28})
    return Rigid(model_id="tiny", lam=lam, n_noise=2, device="cpu", model=Dinov2Model(cfg),
                 processor=proc)


def test_rigid_seeded_and_zero_noise():
    imgs = [_img(64, 64, 1), _img(64, 64, 2)]
    det = _tiny_rigid(0.05)
    assert np.allclose(det.score(imgs, seed=7).score, det.score(imgs, seed=7).score)
    assert np.allclose(_tiny_rigid(0.0).score(imgs).score, 0.0, atol=1e-6)


# ---------------------------------------------------------------- tiny CLIP
def _tiny_clip():
    from transformers import (CLIPImageProcessor, CLIPVisionConfig,
                              CLIPVisionModelWithProjection)

    torch.manual_seed(0)
    cfg = CLIPVisionConfig(image_size=32, patch_size=8, hidden_size=32, intermediate_size=37,
                           num_hidden_layers=2, num_attention_heads=4, projection_dim=16)
    proc = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    return CLIPVisionModelWithProjection(cfg), proc


def test_trained_detector_roundtrip(tmp_path):
    from authidiocy.detectors.trained import TrainedDetector, clip_features, save_head

    model, proc = _tiny_clip()
    w = np.random.default_rng(0).normal(size=16)
    save_head(w, 0.3, tmp_path / "probe-x", {"stage": "probe", "train_set": "toy"})
    det = TrainedDetector(tmp_path / "probe-x", device="cpu", model=model, processor=proc)
    imgs = [_img(40, 40, 1)]
    f = clip_features(model, proc, imgs, "cpu").numpy()
    assert det.score(imgs).score[0] == pytest.approx(float(f[0] @ w + 0.3), rel=1e-5)
    assert det.key() == "trained-probe-x"


# ---------------------------------------------------------------- manifold (tiny SD + CLIP)
def _tiny_components():
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

    torch.manual_seed(0)
    vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4,
                        block_out_channels=(8, 8), norm_num_groups=8, layers_per_block=1,
                        down_block_types=("DownEncoderBlock2D",) * 2,
                        up_block_types=("UpDecoderBlock2D",) * 2)
    unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
                                block_out_channels=(32, 32), layers_per_block=1,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=16, attention_head_dim=8, norm_num_groups=8)
    clip, proc = _tiny_clip()
    return {"vae": vae, "unet": unet, "scheduler": DDPMScheduler(), "clip": clip,
            "clip_processor": proc,
            "encode_text": lambda prompts: torch.zeros(len(prompts), 77, 16)}


@pytest.mark.parametrize("space,mode", [("clip", "real"), ("clip", "zero"), ("clip", "echo"),
                                        ("clip", "random_init"), ("latent", "real")])
def test_manifold_tiny(space, mode):
    pytest.importorskip("diffusers")
    from authidiocy.detectors.manifold import ManifoldCriterion

    det = ManifoldCriterion(model_id="tiny", s=4, batch=4, resolution=16, device="cpu",
                            space=space, unet_mode=mode, components=_tiny_components())
    imgs = [_img(40, 40, 1), _img(40, 40, 2)]
    out = det.score(imgs, seed=5)
    assert out.extras["terms"].shape == (2, 4, 3)
    assert np.isfinite(out.score).all()
    assert np.allclose(out.score, det.score(imgs, seed=5).score, atol=1e-5)
    if mode == "zero" and space == "clip":
        # every image decodes eps=0 to the same picture, so D carries no image information
        t = out.extras["terms"]
        assert np.allclose(t[0, :, 1], t[1, :, 1], atol=1e-4)


def test_manifold_aggregation_is_official_formula():
    from authidiocy.detectors.manifold import ManifoldCriterion

    det = ManifoldCriterion.__new__(ManifoldCriterion)
    det.k_embed = 512
    terms = np.array([[[0.5, 20.0, 0.1], [0.3, 22.0, 0.3]]])  # (1, 2, 3)
    b, d, k = 0.4, 21.0, 0.2
    want = 1 + (math.sqrt(512) * b - d + k) / (math.sqrt(512) + 2)
    assert det.aggregate(terms)[0] == pytest.approx(want)


def test_manifold_shared_noise_cache():
    pytest.importorskip("diffusers")
    from authidiocy.detectors.manifold import ManifoldCriterion

    det = ManifoldCriterion(model_id="tiny", s=4, resolution=16, device="cpu",
                            shared_noise=True, components=_tiny_components())
    det.score([_img(40, 40, 1), _img(40, 40, 2)], seed=0)
    assert len(det._noise_cache) == 1
