"""AEROBLADE (Ricker et al., CVPR 2024) + DID 2nd-order differencing + Null Operators.

Tests whether autoencoder reconstruction error genuinely relies on a learned LDM VAE
manifold or is matched by non-learned low-pass / spatial-bottleneck null operators
(Theorem 2a in docs/THEORY.md).

Supported operator modes (`op_mode`):
  - "real_vae": pretrained Stable Diffusion AutoencoderKL round-trip R(x) = D(E(x))
  - "random_init_vae": same AutoencoderKL architecture with random weights
  - "gaussian_blur": non-learned Gaussian low-pass filter (sigma=blur_sigma)
  - "bicubic_8x": non-learned 8x bicubic downsample + upsample (matches LDM 8x bottleneck)
  - "jpeg_roundtrip": non-learned JPEG quality-q round-trip

Supported distance metrics (`metric`):
  - "lpips_vgg2": LPIPS VGG layer-2 (AEROBLADE paper default)
  - "lpips_vgg": full LPIPS VGG
  - "l2": pixel-space RMSE in [-1, 1]
  - "l1": pixel-space MAE in [-1, 1]

Order (`order`):
  - 1: standard first-order reconstruction error d(x, R(x)) (AEROBLADE)
  - 2: second-order Difference-in-Difference (DID, arXiv:2602.23732):
       returns both d1 = d(x, R(x)), d2 = d(R(x), R(R(x))), and did = |d1 - d2|
       (and pixel 2nd-order norm ||x - 2 R(x) + R(R(x))|| in extras).
"""

from __future__ import annotations

import io
import math
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from . import DetectorOutput

OP_MODES = ("real_vae", "random_init_vae", "gaussian_blur", "bicubic_8x", "jpeg_roundtrip")
METRICS = ("lpips_vgg2", "lpips_vgg", "l2", "l1")


def _gaussian_kernel2d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    g = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    g = g / g.sum()
    k = torch.outer(g, g)
    return k.view(1, 1, k.shape[0], k.shape[1]).repeat(3, 1, 1, 1)


def _apply_gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gaussian_kernel2d(sigma, x.device, x.dtype)
    pad = k.shape[-1] // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(x_pad, k, groups=3)


def _apply_bicubic_downup(x: torch.Tensor, factor: int = 8) -> torch.Tensor:
    h, w = x.shape[-2:]
    lh, lw = max(1, h // factor), max(1, w // factor)
    down = F.interpolate(x.float(), size=(lh, lw), mode="bicubic", align_corners=False, antialias=True)
    up = F.interpolate(down, size=(h, w), mode="bicubic", align_corners=False)
    return up.clamp(-1.0, 1.0).to(x.dtype)


def _apply_jpeg_roundtrip(x: torch.Tensor, quality: int = 75) -> torch.Tensor:
    out = []
    arrs = ((x.float().clamp(-1, 1) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
    for i in range(arrs.shape[0]):
        im = Image.fromarray(arrs[i].permute(1, 2, 0).cpu().numpy())
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        rec = Image.open(buf).convert("RGB")
        t = torch.from_numpy(np.asarray(rec, dtype=np.float32)).permute(2, 0, 1)
        out.append(2.0 * (t / 255.0) - 1.0)
    return torch.stack(out, dim=0).to(x.device, x.dtype)


class AeroBladeDetector:
    """AEROBLADE / DID autoencoder reconstruction detector with structure-matched nulls."""

    name = "aeroblade"

    def __init__(
        self,
        model_id: str = "CompVis/stable-diffusion-v1-4",
        op_mode: str = "real_vae",
        metric: str = "lpips_vgg2",
        order: int = 1,
        resolution: int = 512,
        blur_sigma: float = 1.5,
        downup_factor: int = 8,
        jpeg_quality: int = 75,
        vae_seed: int = 0,
        batch: int = 8,
        device: str | None = None,
        components: dict | None = None,
    ):
        assert op_mode in OP_MODES, f"op_mode must be in {OP_MODES}"
        assert metric in METRICS, f"metric must be in {METRICS}"
        assert order in (1, 2), "order must be 1 (AEROBLADE) or 2 (DID)"
        self.model_id = model_id
        self.op_mode = op_mode
        self.metric = metric
        self.order = order
        self.resolution = resolution
        self.blur_sigma = blur_sigma
        self.downup_factor = downup_factor
        self.jpeg_quality = jpeg_quality
        self.vae_seed = vae_seed
        self.batch = batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        c = components if components is not None else {}
        self.vae = c.get("vae")
        self.lpips_fn = c.get("lpips_fn")

        if self.op_mode in ("real_vae", "random_init_vae") and self.vae is None:
            from diffusers import AutoencoderKL

            self.vae = AutoencoderKL.from_pretrained(self.model_id, subfolder="vae")
        if self.vae is not None:
            self.vae = self.vae.eval().to(self.device, self.dtype)
            if self.op_mode == "random_init_vae":
                g = torch.random.get_rng_state()
                torch.manual_seed(self.vae_seed)
                self.vae = type(self.vae).from_config(self.vae.config).to(
                    self.device, self.dtype
                ).eval()
                torch.random.set_rng_state(g)

        if self.metric.startswith("lpips") and self.lpips_fn is None:
            import lpips

            self.lpips_fn = lpips.LPIPS(net="vgg").eval().to(self.device)

    def key(self) -> str:
        parts = [f"aeroblade-o{self.order}", self.op_mode, self.metric]
        if self.op_mode == "gaussian_blur":
            parts.append(f"sig{self.blur_sigma}")
        elif self.op_mode == "bicubic_8x":
            parts.append(f"f{self.downup_factor}")
        elif self.op_mode == "jpeg_roundtrip":
            parts.append(f"q{self.jpeg_quality}")
        elif self.op_mode == "random_init_vae" and self.vae_seed != 0:
            parts.append(f"vseed{self.vae_seed}")
        if self.op_mode in ("real_vae", "random_init_vae") and self.model_id != "CompVis/stable-diffusion-v1-4":
            parts.append(self.model_id.split("/")[-1])
        return "_".join(parts)

    def config(self) -> dict:
        return {
            "model_id": self.model_id,
            "op_mode": self.op_mode,
            "metric": self.metric,
            "order": self.order,
            "resolution": self.resolution,
            "blur_sigma": self.blur_sigma,
            "downup_factor": self.downup_factor,
            "jpeg_quality": self.jpeg_quality,
            "vae_seed": self.vae_seed,
        }

    def _to_tensor(self, images: list[Image.Image]) -> torch.Tensor:
        xs = []
        r = self.resolution
        for img in images:
            im = img.convert("RGB")
            w, h = im.size
            if r is not None and (w != r or h != r):
                sc = r / min(h, w)
                nh, nw = max(r, round(h * sc)), max(r, round(w * sc))
                im = im.resize((nw, nh), Image.BICUBIC)
                top, left = (nh - r) // 2, (nw - r) // 2
                im = im.crop((left, top, left + r, top + r))
            arr = np.asarray(im, dtype=np.float32)
            t = torch.from_numpy(arr).permute(2, 0, 1)
            xs.append(2.0 * (t / 255.0) - 1.0)
        return torch.stack(xs, dim=0).to(self.device, self.dtype)

    @torch.no_grad()
    def _reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        if self.op_mode in ("real_vae", "random_init_vae"):
            z = self.vae.encode(x).latent_dist.mode()
            rec = self.vae.decode(z, return_dict=False)[0]
            return rec.clamp(-1.0, 1.0)
        if self.op_mode == "gaussian_blur":
            return _apply_gaussian_blur(x, self.blur_sigma).clamp(-1.0, 1.0)
        if self.op_mode == "bicubic_8x":
            return _apply_bicubic_downup(x, self.downup_factor)
        if self.op_mode == "jpeg_roundtrip":
            return _apply_jpeg_roundtrip(x, self.jpeg_quality)
        raise ValueError(f"Unknown op_mode: {self.op_mode}")

    @torch.no_grad()
    def _distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a32, b32 = a.float(), b.float()
        if self.metric == "l2":
            return (a32 - b32).pow(2).flatten(1).mean(1).sqrt()
        if self.metric == "l1":
            return (a32 - b32).abs().flatten(1).mean(1)
        if self.metric == "lpips_vgg":
            return self.lpips_fn(a32, b32).flatten()
        if self.metric == "lpips_vgg2":
            # Extract VGG layer-2 LPIPS distance (Ricker et al., CVPR 2024 default)
            if hasattr(self.lpips_fn, "scaling_layer") and hasattr(self.lpips_fn, "net"):
                in0 = self.lpips_fn.scaling_layer(a32)
                in1 = self.lpips_fn.scaling_layer(b32)
                outs0, outs1 = self.lpips_fn.net(in0), self.lpips_fn.net(in1)
                f0 = F.normalize(outs0[1], dim=1)
                f1 = F.normalize(outs1[1], dim=1)
                diff = (f0 - f1).pow(2)
                if hasattr(self.lpips_fn, "lins") and len(self.lpips_fn.lins) > 1:
                    return self.lpips_fn.lins[1](diff).mean(dim=(1, 2, 3))
                return diff.mean(dim=(1, 2, 3))
            return self.lpips_fn(a32, b32).flatten()
        raise ValueError(f"Unknown metric: {self.metric}")

    @torch.no_grad()
    def score_batch(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        t0 = time.perf_counter()
        scores, d1_all, d2_all, did_px_all = [], [], [], []
        for i in range(0, len(images), self.batch):
            x = self._to_tensor(images[i : i + self.batch])
            x1 = self._reconstruct(x)
            d1 = self._distance(x, x1)
            d1_np = d1.detach().cpu().numpy()
            d1_all.append(d1_np)

            if self.order == 1:
                # Standard AEROBLADE orientation: smaller reconstruction error = fake,
                # so negative distance makes higher score = more likely fake.
                scores.append(-d1_np)
            else:
                x2 = self._reconstruct(x1)
                d2 = self._distance(x1, x2)
                d2_np = d2.detach().cpu().numpy()
                d2_all.append(d2_np)
                # 2nd-order pixel difference ||(I - R)^2 x||_2
                did_px = (x.float() - 2.0 * x1.float() + x2.float()).pow(2).flatten(1).mean(1).sqrt()
                did_px_all.append(did_px.detach().cpu().numpy())
                # Negative (d1 - d2): real images lose much more on step 1 than step 2
                scores.append(-(d1_np - d2_np))

        extras: dict[str, np.ndarray] = {"d1": np.concatenate(d1_all)}
        if self.order == 2:
            extras["d2"] = np.concatenate(d2_all)
            extras["did_pixel_l2"] = np.concatenate(did_px_all)
        return DetectorOutput(
            score=np.concatenate(scores),
            extras=extras,
            seconds=time.perf_counter() - t0,
        )

    def score(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        return self.score_batch(images, seed=seed)
