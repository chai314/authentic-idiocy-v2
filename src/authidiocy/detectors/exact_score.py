"""Exact Latent Score-Geometry Detector (Theorem 3 in docs/THEORY.md).

Fixes every mathematical/implementation flaw in Brokman et al. (ICLR 2025):
  1. Works directly in the diffusion model's native latent space (no invalid VAE.decode -> CLIP).
  2. Uses Tweedie's exact score identity s_theta(z_t, t) = -eps_theta(z_t, t) / sigma_t.
  3. Computes the unbiased Antithetic Hutchinson-Laplacian curvature estimator:
       L_anti(z0) = -(1 / (2 * sigma_t * rho * s * d)) * sum_i u_i^T (eps(mu + rho u_i) - eps(mu - rho u_i))
     which cancels the O(rho^-2) score-gradient nuisance variance identically (Theorem 3a).
  4. Also computes exact multi-scale Denoising Score-Matching / ELBO residual:
       E_t(z0) = (1 / (s * d)) * sum_i ||u_i - eps_theta(sqrt(abar_t) z0 + sigma_t u_i, t)||_2^2
     and exact normalized score norm G_t(z0) = (1 / (s * d)) * sum_i ||eps_theta||_2^2 / sigma_t^2.
  5. Supports identical null-UNet controls (`real`, `zero`, `echo`, `random_init`) so it can be
     graded by the exact same Null-Operator Audit Suite as Brokman et al.
"""

from __future__ import annotations

import math
import time

import numpy as np
from PIL import Image
import torch

from . import DetectorOutput

EXACT_UNET_MODES = ("real", "zero", "echo", "random_init")
SCORE_HEADS = ("laplacian_anti", "elbo_dsm", "score_norm", "laplacian_onesided")


class ExactScoreDetector:
    """Exact latent Hutchinson-Laplacian curvature & multi-scale DSM/ELBO detector."""

    name = "exact_score"

    def __init__(
        self,
        model_id: str = "CompVis/stable-diffusion-v1-4",
        unet_mode: str = "real",
        score_head: str = "laplacian_anti",
        time_fracs: tuple[float, ...] = (0.01, 0.05, 0.20),
        s: int = 8,
        rho_scale: float = 1.0,  # perturbation radius rho = rho_scale * sigma_t
        resolution: int = 512,
        unet_seed: int = 0,
        batch: int = 4,
        device: str | None = None,
        components: dict | None = None,
    ):
        assert unet_mode in EXACT_UNET_MODES
        assert score_head in SCORE_HEADS
        self.model_id = model_id
        self.unet_mode = unet_mode
        self.score_head = score_head
        self.time_fracs = tuple(float(t) for t in time_fracs)
        self.s = s
        self.rho_scale = float(rho_scale)
        self.resolution = resolution
        self.unet_seed = unet_seed
        self.batch = batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32

        c = components if components is not None else self._load()
        self.vae = c["vae"].eval().to(self.device, self.dtype)
        self.unet = c["unet"].eval().to(self.device, self.dtype)
        self.scheduler = c["scheduler"]
        self.tokenizer = c.get("tokenizer")
        self.text_encoder = c.get("text_encoder")
        if self.text_encoder is not None:
            self.text_encoder = self.text_encoder.eval().to(self.device, self.dtype)
        self.encode_text = c.get("encode_text") or self._encode_text
        if self.unet_mode == "random_init":
            g = torch.random.get_rng_state()
            torch.manual_seed(self.unet_seed)
            self.unet = type(self.unet).from_config(self.unet.config).to(
                self.device, self.dtype
            ).eval()
            torch.random.set_rng_state(g)
        if self.device.startswith("cuda"):
            self.unet = self.unet.to(memory_format=torch.channels_last)
        self._empty_text: torch.Tensor | None = None

    def _load(self) -> dict:
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        m = self.model_id
        return {
            "vae": AutoencoderKL.from_pretrained(m, subfolder="vae"),
            "unet": UNet2DConditionModel.from_pretrained(m, subfolder="unet"),
            "scheduler": DDPMScheduler.from_pretrained(m, subfolder="scheduler"),
            "tokenizer": CLIPTokenizer.from_pretrained(m, subfolder="tokenizer"),
            "text_encoder": CLIPTextModel.from_pretrained(m, subfolder="text_encoder"),
        }

    @torch.no_grad()
    def _encode_text(self, prompts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(
            prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        )
        return self.text_encoder(tok.input_ids.to(self.device)).last_hidden_state

    def key(self) -> str:
        ts = "-".join(str(t) for t in self.time_fracs)
        parts = [f"exactscore-{self.score_head}", f"t{ts}", f"s{self.s}", self.unet_mode]
        if self.unet_mode == "random_init" and self.unet_seed != 0:
            parts.append(f"useed{self.unet_seed}")
        if self.model_id != "CompVis/stable-diffusion-v1-4":
            parts.append(self.model_id.split("/")[-1])
        return "_".join(parts)

    def config(self) -> dict:
        return {
            "model_id": self.model_id,
            "unet_mode": self.unet_mode,
            "score_head": self.score_head,
            "time_fracs": list(self.time_fracs),
            "s": self.s,
            "rho_scale": self.rho_scale,
            "resolution": self.resolution,
            "unet_seed": self.unet_seed,
        }

    def _to_tensor(self, images: list[Image.Image]) -> torch.Tensor:
        xs = []
        r = self.resolution
        for img in images:
            im = img.convert("RGB")
            w, h = im.size
            if w != r or h != r:
                sc = r / min(h, w)
                nh, nw = max(r, round(h * sc)), max(r, round(w * sc))
                im = im.resize((nw, nh), Image.BICUBIC)
                top, left = (nh - r) // 2, (nw - r) // 2
                im = im.crop((left, top, left + r, top + r))
            arr = np.asarray(im, dtype=np.float32)
            t = torch.from_numpy(arr).permute(2, 0, 1)
            xs.append(2.0 * (t / 255.0) - 1.0)
        return torch.stack(xs, dim=0).to(self.device, self.dtype)

    def _predict_eps(
        self, zt: torch.Tensor, t_vec: torch.Tensor, txt: torch.Tensor, u: torch.Tensor
    ) -> torch.Tensor:
        if self.unet_mode == "zero":
            return torch.zeros_like(zt)
        if self.unet_mode == "echo":
            return u
        return self.unet(zt, t_vec, encoder_hidden_states=txt).sample

    @torch.no_grad()
    def score_batch(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        t0 = time.perf_counter()
        n_img = len(images)
        n_t = len(self.time_fracs)

        # Analytic short-circuit for zero UNet (ep = em = 0 => lap = 0, gnorm = 0, elbo = ||u||^2/d = 1)
        if self.unet_mode == "zero":
            lap_anti = np.zeros((n_img, n_t), dtype=np.float32)
            lap_1s = np.zeros((n_img, n_t), dtype=np.float32)
            elbo = np.ones((n_img, n_t), dtype=np.float32)
            gnorm = np.zeros((n_img, n_t), dtype=np.float32)
            head_map = {
                "laplacian_anti": -lap_anti.mean(axis=1),
                "laplacian_onesided": -lap_1s.mean(axis=1),
                "elbo_dsm": -elbo.mean(axis=1),
                "score_norm": -gnorm.mean(axis=1),
            }
            return DetectorOutput(
                score=head_map[self.score_head],
                extras={
                    "laplacian_anti": lap_anti,
                    "laplacian_onesided": lap_1s,
                    "elbo_dsm": elbo,
                    "score_norm": gnorm,
                },
                seconds=time.perf_counter() - t0,
            )

        if self._empty_text is None:
            self._empty_text = self.encode_text([""]).to(self.device, self.dtype)

        sf = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        n_steps = int(getattr(self.scheduler.config, "num_train_timesteps", 1000))
        gen = torch.Generator(device=self.device).manual_seed(seed)

        lap_anti_list, lap_1s_list, elbo_list, gnorm_list = [], [], [], []

        for i in range(0, n_img, self.batch):
            x = self._to_tensor(images[i : i + self.batch])
            bsz = x.shape[0]
            z0 = self.vae.encode(x).latent_dist.mode() * sf
            d = float(z0[0].numel())
            txt = self._empty_text.expand(bsz, -1, -1)

            b_lap_anti = torch.zeros((bsz, n_t), device=self.device, dtype=torch.float32)
            b_lap_1s = torch.zeros((bsz, n_t), device=self.device, dtype=torch.float32)
            b_elbo = torch.zeros((bsz, n_t), device=self.device, dtype=torch.float32)
            b_gnorm = torch.zeros((bsz, n_t), device=self.device, dtype=torch.float32)

            for ti, tf in enumerate(self.time_fracs):
                t_idx = max(1, min(n_steps - 1, int(round(tf * n_steps))))
                abar = float(self.scheduler.alphas_cumprod[t_idx])
                sa, sig = math.sqrt(abar), math.sqrt(1.0 - abar)
                rho = self.rho_scale * sig
                mu = sa * z0
                t_vec = torch.full((bsz,), t_idx, device=self.device, dtype=torch.long)

                for _ in range(self.s):
                    # Spherical unit-variance direction u ~ Unif(sqrt(d) S^{d-1}) directly on device
                    g = torch.randn(z0.shape, generator=gen, device=self.device, dtype=torch.float32)
                    u = (g / g.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(d)).to(
                        self.dtype
                    )

                    zp = mu + rho * u
                    zm = mu - rho * u
                    if self.unet_mode in ("zero", "echo"):
                        ep = self._predict_eps(zp, t_vec, txt, u)
                        em = self._predict_eps(zm, t_vec, txt, -u)
                    else:
                        z_both = torch.cat([zp, zm], dim=0)
                        if self.device.startswith("cuda"):
                            z_both = z_both.to(memory_format=torch.channels_last)
                        t_both = torch.cat([t_vec, t_vec], dim=0)
                        txt_both = torch.cat([txt, txt], dim=0)
                        e_both = self.unet(z_both, t_both, encoder_hidden_states=txt_both).sample
                        ep, em = e_both.chunk(2, dim=0)

                    u32, ep32, em32 = u.float(), ep.float(), em.float()
                    # Antithetic Hutchinson-Laplacian per dimension (Theorem 3a: exact ball-averaged
                    # score divergence for ALL rho > 0, and O(1) variance as rho -> 0):
                    b_lap_anti[:, ti] += -(u32 * (ep32 - em32)).flatten(1).sum(1) / (2.0 * sig * rho * d)
                    # One-sided Hutchinson-Laplacian per dimension:
                    b_lap_1s[:, ti] += -(u32 * ep32).flatten(1).sum(1) / (sig * rho * d)
                    # Symmetrized Antithetic DSM / ELBO residual (exact training shell when rho_scale == 1):
                    dsm_p = (u32 - ep32).pow(2).flatten(1).mean(1)
                    dsm_m = (-u32 - em32).pow(2).flatten(1).mean(1)
                    b_elbo[:, ti] += 0.5 * (dsm_p + dsm_m)
                    # Symmetrized Normalized score norm 0.5*(||ep||^2 + ||em||^2) / (d * sig^2):
                    b_gnorm[:, ti] += 0.5 * (ep32.pow(2).flatten(1).mean(1) + em32.pow(2).flatten(1).mean(1)) / (sig * sig)

                b_lap_anti[:, ti] /= self.s
                b_lap_1s[:, ti] /= self.s
                b_elbo[:, ti] /= self.s
                b_gnorm[:, ti] /= self.s

            lap_anti_list.append(b_lap_anti.detach().cpu().numpy())
            lap_1s_list.append(b_lap_1s.detach().cpu().numpy())
            elbo_list.append(b_elbo.detach().cpu().numpy())
            gnorm_list.append(b_gnorm.detach().cpu().numpy())

        lap_anti = np.concatenate(lap_anti_list, axis=0)
        lap_1s = np.concatenate(lap_1s_list, axis=0)
        elbo = np.concatenate(elbo_list, axis=0)
        gnorm = np.concatenate(gnorm_list, axis=0)

        head_map = {
            # More negative Laplacian (sharper local peak) => higher -lap_anti
            "laplacian_anti": -lap_anti.mean(axis=1),
            "laplacian_onesided": -lap_1s.mean(axis=1),
            # Lower ELBO denoising error => higher -elbo
            "elbo_dsm": -elbo.mean(axis=1),
            # Lower score norm (closer to mode) => higher -gnorm
            "score_norm": -gnorm.mean(axis=1),
        }
        return DetectorOutput(
            score=head_map[self.score_head],
            extras={
                "laplacian_anti": lap_anti,
                "laplacian_onesided": lap_1s,
                "elbo_dsm": elbo,
                "score_norm": gnorm,
            },
            seconds=time.perf_counter() - t0,
        )

    def score(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        return self.score_batch(images, seed=seed)
