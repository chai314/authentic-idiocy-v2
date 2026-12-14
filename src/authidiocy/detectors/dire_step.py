"""Single-step Latent Diffusion Reconstruction Error (DIRE / SeDID / LaRE2 family) + Null UNets.

Tests whether the diffusion UNet denoiser adds genuine signal beyond the VAE autoencoder
round-trip alone (isolating UNet vs VAE via `unet_mode="vae_only"`, `"zero"`, `"echo"`,
and `"random_init"`).

For image x:
  1. z0 = VAE.encode(x).mode() * scaling_factor
  2. z_t = sqrt(abar_t) * z0 + sqrt(1 - abar_t) * eps
  3. eps_hat = UNet(z_t, t, empty_text)        (or null operator per unet_mode)
  4. Tweedie 1-step reconstruction: z_hat = (z_t - sqrt(1 - abar_t) * eps_hat) / sqrt(abar_t)
  5. Latent error: e_lat = ||z0 - z_hat||_2 / sqrt(d)
     Pixel error:  e_pix = ||x - VAE.decode(z_hat / scaling_factor)||_2 (optional, space="pixel")

Score orientation: negative error (-e) so higher score = smaller reconstruction error = fake.
"""

from __future__ import annotations

import math
import time

import numpy as np
from PIL import Image
import torch

from . import DetectorOutput

DIRE_UNET_MODES = ("real", "zero", "echo", "random_init", "vae_only")


class DiffusionReconDetector:
    """Single-step latent/pixel diffusion reconstruction detector with null-UNet controls."""

    name = "dire_step"

    def __init__(
        self,
        model_id: str = "CompVis/stable-diffusion-v1-4",
        unet_mode: str = "real",
        space: str = "latent",  # "latent" (LaRE2-style) | "pixel" (DIRE-style)
        time_frac: float = 0.05,
        s: int = 4,
        resolution: int = 512,
        unet_seed: int = 0,
        batch: int = 4,
        device: str | None = None,
        components: dict | None = None,
    ):
        assert unet_mode in DIRE_UNET_MODES, f"unet_mode must be in {DIRE_UNET_MODES}"
        assert space in ("latent", "pixel")
        self.model_id = model_id
        self.unet_mode = unet_mode
        self.space = space
        self.time_frac = time_frac
        self.s = s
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
        parts = [f"dire-{self.space}", f"t{self.time_frac}", f"s{self.s}", self.unet_mode]
        if self.unet_mode == "random_init" and self.unet_seed != 0:
            parts.append(f"useed{self.unet_seed}")
        if self.model_id != "CompVis/stable-diffusion-v1-4":
            parts.append(self.model_id.split("/")[-1])
        return "_".join(parts)

    def config(self) -> dict:
        return {
            "model_id": self.model_id,
            "unet_mode": self.unet_mode,
            "space": self.space,
            "time_frac": self.time_frac,
            "s": self.s,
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

    @torch.no_grad()
    def score_batch(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        t0 = time.perf_counter()
        if self._empty_text is None:
            self._empty_text = self.encode_text([""]).to(self.device, self.dtype)

        sf = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        n_steps = int(getattr(self.scheduler.config, "num_train_timesteps", 1000))
        t_idx = max(1, min(n_steps - 1, int(round(self.time_frac * n_steps))))
        abar = float(self.scheduler.alphas_cumprod[t_idx])
        sa, sb = math.sqrt(abar), math.sqrt(1.0 - abar)

        gen = torch.Generator(device=self.device).manual_seed(seed)
        lat_errs, pix_errs = [], []

        for i in range(0, len(images), self.batch):
            x = self._to_tensor(images[i : i + self.batch])
            bsz = x.shape[0]
            z0 = self.vae.encode(x).latent_dist.mode() * sf

            if self.unet_mode == "vae_only":
                e_lat = torch.zeros(bsz, device=self.device, dtype=torch.float32)
                if self.space == "pixel":
                    x_rec = self.vae.decode(z0 / sf, return_dict=False)[0].clamp(-1.0, 1.0)
                    e_pix = (x.float() - x_rec.float()).pow(2).flatten(1).mean(1).sqrt()
                else:
                    e_pix = torch.zeros_like(e_lat)
            else:
                e_lat_s = []
                e_pix_s = []
                txt = self._empty_text.expand(bsz, -1, -1)
                t_vec = torch.full((bsz,), t_idx, device=self.device, dtype=torch.long)
                for _ in range(self.s):
                    eps = torch.randn(z0.shape, generator=gen, device=self.device, dtype=torch.float32).to(
                        self.dtype
                    )
                    zt = sa * z0 + sb * eps
                    if self.unet_mode == "zero":
                        eps_hat = torch.zeros_like(zt)
                    elif self.unet_mode == "echo":
                        eps_hat = eps
                    else:
                        eps_hat = self.unet(zt, t_vec, encoder_hidden_states=txt).sample
                    z_hat = (zt - sb * eps_hat) / sa
                    el = (z0.float() - z_hat.float()).pow(2).flatten(1).mean(1).sqrt()
                    e_lat_s.append(el)
                    if self.space == "pixel":
                        x_rec = self.vae.decode(z_hat / sf, return_dict=False)[0].clamp(-1.0, 1.0)
                        ep = (x.float() - x_rec.float()).pow(2).flatten(1).mean(1).sqrt()
                        e_pix_s.append(ep)
                e_lat = torch.stack(e_lat_s, dim=0).mean(0)
                e_pix = (
                    torch.stack(e_pix_s, dim=0).mean(0)
                    if self.space == "pixel"
                    else torch.zeros_like(e_lat)
                )

            lat_errs.append(e_lat.detach().cpu().numpy())
            pix_errs.append(e_pix.detach().cpu().numpy())

        e_lat_arr = np.concatenate(lat_errs)
        e_pix_arr = np.concatenate(pix_errs)
        primary = -e_pix_arr if self.space == "pixel" else -e_lat_arr
        return DetectorOutput(
            score=primary,
            extras={"latent_err": e_lat_arr, "pixel_err": e_pix_arr},
            seconds=time.perf_counter() - t0,
        )

    def score(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        return self.score_batch(images, seed=seed)
