"""Manifold-bias criterion (Brokman et al., ICLR 2025, arXiv 2504.15470), reimplemented.

The official script has no licence, so nothing is copied from it. It is run from a separate,
uncommitted clone as a numerical reference (scripts/parity_official.py, ticket T3).

space="clip" (default, the paper's method as the official script computes it), for image x0:
  1. x0 -> resize short side to 515 -> centre-crop 512 -> [-1, 1]
     z0 = VAE.encode(x0).latent_dist.sample() * scaling_factor            (latent="sample")
  2. u_1..u_s on the sphere of radius sqrt(d), d = 4*64*64 (authidiocy.sphere samplers)
     t = time_frac * 1000 = 10;  z_i = sqrt(abar_t) z0 + sqrt(1 - abar_t) u_i
  3. eps_i = UNet(z_i, t, text)                                         (unet_mode="real")
  4. Decode to pixels: E_i = dec(eps_i / scaling_factor), U_i = dec(u_i) (no rescale on u_i,
     as in the reference), resize/crop to 512, clamp, uint8.
  5. CLIP ViT-L/14 image features (768-d): c0 = f(x0), e_i = f(E_i), v_i = f(U_i)
       bias_i  = cos(c0, e_i)
       kappa_i = cos(e_i, v_i)
       D_i     = |e_i|
  6. C = 1 + (sqrt(512) mean(bias) - mean(D) + mean(kappa)) / (sqrt(512) + 2)
     The 512 is the reference's constant even though the features are 768-d (k_embed).

space="latent": the earlier latent-space variant, kept for DIRECTION Q2:
  bias = cos(zhat_i, z0) with zhat the Tweedie estimate, D = |eps_i| / sqrt(d),
  kappa = cos(eps_i, u_i). Same aggregation.

unet_mode (DIRECTION C4 null models): "real" | "zero" (eps = 0) | "echo" (eps = u_i, a
perfect denoiser of the injected noise) | "random_init" (same architecture, random weights).

Per-perturbation terms are always returned, shape (B, s, 3), in TERMS order.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..sphere import sample_directions
from . import DetectorOutput

TERMS = ("bias", "D", "kappa")
UNET_MODES = ("real", "zero", "echo", "random_init")


def official_resize(x: torch.Tensor, siz: int) -> torch.Tensor:
    """(B, C, H, W): resize short side to siz+3 (bilinear, antialiased), centre-crop siz."""
    h, w = x.shape[-2:]
    sc = (siz + 3) / min(h, w)
    nh, nw = max(siz, round(h * sc)), max(siz, round(w * sc))
    x = F.interpolate(x.float(), size=(nh, nw), mode="bilinear", antialias=True,
                      align_corners=False)
    top, left = (nh - siz) // 2, (nw - siz) // 2
    return x[..., top : top + siz, left : left + siz]


class ManifoldCriterion:
    name = "manifold"

    def __init__(
        self,
        model_id: str = "CompVis/stable-diffusion-v1-4",
        clip_id: str = "openai/clip-vit-large-patch14",
        space: str = "clip",
        time_frac: float = 0.01,
        s: int = 8,
        sampler: str = "iid",
        caption: str = "empty",
        unet_mode: str = "real",
        unet_seed: int = 0,
        latent: str = "sample",
        shared_noise: bool = False,
        batch: int = 8,
        decode_batch: int = 2,
        resolution: int = 512,
        k_embed: int = 512,
        resize: str = "torch",
        device: str | None = None,
        components: dict | None = None,
    ):
        assert space in ("clip", "latent") and unet_mode in UNET_MODES
        assert latent in ("sample", "mean")
        self.model_id, self.clip_id, self.space = model_id, clip_id, space
        self.time_frac, self.s, self.sampler, self.caption = time_frac, s, sampler, caption
        self.unet_mode, self.unet_seed, self.latent, self.shared_noise = (
            unet_mode, unet_seed, latent, shared_noise
        )
        self.batch, self.decode_batch, self.resolution, self.k_embed = (
            batch, decode_batch, resolution, k_embed
        )
        # "torch": F.interpolate in fp32 (default); "torchvision": Resize on the model-dtype
        # tensor, exactly as the reference does it (parity diagnosis, see notes/)
        self.resize = resize
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        c = components if components is not None else self._load()
        self.vae = c["vae"].eval().to(self.device, self.dtype)
        self.unet = c["unet"].eval().to(self.device, self.dtype)
        self.scheduler = c["scheduler"]
        self.encode_text = c.get("encode_text") or self._encode_text
        self.tokenizer, self.text_encoder = c.get("tokenizer"), c.get("text_encoder")
        if self.text_encoder is not None:
            self.text_encoder = self.text_encoder.eval().to(self.device, self.dtype)
        self.clip, self.clip_proc = c.get("clip"), c.get("clip_processor")
        if self.clip is not None:
            self.clip = self.clip.eval().to(self.device)  # weights kept fp32; CUDA path uses autocast(fp16)
        if self.unet_mode == "random_init":
            self.unet = self._random_unet(self.unet, self.unet_seed)
        self._blip = None
        self._noise_cache: dict = {}
        self._text_cache: dict[str, torch.Tensor] = {}
        self._static_e_cache: dict = {}

    # ------------------------------------------------------------------ loading
    def _load(self) -> dict:
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import (CLIPImageProcessor, CLIPTextModel, CLIPTokenizer,
                                  CLIPVisionModelWithProjection)

        m = self.model_id
        comps = {
            "vae": AutoencoderKL.from_pretrained(m, subfolder="vae"),
            "unet": UNet2DConditionModel.from_pretrained(m, subfolder="unet"),
            "scheduler": DDPMScheduler.from_pretrained(m, subfolder="scheduler"),
            "tokenizer": CLIPTokenizer.from_pretrained(m, subfolder="tokenizer"),
            "text_encoder": CLIPTextModel.from_pretrained(m, subfolder="text_encoder"),
        }
        if self.space == "clip":
            comps["clip"] = CLIPVisionModelWithProjection.from_pretrained(self.clip_id)
            comps["clip_processor"] = CLIPImageProcessor.from_pretrained(self.clip_id)
        return comps

    @staticmethod
    def _random_unet(unet, seed: int = 0):
        g = torch.random.get_rng_state()
        torch.manual_seed(seed)
        rnd = type(unet).from_config(unet.config).to(unet.device, unet.dtype).eval()
        torch.random.set_rng_state(g)
        return rnd

    def config(self) -> dict:
        cfg = {k: getattr(self, k) for k in (
            "model_id", "clip_id", "space", "time_frac", "s", "sampler", "caption",
            "unet_mode", "latent", "shared_noise", "resolution", "k_embed", "resize")}
        if self.unet_mode == "random_init" and self.unet_seed != 0:
            cfg["unet_seed"] = self.unet_seed
        return cfg

    def key(self) -> str:
        parts = [f"manifold-{self.space}", self.sampler, f"s{self.s}", self.caption]
        if self.model_id != "CompVis/stable-diffusion-v1-4":
            parts.append(self.model_id.split("/")[-1])
        if self.unet_mode != "real":
            parts.append(self.unet_mode)
            if self.unet_mode == "random_init" and self.unet_seed != 0:
                parts.append(f"useed{self.unet_seed}")
        if self.latent != "sample":
            parts.append("latmean")
        if self.shared_noise:
            parts.append("shared")
        if self.resize != "torch":
            parts.append(f"rs-{self.resize}")
        return "_".join(parts)

    # ------------------------------------------------------------------ text
    @torch.no_grad()
    def _encode_text(self, prompts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(prompts, padding="max_length", max_length=77, truncation=True,
                             return_tensors="pt")
        return self.text_encoder(tok.input_ids.to(self.device)).last_hidden_state

    @torch.no_grad()
    def captions_for(self, images: list[Image.Image]) -> list[str]:
        if self.caption == "empty":
            return [""] * len(images)
        if self.caption == "llava":
            return self._llava(images)
        if self.caption != "blip":
            raise ValueError("caption must be empty|blip|llava, or pass captions= explicitly")
        if self._blip is None:
            from transformers import BlipForConditionalGeneration, BlipProcessor

            mid = "Salesforce/blip-image-captioning-base"
            self._blip = (BlipProcessor.from_pretrained(mid),
                          BlipForConditionalGeneration.from_pretrained(mid).eval()
                          .to(self.device))
        proc, model = self._blip
        inputs = proc(images=images, return_tensors="pt").to(self.device)
        ids = model.generate(**inputs, max_new_tokens=30)
        return [c.strip() for c in proc.batch_decode(ids, skip_special_tokens=True)]

    @torch.no_grad()
    def _llava(self, images: list[Image.Image]) -> list[str]:
        """The paper's captioner: LLaVA-1.5-7B, loaded in 4-bit so it fits beside SD on a T4."""
        if self._blip is None:
            from transformers import (AutoProcessor, BitsAndBytesConfig,
                                      LlavaForConditionalGeneration)

            mid = "llava-hf/llava-1.5-7b-hf"
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            self._blip = (AutoProcessor.from_pretrained(mid),
                          LlavaForConditionalGeneration.from_pretrained(
                              mid, quantization_config=q, device_map={"": self.device}))
        proc, model = self._blip
        prompt = ("USER: <image>\nWrite a factual, detailed caption for this image.\n"
                  "ASSISTANT:")
        out = []
        for img in images:
            inp = proc(images=img, text=prompt, return_tensors="pt").to(self.device,
                                                                         torch.float16)
            ids = model.generate(**inp, max_new_tokens=76, do_sample=False)
            txt = proc.decode(ids[0], skip_special_tokens=True)
            out.append(txt.split("ASSISTANT:")[-1].strip())
        return out

    # ------------------------------------------------------------------ pieces
    def _to_input(self, img: Image.Image) -> torch.Tensor:
        a = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32))
        a = a.permute(2, 0, 1).unsqueeze(0)
        if self.resize == "torchvision":
            import torchvision

            r = self.resolution
            t = torchvision.transforms.Resize(r + 3)(a.to(self.device, self.dtype))
            top, left = (t.shape[-2] - r) // 2, (t.shape[-1] - r) // 2
            x = t[..., top : top + r, left : left + r]
            return 2 * (x / 255.0) - 1
        x = official_resize(a, self.resolution)
        return (2 * (x / 255.0) - 1).to(self.device, self.dtype)

    @torch.no_grad()
    def _decode_uint8(self, lat: torch.Tensor) -> list[np.ndarray]:
        out = []
        db = max(1, int(self.decode_batch))
        for i in range(0, lat.shape[0], db):
            x = self.vae.decode(lat[i : i + db].to(self.dtype), return_dict=False)[0]
            x = official_resize(x, self.resolution)
            x = ((x / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
            out += list(x.permute(0, 2, 3, 1).cpu().numpy())
        return out

    @torch.no_grad()
    def _decode_and_clip(self, lat: torch.Tensor) -> torch.Tensor:
        """Fused GPU VAE-decode -> uint8-quantize -> bicubic 224x224 -> CLIP embed (zero CPU stall)."""
        if not hasattr(self.clip, "parameters") or not hasattr(self.clip_proc, "image_mean"):
            return self._clip(self._decode_uint8(lat))
        img_sz = getattr(getattr(self.clip, "config", None), "image_size", None)
        if img_sz is not None:
            h = w = int(img_sz)
        else:
            size = getattr(self.clip_proc, "crop_size", None)
            if isinstance(size, dict):
                h, w = int(size.get("height", 224)), int(size.get("width", 224))
            else:
                h = w = 224
        mean = torch.tensor(self.clip_proc.image_mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(self.clip_proc.image_std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        out = []
        db = max(1, int(self.decode_batch))
        use_amp = self.device.startswith("cuda")
        for i in range(0, lat.shape[0], db):
            x = self.vae.decode(lat[i : i + db].to(self.dtype), return_dict=False)[0]
            x = official_resize(x, self.resolution)
            x = ((x / 2 + 0.5).clamp(0, 1) * 255).round() / 255.0
            x = F.interpolate(x.float(), size=(h, w), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            px = (x - mean) / std
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    emb = self.clip(pixel_values=px).image_embeds.float()
            else:
                emb = self.clip(pixel_values=px).image_embeds.float()
            out.append(emb)
        return torch.cat(out, 0)

    @torch.no_grad()
    def _clip(self, images) -> torch.Tensor:
        out = []
        cb = max(16, int(self.decode_batch) * 4)
        use_amp = self.device.startswith("cuda")
        for i in range(0, len(images), cb):
            inp = self.clip_proc(images=images[i : i + cb], return_tensors="pt").to(self.device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=self.dtype):
                    emb = self.clip(**inp).image_embeds.float()
            else:
                emb = self.clip(**inp).image_embeds.float()
            out.append(emb)
        return torch.cat(out, 0)

    def _cached_text(self, cap: str) -> torch.Tensor:
        if cap not in self._text_cache:
            self._text_cache[cap] = self.encode_text([cap])
        return self._text_cache[cap]

    @torch.no_grad()
    def _cached_noise_clip(self, u: torch.Tensor, nseed: int) -> torch.Tensor:
        ck = (nseed, self.sampler, self.s)
        if self.shared_noise and ck in self._noise_cache:
            return self._noise_cache[ck]
        v = self._clip(self._decode_uint8(u))
        if self.shared_noise:
            self._noise_cache[ck] = v
        return v

    @torch.no_grad()
    def _static_e(self, sf: float, shape: tuple[int, ...], u: torch.Tensor, nseed: int) -> torch.Tensor | None:
        """Exact cached CLIP(VAE.decode(eps / sf)) when eps is independent of the input image."""
        if self.unet_mode == "zero":
            ck = ("zero", shape, self.s)
            if ck not in self._static_e_cache:
                z0 = torch.zeros((1, *shape), device=self.device, dtype=torch.float32)
                e1 = self._clip(self._decode_uint8(z0))  # (1, D)
                self._static_e_cache[ck] = e1.expand(self.s, -1).contiguous()
            return self._static_e_cache[ck]
        if self.unet_mode == "echo" and self.shared_noise:
            ck = ("echo", nseed, self.sampler, self.s, sf)
            if ck not in self._static_e_cache:
                self._static_e_cache[ck] = self._clip(self._decode_uint8(u / sf))
            return self._static_e_cache[ck]
        return None

    def _eps(self, zt, tt, cond, u):
        if self.unet_mode == "zero":
            return torch.zeros_like(u)
        if self.unet_mode == "echo":
            return u.clone()
        return self.unet(zt.to(self.dtype), tt, encoder_hidden_states=cond).sample.float()

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def terms_one(self, img: Image.Image, text_emb: torch.Tensor, seed: int) -> np.ndarray:
        x = self._to_input(img)
        sf = getattr(self.vae.config, "scaling_factor", 0.18215)
        dist = self.vae.encode(x).latent_dist
        if self.latent == "sample":
            g = torch.Generator(device=self.device).manual_seed(int(seed))
            z0 = dist.sample(generator=g)
        else:
            z0 = dist.mean
        z0 = (z0 * sf).float()
        shape, d = tuple(z0.shape[1:]), z0[0].numel()
        t = int(self.time_frac * self.scheduler.config.num_train_timesteps)
        abar = float(self.scheduler.alphas_cumprod[t])
        sa, sn = math.sqrt(abar), math.sqrt(1.0 - abar)
        nseed = 12345 if self.shared_noise else int(seed)
        u = sample_directions(self.sampler, self.s, d, nseed, device=self.device)
        u = u.view(self.s, *shape)

        eps_all = []
        for i in range(0, self.s, self.batch):
            ub = u[i : i + self.batch]
            n = ub.shape[0]
            zt = sa * z0 + sn * ub
            tt = torch.full((n,), t, device=self.device, dtype=torch.long)
            cond = text_emb.expand(n, -1, -1).to(self.dtype)
            eps_all.append(self._eps(zt, tt, cond, ub))
        eps = torch.cat(eps_all, 0)  # (s, C, H, W) float32

        if self.space == "latent":
            ef, uf = eps.reshape(self.s, d), u.reshape(self.s, d)
            zhat = (sa * z0.reshape(1, d) + sn * uf - sn * ef) / sa
            bias = F.cosine_similarity(zhat, z0.reshape(1, d), dim=1)
            dd = ef.norm(dim=1) / math.sqrt(d)
            kappa = F.cosine_similarity(ef, uf, dim=1)
            return torch.stack([bias, dd, kappa], 1).cpu().numpy()

        c0 = self._clip([img.convert("RGB")])  # (1, 768)
        e = self._static_e(sf, shape, u, nseed)
        if e is None:
            e = self._clip(self._decode_uint8(eps / sf))  # (s, 768)
        v = self._cached_noise_clip(u, nseed)
        bias = F.cosine_similarity(c0, e, dim=1, eps=1e-6)
        kappa = F.cosine_similarity(e, v, dim=1, eps=1e-6)
        dd = e.norm(dim=1)
        return torch.stack([bias, dd, kappa], 1).cpu().numpy()

    @torch.no_grad()
    def terms_batch(self, images: list[Image.Image], captions: list[str],
                    seeds: list[int]) -> np.ndarray:
        """Batched equivalent of [terms_one(...) for ...]: saturates L4/A100 GPUs."""
        B = len(images)
        if B == 1 or self.space == "latent":
            return np.stack([
                self.terms_one(img, self._cached_text(cap), sd)
                for img, cap, sd in zip(images, captions, seeds)
            ])
        sf = getattr(self.vae.config, "scaling_factor", 0.18215)
        t = int(self.time_frac * self.scheduler.config.num_train_timesteps)
        abar = float(self.scheduler.alphas_cumprod[t])
        sa, sn = math.sqrt(abar), math.sqrt(1.0 - abar)

        # Fast path for zero / shared-noise echo: skip VAE.encode + UNet + VAE.decode entirely!
        if self.unet_mode == "zero" or (self.unet_mode == "echo" and self.shared_noise):
            shape = (4, self.resolution // 8, self.resolution // 8)
            d = shape[0] * shape[1] * shape[2]
            nseed = 12345 if self.shared_noise else int(seeds[0])
            u = sample_directions(self.sampler, self.s, d, nseed, device=self.device).view(self.s, *shape)
            e = self._static_e(sf, shape, u, nseed)
            assert e is not None
            c0 = self._clip([im.convert("RGB") for im in images])  # (B, D)
            if self.shared_noise:
                v = self._cached_noise_clip(u, nseed)  # (s, D)
                kappa_1 = F.cosine_similarity(e, v, dim=1, eps=1e-6).unsqueeze(0).expand(B, -1)
            else:
                kaps = []
                for sd in seeds:
                    u_j = sample_directions(self.sampler, self.s, d, int(sd), device=self.device).view(self.s, *shape)
                    v_j = self._clip(self._decode_uint8(u_j))
                    kaps.append(F.cosine_similarity(e, v_j, dim=1, eps=1e-6))
                kappa_1 = torch.stack(kaps, 0)
            # bias: (B, s) = cos(c0[j], e[i])
            c0_n = F.normalize(c0, dim=1, eps=1e-6)
            e_n = F.normalize(e, dim=1, eps=1e-6)
            bias = c0_n @ e_n.T  # (B, s)
            dd = e.norm(dim=1).unsqueeze(0).expand(B, -1)  # (B, s)
            return torch.stack([bias, dd, kappa_1], 2).cpu().numpy()

        # General batched path (real / random_init / non-shared echo)
        xs = torch.cat([self._to_input(im) for im in images], dim=0)  # (B, 3, H, W)
        dist = self.vae.encode(xs).latent_dist
        if self.latent == "sample":
            z0_list = []
            for j, sd in enumerate(seeds):
                g = torch.Generator(device=self.device).manual_seed(int(sd))
                mean_j = dist.mean[j : j + 1]
                std_j = dist.std[j : j + 1]
                noise_j = torch.randn(mean_j.shape, generator=g, device=self.device, dtype=mean_j.dtype)
                z0_list.append(mean_j + std_j * noise_j)
            z0 = torch.cat(z0_list, dim=0)
        else:
            z0 = dist.mean
        z0 = (z0 * sf).float()  # (B, C, h, w)
        shape, d = tuple(z0.shape[1:]), z0[0].numel()

        if self.shared_noise:
            u1 = sample_directions(self.sampler, self.s, d, 12345, device=self.device).view(1, self.s, *shape)
            u_all = u1.expand(B, -1, -1, -1, -1).reshape(B * self.s, *shape)
            v_shared = self._cached_noise_clip(u1[0], 12345)  # (s, D)
        else:
            u_list = [
                sample_directions(self.sampler, self.s, d, int(sd), device=self.device).view(self.s, *shape)
                for sd in seeds
            ]
            u_all = torch.cat(u_list, dim=0)  # (B*s, C, h, w)
            v_shared = None

        zt_all = sa * z0.repeat_interleave(self.s, dim=0) + sn * u_all  # (B*s, C, h, w)
        cond_list = [self._cached_text(cap).expand(self.s, -1, -1) for cap in captions]
        cond_all = torch.cat(cond_list, dim=0).to(self.dtype)  # (B*s, 77, D_t)

        eps_chunks = []
        total = B * self.s
        for i in range(0, total, self.batch):
            zt_b = zt_all[i : i + self.batch]
            n = zt_b.shape[0]
            tt = torch.full((n,), t, device=self.device, dtype=torch.long)
            eps_chunks.append(self._eps(zt_b, tt, cond_all[i : i + self.batch], u_all[i : i + self.batch]))
        eps_all = torch.cat(eps_chunks, dim=0)  # (B*s, C, h, w)

        c0 = self._clip([im.convert("RGB") for im in images])  # (B, D)
        e_all = self._decode_and_clip(eps_all / sf).view(B, self.s, -1)  # (B, s, D)
        if v_shared is not None:
            v_all = v_shared.unsqueeze(0).expand(B, -1, -1)
        else:
            v_all = self._decode_and_clip(u_all).view(B, self.s, -1)

        bias = F.cosine_similarity(c0.unsqueeze(1), e_all, dim=2, eps=1e-6)  # (B, s)
        kappa = F.cosine_similarity(e_all, v_all, dim=2, eps=1e-6)  # (B, s)
        dd = e_all.norm(dim=2)  # (B, s)
        return torch.stack([bias, dd, kappa], dim=2).cpu().numpy()

    def aggregate(self, terms: np.ndarray) -> np.ndarray:
        """terms (..., s, 3) -> C (...). Works on any prefix terms[..., :k, :]."""
        b, dd, kap = (terms[..., j].mean(-1) for j in range(3))
        rk = math.sqrt(self.k_embed)
        return 1.0 + (rk * b - dd + kap) / (rk + 2.0)

    @torch.no_grad()
    def score(self, images: list[Image.Image], seed: int = 0,
              captions: list[str] | None = None,
              seeds: list[int] | None = None) -> DetectorOutput:
        t0 = time.perf_counter()
        captions = captions if captions is not None else self.captions_for(images)
        sd_list = list(seeds) if seeds is not None else [seed + j for j in range(len(images))]
        terms = self.terms_batch(images, captions, sd_list)
        return DetectorOutput(score=self.aggregate(terms),
                              extras={"terms": terms,
                                      "captions": np.array(captions, dtype=object)},
                              seconds=time.perf_counter() - t0)
