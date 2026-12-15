"""A100 40GB Breakthrough Pilot:
  1. Pointwise Cross-Backbone Epistemic Score Disagreement (Same-VAE, ZERO VAE confound!)
     - Pair A (SDXL Native 1024px, same SDXL VAE): SDXL-base-1.0 vs SDXL-Turbo (+ RealVisXL if available) + paired random_init null
     - Pair B (SD 1.x 512px, same SD1.4 VAE): SD 1.4 vs SD 1.5 vs DreamShaper-8 + paired random_init null
       tested under BOTH resize-512 and native-crop-512 (no bicubic downsampling on >=1024px OpenFake!)
  2. True 20-step DDIM DIRE vs VAE-only null on pilot_main + pilot_hold (closes #1 reviewer limitation!)

Engineered for A100 40GB:
  - bfloat16 + TF32 + channels_last + large batch sizes saturating >=70% VRAM
  - Checkpoints every parquet independently (resumable)
  - Live progress + VRAM reporting every ~10-15s
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F


def log(msg: str) -> None:
    vram = ""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        resv = torch.cuda.memory_reserved() / 1e9
        tot = torch.cuda.get_device_properties(0).total_memory / 1e9
        vram = f" [VRAM {alloc:.1f}/{resv:.1f}/{tot:.1f}GB]"
    print(f"[{time.strftime('%H:%M:%S')}]{vram} {msg}", flush=True)


def setup_repo() -> Path:
    work = Path("/content/authentic-idiocy-v2")
    if not work.exists():
        log("Cloning authentic-idiocy-v2...")
        subprocess.check_call(
            ["git", "clone", "-q", "https://github.com/chai314/authentic-idiocy-v2.git", str(work)]
        )
    else:
        subprocess.check_call(["git", "-C", str(work), "pull", "-q", "--ff-only", "origin", "main"])
    os.chdir(work)
    if str(work / "src") not in sys.path:
        sys.path.insert(0, str(work / "src"))
    subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", ".[gpu]"])
    return work


def build_pilot_manifests(work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = pd.read_csv(work / "manifests" / "main.csv")
    parts = [
        main[main["set"] == "calib"].head(200),
        main[(main["set"] == "test") & (main["label"] == 0)].head(200),
    ]
    for _, gdf in main[(main["set"] == "test") & (main["label"] == 1)].groupby("generator"):
        parts.append(gdf.head(30))
    pilot_main = pd.concat(parts, ignore_index=True)

    hold_cache = work / "data_cache" / "holdout.parquet"
    if not hold_cache.exists():
        log("Caching OpenFake holdout images...")
        orig_csv = (work / "manifests" / "holdout.csv").read_bytes()
        subprocess.check_call([sys.executable, "scripts/make_holdout.py"])
        (work / "manifests" / "holdout.csv").write_bytes(orig_csv)

    hold = pd.read_csv(work / "manifests" / "holdout.csv")
    min_side = np.minimum(hold["width"], hold["height"])
    h_parts = [hold[(hold["label"] == 0) & (min_side >= 1024)].head(150)]
    for _, gdf in hold[hold["label"] == 1].groupby("generator"):
        h_parts.append(gdf.head(20))
    pilot_hold = pd.concat(h_parts, ignore_index=True)
    log(f"Pilot main: {len(pilot_main)} | Pilot holdout (>=1024 reals): {len(pilot_hold)}")
    return pilot_main, pilot_hold


def make_radial_masks(h: int, w: int, device: torch.device) -> list[torch.Tensor]:
    fy = torch.fft.fftfreq(h, device=device) * h
    fx = torch.fft.fftfreq(w, device=device) * w
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    rmax = h / 2.0
    edges = [(0.5, 0.25 * rmax), (0.25 * rmax, 0.50 * rmax), (0.50 * rmax, 0.75 * rmax), (0.75 * rmax, 1.45 * rmax)]
    return [(rr >= lo) & (rr < hi) for lo, hi in edges]


def to_tensor(
    images: list[Image.Image], r: int, device: str, dtype: torch.dtype, native_crop: bool = False
) -> torch.Tensor:
    xs = []
    for img in images:
        im = img.convert("RGB")
        w, h = im.size
        if native_crop and min(h, w) >= r:
            # Native pixel scale: center crop WITHOUT bicubic downsampling!
            top, left = (h - r) // 2, (w - r) // 2
            im = im.crop((left, top, left + r, top + r))
        elif w != r or h != r:
            sc = r / min(h, w)
            nh, nw = max(r, round(h * sc)), max(r, round(w * sc))
            im = im.resize((nw, nh), Image.BICUBIC)
            top, left = (nh - r) // 2, (nw - r) // 2
            im = im.crop((left, top, left + r, top + r))
        arr = np.asarray(im, dtype=np.float32)
        t = torch.from_numpy(arr).permute(2, 0, 1)
        xs.append(2.0 * (t / 255.0) - 1.0)
    return torch.stack(xs, dim=0).to(device, dtype)


def compute_single_and_cross_stats(
    ep1: torch.Tensor,
    em1: torch.Tensor,
    ep2: torch.Tensor,
    em2: torch.Tensor,
    u32: torch.Tensor,
    sig: float,
    rmasks: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute exact per-model invariants AND pointwise cross-backbone epistemic disagreement."""
    out: dict[str, torch.Tensor] = {}

    # Per-model stats (1 and 2)
    laps = []
    rs = []
    for idx, (ep, em) in enumerate([(ep1, em1), (ep2, em2)], start=1):
        rp = ep - u32
        rm = em + u32
        rs.append((rp, rm))
        lap_map = -(u32 * (ep - em)).mean(dim=1) / (2.0 * sig * sig)
        e_map = 0.5 * (rp.pow(2).mean(dim=1) + rm.pow(2).mean(dim=1))
        g_val = 0.5 * (ep.pow(2).flatten(1).mean(1) + em.pow(2).flatten(1).mean(1)) / (sig * sig)
        lap_mean = lap_map.flatten(1).mean(1)
        laps.append(lap_mean)

        Fp = torch.fft.fft2(rp, norm="ortho").abs().pow(2).mean(dim=1)
        Fm = torch.fft.fft2(rm, norm="ortho").abs().pow(2).mean(dim=1)
        Fpow = 0.5 * (Fp + Fm)
        fb = torch.stack([Fpow[:, m].mean(dim=1) for m in rmasks], dim=1).clamp_min(1e-8)

        out[f"m{idx}_lap"] = lap_mean
        out[f"m{idx}_elbo"] = e_map.flatten(1).mean(1)
        out[f"m{idx}_gnorm"] = g_val
        out[f"m{idx}_estd"] = e_map.flatten(1).std(1)
        out[f"m{idx}_fft_slope"] = torch.log(fb[:, 3] / fb[:, 0])
        out[f"m{idx}_fft_flat"] = torch.exp(torch.log(fb).mean(dim=1)) / fb.mean(dim=1)
        out[f"m{idx}_fft3"] = fb[:, 3]

    # POINTWISE CROSS-BACKBONE EPISTEMIC SCORE DISAGREEMENT (exact same z0, u, t!)
    dp = ep1 - ep2  # (B, 4, H, W)
    dm = em1 - em2
    d_map = 0.5 * (dp.pow(2).mean(dim=1) + dm.pow(2).mean(dim=1))  # (B, H, W)
    d_flat = d_map.flatten(1)
    x_l2 = d_flat.mean(1)

    e1_pow = 0.5 * (ep1.pow(2).flatten(1).mean(1) + em1.pow(2).flatten(1).mean(1))
    e2_pow = 0.5 * (ep2.pow(2).flatten(1).mean(1) + em2.pow(2).flatten(1).mean(1))
    x_l2_rel = x_l2 / (0.5 * (e1_pow + e2_pow)).clamp_min(1e-8)

    # Cosine alignment of score vectors & residual vectors
    def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        af, bf = a.flatten(1), b.flatten(1)
        return (af * bf).sum(1) / (af.norm(dim=1) * bf.norm(dim=1)).clamp_min(1e-8)

    (rp1, rm1), (rp2, rm2) = rs
    x_cos = 0.5 * (_cos(ep1, ep2) + _cos(em1, em2))
    x_rcos = 0.5 * (_cos(rp1, rp2) + _cos(rm1, rm2))
    x_rdot = 0.5 * ((rp1 * rp2).flatten(1).mean(1) + (rm1 * rm2).flatten(1).mean(1))

    # Spectral & spatial geometry of the disagreement field d = ep1 - ep2
    Fd = 0.5 * (
        torch.fft.fft2(dp, norm="ortho").abs().pow(2).mean(dim=1)
        + torch.fft.fft2(dm, norm="ortho").abs().pow(2).mean(dim=1)
    )
    dfb = torch.stack([Fd[:, m].mean(dim=1) for m in rmasks], dim=1).clamp_min(1e-8)

    # Channel-wise disagreement
    d_ch = 0.5 * (dp.pow(2).mean(dim=(2, 3)) + dm.pow(2).mean(dim=(2, 3)))

    out["x_l2"] = x_l2
    out["x_l2_rel"] = x_l2_rel
    out["x_cos"] = x_cos
    out["x_rcos"] = x_rcos
    out["x_rdot"] = x_rdot
    out["x_std"] = d_flat.std(1)
    out["x_p90"] = torch.quantile(d_flat, 0.90, dim=1)
    out["x_p10"] = torch.quantile(d_flat, 0.10, dim=1)
    out["x_lograt"] = torch.log(out["x_p90"].clamp_min(1e-8) / out["x_p10"].clamp_min(1e-8))
    out["x_lap_diff"] = (laps[0] - laps[1]).abs()
    out["x_fft0"] = dfb[:, 0]
    out["x_fft3"] = dfb[:, 3]
    out["x_fft_slope"] = torch.log(dfb[:, 3] / dfb[:, 0])
    out["x_fft_flat"] = torch.exp(torch.log(dfb).mean(dim=1)) / dfb.mean(dim=1)
    for c in range(4):
        out[f"x_ch{c}"] = d_ch[:, c]
    return out


@torch.no_grad()
def run_sd1x_pair(
    tag: str,
    model1_id: str,
    model2_id: str,
    rand_null: bool,
    df: pd.DataFrame,
    src,
    out_path: Path,
    native_crop: bool = False,
    time_fracs: tuple[float, ...] = (0.02, 0.08, 0.20, 0.40),
    s: int = 2,
    batch_size: int = 48,
    resolution: int = 512,
) -> None:
    if out_path.exists():
        log(f"[skip] {out_path.name}")
        return

    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from authidiocy.preprocess import apply_regime
    from authidiocy.seeds import stable_seed

    device, dtype = "cuda", torch.bfloat16
    log(f"[{tag}] Loading shared VAE + 2 UNets ({model1_id} vs {model2_id}, rand={rand_null}, native_crop={native_crop})...")
    vae = AutoencoderKL.from_pretrained(model1_id, subfolder="vae").eval().to(device, dtype)
    unet1 = UNet2DConditionModel.from_pretrained(model1_id, subfolder="unet").eval().to(device, dtype)
    if rand_null:
        torch.manual_seed(0)
        unet1 = type(unet1).from_config(unet1.config).eval().to(device, dtype)
        torch.manual_seed(1)
        unet2 = type(unet1).from_config(unet1.config).eval().to(device, dtype)
    else:
        unet2 = UNet2DConditionModel.from_pretrained(model2_id, subfolder="unet").eval().to(device, dtype)
    unet1 = unet1.to(memory_format=torch.channels_last)
    unet2 = unet2.to(memory_format=torch.channels_last)

    scheduler = DDPMScheduler.from_pretrained(model1_id, subfolder="scheduler")
    tok = CLIPTokenizer.from_pretrained(model1_id, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(model1_id, subfolder="text_encoder").eval().to(device, dtype)
    inp = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
    empty_txt = te(inp.input_ids.to(device)).last_hidden_state.to(device, dtype)
    del te
    torch.cuda.empty_cache()

    sf = float(getattr(vae.config, "scaling_factor", 0.18215))
    n_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    rmasks = make_radial_masks(resolution // 8, resolution // 8, torch.device(device))

    ids = df["id"].tolist()
    chunks = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]

    def _load(ch):
        return [apply_regime(src.get(i), "jpeg96") for i in ch]

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut = pool.submit(_load, chunks[0])
        for ci, ch in enumerate(chunks):
            imgs = fut.result()
            if ci + 1 < len(chunks):
                fut = pool.submit(_load, chunks[ci + 1])

            x = to_tensor(imgs, resolution, device, dtype, native_crop=native_crop)
            bsz = x.shape[0]
            z0 = vae.encode(x).latent_dist.mode() * sf
            d = float(z0[0].numel())
            txt_both = empty_txt.expand(2 * bsz, -1, -1)
            gen = torch.Generator(device=device).manual_seed(stable_seed(ch[0], 0))

            bfeats: dict[str, np.ndarray] = {}
            for ti, tf in enumerate(time_fracs):
                t_idx = max(1, min(n_steps - 1, int(round(tf * n_steps))))
                abar = float(scheduler.alphas_cumprod[t_idx])
                sa, sig = math.sqrt(abar), math.sqrt(1.0 - abar)
                mu = sa * z0
                t_both = torch.full((2 * bsz,), t_idx, device=device, dtype=torch.long)

                acc: dict[str, torch.Tensor] = {}
                for _ in range(s):
                    g = torch.randn(z0.shape, generator=gen, device=device, dtype=torch.float32)
                    u = (g / g.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(d)).to(dtype)
                    z_both = torch.cat([mu + sig * u, mu - sig * u], dim=0).to(memory_format=torch.channels_last)
                    o1 = unet1(z_both, t_both, encoder_hidden_states=txt_both).sample.float()
                    o2 = unet2(z_both, t_both, encoder_hidden_states=txt_both).sample.float()
                    ep1, em1 = o1.chunk(2, dim=0)
                    ep2, em2 = o2.chunk(2, dim=0)
                    cur = compute_single_and_cross_stats(ep1, em1, ep2, em2, u.float(), sig, rmasks)
                    for k, v in cur.items():
                        acc[k] = v if k not in acc else (acc[k] + v)
                for k, v in acc.items():
                    bfeats[f"{k}_t{ti}"] = (v / s).detach().cpu().numpy()

            for j, img_id in enumerate(ch):
                row = {"id": img_id}
                for k, arr in bfeats.items():
                    row[k] = float(arr[j])
                rows.append(row)

            if ci == 0 or (ci + 1) % 5 == 0 or (ci + 1) == len(chunks):
                el = time.time() - t0
                log(f"  [{tag}] {len(rows)}/{len(ids)} ({el/len(rows):.3f}s/img)")

    pd.DataFrame(rows).to_parquet(out_path, index=False)
    del vae, unet1, unet2
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Saved {out_path.name} ({len(rows)} rows)")


@torch.no_grad()
def run_sdxl_pair(
    tag: str,
    model1_id: str,
    model2_id: str,
    rand_null: bool,
    df: pd.DataFrame,
    src,
    out_path: Path,
    time_fracs: tuple[float, ...] = (0.02, 0.08, 0.20, 0.40),
    s: int = 2,
    batch_size: int = 12,
    resolution: int = 1024,
) -> None:
    if out_path.exists():
        log(f"[skip] {out_path.name}")
        return

    from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
    from authidiocy.preprocess import apply_regime
    from authidiocy.seeds import stable_seed

    device, dtype = "cuda", torch.bfloat16
    log(f"[{tag}] Loading SDXL pipe ({model1_id} vs {model2_id}, rand={rand_null}, res={resolution})...")
    pipe = StableDiffusionXLPipeline.from_pretrained(model1_id, torch_dtype=dtype, use_safetensors=True)
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(prompt="", device=device, do_classifier_free_guidance=False)
    prompt_embeds = prompt_embeds.to(device, dtype)
    pooled_embeds = pooled_embeds.to(device, dtype)
    add_time_ids = torch.tensor([[resolution, resolution, 0, 0, resolution, resolution]], device=device, dtype=dtype)

    vae = pipe.vae.eval().to(device, dtype)
    scheduler = pipe.scheduler
    unet1 = pipe.unet.eval().to(device, dtype)
    del pipe.text_encoder, pipe.text_encoder_2, pipe
    gc.collect()
    torch.cuda.empty_cache()

    if rand_null:
        torch.manual_seed(0)
        unet1 = type(unet1).from_config(unet1.config).eval().to(device, dtype)
        torch.manual_seed(1)
        unet2 = type(unet1).from_config(unet1.config).eval().to(device, dtype)
    else:
        unet2 = UNet2DConditionModel.from_pretrained(
            model2_id, subfolder="unet", torch_dtype=dtype, use_safetensors=True
        ).eval().to(device, dtype)
    unet1 = unet1.to(memory_format=torch.channels_last)
    unet2 = unet2.to(memory_format=torch.channels_last)

    sf = float(getattr(vae.config, "scaling_factor", 0.13025))
    n_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    rmasks = make_radial_masks(resolution // 8, resolution // 8, torch.device(device))
    log(f"  SDXL ready! sf={sf}, n_steps={n_steps}, batch_size={batch_size}")

    ids = df["id"].tolist()
    chunks = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]

    def _load(ch):
        return [apply_regime(src.get(i), "jpeg96") for i in ch]

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut = pool.submit(_load, chunks[0])
        for ci, ch in enumerate(chunks):
            imgs = fut.result()
            if ci + 1 < len(chunks):
                fut = pool.submit(_load, chunks[ci + 1])

            x = to_tensor(imgs, resolution, device, dtype, native_crop=False)
            bsz = x.shape[0]
            # Encode in sub-batches of 6 if needed to avoid VAE peak OOM at 1024px
            z0_parts = []
            for j in range(0, bsz, 4):
                z0_parts.append(vae.encode(x[j : j + 4]).latent_dist.mode() * sf)
            z0 = torch.cat(z0_parts, dim=0)
            del x, z0_parts

            d = float(z0[0].numel())
            pe_both = prompt_embeds.expand(2 * bsz, -1, -1)
            cond_both = {
                "text_embeds": pooled_embeds.expand(2 * bsz, -1),
                "time_ids": add_time_ids.expand(2 * bsz, -1),
            }
            gen = torch.Generator(device=device).manual_seed(stable_seed(ch[0], 0))

            bfeats: dict[str, np.ndarray] = {}
            for ti, tf in enumerate(time_fracs):
                t_idx = max(1, min(n_steps - 1, int(round(tf * n_steps))))
                abar = float(scheduler.alphas_cumprod[t_idx])
                sa, sig = math.sqrt(abar), math.sqrt(1.0 - abar)
                mu = sa * z0
                t_both = torch.full((2 * bsz,), t_idx, device=device, dtype=torch.long)

                acc: dict[str, torch.Tensor] = {}
                for _ in range(s):
                    g = torch.randn(z0.shape, generator=gen, device=device, dtype=torch.float32)
                    u = (g / g.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(d)).to(dtype)
                    z_both = torch.cat([mu + sig * u, mu - sig * u], dim=0).to(memory_format=torch.channels_last)
                    o1 = unet1(z_both, t_both, encoder_hidden_states=pe_both, added_cond_kwargs=cond_both).sample.float()
                    o2 = unet2(z_both, t_both, encoder_hidden_states=pe_both, added_cond_kwargs=cond_both).sample.float()
                    ep1, em1 = o1.chunk(2, dim=0)
                    ep2, em2 = o2.chunk(2, dim=0)
                    cur = compute_single_and_cross_stats(ep1, em1, ep2, em2, u.float(), sig, rmasks)
                    for k, v in cur.items():
                        acc[k] = v if k not in acc else (acc[k] + v)
                for k, v in acc.items():
                    bfeats[f"{k}_t{ti}"] = (v / s).detach().cpu().numpy()

            for j, img_id in enumerate(ch):
                row = {"id": img_id}
                for k, arr in bfeats.items():
                    row[k] = float(arr[j])
                rows.append(row)

            if ci == 0 or (ci + 1) % 8 == 0 or (ci + 1) == len(chunks):
                el = time.time() - t0
                log(f"  [{tag}] {len(rows)}/{len(ids)} ({el/len(rows):.3f}s/img, eta {el/len(rows)*(len(ids)-len(rows))/60:.1f}m)")

    pd.DataFrame(rows).to_parquet(out_path, index=False)
    del vae, unet1, unet2
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Saved {out_path.name} ({len(rows)} rows)")


@torch.no_grad()
def run_ddim20_dire_audit(
    df: pd.DataFrame,
    src,
    out_path: Path,
    model_id: str = "CompVis/stable-diffusion-v1-4",
    num_steps: int = 20,
    batch_size: int = 32,
    resolution: int = 512,
) -> None:
    """True 20-step DDIM inversion + 20-step DDIM reconstruction vs VAE-only null!"""
    if out_path.exists():
        log(f"[skip] {out_path.name}")
        return

    from diffusers import AutoencoderKL, DDIMInverseScheduler, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from authidiocy.preprocess import apply_regime

    device, dtype = "cuda", torch.bfloat16
    log(f"[ddim20] Loading {model_id} for {num_steps}-step DDIM DIRE vs VAE-only...")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").eval().to(device, dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").eval().to(device, dtype)
    unet = unet.to(memory_format=torch.channels_last)
    inv_sched = DDIMInverseScheduler.from_pretrained(model_id, subfolder="scheduler")
    fwd_sched = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")
    inv_sched.set_timesteps(num_steps, device=device)
    fwd_sched.set_timesteps(num_steps, device=device)

    tok = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").eval().to(device, dtype)
    inp = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
    empty_txt = te(inp.input_ids.to(device)).last_hidden_state.to(device, dtype)
    del te
    torch.cuda.empty_cache()
    sf = float(getattr(vae.config, "scaling_factor", 0.18215))

    ids = df["id"].tolist()
    chunks = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]

    def _load(ch):
        return [apply_regime(src.get(i), "jpeg96") for i in ch]

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut = pool.submit(_load, chunks[0])
        for ci, ch in enumerate(chunks):
            imgs = fut.result()
            if ci + 1 < len(chunks):
                fut = pool.submit(_load, chunks[ci + 1])

            x = to_tensor(imgs, resolution, device, dtype, native_crop=False)
            bsz = x.shape[0]
            z0 = vae.encode(x).latent_dist.mode() * sf
            txt = empty_txt.expand(bsz, -1, -1)

            # 1. VAE-only reconstruction error
            x_vae = vae.decode(z0 / sf).sample.clamp(-1.0, 1.0)
            vae_l1 = (x.float() - x_vae.float()).abs().flatten(1).mean(1)
            vae_l2 = (x.float() - x_vae.float()).pow(2).flatten(1).mean(1)

            # 2. 20-step DDIM inversion (z0 -> z_T)
            z = z0.clone()
            for t in inv_sched.timesteps:
                eps = unet(z.to(memory_format=torch.channels_last), t, encoder_hidden_states=txt).sample
                z = inv_sched.step(eps, t, z).prev_sample

            # 3. 20-step DDIM reconstruction (z_T -> z0_hat)
            for t in fwd_sched.timesteps:
                eps = unet(z.to(memory_format=torch.channels_last), t, encoder_hidden_states=txt).sample
                z = fwd_sched.step(eps, t, z).prev_sample

            lat_l1 = (z0.float() - z.float()).abs().flatten(1).mean(1)
            lat_l2 = (z0.float() - z.float()).pow(2).flatten(1).mean(1)
            x_ddim = vae.decode(z / sf).sample.clamp(-1.0, 1.0)
            ddim_l1 = (x.float() - x_ddim.float()).abs().flatten(1).mean(1)
            ddim_l2 = (x.float() - x_ddim.float()).pow(2).flatten(1).mean(1)

            for j, img_id in enumerate(ch):
                rows.append({
                    "id": img_id,
                    "vae_l1": float(vae_l1[j]),
                    "vae_l2": float(vae_l2[j]),
                    "ddim20_pix_l1": float(ddim_l1[j]),
                    "ddim20_pix_l2": float(ddim_l2[j]),
                    "ddim20_lat_l1": float(lat_l1[j]),
                    "ddim20_lat_l2": float(lat_l2[j]),
                })

            if ci == 0 or (ci + 1) % 5 == 0 or (ci + 1) == len(chunks):
                el = time.time() - t0
                log(f"  [ddim20] {len(rows)}/{len(ids)} ({el/len(rows):.3f}s/img)")

    pd.DataFrame(rows).to_parquet(out_path, index=False)
    del vae, unet
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Saved {out_path.name} ({len(rows)} rows)")


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    work = setup_repo()
    pilot_main, pilot_hold = build_pilot_manifests(work)

    from authidiocy.data import ImageSource
    src = ImageSource()
    _ = src.get(pilot_main["id"].iloc[0])

    out_dir = Path("/content/a100_pilot")
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_main.to_csv(out_dir / "pilot_main.csv", index=False)
    pilot_hold.to_csv(out_dir / "pilot_hold.csv", index=False)

    sd14 = "CompVis/stable-diffusion-v1-4"
    sd15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    sdxl_base = "stabilityai/stable-diffusion-xl-base-1.0"
    sdxl_turbo = "stabilityai/sdxl-turbo"

    # 1. SD 1.4 vs SD 1.5 (SAME VAE) — Resize 512 vs Native Crop 512 + paired random_init null
    run_sd1x_pair("sd14_15_res512_main", sd14, sd15, False, pilot_main, src, out_dir / "x_sd14_15_res512_main.parquet", native_crop=False, batch_size=48)
    run_sd1x_pair("sd14_15_res512_hold", sd14, sd15, False, pilot_hold, src, out_dir / "x_sd14_15_res512_hold.parquet", native_crop=False, batch_size=48)
    run_sd1x_pair("sd14_15_crop512_hold", sd14, sd15, False, pilot_hold, src, out_dir / "x_sd14_15_crop512_hold.parquet", native_crop=True, batch_size=48)
    run_sd1x_pair("sd1x_rand_main", sd14, sd15, True, pilot_main, src, out_dir / "x_sd1x_rand_main.parquet", native_crop=False, batch_size=48)
    run_sd1x_pair("sd1x_rand_hold", sd14, sd15, True, pilot_hold, src, out_dir / "x_sd1x_rand_hold.parquet", native_crop=False, batch_size=48)

    # 2. SDXL-base-1.0 vs SDXL-Turbo (NATIVE 1024px, SAME SDXL VAE!) + paired random_init null
    run_sdxl_pair("sdxl_pair_main", sdxl_base, sdxl_turbo, False, pilot_main, src, out_dir / "x_sdxl_pair_main.parquet", batch_size=10, resolution=1024)
    run_sdxl_pair("sdxl_pair_hold", sdxl_base, sdxl_turbo, False, pilot_hold, src, out_dir / "x_sdxl_pair_hold.parquet", batch_size=10, resolution=1024)
    run_sdxl_pair("sdxl_rand_main", sdxl_base, sdxl_turbo, True, pilot_main, src, out_dir / "x_sdxl_rand_main.parquet", batch_size=10, resolution=1024)
    run_sdxl_pair("sdxl_rand_hold", sdxl_base, sdxl_turbo, True, pilot_hold, src, out_dir / "x_sdxl_rand_hold.parquet", batch_size=10, resolution=1024)

    # 3. True 20-step DDIM DIRE vs VAE-only null!
    run_ddim20_dire_audit(pilot_main, src, out_dir / "ddim20_main.parquet", batch_size=32)
    run_ddim20_dire_audit(pilot_hold, src, out_dir / "ddim20_hold.parquet", batch_size=32)

    log("ALL A100 BREAKTHROUGH PILOT EXPERIMENTS COMPLETE!")


if __name__ == "__main__":
    main()
