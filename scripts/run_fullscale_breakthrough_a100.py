"""Full-Scale A100 40GB Validation of SpecCross-SDXL + Paired Random-Init Null + 20-Step DDIM DIRE.

Runs on ALL 6,985 images:
  - OpenFake holdout (manifests/holdout.csv, n=1,985, 10 frontier 2024-2026 generators + 1,000 reals)
  - Tiny-GenImage main (manifests/main.csv, n=5,000: 500 calib + 750 dev + 3,750 test, jpeg96)

Extracts:
  1. SpecCross-SDXL (SDXL-base-1.0 vs SDXL-Turbo, native 1024px, SAME SDXL VAE, t in {0.02, 0.20}, s=1 antithetic pair)
     -> speccross_sdxl_real_holdout.parquet, speccross_sdxl_real_main.parquet
  2. Paired Random-Init Null (SDXL_rand1 vs SDXL_rand2, identical SDXL VAE & protocol)
     -> speccross_sdxl_rand_holdout.parquet, speccross_sdxl_rand_main.parquet
  3. True 20-Step DDIM DIRE vs VAE-only Null (SD v1.4, 20-step DDIM inv + 20-step DDIM recon)
     -> ddim20_dire_holdout.parquet, ddim20_dire_main.parquet

Engineered for A100 40GB:
  - bfloat16 + TF32 + channels_last + batch_size=24 (SDXL) / 32 (DDIM20) saturating >=72-84% VRAM
  - Checkpoints every 500 images to disk (.partial.parquet) so progress is never lost
  - Live progress + VRAM + ETA logging every ~15s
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

    hold_cache = work / "data_cache" / "holdout.parquet"
    if not hold_cache.exists():
        log("Caching OpenFake holdout images...")
        orig_csv = (work / "manifests" / "holdout.csv").read_bytes()
        subprocess.check_call([sys.executable, "scripts/make_holdout.py"])
        (work / "manifests" / "holdout.csv").write_bytes(orig_csv)
    return work


def make_radial_masks(h: int, w: int, device: torch.device) -> list[torch.Tensor]:
    fy = torch.fft.fftfreq(h, device=device) * h
    fx = torch.fft.fftfreq(w, device=device) * w
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    rmax = h / 2.0
    edges = [
        (0.5, 0.25 * rmax),
        (0.25 * rmax, 0.50 * rmax),
        (0.50 * rmax, 0.75 * rmax),
        (0.75 * rmax, 1.45 * rmax),
    ]
    return [(rr >= lo) & (rr < hi) for lo, hi in edges]


def to_tensor(images: list[Image.Image], r: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    xs = []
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
    return torch.stack(xs, dim=0).to(device, dtype)


def compute_stats(
    ep1: torch.Tensor,
    em1: torch.Tensor,
    ep2: torch.Tensor,
    em2: torch.Tensor,
    u32: torch.Tensor,
    sig: float,
    rmasks: list[torch.Tensor],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    laps, rs = [], []
    for idx, (ep, em) in enumerate([(ep1, em1), (ep2, em2)], start=1):
        rp, rm = ep - u32, em + u32
        rs.append((rp, rm))
        lap_val = (-(u32 * (ep - em)).mean(dim=1) / (2.0 * sig * sig)).flatten(1).mean(1)
        e_map = 0.5 * (rp.pow(2).mean(dim=1) + rm.pow(2).mean(dim=1))
        g_val = 0.5 * (ep.pow(2).flatten(1).mean(1) + em.pow(2).flatten(1).mean(1)) / (sig * sig)
        laps.append(lap_val)

        Fpow = 0.5 * (
            torch.fft.fft2(rp, norm="ortho").abs().pow(2).mean(dim=1)
            + torch.fft.fft2(rm, norm="ortho").abs().pow(2).mean(dim=1)
        )
        fb = torch.stack([Fpow[:, m].mean(dim=1) for m in rmasks], dim=1).clamp_min(1e-8)

        out[f"m{idx}_lap"] = lap_val
        out[f"m{idx}_elbo"] = e_map.flatten(1).mean(1)
        out[f"m{idx}_gnorm"] = g_val
        out[f"m{idx}_estd"] = e_map.flatten(1).std(1)
        out[f"m{idx}_fft0"] = fb[:, 0]
        out[f"m{idx}_fft3"] = fb[:, 3]
        out[f"m{idx}_fft_slope"] = torch.log(fb[:, 3] / fb[:, 0])
        out[f"m{idx}_fft_flat"] = torch.exp(torch.log(fb).mean(dim=1)) / fb.mean(dim=1)

    dp, dm = ep1 - ep2, em1 - em2
    d_map = 0.5 * (dp.pow(2).mean(dim=1) + dm.pow(2).mean(dim=1))
    d_flat = d_map.flatten(1)
    x_l2 = d_flat.mean(1)
    e1_pow = 0.5 * (ep1.pow(2).flatten(1).mean(1) + em1.pow(2).flatten(1).mean(1))
    e2_pow = 0.5 * (ep2.pow(2).flatten(1).mean(1) + em2.pow(2).flatten(1).mean(1))

    def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        af, bf = a.flatten(1), b.flatten(1)
        return (af * bf).sum(1) / (af.norm(dim=1) * bf.norm(dim=1)).clamp_min(1e-8)

    (rp1, rm1), (rp2, rm2) = rs
    out["x_l2"] = x_l2
    out["x_l2_rel"] = x_l2 / (0.5 * (e1_pow + e2_pow)).clamp_min(1e-8)
    out["x_cos"] = 0.5 * (_cos(ep1, ep2) + _cos(em1, em2))
    out["x_rcos"] = 0.5 * (_cos(rp1, rp2) + _cos(rm1, rm2))
    out["x_rdot"] = 0.5 * ((rp1 * rp2).flatten(1).mean(1) + (rm1 * rm2).flatten(1).mean(1))
    out["x_lap_diff"] = (laps[0] - laps[1]).abs()
    return out


@torch.no_grad()
def run_sdxl_suite(
    rand_null: bool,
    jobs: list[tuple[str, pd.DataFrame, Path]],
    src,
    time_fracs: tuple[float, ...] = (0.02, 0.20),
    batch_size: int = 24,
    resolution: int = 1024,
) -> None:
    pending = [(tag, df, p) for tag, df, p in jobs if not p.exists()]
    if not pending:
        log(f"[skip] All SDXL jobs (rand={rand_null}) already complete")
        return

    from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
    from authidiocy.preprocess import apply_regime
    from authidiocy.seeds import stable_seed

    device, dtype = "cuda", torch.bfloat16
    m1_id = "stabilityai/stable-diffusion-xl-base-1.0"
    m2_id = "stabilityai/sdxl-turbo"
    log(f"[SDXL rand={rand_null}] Loading models once for {len(pending)} dataset(s)...")
    pipe = StableDiffusionXLPipeline.from_pretrained(m1_id, torch_dtype=dtype, use_safetensors=True)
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
            m2_id, subfolder="unet", torch_dtype=dtype, use_safetensors=True
        ).eval().to(device, dtype)
    unet1 = unet1.to(memory_format=torch.channels_last)
    unet2 = unet2.to(memory_format=torch.channels_last)

    sf = float(getattr(vae.config, "scaling_factor", 0.13025))
    n_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    rmasks = make_radial_masks(resolution // 8, resolution // 8, torch.device(device))

    for tag, df, out_path in pending:
        part_path = out_path.with_suffix(".partial.parquet")
        done_rows: list[dict] = []
        done_ids: set[str] = set()
        if part_path.exists():
            prev = pd.read_parquet(part_path)
            done_rows = prev.to_dict("records")
            done_ids = set(prev["id"].tolist())
            log(f"  [{tag}] Resuming from checkpoint: {len(done_ids)}/{len(df)} already done")

        rem_ids = [i for i in df["id"].tolist() if i not in done_ids]
        bsz_cur = batch_size
        chunks = [rem_ids[i : i + bsz_cur] for i in range(0, len(rem_ids), bsz_cur)]

        def _load(ch):
            return [apply_regime(src.get(i), "jpeg96") for i in ch]

        t0 = time.time()
        n_start = len(done_rows)
        with ThreadPoolExecutor(max_workers=6) as pool:
            if chunks:
                fut = pool.submit(_load, chunks[0])
            for ci, ch in enumerate(chunks):
                imgs = fut.result()
                if ci + 1 < len(chunks):
                    fut = pool.submit(_load, chunks[ci + 1])

                x = to_tensor(imgs, resolution, device, dtype)
                bsz = x.shape[0]
                # Encode VAE in sub-batches of 6 to avoid 1024px VAE activation spike
                z0 = torch.cat([vae.encode(x[j : j + 6]).latent_dist.mode() * sf for j in range(0, bsz, 6)], dim=0)
                del x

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

                    g = torch.randn(z0.shape, generator=gen, device=device, dtype=torch.float32)
                    u = (g / g.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(d)).to(dtype)
                    z_both = torch.cat([mu + sig * u, mu - sig * u], dim=0).to(memory_format=torch.channels_last)
                    o1 = unet1(z_both, t_both, encoder_hidden_states=pe_both, added_cond_kwargs=cond_both).sample.float()
                    o2 = unet2(z_both, t_both, encoder_hidden_states=pe_both, added_cond_kwargs=cond_both).sample.float()
                    ep1, em1 = o1.chunk(2, dim=0)
                    ep2, em2 = o2.chunk(2, dim=0)
                    cur = compute_stats(ep1, em1, ep2, em2, u.float(), sig, rmasks)
                    for k, v in cur.items():
                        bfeats[f"{k}_t{ti}"] = v.detach().cpu().numpy()

                for j, img_id in enumerate(ch):
                    row = {"id": img_id}
                    for k, arr in bfeats.items():
                        row[k] = float(arr[j])
                    done_rows.append(row)

                done_now = len(done_rows) - n_start
                if ci == 0 or (ci + 1) % 8 == 0 or (ci + 1) == len(chunks):
                    el = time.time() - t0
                    rate = el / max(1, done_now)
                    eta = rate * (len(rem_ids) - done_now) / 60.0
                    log(f"  [{tag}] {len(done_rows)}/{len(df)} ({rate:.3f}s/img, eta {eta:.1f}m)")
                if (ci + 1) % 20 == 0:
                    pd.DataFrame(done_rows).to_parquet(part_path, index=False)

        pd.DataFrame(done_rows).to_parquet(out_path, index=False)
        if part_path.exists():
            part_path.unlink()
        log(f"Saved {out_path.name} ({len(done_rows)} rows)")

    del vae, unet1, unet2
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def run_ddim20_suite(
    jobs: list[tuple[str, pd.DataFrame, Path]],
    src,
    num_steps: int = 20,
    batch_size: int = 32,
    resolution: int = 512,
) -> None:
    pending = [(tag, df, p) for tag, df, p in jobs if not p.exists()]
    if not pending:
        log("[skip] All DDIM20 jobs already complete")
        return

    from diffusers import AutoencoderKL, DDIMInverseScheduler, DDIMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from authidiocy.preprocess import apply_regime

    device, dtype = "cuda", torch.bfloat16
    model_id = "CompVis/stable-diffusion-v1-4"
    log(f"[DDIM20] Loading {model_id} for {len(pending)} dataset(s)...")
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

    for tag, df, out_path in pending:
        part_path = out_path.with_suffix(".partial.parquet")
        done_rows: list[dict] = []
        done_ids: set[str] = set()
        if part_path.exists():
            prev = pd.read_parquet(part_path)
            done_rows = prev.to_dict("records")
            done_ids = set(prev["id"].tolist())
            log(f"  [{tag}] Resuming from checkpoint: {len(done_ids)}/{len(df)} already done")

        rem_ids = [i for i in df["id"].tolist() if i not in done_ids]
        chunks = [rem_ids[i : i + batch_size] for i in range(0, len(rem_ids), batch_size)]

        def _load(ch):
            return [apply_regime(src.get(i), "jpeg96") for i in ch]

        t0 = time.time()
        n_start = len(done_rows)
        with ThreadPoolExecutor(max_workers=6) as pool:
            if chunks:
                fut = pool.submit(_load, chunks[0])
            for ci, ch in enumerate(chunks):
                imgs = fut.result()
                if ci + 1 < len(chunks):
                    fut = pool.submit(_load, chunks[ci + 1])

                x = to_tensor(imgs, resolution, device, dtype)
                bsz = x.shape[0]
                z0 = vae.encode(x).latent_dist.mode() * sf
                txt = empty_txt.expand(bsz, -1, -1)

                x_vae = vae.decode(z0 / sf).sample.clamp(-1.0, 1.0)
                vae_l1 = (x.float() - x_vae.float()).abs().flatten(1).mean(1)
                vae_l2 = (x.float() - x_vae.float()).pow(2).flatten(1).mean(1)

                z = z0.clone()
                for t in inv_sched.timesteps:
                    eps = unet(z.to(memory_format=torch.channels_last), t, encoder_hidden_states=txt).sample
                    z = inv_sched.step(eps, t, z).prev_sample
                for t in fwd_sched.timesteps:
                    eps = unet(z.to(memory_format=torch.channels_last), t, encoder_hidden_states=txt).sample
                    z = fwd_sched.step(eps, t, z).prev_sample

                lat_l1 = (z0.float() - z.float()).abs().flatten(1).mean(1)
                lat_l2 = (z0.float() - z.float()).pow(2).flatten(1).mean(1)
                x_ddim = vae.decode(z / sf).sample.clamp(-1.0, 1.0)
                ddim_l1 = (x.float() - x_ddim.float()).abs().flatten(1).mean(1)
                ddim_l2 = (x.float() - x_ddim.float()).pow(2).flatten(1).mean(1)

                for j, img_id in enumerate(ch):
                    done_rows.append({
                        "id": img_id,
                        "vae_l1": float(vae_l1[j]),
                        "vae_l2": float(vae_l2[j]),
                        "ddim20_pix_l1": float(ddim_l1[j]),
                        "ddim20_pix_l2": float(ddim_l2[j]),
                        "ddim20_lat_l1": float(lat_l1[j]),
                        "ddim20_lat_l2": float(lat_l2[j]),
                    })

                done_now = len(done_rows) - n_start
                if ci == 0 or (ci + 1) % 8 == 0 or (ci + 1) == len(chunks):
                    el = time.time() - t0
                    rate = el / max(1, done_now)
                    eta = rate * (len(rem_ids) - done_now) / 60.0
                    log(f"  [{tag}] {len(done_rows)}/{len(df)} ({rate:.3f}s/img, eta {eta:.1f}m)")
                if (ci + 1) % 20 == 0:
                    pd.DataFrame(done_rows).to_parquet(part_path, index=False)

        pd.DataFrame(done_rows).to_parquet(out_path, index=False)
        if part_path.exists():
            part_path.unlink()
        log(f"Saved {out_path.name} ({len(done_rows)} rows)")

    del vae, unet
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    tot_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    sdxl_bsz = 24 if tot_gb >= 35.0 else 10
    ddim_bsz = 32 if tot_gb >= 35.0 else 16
    log(f"GPU: {torch.cuda.get_device_name(0)} ({tot_gb:.1f} GB) -> sdxl_bsz={sdxl_bsz}, ddim_bsz={ddim_bsz}")

    work = setup_repo()
    df_hold = pd.read_csv(work / "manifests" / "holdout.csv")
    df_main = pd.read_csv(work / "manifests" / "main.csv")
    log(f"Full manifests: holdout={len(df_hold)}, main={len(df_main)}")

    from authidiocy.data import ImageSource
    src = ImageSource()
    _ = src.get(df_main["id"].iloc[0])

    out_dir = Path("/content/fullscale_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="real_hold,real_main,rand_hold,rand_main,ddim_hold,ddim_main")
    args = ap.parse_args()
    wanted = {j.strip() for j in args.jobs.split(",") if j.strip()}
    log(f"Selected jobs: {sorted(wanted)}")

    # 1. SpecCross-SDXL REAL
    real_jobs = []
    if "real_hold" in wanted:
        real_jobs.append(("sdxl_real_holdout", df_hold, out_dir / "speccross_sdxl_real_holdout.parquet"))
    if "real_main" in wanted:
        real_jobs.append(("sdxl_real_main", df_main, out_dir / "speccross_sdxl_real_main.parquet"))
    if real_jobs:
        run_sdxl_suite(rand_null=False, jobs=real_jobs, src=src, batch_size=sdxl_bsz, resolution=1024)

    # 2. SpecCross-SDXL PAIRED RANDOM-INIT NULL
    rand_jobs = []
    if "rand_hold" in wanted:
        rand_jobs.append(("sdxl_rand_holdout", df_hold, out_dir / "speccross_sdxl_rand_holdout.parquet"))
    if "rand_main" in wanted:
        rand_jobs.append(("sdxl_rand_main", df_main, out_dir / "speccross_sdxl_rand_main.parquet"))
    if rand_jobs:
        run_sdxl_suite(rand_null=True, jobs=rand_jobs, src=src, batch_size=sdxl_bsz, resolution=1024)

    # 3. Full 20-step DDIM DIRE vs VAE-only Null
    ddim_jobs = []
    if "ddim_hold" in wanted:
        ddim_jobs.append(("ddim20_holdout", df_hold, out_dir / "ddim20_dire_holdout.parquet"))
    if "ddim_main" in wanted:
        ddim_jobs.append(("ddim20_main", df_main, out_dir / "ddim20_dire_main.parquet"))
    if ddim_jobs:
        run_ddim20_suite(jobs=ddim_jobs, src=src, batch_size=ddim_bsz, resolution=512)

    log("ALL FULL-SCALE BREAKTHROUGH EXTRACTIONS COMPLETE!")


if __name__ == "__main__":
    main()
