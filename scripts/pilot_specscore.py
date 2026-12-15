"""Fast L4 GPU pilot for Spatial-Spectral Latent Score-Residual Geometry (SpecScore).

Extracts global, spatial-heterogeneity, 2D-FFT spectral-whiteness, and channel-wise
invariants of the diffusion score-residual field r_t(z0; u) = eps_theta(mu_t + sig_t u, t) - u
across 4 noise scales t in (0.01, 0.05, 0.15, 0.30) on a balanced 960-image pilot
(GenImage calib + GenImage test + OpenFake size-matched holdout).

Runs:
  1. SD v1.4 real UNet
  2. SD v1.4 random_init UNet (null-operator control)
  3. SD 2.0-base real UNet (independent modern backbone)

Saves compact parquet tables to /content/pilot_out/ for local analysis.
"""

from __future__ import annotations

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
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    h_parts = [
        hold[(hold["label"] == 0) & (min_side >= 1024)].head(150),
    ]
    for _, gdf in hold[hold["label"] == 1].groupby("generator"):
        h_parts.append(gdf.head(20))
    pilot_hold = pd.concat(h_parts, ignore_index=True)
    log(f"Pilot main: {len(pilot_main)} rows | Pilot holdout (size>=1024 reals): {len(pilot_hold)} rows")
    return pilot_main, pilot_hold


def make_radial_masks(h: int, w: int, device: torch.device) -> list[torch.Tensor]:
    fy = torch.fft.fftfreq(h, device=device) * h
    fx = torch.fft.fftfreq(w, device=device) * w
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(yy * yy + xx * xx)
    edges = [(0.5, 8.0), (8.0, 16.0), (16.0, 24.0), (24.0, 46.0)]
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


@torch.no_grad()
def extract_specscore(
    model_id: str,
    unet_mode: str,
    df: pd.DataFrame,
    src,
    out_path: Path,
    time_fracs: tuple[float, ...] = (0.01, 0.05, 0.15, 0.30),
    s: int = 2,
    batch_size: int = 12,
    resolution: int = 512,
) -> None:
    if out_path.exists():
        log(f"[skip] {out_path.name} already exists")
        return

    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer
    from authidiocy.preprocess import apply_regime
    from authidiocy.seeds import stable_seed

    device = "cuda"
    dtype = torch.float16
    log(f"Loading {model_id} (mode={unet_mode})...")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae").eval().to(device, dtype)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet").eval().to(device, dtype)
    if unet_mode == "random_init":
        torch.manual_seed(0)
        unet = type(unet).from_config(unet.config).eval().to(device, dtype)
    unet = unet.to(memory_format=torch.channels_last)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").eval().to(device, dtype)

    tok = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length,
                    truncation=True, return_tensors="pt")
    empty_txt = text_encoder(tok.input_ids.to(device)).last_hidden_state.to(device, dtype)
    sf = float(getattr(vae.config, "scaling_factor", 0.18215))
    n_steps = int(getattr(scheduler.config, "num_train_timesteps", 1000))
    pred_type = str(getattr(scheduler.config, "prediction_type", "epsilon"))
    log(f"  prediction_type={pred_type}, sf={sf}, n_steps={n_steps}")

    lat_hw = resolution // 8
    rmasks = make_radial_masks(lat_hw, lat_hw, torch.device(device))

    ids = df["id"].tolist()
    chunks = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]

    def _load(ch):
        return [apply_regime(src.get(i), "jpeg96") for i in ch]

    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut = pool.submit(_load, chunks[0])
        for c_idx, ch in enumerate(chunks):
            imgs = fut.result()
            if c_idx + 1 < len(chunks):
                fut = pool.submit(_load, chunks[c_idx + 1])

            x = to_tensor(imgs, resolution, device, dtype)
            bsz = x.shape[0]
            z0 = vae.encode(x).latent_dist.mode() * sf
            d = float(z0[0].numel())
            txt = empty_txt.expand(bsz, -1, -1)
            txt_both = torch.cat([txt, txt], dim=0)
            gen = torch.Generator(device=device).manual_seed(stable_seed(ch[0], 0))

            batch_feats: dict[str, np.ndarray] = {}

            for ti, tf in enumerate(time_fracs):
                t_idx = max(1, min(n_steps - 1, int(round(tf * n_steps))))
                abar = float(scheduler.alphas_cumprod[t_idx])
                sa, sig = math.sqrt(abar), math.sqrt(1.0 - abar)
                mu = sa * z0
                t_vec = torch.full((bsz,), t_idx, device=device, dtype=torch.long)
                t_both = torch.cat([t_vec, t_vec], dim=0)

                # Accumulators across s antithetic pairs
                acc = {}
                for _ in range(s):
                    g = torch.randn(z0.shape, generator=gen, device=device, dtype=torch.float32)
                    u = (g / g.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * math.sqrt(d)).to(dtype)

                    zp = mu + sig * u
                    zm = mu - sig * u
                    z_both = torch.cat([zp, zm], dim=0).to(memory_format=torch.channels_last)
                    out_both = unet(z_both, t_both, encoder_hidden_states=txt_both).sample
                    op, om = out_both.chunk(2, dim=0)

                    # Convert v-prediction to epsilon if needed (SD 2.0-base uses epsilon, SD 2.1-v uses v)
                    if pred_type == "v_prediction":
                        ep = sa * op.float() + sig * zp.float()
                        em = sa * om.float() + sig * zm.float()
                    else:
                        ep, em = op.float(), om.float()
                    u32 = u.float()

                    rp = ep - u32       # residual at +u
                    rm = em + u32       # residual at -u

                    # 1. Global exact invariants
                    lap_map = -(u32 * (ep - em)).mean(dim=1) / (2.0 * sig * sig)  # (B, H, W)
                    e_map = 0.5 * (rp.pow(2).mean(dim=1) + rm.pow(2).mean(dim=1)) # (B, H, W)
                    g_val = 0.5 * (ep.pow(2).flatten(1).mean(1) + em.pow(2).flatten(1).mean(1)) / (sig * sig)

                    # 2. Spatial heterogeneity of residual energy & local curvature
                    e_flat = e_map.flatten(1)
                    l_flat = lap_map.flatten(1)
                    e_p10 = torch.quantile(e_flat, 0.10, dim=1)
                    e_p50 = torch.quantile(e_flat, 0.50, dim=1)
                    e_p90 = torch.quantile(e_flat, 0.90, dim=1)
                    e_p99 = torch.quantile(e_flat, 0.99, dim=1)
                    l_p10 = torch.quantile(l_flat, 0.10, dim=1)
                    l_p90 = torch.quantile(l_flat, 0.90, dim=1)

                    # 8x8 pooled patch heterogeneity
                    p8 = F.avg_pool2d(e_map.unsqueeze(1), kernel_size=8, stride=8).flatten(1)
                    p8_std = p8.std(dim=1)
                    p8_ratio = torch.log(p8.max(dim=1).values.clamp_min(1e-6) / p8.min(dim=1).values.clamp_min(1e-6))

                    # 3. 2D Latent Fourier Power Spectrum of score residual r_t (spectral whiteness!)
                    Fp = torch.fft.fft2(rp, norm="ortho").abs().pow(2).mean(dim=1)  # (B, H, W)
                    Fm = torch.fft.fft2(rm, norm="ortho").abs().pow(2).mean(dim=1)
                    Fpow = 0.5 * (Fp + Fm)
                    fb = [Fpow[:, m].mean(dim=1) for m in rmasks]
                    fb_stack = torch.stack(fb, dim=1).clamp_min(1e-8)
                    fft_slope = torch.log(fb_stack[:, 3] / fb_stack[:, 0])
                    fft_flat = torch.exp(torch.log(fb_stack).mean(dim=1)) / fb_stack.mean(dim=1)

                    # 4. Channel-wise residual energy (4 latent channels)
                    ch_e = 0.5 * (rp.pow(2).mean(dim=(2, 3)) + rm.pow(2).mean(dim=(2, 3)))  # (B, 4)

                    cur = {
                        "lap": lap_map.flatten(1).mean(1),
                        "elbo": e_flat.mean(1),
                        "gnorm": g_val,
                        "e_std": e_flat.std(1),
                        "e_p10": e_p10,
                        "e_p50": e_p50,
                        "e_p90": e_p90,
                        "e_p99": e_p99,
                        "e_iqr": e_p90 - e_p10,
                        "e_lograt": torch.log(e_p90.clamp_min(1e-6) / e_p10.clamp_min(1e-6)),
                        "lap_std": l_flat.std(1),
                        "lap_iqr": l_p90 - l_p10,
                        "p8_std": p8_std,
                        "p8_rat": p8_ratio,
                        "fft0": fb_stack[:, 0],
                        "fft1": fb_stack[:, 1],
                        "fft2": fb_stack[:, 2],
                        "fft3": fb_stack[:, 3],
                        "fft_slope": fft_slope,
                        "fft_flat": fft_flat,
                        "ch0": ch_e[:, 0],
                        "ch1": ch_e[:, 1],
                        "ch2": ch_e[:, 2],
                        "ch3": ch_e[:, 3],
                    }
                    for k, v in cur.items():
                        acc[k] = v if k not in acc else (acc[k] + v)

                for k, v in acc.items():
                    batch_feats[f"{k}_t{ti}"] = (v / s).detach().cpu().numpy()

            for j, img_id in enumerate(ch):
                row = {"id": img_id}
                for k, arr in batch_feats.items():
                    row[k] = float(arr[j])
                rows.append(row)

            if c_idx == 0 or (c_idx + 1) % 10 == 0 or (c_idx + 1) == len(chunks):
                el = time.time() - t0
                done_n = len(rows)
                log(f"  [{out_path.stem}] {done_n}/{len(ids)} ({el/done_n:.3f}s/img, eta {el/done_n*(len(ids)-done_n)/60:.1f}m)")

    pd.DataFrame(rows).to_parquet(out_path, index=False)
    del vae, unet, text_encoder
    torch.cuda.empty_cache()
    log(f"Saved {out_path} ({len(rows)} rows)")


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    work = setup_repo()
    pilot_main, pilot_hold = build_pilot_manifests(work)

    from authidiocy.data import ImageSource
    src = ImageSource()
    _ = src.get(pilot_main["id"].iloc[0])

    out_dir = Path("/content/pilot_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_main.to_csv(out_dir / "pilot_main.csv", index=False)
    pilot_hold.to_csv(out_dir / "pilot_hold.csv", index=False)

    sd14 = "CompVis/stable-diffusion-v1-4"
    sd20 = "sd2-community/stable-diffusion-2-base"

    # 1. SD v1.4 real UNet (main + holdout)
    extract_specscore(sd14, "real", pilot_main, src, out_dir / "spec_sd14_real_main.parquet", batch_size=24)
    extract_specscore(sd14, "real", pilot_hold, src, out_dir / "spec_sd14_real_hold.parquet", batch_size=24)

    # 2. SD v1.4 random_init UNet (null control on main + holdout)
    extract_specscore(sd14, "random_init", pilot_main, src, out_dir / "spec_sd14_rand_main.parquet", batch_size=24)
    extract_specscore(sd14, "random_init", pilot_hold, src, out_dir / "spec_sd14_rand_hold.parquet", batch_size=24)

    # 3. SD 2.0-base real UNet (independent modern backbone on main + holdout)
    extract_specscore(sd20, "real", pilot_main, src, out_dir / "spec_sd20_real_main.parquet", batch_size=20)
    extract_specscore(sd20, "real", pilot_hold, src, out_dir / "spec_sd20_real_hold.parquet", batch_size=20)

    log("ALL PILOT EXTRACTIONS COMPLETE!")


if __name__ == "__main__":
    main()
