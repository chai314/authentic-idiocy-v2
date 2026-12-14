"""GPU stage: score manifest images with one detector config into the resumable score store.

    python scripts/extract.py --detector rigid --regime raw
    python scripts/extract.py --detector manifold --s 16 --caption blip --regime raw
    python scripts/extract.py --detector manifold --s 8 --unet-mode zero --per-gen 50 --n-real 400
    python scripts/extract.py --detector rigid --regime jpeg96 --corruption jpeg75 --per-gen 50 --n-real 400
    python scripts/extract.py --detector trained --weights weights/probe-all8 --regime jpeg96

Store key: <detector key>__<regime>[__<corruption>][__sub<per_gen>]. Kill it any time; rerun
the same command to resume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.data import ImageSource, read_manifest
from authidiocy.preprocess import prepare
from authidiocy.seeds import HASHED, chunk_seed, seed_scheme_for, stable_seed
from authidiocy.store import ScoreStore


def build_detector(a):
    if a.detector == "rigid":
        from authidiocy.detectors.rigid import Rigid

        return Rigid(model_id=a.rigid_model, lam=a.lam, n_noise=a.n_noise)
    if a.detector == "trained":
        from authidiocy.detectors.trained import TrainedDetector

        return TrainedDetector(a.weights)
    if a.detector == "aeroblade":
        from authidiocy.detectors.aeroblade import AeroBladeDetector

        return AeroBladeDetector(
            model_id=a.model_id, op_mode=a.op_mode, metric=a.metric, order=a.order,
            resolution=a.resolution, blur_sigma=a.blur_sigma, downup_factor=a.downup_factor,
            jpeg_quality=a.jpeg_quality, vae_seed=a.vae_seed, batch=a.batch,
        )
    if a.detector == "dire_step":
        from authidiocy.detectors.dire_step import DiffusionReconDetector

        return DiffusionReconDetector(
            model_id=a.model_id, unet_mode=a.unet_mode, space=a.dire_space,
            time_frac=a.time_frac, s=a.s, resolution=a.resolution,
            unet_seed=a.unet_seed, batch=a.batch,
        )
    if a.detector == "exact_score":
        from authidiocy.detectors.exact_score import ExactScoreDetector

        tfs = tuple(float(x) for x in a.time_fracs.split(","))
        return ExactScoreDetector(
            model_id=a.model_id, unet_mode=a.unet_mode, score_head=a.score_head,
            time_fracs=tfs, s=a.s, rho_scale=a.rho_scale, resolution=a.resolution,
            unet_seed=a.unet_seed, batch=a.batch,
        )
    from authidiocy.detectors.manifold import ManifoldCriterion

    return ManifoldCriterion(model_id=a.model_id, space=a.space, s=a.s, sampler=a.sampler, caption=a.caption,
                             unet_mode=a.unet_mode, unet_seed=a.unet_seed, latent=a.latent,
                             time_frac=a.time_frac, shared_noise=a.shared_noise, batch=a.batch,
                             decode_batch=a.decode_batch)


def store_key(det, a) -> str:
    k = f"{det.key()}__{a.regime}"
    if a.corruption:
        k += f"__{a.corruption}"
    if a.per_gen is not None:
        k += f"__sub{a.per_gen}"
    if a.tag:
        k += f"__{a.tag}"
    return k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--detector",
                   choices=["rigid", "manifold", "trained", "aeroblade", "dire_step", "exact_score"],
                   required=True)
    p.add_argument("--manifest", default=str(ROOT / "manifests" / "main.csv"))
    p.add_argument("--sets", default="calib,dev,test")
    p.add_argument("--per-gen", type=int, default=None, help="fakes per generator per set")
    p.add_argument("--n-real", type=int, default=None, help="reals per dev/test set")
    p.add_argument("--regime", default="raw")
    p.add_argument("--corruption", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None, help="suffix for the store key, e.g. holdout")
    p.add_argument("--model-id", default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--store", default=str(ROOT / "results" / "scores"))
    p.add_argument("--flush-every", type=int, default=250)  # fewer files: see CLAUDE.local.md
    p.add_argument("--resolution", type=int, default=512)
    # rigid
    p.add_argument("--rigid-model", default=None)
    p.add_argument("--lam", type=float, default=0.05)
    p.add_argument("--n-noise", type=int, default=4)
    # trained
    p.add_argument("--weights", default=str(ROOT / "weights" / "probe-all8"))
    # aeroblade / DID
    p.add_argument("--op-mode", default="real_vae")
    p.add_argument("--metric", default="lpips_vgg2")
    p.add_argument("--order", type=int, default=2)
    p.add_argument("--blur-sigma", type=float, default=1.5)
    p.add_argument("--downup-factor", type=int, default=8)
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--vae-seed", type=int, default=0)
    # dire_step / exact_score
    p.add_argument("--dire-space", default="pixel", choices=["latent", "pixel"])
    p.add_argument("--score-head", default="laplacian_anti")
    p.add_argument("--time-fracs", default="0.01,0.05,0.20")
    p.add_argument("--rho-scale", type=float, default=1.0)
    # manifold
    p.add_argument("--space", default="clip", choices=["clip", "latent"])
    p.add_argument("--s", type=int, default=8)
    p.add_argument("--sampler", default="iid")
    p.add_argument("--caption", default="empty")
    p.add_argument("--unet-mode", default="real")
    p.add_argument("--unet-seed", type=int, default=0,
                   help="RNG seed for --unet-mode random_init (default 0)")
    p.add_argument("--latent", default="sample")
    p.add_argument("--time-frac", type=float, default=0.01)
    p.add_argument("--shared-noise", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--decode-batch", type=int, default=2,
                   help="VAE decode batch size (default 2 for T4; 8-16 for L4/A100)")
    p.add_argument("--img-batch", type=int, default=None,
                   help="Images scored per GPU batch (default 16 for rigid/trained, 1 for manifold; 4-8 saturates L4/A100)")
    a = p.parse_args()

    m = read_manifest(a.manifest, a.sets.split(","), a.per_gen, a.n_real)
    det = build_detector(a)
    key = store_key(det, a)
    scheme, legacy = seed_scheme_for(Path(a.store) / key)
    if legacy:
        print(f"[{key}] existing store has no seed_scheme: keeping the old positional seeds "
              "for this store", flush=True)
    cfg = {**det.config(), "regime": a.regime, "corruption": a.corruption,
           "per_gen": a.per_gen, "n_real": a.n_real, "seed": a.seed, "seed_scheme": scheme}
    store = ScoreStore(a.store, key, cfg)
    done = store.done_ids()
    todo = m[~m.id.isin(done)]
    print(f"[{key}] {len(m)} images, {len(done)} done, {len(todo)} to go", flush=True)
    src = ImageSource()
    bs = a.img_batch if a.img_batch is not None else (16 if a.detector != "manifold" else 1)
    t0, n = time.time(), 0
    ids = todo.id.tolist()
    chunks = [ids[i : i + bs] for i in range(0, len(ids), bs)]

    def _load_chunk(ch: list[str]):
        return [prepare(src.get(x), a.regime, a.corruption) for x in ch]

    with ThreadPoolExecutor(max_workers=2) as pool:
        next_fut = pool.submit(_load_chunk, chunks[0]) if chunks else None
        for idx, chunk in enumerate(chunks):
            imgs = next_fut.result()
            next_fut = pool.submit(_load_chunk, chunks[idx + 1]) if idx + 1 < len(chunks) else None
            i = idx * bs
            if a.detector == "manifold":
                img_seeds = (
                    [stable_seed(x, a.seed) for x in chunk]
                    if scheme == HASHED
                    else [a.seed * 1_000_003 + i + j for j in range(len(chunk))]
                )
                out = det.score(imgs, seed=img_seeds[0], seeds=img_seeds)
            else:
                seed = chunk_seed(scheme, a.seed, chunk, i)
                img_seeds = [seed + j for j in range(len(chunk))]
                out = det.score(imgs, seed=seed)
            for j, x in enumerate(chunk):
                terms = out.extras["terms"][j] if "terms" in out.extras else None
                extra = {}
                if "captions" in out.extras:
                    extra["caption"] = str(out.extras["captions"][j])
                for ek, ev in out.extras.items():
                    if ek in ("terms", "captions"):
                        continue
                    arr = ev[j]
                    if hasattr(arr, "ndim"):
                        if arr.ndim == 0:
                            extra[ek] = float(arr)
                        elif arr.ndim == 1:
                            extra[f"{ek}_mean"] = float(arr.mean())
                            for ti, val in enumerate(arr):
                                extra[f"{ek}_t{ti}"] = float(val)
                    else:
                        extra[ek] = float(arr)
                store.add(x, img_seeds[j], out.score[j], terms, **extra)
            n += len(chunk)
            if n % a.flush_every < bs or idx + 1 == len(chunks):
                store.flush()
                el = time.time() - t0
                print(f"  {len(done) + n}/{len(m)}  {el / n:.2f}s/img  "
                      f"eta {el / n * (len(ids) - n) / 60:.0f} min", flush=True)
    store.flush()
    print(f"done -> {store.dir}")


if __name__ == "__main__":
    main()
