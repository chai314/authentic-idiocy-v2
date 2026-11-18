"""T2: CLIP ViT-L/14 features (L2-normalised, 768-d) for the probe, extracted once.

    python train/extract_features.py --manifest manifests/main.csv        -> features/main.npz
    python train/extract_features.py --manifest manifests/train_pool.csv  -> features/train_pool.npz

Images go through the `jpeg96` regime first (same as the app). Resumable per 1,000 images.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.data import ImageSource  # noqa: E402
from authidiocy.detectors.trained import clip_features, load_clip  # noqa: E402
from authidiocy.preprocess import prepare  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--regime", default="jpeg96")
    p.add_argument("--out", default=str(ROOT / "features"))
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, proc = load_clip(device=dev)
    if dev == "cuda":
        model = model.half()
    m = pd.read_csv(a.manifest)
    name = Path(a.manifest).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(out.glob(f"{name}.part*.npz"))
    done = set(np.concatenate([np.load(f, allow_pickle=True)["ids"] for f in parts])) \
        if parts else set()
    todo = m[~m.id.isin(done)].id.tolist()
    print(f"{name}: {len(m)} images, {len(done)} done", flush=True)
    src = ImageSource()
    for c0 in range(0, len(todo), 1000):
        ids = todo[c0 : c0 + 1000]
        feats = []
        for i in range(0, len(ids), a.batch):
            imgs = [prepare(src.get(x), a.regime) for x in ids[i : i + a.batch]]
            feats.append(clip_features(model, proc, imgs, dev).cpu().numpy().astype(np.float16))
        np.savez(out / f"{name}.part{len(parts):04d}.npz", ids=np.array(ids, dtype=object),
                 X=np.concatenate(feats))
        parts = sorted(out.glob(f"{name}.part*.npz"))
        print(f"  {len(done) + c0 + len(ids)}/{len(m)}", flush=True)
    ids = np.concatenate([np.load(f, allow_pickle=True)["ids"] for f in parts])
    X = np.concatenate([np.load(f, allow_pickle=True)["X"] for f in parts])
    np.savez(out / f"{name}.npz", ids=ids, X=X)
    print(f"-> {out / (name + '.npz')}  {X.shape}")


if __name__ == "__main__":
    main()
