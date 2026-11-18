"""T9: modern holdout from OpenFake (ComplexDataLab/OpenFake, CC BY-NC 4.0).

Downloads `core/test` parquet shards one at a time (no HF streaming: it hung on Kaggle), reads
them in record batches, and keeps:
  fakes  still images (type == "image") from generators released 2024 or later, capped per
         generator for diversity
  reals  OpenFake's own real images (ImageNet, DOCCI, ...)
Selected images are cached to data_cache/holdout.parquet (git-ignored) and listed in
manifests/holdout.csv (ids "holdout/<i>", set "test"). Each shard is deleted after reading.

    python scripts/make_holdout.py --n-fake 1000 --n-real 1000 --cap 150
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = "ComplexDataLab/OpenFake"


def shard_names() -> list[str]:
    from huggingface_hub import list_repo_files

    return sorted(f for f in list_repo_files(REPO, repo_type="dataset")
                  if f.startswith("core/test-") and f.endswith(".parquet"))


def image_bytes(v) -> bytes | None:
    if isinstance(v, dict):
        return v.get("bytes")
    return v if isinstance(v, (bytes, bytearray)) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-fake", type=int, default=1000)
    p.add_argument("--n-real", type=int, default=1000)
    p.add_argument("--cap", type=int, default=150)
    p.add_argument("--min-release", default="2024-01")
    p.add_argument("--max-shards", type=int, default=6)
    a = p.parse_args()
    from huggingface_hub import hf_hub_download

    per, rows, blobs = Counter(), [], []
    nf = nr = 0
    cols = ["image", "label", "model", "type", "release_date"]
    for shard in shard_names()[: a.max_shards]:
        if nf >= a.n_fake and nr >= a.n_real:
            break
        print(f"downloading {shard} ...", flush=True)
        path = hf_hub_download(REPO, shard, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            for ex in batch.to_pylist():
                lab = 1 if ex["label"] == "fake" else 0
                if lab == 1:
                    rel = ex.get("release_date") or ""
                    if (nf >= a.n_fake or ex.get("type") != "image" or rel < a.min_release
                            or per[ex["model"]] >= a.cap):
                        continue
                elif nr >= a.n_real:
                    continue
                b = image_bytes(ex["image"])
                if not b:
                    continue
                try:
                    with Image.open(io.BytesIO(b)) as im:
                        w, h, fmt = im.width, im.height, (im.format or "?").upper()
                except Exception:  # noqa: BLE001
                    continue
                i = len(rows)
                rows.append({"id": f"holdout/{i}", "set": "test", "label": lab,
                             "generator": ex["model"] if lab else "Real", "width": w,
                             "height": h, "format": fmt, "nbytes": len(b),
                             "sha1": hashlib.sha1(b).hexdigest(),
                             "release_date": ex.get("release_date")})
                blobs.append({"id": f"holdout/{i}", "bytes": b})
                if lab:
                    nf += 1
                    per[ex["model"]] += 1
                else:
                    nr += 1
            if nf >= a.n_fake and nr >= a.n_real:
                break
        print(f"  so far: {nf} fakes, {nr} reals", flush=True)
        try:
            os.remove(os.path.realpath(path))
        except OSError:
            pass
    (ROOT / "data_cache").mkdir(exist_ok=True)
    pd.DataFrame(blobs).to_parquet(ROOT / "data_cache" / "holdout.parquet", index=False)
    m = pd.DataFrame(rows).drop_duplicates("sha1")
    m.to_csv(ROOT / "manifests" / "holdout.csv", index=False)
    print(f"holdout: {nf} fakes, {nr} reals\n{m.groupby('generator').size().to_string()}")
    print(m.groupby("label").format.value_counts().to_string())


if __name__ == "__main__":
    main()
