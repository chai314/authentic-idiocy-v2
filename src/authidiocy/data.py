"""Tiny-GenImage access by manifest.

Image ids are "<split>/<row index>" into `TheKernel01/Tiny-GenImage`. A manifest is a CSV with
one row per image: id, set, label (0 real / 1 AI), generator, width, height, format, nbytes,
sha1. Experiments read images only through manifests, so every run uses the same images.

Sets drawn from the validation split (seed 2026, disjoint, duplicates by sha1 removed):
    calib   real images only: thresholds (5% FPR on reals)
    dev     reals + fakes: score direction, hyperparameters, metadata-baseline fit
    test    reals + fakes: every reported number
The `train` split feeds the trained detector only (`train_pool.csv`).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DATASET = "TheKernel01/Tiny-GenImage"
SIZES = {"calib_real": 500, "dev_real": 400, "dev_per_gen": 50, "test_real": 2000,
         "test_per_gen": 250}


def load_split(split: str):
    from datasets import Image as HFImage
    from datasets import load_dataset

    # data_files restricts the download to this split's parquet shards (train is ~6.4 GB)
    # no_checks: newer `datasets` otherwise raises ExpectedMoreSplitsError when only one split's
    # files are requested (seen on Kaggle, not with the local version).
    ds = load_dataset(DATASET, data_files={split: f"data/{split}-*.parquet"}, split=split,
                      verification_mode="no_checks")
    names = ds.features["generator"].names
    return ds.cast_column("image", HFImage(decode=False)), names


def metadata_table(ds, names, split: str) -> pd.DataFrame:
    rows = []
    labels, gens = ds["label"], ds["generator"]
    for i in range(len(ds)):
        b = ds[i]["image"]["bytes"]
        with Image.open(io.BytesIO(b)) as im:
            w, h, fmt = im.width, im.height, (im.format or "?").upper()
        rows.append({"id": f"{split}/{i}", "label": int(labels[i]),
                     "generator": names[gens[i]], "width": w, "height": h, "format": fmt,
                     "nbytes": len(b), "sha1": hashlib.sha1(b).hexdigest()})
    return pd.DataFrame(rows)


def assign_sets(meta: pd.DataFrame, seed: int = 2026, sizes: dict = SIZES) -> pd.DataFrame:
    """Seeded, disjoint calib/dev/test sets; shrinks per-generator counts to what exists."""
    meta = meta.drop_duplicates("sha1").reset_index(drop=True)
    rng = np.random.default_rng(seed)
    out = []
    reals = meta[meta.label == 0].sample(frac=1, random_state=rng.integers(1 << 31))
    a, b = sizes["calib_real"], sizes["calib_real"] + sizes["dev_real"]
    c = b + sizes["test_real"]
    for name, part in (("calib", reals[:a]), ("dev", reals[a:b]), ("test", reals[b:c])):
        out.append(part.assign(set=name))
    for _, g in meta[meta.label == 1].groupby("generator"):
        g = g.sample(frac=1, random_state=rng.integers(1 << 31))
        nd = min(sizes["dev_per_gen"], len(g) // 6)
        nt = min(sizes["test_per_gen"], len(g) - nd)
        out += [g[:nd].assign(set="dev"), g[nd : nd + nt].assign(set="test")]
    return pd.concat(out, ignore_index=True)


class ImageSource:
    """Lazily opens the HF splits and returns PIL images by manifest id."""

    def __init__(self):
        self._splits: dict = {}

    def _split(self, split: str):
        if split not in self._splits:
            if split == "holdout":  # OpenFake images cached by scripts/make_holdout.py
                root = Path(__file__).resolve().parents[2]
                df = pd.read_parquet(root / "data_cache" / "holdout.parquet")
                self._splits[split] = dict(zip(df["id"], df["bytes"]))
            else:
                self._splits[split] = load_split(split)[0]
        return self._splits[split]

    def raw_bytes(self, img_id: str) -> bytes:
        split, idx = img_id.split("/")
        if split == "holdout":
            return self._split(split)[img_id]
        return self._split(split)[int(idx)]["image"]["bytes"]

    def get(self, img_id: str) -> Image.Image:
        im = Image.open(io.BytesIO(self.raw_bytes(img_id)))
        im.load()
        return im


def read_manifest(path: str | Path, sets: list[str] | None = None,
                  per_gen: int | None = None, n_real: int | None = None,
                  seed: int = 0) -> pd.DataFrame:
    """Load a manifest, optionally restricted to sets and subsampled (for 800-image subsets)."""
    m = pd.read_csv(path)
    if sets:
        m = m[m["set"].isin(sets)]
    if per_gen is not None or n_real is not None:
        parts = []
        for (st, lab), g in m.groupby(["set", "label"]):
            if lab == 1 and per_gen is not None:
                g = g.groupby("generator", group_keys=False).apply(
                    lambda x: x.sample(min(per_gen, len(x)), random_state=seed))
            elif lab == 0 and n_real is not None and st != "calib":
                g = g.sample(min(n_real, len(g)), random_state=seed)
            parts.append(g)
        m = pd.concat(parts)
    return m.reset_index(drop=True)
