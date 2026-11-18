"""T0: build committed manifests and a dataset summary.

    python scripts/make_manifests.py                 # validation -> manifests/main.csv
    python scripts/make_manifests.py --split train   # train -> manifests/train_pool.csv (Kaggle)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.data import assign_sets, load_split, metadata_table  # noqa: E402


def summarise(m, title: str) -> str:
    lines = [f"## {title}", "", f"{len(m)} images", ""]
    t = m.groupby("generator").agg(
        n=("id", "size"), formats=("format", lambda x: ", ".join(
            f"{k} {v}" for k, v in x.value_counts().items())),
        w_med=("width", "median"), h_med=("height", "median")).reset_index()
    bpp = (m.nbytes / (m.width * m.height)).groupby(m.generator).median()
    t["bytes_per_px_med"] = t.generator.map(bpp).round(3)
    lines.append(t.to_markdown(index=False))
    if "set" in m:
        lines += ["", m.groupby(["set", "generator"]).size().unstack(0).fillna(0).astype(int)
                  .to_markdown()]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="validation", choices=["validation", "train"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", default=str(ROOT / "manifests"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds, names = load_split(a.split)
    print(f"{a.split}: {len(ds)} rows; generator names {names}", flush=True)
    meta = metadata_table(ds, names, a.split)
    dups = meta.duplicated("sha1").sum()
    if a.split == "validation":
        m = assign_sets(meta, a.seed)
        m.to_csv(out / "main.csv", index=False)
        text = summarise(meta, "Validation split, all rows") + "\n" + summarise(m, "Manifest")
    else:
        m = meta.drop_duplicates("sha1").assign(set="train")
        m.to_csv(out / "train_pool.csv", index=False)
        text = summarise(m, "Train split (deduplicated)")
    text += f"\nExact duplicates (sha1) dropped: {dups}\n"
    (out / f"summary_{a.split}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
