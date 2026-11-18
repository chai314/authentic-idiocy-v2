"""T3 parity gate: our manifold criterion vs the official script, on the same images.

The official repository has no licence, so it is never copied into this repo. Clone it
somewhere OUTSIDE this folder and point --official-dir at it:

    git clone https://github.com/JonathanBrok/Manifold-Induced-Biases-for-Zero-shot-and-Few-shot-Detection-of-Generated-Images /content/official
    python scripts/parity_official.py --official-dir /content/official --n 50 --s 8 --repeats 3

Both implementations share the same SD v1.4 / CLIP weights and a fixed empty prompt (so
captioning drops out). Each image is scored `repeats` times by each implementation with
different noise; agreement means |mean_ours - mean_official| < 3 combined Monte Carlo standard
errors per image, and Pearson r >= 0.98 across images (DIRECTION section 2).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.data import ImageSource, read_manifest  # noqa: E402
from authidiocy.detectors.manifold import ManifoldCriterion  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--official-dir", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--s", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--time-frac", type=float, default=0.01)
    p.add_argument("--resize", default="torch", choices=["torch", "torchvision"])
    p.add_argument("--out", default="parity")
    a = p.parse_args()
    off_dir = Path(a.official_dir).resolve()
    assert ROOT not in off_dir.parents, "keep the official clone outside this repository"
    sys.path.insert(0, str(off_dir))
    import manifold_bias_criteria as off  # noqa: E402
    from transformers import AutoImageProcessor

    dev = "cuda"
    ours = ManifoldCriterion(space="clip", s=a.s, caption="empty", time_frac=a.time_frac,
                             resize=a.resize)
    ours.vae.enable_slicing()  # shared VAE: decode one image at a time for both implementations
    class _ClipShim:  # newer transformers: get_image_features returns an output object, the
        # reference calls .detach() on it; return the projected embedding tensor as the old API did
        def __init__(self, m):
            self.m = m

        def get_image_features(self, **kw):
            return self.m(pixel_values=kw["pixel_values"]).image_embeds

    clip_full = _ClipShim(ours.clip)
    proc = AutoImageProcessor.from_pretrained(ours.clip_id)
    cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6).to(dev)
    official = off.factory_sdv14_based_criterion(
        dev, a.s, 1e-8, a.time_frac, ours.tokenizer, ours.text_encoder, None, ours.vae,
        ours.scheduler, ours.unet, clip_full, proc, cos, 512, prompts_list=[""],
        return_terms=True)

    per = max(1, a.n // 16)
    m = read_manifest(ROOT / "manifests" / "main.csv", ["test"], per_gen=per, n_real=a.n // 2)
    src = ImageSource()
    items = [(r.id, r.label, src.get(r.id).convert("RGB")) for r in m.itertuples()]
    for f in sorted((off_dir / "example_images").glob("*")):
        items.append((f"official/{f.name}", int(f.name.startswith("gen")),
                      Image.open(f).convert("RGB")))

    rows = []
    for k, (iid, lab, img) in enumerate(items):
        o_ours, o_off = [], []
        for r in range(a.repeats):
            t = ours.score([img], seed=1000 * k + r, captions=[""])
            o_ours.append([t.score[0], *t.extras["terms"][0].mean(0)])
            torch.cuda.empty_cache()
            torch.manual_seed(1000 * k + r)
            with torch.no_grad():  # the reference decodes outside no_grad -> OOM on a T4
                res = official([torch.tensor(np.asarray(img))])[0]
            torch.cuda.empty_cache()
            o_off.append([res["criterion"], res["bias"], res["D"], res["kappa"]])
        o_ours, o_off = np.array(o_ours), np.array(o_off)
        row = {"id": iid, "label": lab}
        for j, nm in enumerate(["C", "bias", "D", "kappa"]):
            mo, mf = o_ours[:, j].mean(), o_off[:, j].mean()
            se = np.sqrt(o_ours[:, j].var(ddof=1) / a.repeats + o_off[:, j].var(ddof=1) / a.repeats)
            row.update({f"{nm}_ours": mo, f"{nm}_official": mf, f"{nm}_se": se,
                        f"{nm}_ok": bool(abs(mo - mf) < 3 * se + 1e-6)})
        rows.append(row)
        print(f"  {k + 1}/{len(items)} {iid}: C ours {row['C_ours']:.4f}  "
              f"official {row['C_official']:.4f}  ok={row['C_ok']}", flush=True)

    out = ROOT / "results" / a.out
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "parity.csv", index=False)
    summ = {nm: {"pearson_r": float(np.corrcoef(df[f"{nm}_ours"], df[f"{nm}_official"])[0, 1]),
                 "share_within_3se": float(df[f"{nm}_ok"].mean())}
            for nm in ["C", "bias", "D", "kappa"]}
    summ["gate_passed"] = bool(summ["C"]["pearson_r"] >= 0.98
                               and summ["C"]["share_within_3se"] >= 0.9)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for ax, nm in zip(axes, ["C", "bias", "D", "kappa"]):
        x, y = df[f"{nm}_official"], df[f"{nm}_ours"]
        ax.errorbar(x, y, yerr=df[f"{nm}_se"], fmt="o", ms=3, alpha=0.7)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
        ax.set_title(f"{nm}  r={summ[nm]['pearson_r']:.3f}")
        ax.set_xlabel("official")
    axes[0].set_ylabel("ours")
    fig.tight_layout()
    fig.savefig(out / "parity.png", dpi=150)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
