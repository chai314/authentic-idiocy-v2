"""C4 mechanism: what does the manifold criterion actually measure?

With the UNet output replaced by zeros, the decoded "predicted noise" is the same image for
every input (VAE.decode(0)), so D is constant and kappa depends only on the injected noise.
The criterion then collapses to its bias term, bias = cos(CLIP(x), CLIP(VAE.decode(0))): a
fixed-reference CLIP similarity that needs no diffusion model.

This script quantifies that from the score store (CPU only): per-term spread and AUC under the
real, zero and random-init UNet, and how much of the real criterion the zero-UNet bias term
explains across images. Writes results/c4_mechanism.json and .csv.

    python scripts/mechanism.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze import load

from authidiocy.metrics import auc_ci

BASE = "manifold-clip_iid_s8_empty{}__raw__sub30"
MODES = {"real": "", "zero": "_zero", "random_init": "_random_init", "echo": "_echo"}
TERMS = ["bias", "D", "kappa"]


def main():
    frames = {}
    for mode, suf in MODES.items():
        df, t, _ = load(BASE.format(suf))
        m = pd.DataFrame(t.mean(1), columns=TERMS)
        m["C"], m["id"], m["set"], m["label"] = df.score.values, df.id.values, df.set.values, \
            df.label.values
        m["D_within_std"] = t[:, :, 1].std(1)
        frames[mode] = m.set_index("id")
    ids = frames["real"].index
    for f in frames.values():
        ids = ids.intersection(f.index)
    real = frames["real"].loc[ids]
    te, y = real.set.eq("test").to_numpy(), real.label.to_numpy()

    rows = []
    for mode, f in frames.items():
        f = f.loc[ids]
        for col in TERMS + ["C"]:
            a, lo, hi = auc_ci(y[te], f[col].to_numpy()[te], n_boot=1000)
            rows.append({"unet": mode, "quantity": col, "auc_raw": a, "lo": lo, "hi": hi,
                         "auc_oriented": max(a, 1 - a), "std_across_images": f[col].std()})
    tab = pd.DataFrame(rows)
    zero = frames["zero"].loc[ids]
    r = float(np.corrcoef(real.C, zero.bias)[0, 1])
    summary = {
        "n_images": len(ids),
        "zero_unet_D_std_across_images": float(zero.D.std()),
        "zero_unet_D_std_within_image_mean": float(zero.D_within_std.mean()),
        "zero_unet_kappa_std_across_images": float(zero.kappa.std()),
        "corr_realC_vs_zeroBias": r,
        "share_of_realC_variance_explained_by_zeroBias": r ** 2,
        "corr_realBias_vs_zeroBias": float(np.corrcoef(real.bias, zero.bias)[0, 1]),
        "corr_realC_vs_randomC": float(np.corrcoef(real.C, frames["random_init"].loc[ids].C)[0, 1]),
        "reading": "With a zero UNet the criterion reduces, up to a small noise term from "
                   "kappa, to cos(CLIP(x), CLIP(VAE.decode(0))); its AUC matches or beats the "
                   "full criterion. r^2 is the share of the variance of the real criterion's "
                   "scores across images that the zero-UNet bias term explains; it is not a "
                   "share of detection ability.",
    }
    out = ROOT / "results"
    tab.to_csv(out / "c4_mechanism.csv", index=False)
    (out / "c4_mechanism.json").write_text(json.dumps(summary, indent=1))
    print(tab.round(3).to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
