"""Every figure from results/ (never typed-in numbers). Writes results/figures/F*.png.

    python scripts/make_figures.py

A figure whose inputs are missing is skipped with a message.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
PAPER = {"ADM": 0.68, "BigGAN": 0.86, "GLIDE": 0.95, "Midjourney": 0.63, "SD15": 0.80,
         "VQDM": 0.87, "Wukong": 0.79}  # Brokman et al. Table 3 (notes/paper_reference_numbers.md)
MAIN_M = "manifold-clip_iid_s8_blip_shared__raw"
MAIN_R = "rigid-dinov2-large_lam0.05__raw"
ZS_M = "manifold-clip_iid_s8_blip_shared__jpeg96__sub30"  # F4 zero-shot, probe's regime
ZS_R = "rigid-dinov2-large_lam0.05__jpeg96"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False})


def pg(key: str) -> pd.DataFrame | None:
    f = RES / key / "per_generator.csv"
    return pd.read_csv(f) if f.exists() else None


def overall(key: str):
    t = pg(key)
    if t is None:
        return None
    r = t[t.generator == "ALL"].iloc[0]
    return r.auc, r.lo, r.hi


def n_images(key: str) -> int | None:
    """Test images behind a store's AUCs (real + fake rows of its ALL line)."""
    t = pg(key)
    if t is None:
        return None
    r = t[t.generator == "ALL"].iloc[0]
    return int(r.n_real + r.n_fake)


def save(fig, name: str, subtitle: str):
    fig.text(0.01, 0.005, subtitle, fontsize=7, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def whisk(ax, x, auc, lo, hi, color, marker="o", label=None, offset=0.0):
    ax.errorbar(np.asarray(x) + offset, auc, yerr=[np.asarray(auc) - lo, np.asarray(hi) - auc],
                fmt=marker, color=color, ms=5, capsize=2, lw=1, label=label)


def f1_reproduction():
    m, r = pg(MAIN_M), pg(MAIN_R)
    if m is None or r is None:
        return print("skip F1")
    gens = [g for g in PAPER if g in set(m.generator)]
    x = np.arange(len(gens))
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    mm, rr = m.set_index("generator").loc[gens], r.set_index("generator").loc[gens]
    ax.scatter(x - 0.18, [PAPER[g] for g in gens], marker="D", color=INK, s=22,
               label="paper (Table 3)", zorder=3)
    whisk(ax, x, mm.auc, mm.lo, mm.hi, BLUE, label="manifold criterion (ours)")
    whisk(ax, x, rr.auc, rr.lo, rr.hi, ORANGE, marker="s", label="RIGID", offset=0.18)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1)
    ax.set_xticks(x, gens)
    ax.set_ylabel("AUC")
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower left", ncol=3, fontsize=8)
    a, b = overall(MAIN_M), overall(MAIN_R)
    ax.set_title(f"C1/C2: ranking reproduces, level does not; RIGID wins "
                 f"({a[0]:.2f} vs {b[0]:.2f})")
    save(fig, "F1_reproduction", "Tiny-GenImage test set, raw files, 95% bootstrap CIs. "
         "Paper values from Brokman et al. 2025 Table 3.")


def f2_nulls():
    keys = [("real UNet", "manifold-clip_iid_s8_empty__raw__sub30"),
            ("zeros", "manifold-clip_iid_s8_empty_zero__raw__sub30"),
            ("injected noise", "manifold-clip_iid_s8_empty_echo__raw__sub30"),
            ("random-init UNet", "manifold-clip_iid_s8_empty_random_init__raw__sub30"),
            ("latent space", "manifold-latent_iid_s8_empty__raw__sub30")]
    vals = [(n, overall(k)) for n, k in keys if overall(k)]
    if len(vals) < 4:
        return print("skip F2")
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    y = np.arange(len(vals))[::-1]
    for yi, (n, (a, lo, hi)) in zip(y, vals):
        c = BLUE if n == "real UNet" else (MUTED if n == "latent space" else ORANGE)
        ax.errorbar(a, yi, xerr=[[a - lo], [hi - a]], fmt="o", color=c, capsize=2, ms=6)
        ax.text(hi + 0.01, yi, f"{a:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [n for n, _ in vals])
    ax.set_xlabel("AUC")
    ax.set_xlim(0.55, 0.95)
    mech = RES / "c4_mechanism.json"
    sub = f"{n_images(keys[0][1])} test images, s = 8, empty caption."
    if mech.exists():
        j = json.loads(mech.read_text())
        sub += (f" Zero-UNet bias term explains r² = {j['share_of_realC_variance_explained_by_zeroBias']:.2f}"
                " of the real criterion across images.")
    ax.set_title("C4: null UNets match or beat the real one")
    save(fig, "F2_null_models", sub)


def f3_holdout():
    keys = [("manifold criterion", MAIN_M + "__holdout", BLUE),
            ("RIGID", MAIN_R + "__holdout", ORANGE),
            ("trained probe (ours)", "trained-probe-all8__jpeg96__holdout", AQUA)]
    tabs = [(n, pg(k), c) for n, k, c in keys if pg(k) is not None]
    if len(tabs) < 2:
        return print("skip F3")
    gens = [g for g in tabs[0][1].generator if g != "ALL"]
    gens = ["ALL"] + sorted(gens)
    x = np.arange(len(gens))
    strata = RES / "holdout_by_real_size.csv"
    st = pd.read_csv(strata) if strata.exists() else None
    if st is not None:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.7),
                                      gridspec_kw={"width_ratios": [2.6, 1]})
    else:
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for i, (n, t, c) in enumerate(tabs):
        t = t.set_index("generator").reindex(gens)
        whisk(ax, x, t.auc, t.lo, t.hi, c, label=n, offset=(i - 1) * 0.22)
    ax.axhline(0.5, color=INK, ls="--", lw=0.8)
    ax.text(-0.45, 0.52, "chance", fontsize=7, color=MUTED, ha="left")
    ax.set_xticks(x, gens, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("AUC (all holdout reals, pooled over sizes)")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8, ncol=3)
    ax.set_title("Modern holdout (2024–26 generators): the manifold criterion inverts",
                 pad=22)
    sub = (f"OpenFake core/test, {len(gens) - 1} recent generators; thresholds and score "
           "direction fixed on Tiny-GenImage.")
    if st is not None:
        names = [("manifold", "manifold (raw)", BLUE), ("RIGID", "RIGID-large (raw)", ORANGE),
                 ("probe", "trained probe-all8 (jpeg96)", AQUA)]
        for j, (nm, det, c) in enumerate(names):
            vals = [st[(st.detector == det) & (st.stratum == sz)] for sz in ("small", "large")]
            if any(v.empty for v in vals):
                continue
            ax2.bar(np.arange(2) + (j - 1) * 0.26, [v.auc.iloc[0] for v in vals], 0.24,
                    color=c, label=nm)
        nr = {sz: int(st[st.stratum == sz].n_real.iloc[0]) for sz in ("small", "large")}
        ax2.set_xticks([0, 1], [f"small reals\n(<=640 px, n={nr['small']})",
                                f"large reals\n(>=1024 px, n={nr['large']})"], fontsize=7.5)
        ax2.axhline(0.5, color=INK, ls="--", lw=0.8)
        ax2.set_ylim(0, 1)
        ax2.set_title("AUC by size of the real photos", fontsize=9)
        sub += " Right: each size stratum of reals vs all holdout fakes (holdout_by_real_size.csv)."
    save(fig, "F3_holdout", sub)


def f4_trained_vs_zeroshot():
    f = RES / "q4_probe_curve__sd15.csv"
    if not f.exists():
        return print("skip F4")
    c = pd.read_csv(f)
    g = c.groupby("n_fakes").auc_unseen_mean.agg(["mean", "min", "max"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.fill_between(g.n_fakes, g["min"], g["max"], color=AQUA, alpha=0.2, lw=0)
    ax.plot(g.n_fakes, g["mean"], "o-", color=AQUA,
            label=f"frozen CLIP probe ({c.seed.nunique()} seeds)")
    unseen = [x for x in PAPER if x != "SD15"]
    lora = []
    for n, k in ((32, "trained-lora-sd15-n32__jpeg96"), (128, "trained-lora-sd15-n128__jpeg96"),
                 (512, "trained-lora-sd15-n512__jpeg96")):
        t = pg(k)
        if t is not None:
            lora.append((n, t[t.generator.isin(unseen)].auc.mean()))
    full = [pg(f"trained-lora-sd15-s{s}__jpeg96") for s in range(3)]
    full = [t[t.generator.isin(unseen)].auc.mean() for t in full if t is not None]
    if full:
        lora.append((int(g.n_fakes.max()), float(np.mean(full))))
    if lora:
        ax.plot(*zip(*lora), "s--", color=YELLOW, label="LoRA fine-tune")
    # zero-shot lines in the probe's regime (jpeg96), not on raw files
    for k, n, col in ((ZS_M, "manifold (zero-shot, jpeg96)", BLUE),
                      (ZS_R, "RIGID-large (zero-shot, jpeg96)", ORANGE)):
        t = pg(k)
        if t is not None:
            v = t[t.generator.isin(unseen)].auc.mean()
            ax.axhline(v, color=col, ls=":", lw=1.2)
            ax.text(9, v + 0.008, f"{n}: {v:.2f}", color=col, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("labelled fakes from SD 1.5 used for training")
    ax.set_ylabel(f"mean AUC on {len(unseen)} unseen generators")
    ax.set_ylim(0.48, 0.92)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Q4: trained on one generator vs zero-shot, on unseen generators")
    save(fig, "F4_trained_vs_zeroshot", "SD 1.5 fakes + reals for training; tested on "
         + ", ".join(unseen) + ". All jpeg96.")


def f5_corruptions():
    conds = ["none", "jpeg90", "jpeg75", "jpeg50", "blur3", "down0.5"]
    dets = [("manifold", "manifold-clip_iid_s8_empty_shared__jpeg96{}__sub30", BLUE),
            ("RIGID", "rigid-dinov2-large_lam0.05__jpeg96{}__sub30", ORANGE),
            ("trained probe", "trained-probe-all8__jpeg96{}__sub30", AQUA)]
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    drawn, n_img = 0, None
    for i, (n, pat, col) in enumerate(dets):
        pts = [(j, overall(pat.format("" if c == "none" else f"__{c}"))) for j, c in
               enumerate(conds)]
        pts = [(j, v) for j, v in pts if v]
        if len(pts) < 3:
            continue
        drawn += 1
        n_img = n_img or n_images(pat.format(""))
        xs = np.array([j for j, _ in pts]) + (i - 1) * 0.12
        a = np.array([v[0] for _, v in pts])
        ax.errorbar(xs, a, yerr=[a - [v[1] for _, v in pts], [v[2] for _, v in pts] - a],
                    fmt="o-", color=col, capsize=2, ms=4, lw=1, label=n)
    if not drawn:
        plt.close(fig)
        return print("skip F5")
    ax.set_xticks(range(len(conds)), ["clean", "JPEG 90", "JPEG 75", "JPEG 50", "blur",
                                      "0.5x"])
    ax.set_ylabel("AUC")
    ax.set_ylim(0.58, 1.01)
    ax.legend(fontsize=8, loc="lower left", ncol=3)
    ax.set_title("C5: robustness to corruptions (applied to real and fake alike)")
    save(fig, "F5_corruptions", f"{n_img} test images per condition, format-controlled (jpeg96) before "
         "corruption.")


def f6_format():
    rows = [("metadata only\n(no pixels)", "metadata-baseline", MUTED)]
    for reg, lab in (("raw", "raw files"), ("jpeg96", "JPEG q96"),
                     ("jpeg96_res256", "JPEG + 256 px")):
        rows.append((f"RIGID\n{lab}", f"rigid-dinov2-large_lam0.05__{reg}", ORANGE))
    vals = [(n, overall(k), c) for n, k, c in rows if overall(k)]
    if len(vals) < 2:
        return print("skip F6")
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    for i, (n, (a, lo, hi), c) in enumerate(vals):
        ax.bar(i, a, color=c, width=0.6)
        ax.errorbar(i, a, yerr=[[a - lo], [hi - a]], color=INK, capsize=2, lw=1)
        ax.text(i, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals)), [n for n, _, _ in vals], fontsize=7.5)
    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("AUC")
    ax.set_title("Q1: on raw files the benchmark is solvable without looking at pixels")
    save(fig, "F6_format_bias", "Metadata model: logistic regression on width, height, format, "
         "bytes per pixel, fitted on dev. All reals are JPEG; all fakes PNG.")


def f7_parity():
    f = RES / "parity" / "parity.csv"
    if not f.exists():
        return print("skip F7")
    d = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0))
    for ax, nm in zip(axes, ["C", "bias"]):
        x, y = d[f"{nm}_official"], d[f"{nm}_ours"]
        ax.errorbar(x, y, yerr=d[f"{nm}_se"], fmt="o", ms=3, color=BLUE, alpha=0.8, lw=0.8)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color=INK, ls="--", lw=0.8)
        ax.set_xlabel(f"{nm}: official script")
        ax.set_ylabel(f"{nm}: our reimplementation")
        ax.set_title(f"{nm}: r = {np.corrcoef(x, y)[0, 1]:.4f}")
    n_off = int(d.id.str.startswith("official/").sum())
    save(fig, "F7_parity", f"{len(d)} images ({len(d) - n_off} Tiny-GenImage + {n_off} official "
         "examples), s = 8, 3 repeats each, empty prompt; bars = combined MC standard error.")


def f8_mc():
    f = RES / "manifold-clip_iid_s32_empty_shared__raw__sub15" / "c3_auc_vs_s.csv"
    if not f.exists():
        return print("skip F8")
    d = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.fill_between(d.s, d.lo, d.hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(d.s, d.auc, "o-", color=BLUE, label="measured (i.i.d. directions)")
    ax.plot(d.s, d.auc_binormal_pred, "s--", color=INK, ms=4,
            label="predicted from two variances (binormal)")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("perturbations s (UNet calls per image)")
    ax.set_ylabel("AUC")
    ax.legend(fontsize=8, loc="lower right")
    sub = (f"{n_images('manifold-clip_iid_s32_empty_shared__raw__sub15')} test images, "
           "prefixes of one s = 32 run.")
    q3 = sorted(RES.glob("q3_antithetic__*.csv"))
    if q3:
        a = pd.read_csv(q3[0])
        sub += (f" Antithetic variance ratio: measured {a.ratio.median():.3f}, "
                f"predicted {a.pred_ratio.median():.3f}.")
    ax.set_title("C3/Q3: the Monte Carlo budget barely matters")
    save(fig, "F8_monte_carlo", sub)


if __name__ == "__main__":
    for f in (f1_reproduction, f2_nulls, f3_holdout, f4_trained_vs_zeroshot, f5_corruptions,
              f6_format, f7_parity, f8_mc):
        f()
