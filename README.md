# Authentic Idiocy v2

> **TL;DR.** We rebuilt the training-free AI-image detector from Brokman et al. (ICLR 2025).
> Our scores match the official code at r = 0.9988 (no systematic offset, though a strict 3-SE
> per-image gate formally fails). Across all **3,750 Tiny-GenImage test images** under `jpeg96`
> format control and **two diffusion backbones** (SD v1.4 and SD 2.0-base), swapping the
> pretrained UNet (**0.718** / **0.723** AUC) for an **all-zero UNet** (**0.762** / **0.777**),
> an **echo UNet** (**0.731** on SD v1.4), or **random-init UNets** (**0.774 ± 0.003** across
> 3 seeds on SD v1.4; **0.780** on SD 2.0-base) statistically significantly **beats** the real
> UNet in every single case. Direct CLIP cosine similarity to a single blank-latent decode
> `CLIP(VAE.decode(0))` alone reaches **0.763** (`jpeg96`), **0.773** (`raw`), and **0.781**
> (`jpeg96_res256`) AUC, and explains **r² = 0.784** of the real detector's score variance
> (`n = 3,750`, `jpeg96`). On 2024–26 generators (OpenFake holdout), the manifold detector
> inverts (AUC 0.310 pooled; 0.258 small reals, 0.401 large reals), while pooled holdout AUCs
> for RIGID and our trained probe are confounded by image size and collapse to near chance
> (~0.51–0.54) on size-matched large real photos.

**Can a detector spot AI-generated images without any training? This project rebuilds one
such detector from an ICLR 2025 paper, tests what the paper claims about it, and compares it
with a detector we trained ourselves.**

The paper is Brokman et al., "Manifold Induced Biases for Zero-shot and Few-shot Detection of
Generated Images" (ICLR 2025). *Zero-shot* means the detector never sees a labelled example:
it uses an existing image model (Stable Diffusion) as-is. *Few-shot* means it may also learn
from a handful of labelled examples.

What we did:

1. Reimplemented the paper's detector and checked it against the authors' official script.
2. Tested six of the paper's claims (C1–C6) on the Tiny-GenImage dataset.
3. Answered four follow-up questions (Q1–Q4) and ran a post-hoc audit (`notes/AUDIT.md`).
4. Trained CLIP linear-probe and LoRA detectors, and built a side-by-side Gradio demo app.

The original plan is in [`docs/DIRECTION.md`](docs/DIRECTION.md), and the full audit of
limitations and confounders is in [`notes/AUDIT.md`](notes/AUDIT.md).

## Key terms

- **AUC** (area under the ROC curve): the chance that the detector scores a random fake as
  more fake than a random real photo. 1.0 is perfect, 0.5 is a coin flip, and below 0.5 means
  the detector is pointing the wrong way.
- **95% CI** (confidence interval), written [low, high]: the range the true value probably
  lies in, estimated by bootstrapping the test images.
- **Generator**: the AI model that made a fake image (Midjourney, GLIDE, and so on).
- **Holdout set**: images from 10 newer generators (released 2024–26, from the OpenFake
  `core/test` split; 991 reals after removing 9 `train_pool` overlaps, 994 fakes). No detector
  was tuned on them.
- **CLIP** and **DINOv2**: large pretrained image models that map an image to an embedding
  vector, compared via cosine similarity (cos).

## Results

Every number here comes from the files in `results/`. The scripts `scripts/analyze.py` and
`scripts/mechanism.py` produce them from the stored detector scores, and
`scripts/make_figures.py` draws the figures. Unless stated otherwise, the main test set is the
Tiny-GenImage validation split: 7 generators (it has no SD1.4), 250 fakes per generator and
2,000 real photos (n = 3,750 test images).

### Headline

**On this benchmark, the paper's detector works, but not for the reason the paper gives.**

The detector relies on Stable Diffusion's *UNet*, the network that predicts the noise in an
image. The paper says the learned predictions carry the signal. Across the **full 3,750-image
Tiny-GenImage test set** under `jpeg96` format control (`s = 8`, empty caption, shared noise,
all `+1` orientation on `dev`), we replaced the UNet with null versions that know nothing about
natural images across **two independent backbones** (`results/crown_jewel/crown_jewel_summary.csv`):

| Backbone | UNet mode | Seed | AUC [95% CI] | Diff vs real [95% CI] |
|---|---|---:|---:|---:|
| **SD v1.4** | `real` (pretrained) | 0 | 0.718 [0.701, 0.734] | — |
| **SD v1.4** | `echo` (returns input noise) | 0 | **0.731** [0.715, 0.747] | **+0.013** [+0.008, +0.018] |
| **SD v1.4** | `zero` (all zeros) | 0 | **0.762** [0.746, 0.776] | **+0.044** [+0.035, +0.053] |
| **SD v1.4** | `random_init` (3 seeds) | 0 / 1 / 2 | **0.774 ± 0.003** (`0.777, 0.772, 0.774`) | **+0.057** (`+0.060, +0.054, +0.056`) |
| **SD 2.0-base** | `real` (pretrained) | 0 | 0.723 [0.707, 0.739] | — |
| **SD 2.0-base** | `zero` (all zeros) | 0 | **0.777** [0.761, 0.791] | **+0.053** [+0.046, +0.062] |
| **SD 2.0-base** | `random_init` | 0 | **0.780** [0.765, 0.794] | **+0.056** [+0.045, +0.067] |

Why? Because the implementation decodes tiny-timestep noise predictions through the VAE into
CLIP and weights the `bias` term by √512 (~92% of the score), the zero-UNet formula collapses
(zero-UNet `D` SD 0.0002, `κ` SD 0.00002) to a single fixed-anchor similarity:
`cos(CLIP(x), CLIP(VAE.decode(0)))`. Directly computing `e0 = CLIP(VAE.decode(0))` on GPU
(`results/crown_jewel/stage2_direct_anchor.csv`, `n = 3,750`) reproduces the zero-UNet bias at
**r = 0.9999**, reaches AUC **0.773** (`raw`), **0.763** (`jpeg96`), and **0.781**
(`jpeg96_res256`) — compared to 3 random isotropic CLIP unit vectors averaging **0.543** under
`jpeg96` (`0.499, 0.512, 0.620`; `0.496–0.683` across all regimes) — and explains
**r² = 0.784** of the real SD v1.4 detector's score variance across all 3,750 `jpeg96` test
images (`results/crown_jewel/stage2_mechanism_jpeg96_full.json`).

![crown jewel null-UNet and direct anchor](results/crown_jewel/F_crown_jewel.png)

**Holdout (2024–26 OpenFake generators): manifold inverts, and size confounds pooled AUCs.**
On the 10-generator OpenFake holdout (991 reals, 994 fakes), the manifold detector **inverts**
(AUC **0.310** [0.29, 0.33]), and this inversion persists across real-photo sizes (0.258 vs
small reals, 0.401 vs large reals). However, pooled holdout AUCs for the other detectors
(`probe-all8` 0.812, `RIGID-L` 0.773, `RIGID-B` 0.744) are **heavily confounded by image
size**: 62% of holdout reals are ≤640 px (n = 612), whereas fakes are mostly ≥1024 px. Aspect
ratio alone gets AUC **0.863**, and log pixel count gets **0.740** pooled (**0.9999** against
small reals). Stratified by real-photo size (`results/holdout_by_real_size.csv`):

| Detector | vs small reals (≤640 px, n = 612) | vs large reals (≥1024 px, n = 340) | Pooled (n = 991) | FPR on large reals (at 5% main thr) |
|---|---:|---:|---:|---:|
| `probe-all8` (`jpeg96`) | 0.973 | **0.511** | 0.812 | **90.0%** |
| `RIGID-L` (`raw`) | 0.894 | **0.536** | 0.773 | 35.0% |
| `RIGID-B` (`jpeg96`) | 0.857 | **0.522** | 0.744 | 33.2% |
| `manifold` (`raw`) | 0.258 | **0.401** | 0.310 | 7.6% |
| `log-pixels` only | 1.000 | 0.243 | 0.740 | — |

Against size-matched large reals (≥1024 px), none of the detectors beat chance cleanly, and
`probe-all8`'s 5% FPR threshold from Tiny-GenImage flags 90% of large real photos (35.5% of
all OpenFake reals), largely due to the 512-px centre crop before CLIP preprocessing.

![null models](results/figures/F2_null_models.png)
![holdout](results/figures/F3_holdout.png)

### The paper's claims

| # | What the paper claims | What we found | Verdict |
|---|---|---|---|
| C1 | Per-generator AUCs (Table 3; mean ≈ 0.80 on these 7 generators) | **0.739** [0.72, 0.75] on Tiny-GenImage (n = 3,750). Generator rank order is weakly aligned (Spearman 0.75, n = 7, p = 0.052); note the paper's GLIDE rows may come from a different split | partly |
| C2 | Beats other training-free detectors such as RIGID | RIGID-large gets **0.851** [0.84, 0.86] raw (+0.112 [0.094, 0.130]) and **0.833** at `jpeg96`. Caveat: we did not run a code-parity check against official RIGID (our per-generator RIGID ranks correlate at Spearman −0.79 with the paper) | refuted here |
| C3 | Number of random samples barely matters (4 vs 64) | On 210 test images (`sub15`): 4 samples 0.792, 32 samples 0.791; single-direction noise is only ~2% of between-image variance, so `s` barely moves AUC (wide CIs ~±0.06) | confirmed (low power) |
| C4 | Signal comes from what the UNet learned | Across all 3,750 `jpeg96` test images and two backbones (SD v1.4 & SD 2.0-base), `zero` (0.762 / 0.777), `echo` (0.731), and multi-seed `random_init` (0.774 ± 0.003 / 0.780) all beat the real UNet (0.718 / 0.723), and direct `CLIP(VAE.decode(0))` gets 0.763 (`r² = 0.784`) | **refuted here** |
| C5 | Survives JPEG compression and blur | On 420 test images (`jpeg96` base), worst drop is 0.024 (JPEG 50), vs 0.066 for RIGID at JPEG 75; CIs are ~±0.05 | confirmed (low power) |
| C6 | Combining it with a few labelled examples helps | Raw `probe-all8-1k` gets **0.944** (0.9435). Logistic fusion gets **0.944** (+0.0006 [−0.0003, 0.0015], no gain). RF fusion gets **0.934** (−0.009 vs raw probe). Protocol also used ~3,000 fusion labels vs 1,000 in the paper | **refuted here** |

"Refuted here" means refuted on this dataset with this setup, not refuted in general.

![reproduction](results/figures/F1_reproduction.png)

### Four follow-up questions

**Q1. Can file format alone give fakes away?** Yes, completely on raw files. In Tiny-GenImage
every real photo is a JPEG and every fake is a PNG, and each generator outputs its own image
size. A logistic regression seeing only width, height, format and bytes per pixel gets
**AUC 1.000** on every generator. Re-saving every image as JPEG q=96 (`jpeg96`) or resizing to
256 px (`jpeg96_res256`) **reduces** (but does not completely remove: reals are JPEG-encoded
twice vs fakes once, and sizes still differ) this bias. RIGID moves from 0.851 (`raw`) to
0.833 (`jpeg96`) to 0.812 (`jpeg96_res256`); the full-test-set manifold detector moves from
0.739 (`raw`, BLIP) to 0.718 (`jpeg96`, empty; 0.735–0.743 on `sub30`).

**Q2. Which part of the formula does the work?** The formula adds three terms: a *bias* term
(how the predicted noise lines up with the image in CLIP space), a *curvature* term κ, and a
*norm* term D. On 420 test images, the bias term alone (AUC 0.775) beats the full formula
(0.764). κ is weakest (0.65) and points opposite to the sign the formula gives it. LLaVA
captions give the same AUC as an empty caption (0.764 vs 0.764).

**Q3. Can we predict how many random samples are needed?** Averaging over random directions on
the latent sphere is a Monte Carlo estimate. Because single-direction noise is only 1.8–2.1%
of between-image variance, a binormal model predicts nearly flat AUC across `s` (in-sample).
For antithetic sampling (`sub15`), the median predicted variance ratio was **0.961** vs
**0.940** measured across all 420 `dev + test` images (~2% median gap), and **0.957** vs
**0.907** on the 210 test images alone (~5.3% gap, still within the pre-registered 10%
tolerance, though both share the same data and per-image ratios range from 0.27 to 2.29).

**Q4. When does a trained detector beat a zero-shot one on new generators?** All comparisons
below are in the same `jpeg96` regime:

- Trained on SD1.5 only, a frozen-CLIP linear probe reaches mean unseen AUC **0.764** at full
  data (2,000 fakes), matching the `jpeg96` manifold detector (0.755 on `sub30`) but remaining
  below `jpeg96` RIGID-large (**0.861** on the 6 unseen generators).
- LoRA fine-tuning on SD1.5 matches the probe at full data (unseen mean **0.759** over 3 seeds)
  and beats the probe in-distribution when trained on all 7 generators (**0.991** vs **0.978**;
  note the label `all8` reflects the 7 generators present in Tiny-GenImage). At small n (32,
  128), LoRA got 0.50–0.54, but those runs used 1 seed and as few as 10 optimiser steps, so
  that gap may be undertraining.
- On the 2024–26 OpenFake holdout, the multi-generator probe (`probe-all8`) does **not** beat
  chance once real-photo size is matched (0.511 on ≥1024 px reals; see Headline).

![trained vs zero-shot](results/figures/F4_trained_vs_zeroshot.png)

### Does our code match the official code?

We ran both on **50 images** (46 from Tiny-GenImage plus the 4 examples from the official
repository), 3 repeats each, empty caption, s = 8. The two sets of scores correlate at
**r = 0.9988** with **no systematic offset**:

- mean difference per image is +0.0004 for C and 0.0000 for bias;
- ours is higher on 46–56% of images.

Before running, we set a strict pass rule: at least 90% of images must agree within 3 standard
errors (SE). D and κ pass (100% and 96%), while C and bias fail (78%; mean |t| = 1.83 for C
and 2.05 for bias, vs ~1.0 and 96% within 3 SE expected by simulation under zero difference).
There is therefore a small, unexplained, non-systematic per-image difference (SD ≈ 0.005, about
5% of the between-image SD). Copying the official resizing changes little (80% and 84%), and
CLIP preprocessing is identical (cosine 1.0000). The strict gate formally fails, and we report
that openly.

### Limits

- Tiny-GenImage only (7 generators, no SD1.4) for the main benchmark, plus OpenFake (10 newer 2024–26 generators) for holdout.
- Secondary ablations (`sub30` raw/LLaVA/perturbation) use **420 test images**, Monte Carlo (`sub15`) uses **210**, and orthogonal (`sub8`) uses **112**; the core null-UNet, direct-anchor, and SD 2.0-base results all use the **full 3,750-image test set** under `jpeg96`.
- The main run uses one shared set of random directions across images.
- `SD v1.4 random_init` seed 2 and the three `SD 2.0-base` runs used the fused GPU bicubic + fp16 CLIP path (`_decode_and_clip`, commit `39c60d8`); `SD v1.4 random_init` seed 2 (`0.774`) matches pre-`39c60d8` seeds 0 and 1 (`0.777, 0.772`) within 0.003 AUC.

## The three detectors

| Detector | How it works | Trained? |
|---|---|---|
| **Manifold criterion** (`detectors/manifold.py`), the paper's | Encode image into SD v1.4 latent space, nudge in random directions on a sphere of radius √d (d = 16,384), decode UNet predicted noise and added noise, embed with CLIP. Combine: C = 1 + (√512·bias − D + κ)/(√512 + 2) | no |
| **RIGID** (`detectors/rigid.py`) | Add Gaussian noise and measure DINOv2 embedding shift: 1 − cos(DINOv2(x), DINOv2(x + 0.05ε)) | no |
| **Trained** (`detectors/trained.py`), ours | CLIP ViT-L/14 with a linear layer on top: frozen probe or LoRA fine-tune | **yes** (`train/`) |

Thresholds are calibrated for 5% FPR on Tiny-GenImage real photos (`calib`), and score
directions are fixed on `dev` (never `test`). Note that the 5% Tiny-GenImage calibration does
**not** transfer to large real photos (≥1024 px), where `probe-all8` flags 90% of reals; the
demo app warns on large images until a resize-first probe is trained and recalibrated.

## Generalizing Beyond One Paper: Theory & Null-Operator Audit Suite

To turn this single-paper refutation into a general framework for the entire class of training-free diffusion and reconstruction detectors (**"Sanity Checks for Training-Free Diffusion Detectors"**), this repository now includes:

1. **Complete, Assumption-Explicit Mathematical Theory ([`docs/THEORY.md`](docs/THEORY.md) & [`scripts/verify_theory.py`](scripts/verify_theory.py)):**
   - **Lemma 1.1, Prop. 1.2 & Theorem 1 (Blank-Anchor Collapse & Off-Manifold Sign Reversal):** Proves non-homogeneity ($\Phi(0) = e_0 \neq 0$) breaks Green's identity, proves off-manifold restoring forces invert **all 6/6** UNet term increments across SD v1.4 & SD 2.0-base ($\mathrm{AUC} \in [0.393, 0.426]$), and predicts the real-world AUROC degradation to within **0.0038** (`-0.0400` vs `-0.0438` on SD v1.4) and **0.0017** (`-0.0518` vs `-0.0534` on SD 2.0-base) across all 3,750 photographs.
   - **Theorems 2A & 2B (Distribution-Free Nonlinear & Hanson–Wright Spectral Inversion):** Proves distribution-free nonlinear $\varepsilon$-tube and Cantelli direction-inversion bounds (zero linearity or Gaussianity assumed) plus sub-Gaussian Hanson–Wright exponential tail collapse across eras.
   - **Lemma 3.1 & Theorem 3 (Exact Finite-Radius Ball-Averaged Score Geometry & Typical-Set Obstruction):** Proves via Gauss–Green that our dimension-normalized **Spherical Antithetic Hutchinson-Laplacian** is **strictly unbiased at every finite radius $\rho > 0$** (including the exact in-distribution DDPM training shell $\rho = \sigma_t$, zero truncation error!) while cutting variance from $O(\rho^{-2})$ to the exact closed-form constant $\frac{2}{s d(d+2)\sigma_t^2}\|J_\epsilon^{\mathrm{sym}} - \frac{\mathrm{tr}\,J_\epsilon}{d}I_d\|_F^2$ (`36,419×` reduction at $\rho=0.01$; `7.8×` below Gaussian Hutchinson), and proves the **Typical-Set Obstruction** for exact diffusion ELBOs.
   - **Theorem 4 (Minimax Optimality of Real-Only Null-Residualization $S_\perp$):** Proves one-class identifiability from real calibration photos alone (unlike biased unsupervised test-mixture whitening) and proves $S_\perp^*$ is the **unique minimax-optimal shift-invariant linear score** under adversarial generator-era confounder shifts, with $O(\sqrt{p/n_{\mathrm{cal}}})$ finite-sample concentration.
2. **Leak-Free, Selection-Bias-Free 4-Axis Audit Framework ([`src/authidiocy/audit.py`](src/authidiocy/audit.py) & [`scripts/run_audit_scorecard.py`](scripts/run_audit_scorecard.py)):**
   Enforces strict `calib` / `dev` / `test` disjointness (with 5-fold cross-fitted fallback), `dev`-selected null comparisons (zero post-hoc max-over-$K$ selection bias), and **Holm–Bonferroni** step-down adjusted $p$-values ($p_{\mathrm{Holm}} = 3.7 \times 10^{-31}$ on SD v1.4; $6.7 \times 10^{-39}$ on SD 2.0-base). Full scorecard: [`results/audit_scorecard/audit_scorecard.md`](results/audit_scorecard/audit_scorecard.md).
3. **Multi-Detector Null-Operator Suite & Colab A100 Notebook:**
   - [`src/authidiocy/detectors/aeroblade.py`](src/authidiocy/detectors/aeroblade.py): AEROBLADE (CVPR 2024) & DID (2026) vs `random_init_vae`, `gaussian_blur`, `bicubic_8x`, `jpeg_roundtrip`.
   - [`src/authidiocy/detectors/dire_step.py`](src/authidiocy/detectors/dire_step.py): Single-step DIRE / LaRE² reconstruction vs `vae_only`, `zero`, `random_init` UNet.
   - [`src/authidiocy/detectors/exact_score.py`](src/authidiocy/detectors/exact_score.py): Exact Latent Antithetic Hutchinson-Laplacian & multi-scale DSM/ELBO vs `zero`, `random_init` UNet.
   - [`notebooks/colab_sanity_checks_suite.ipynb`](notebooks/colab_sanity_checks_suite.ipynb): One-click Colab A100/L4 notebook with GitHub auto-checkpointing to populate the remaining GPU rows of the audit scorecard.
   - [`paper/ICLR_SUBMISSION_DRAFT.md`](paper/ICLR_SUBMISSION_DRAFT.md): Full paper outline and draft.

## Reproduce

**Rebuild all tables and figures from the stored scores (CPU only, a few minutes):**

```bash
bash scripts/reproduce_tables.sh
python scripts/check_results.py
python scripts/verify_theory.py
python scripts/run_audit_scorecard.py
```

GitHub Actions (`.github/workflows/ci.yml`) runs the unit tests and this rebuild on every
push, failing if regenerated tables differ from the committed ones.

**Run locally:**

```bash
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -e ".[gpu,app,dev]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts/make_manifests.py
.venv\Scripts\python scripts/analyze.py metadata
```

**GPU experiments (Kaggle / Colab):**

- `kaggle/run_pipeline.py` lists the original Kaggle T4 pipeline.
- `notebooks/authentic_idiocy_v2.ipynb` wraps the full pipeline for Colab / Kaggle.
- `notebooks/colab_audit_followups.ipynb` is a self-contained Colab GPU notebook (A100 / L4)
  for the full-test-set crown-jewel verification suite (n = 3,750 under `jpeg96` across `real`,
  `zero`, `echo`, and multi-seed `random_init`, direct `VAE.decode(0)` anchor verification across
  all 3 regimes, and a second SD 2.0-base backbone, with GitHub auto-checkpointing to `colab-results`).

## App

```bash
.venv\Scripts\python app/gradio_app.py
```

Upload an image to inspect all three detectors side by side with their calibrated thresholds
and per-generator track records. Because `probe-all8` was trained with a 512-px centre crop on
Tiny-GenImage, it over-flags high-resolution real photos (≥1024 px); the app displays a
warning for large images.

## Licences and rules

Code: MIT. Data: Tiny-GenImage (CC BY-NC-SA 4.0) and OpenFake (CC BY-NC 4.0), so the project
and trained weights are non-commercial. The repository stores image ids and hashes only, never
the images. The official Brokman et al. script has no licence; it is downloaded at run time
outside this repository, used only for the parity check, and never copied.
