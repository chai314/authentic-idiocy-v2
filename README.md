# Authentic Idiocy v2

> **TL;DR.** We rebuilt the training-free AI-image detector from Brokman et al. (ICLR 2025).
> Our scores match the official code at r = 0.9988 (no systematic offset, though a strict 3-SE
> per-image gate formally fails). On the full Tiny-GenImage test set (n = 3,750), the detector
> gets AUC 0.739 — below the paper's ~0.80 and behind RIGID (0.851). On a 420-image ablation
> subset, swapping Stable Diffusion's UNet for zeros or random weights raises AUC from 0.764 to
> 0.796 (zero) and 0.830 (random, single raw seed); the zero-UNet result holds under format
> control (0.773 vs 0.735 at jpeg96). One CLIP similarity to a fixed VAE decoding explains
> r² = 0.76 of the variance in the real detector's scores. On 2024–26 generators (OpenFake
> holdout), the manifold detector inverts (AUC 0.310 pooled; 0.258 small reals, 0.401 large
> reals), while pooled holdout AUCs for RIGID and our trained probe are confounded by image
> size and collapse to near chance (~0.51–0.54) on size-matched large real photos.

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
image. The paper says the learned predictions carry the signal. On a 420-image test subset
(`sub30`, raw files, s = 8, empty caption), we replaced the UNet with null versions that know
nothing about natural images:

- a **zero UNet** that always outputs zero: AUC **0.796** [0.75, 0.84] vs **0.764** [0.72, 0.81]
  for the real UNet (+0.033 [0.006, 0.056]);
- an **echo UNet** that returns the injected noise: AUC **0.776** [0.73, 0.82]
  (+0.012 [−0.002, 0.026], matching the real UNet);
- a **random-init UNet** with untrained weights (one seed, raw files): AUC **0.830** [0.79, 0.87]
  (+0.066 [0.039, 0.094] over the real UNet, with gains coming mostly from ADM and Midjourney).

Why? With the zero UNet, the paper's formula reduces (up to a small noise term from κ, SD 0.003;
D SD 0) to a single number: how similar the image looks to one fixed image in CLIP space. That
fixed image is what Stable Diffusion's VAE decoder outputs for an all-zero latent,
`cos(CLIP(x), CLIP(VAE.decode(0)))`. This single similarity explains **r² = 0.76** of the
variance of the real detector's **scores** across images (this is score variance explained, not
a share of detection ability).

The zero-UNet result survives format control: recovering `e0 = CLIP(VAE.decode(0))` from stored
scores (held-out correlation 0.9997) gives AUC **0.773** vs **0.735** for the real UNet on the
420-image test set at `jpeg96` (+0.038 [0.013, 0.063]), **0.785** vs **0.743** at
`jpeg96_res256` (+0.042 [0.017, 0.066]), and **0.763** [0.748, 0.777] across all 3,750 test
images at `jpeg96`. Multi-seed random-init UNet under `jpeg96` is queued in
`notebooks/colab_audit_followups.ipynb`.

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
| C4 | Signal comes from what the UNet learned | On 420 test images, zero UNet (0.796) and random-init UNet (0.830, 1 raw seed) beat the real UNet (0.764); zero UNet also beats real under `jpeg96` (0.773 vs 0.735) | refuted here |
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
0.833 (`jpeg96`) to 0.812 (`jpeg96_res256`); the manifold detector stays around 0.74.

**Q2. Which part of the formula does the work?** The formula adds three terms: a *bias* term
(how the predicted noise lines up with the image in CLIP space), a *curvature* term κ, and a
*norm* term D. On 420 test images, the bias term alone (AUC 0.775) beats the full formula
(0.764). κ is weakest (0.65) and points opposite to the sign the formula gives it. LLaVA
captions give the same AUC as an empty caption (0.764 vs 0.764).

**Q3. Can we predict how many random samples are needed?** Averaging over random directions on
the latent sphere is a Monte Carlo estimate. Because single-direction noise is only 1.8–2.1%
of between-image variance, a binormal model predicts nearly flat AUC across `s` (in-sample).
For antithetic sampling (`sub15`, 210 test images), the median predicted variance ratio was
**0.961** vs **0.940** measured (~2% median gap, within the pre-registered 10% tolerance,
though both share the same data and per-image ratios range from 0.27 to 2.29).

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

- Tiny-GenImage only (7 generators, no SD1.4).
- Ablations (`sub30`) use **420 test images**, Monte Carlo (`sub15`) uses **210**, and
  orthogonal (`sub8`) uses **112**, so their CIs are wider (~±0.05 to ±0.07).
- `random_init` UNet was run with 1 seed on raw files only; full-test-set (n = 3,750)
  multi-seed `jpeg96` runs, direct `VAE.decode(0)` anchor checks, and a second SD 2.0-base
  backbone are staged in `notebooks/colab_audit_followups.ipynb`.
- The main run uses one shared set of random directions across images.
- Stable Diffusion 2 swap was planned but not run (compute budget).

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

## Reproduce

**Rebuild all tables and figures from the stored scores (CPU only, a few minutes):**

```bash
bash scripts/reproduce_tables.sh
python scripts/check_results.py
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
