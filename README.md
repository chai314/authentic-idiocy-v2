# Authentic Idiocy v2

> **TL;DR.** We rebuilt the training-free AI-image detector from Brokman et al. (ICLR 2025).
> Our scores match the official code at r = 0.999. On Tiny-GenImage it works (AUC 0.74), but
> not for the reason the paper gives. Swap Stable Diffusion's UNet for zeros or random weights
> and it gets *better* (0.83). Most of its signal (r² = 0.76) is one CLIP similarity to a fixed
> image. On 2024–26 generators it flips (AUC 0.31). Our trained CLIP probe does best there
> (0.81) and powers the demo app. Every number is rebuilt from stored scores by CI on each push.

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
3. Answered four small follow-up questions (Q1–Q4).
4. Trained our own detector. It is the default model in the demo app.

The original plan is in [`docs/DIRECTION.md`](docs/DIRECTION.md).

## Key terms

- **AUC** (area under the ROC curve): the chance that the detector scores a random fake as
  more fake than a random real photo. 1.0 is perfect, 0.5 is a coin flip, and below 0.5 means
  the detector is pointing the wrong way.
- **95% CI** (confidence interval), written [low, high]: the range the true value probably
  lies in. We get it by *bootstrapping*: resampling the test images many times and
  recomputing the number each time.
- **Generator**: the AI model that made a fake image (Midjourney, GLIDE, and so on).
- **Holdout set**: images from 10 newer generators (released 2024–26, from the OpenFake
  dataset). No detector was tuned on them, so they test how well a detector handles models
  it has never met.
- **CLIP** and **DINOv2**: large pretrained image models. Each turns an image into a vector
  (an *embedding*). Similar images get vectors that point in similar directions, which we
  measure with *cosine similarity* (cos).

## Results

Every number here comes from the files in `results/`. The scripts `scripts/analyze.py` and
`scripts/mechanism.py` produce them from the stored detector scores, and
`scripts/make_figures.py` draws the figures. Unless stated otherwise, the test set is the
Tiny-GenImage validation split: 7 generators (it has no SD1.4), 250 fakes per generator and
2,000 real photos.

### Headline

**On this benchmark, the paper's detector works, but not for the reason the paper gives.**

The detector relies on Stable Diffusion's *UNet*, the network that predicts the noise in an
image. The paper says the learned predictions carry the signal. We replaced the UNet with
two "null" versions that know nothing about images:

- a UNet that always outputs zero,
- a UNet with random, untrained weights.

Detection got *better*, not worse: AUC went from 0.764 (real UNet) to 0.796 (zero) and
**0.830** (random). The random UNet beats the real one by +0.066 [0.039, 0.094].

Why? With the zero UNet, the paper's formula collapses to a single number: how similar the
image looks to one fixed image to CLIP. That fixed image is what Stable Diffusion's decoder
(the *VAE*) outputs for an all-zero input. In symbols, cos(CLIP(x), CLIP(VAE.decode(0))).
This one number explains **r² = 0.76** of the variation in the real detector's scores
(r² is the share of variation explained; 1.0 would mean it explains everything).

On the 2024–26 holdout generators the detector **flips**: AUC 0.31, so in 69% of
fake–real pairs it rates the fake as the more real-looking one. Two other detectors hold up there: RIGID (0.77) and our trained
probe (0.81).

![null models](results/figures/F2_null_models.png)
![holdout](results/figures/F3_holdout.png)

### The paper's claims

| # | What the paper claims | What we found | Verdict |
|---|---|---|---|
| C1 | Its per-generator AUCs (Table 3; mean ≈ 0.80 on these 7 generators) | **0.739** [0.72, 0.75]. The order of easy-to-hard generators matches the paper (Spearman rank correlation 0.75) | partly |
| C2 | It beats other training-free detectors, such as RIGID | RIGID gets **0.851**, better by 0.112 [0.094, 0.130]. The paper reports RIGID at 0.05 on GLIDE; we get 0.96 | refuted here |
| C3 | The number of random samples barely matters (4 vs 64) | 4 samples: 0.792. 32 samples: 0.791. All three sampling schemes give about 0.79. A simple statistical model predicts these values (0.78), inside the CI at every sample count | confirmed |
| C4 | The signal comes from what the UNet learned | Untrained UNets do as well or better (see Headline) | refuted here |
| C5 | It survives JPEG compression and blur | Worst drop is 0.024 (JPEG quality 50). RIGID drops 0.066 at quality 75 | confirmed |
| C6 | Combining it with a few labelled examples helps | +0.006 [0.003, 0.010] on generators seen in training. On generators left out of training, the gain is mostly indistinguishable from 0 | technically, barely |

"Refuted here" means refuted on this dataset with this setup, not refuted in general.

![reproduction](results/figures/F1_reproduction.png)

### Four small questions

**Q1. Can file format alone give fakes away?** Yes, completely. In this dataset every real
photo is a JPEG and every fake is a PNG, and each generator outputs its own image size. A
simple classifier (logistic regression) that sees only width, height, format and bytes per
pixel gets **AUC 1.000** on every generator. So we also re-save every image the same way
before testing. That moves RIGID from 0.851 (original files) to 0.833 (all re-saved as JPEG
quality 96) to 0.812 (also resized to 256 px). The paper's detector stays at about 0.74 in
all three settings.

**Q2. Which part of the formula does the work?** The formula adds three terms:

- a *bias* term (how the predicted noise lines up with the image in CLIP space),
- a *curvature* term κ,
- a *norm* term D (the length of an embedding vector).

The bias term alone (AUC 0.775) beats the full formula (0.764). κ is the weakest (0.65),
and it works in the opposite direction to the sign the formula gives it. Image captions
from LLaVA (a vision-language model, as in the paper) give the same AUC as an empty
caption (0.764 vs 0.764).

**Q3. Can we predict how many random samples are needed?** The detector averages over
random directions in Stable Diffusion's *latent space* (its compressed internal image
representation). This is a *Monte Carlo* estimate: more samples, less noise. A *binormal*
model treats real and fake scores as two bell curves. If it knows how much scores vary
between images and within one image, it predicts AUC for any sample count. *Antithetic*
sampling pairs each direction with its opposite to cancel noise. Our formula predicted it
would shrink the variance to **0.961** of plain sampling; we measured **0.940**, a gap of
about 2%.

**Q4. When does a trained detector beat a zero-shot one on new generators?** Our trained
detector is a *linear probe*: CLIP stays frozen, and we train only a single linear layer on
its embeddings.

- Trained on SD1.5 images only, the probe needs about 2,000 labelled fakes to match the
  zero-shot detector (0.75) on the 6 generators it never saw. It never reaches RIGID (0.87).
- *LoRA* fine-tuning (training small add-on weights inside CLIP itself) does worse with
  little data: 0.50 with 32 fakes, 0.54 with 128.
- Trained on all generators, the probe reaches 0.978 on those generators and **0.814 on
  the 2024–26 holdout**, the best of all detectors there.

![trained vs zero-shot](results/figures/F4_trained_vs_zeroshot.png)

### Does our code match the official code?

We ran both on 54 images: 50 of ours plus the 4 examples from the official repository. Each
image was run 3 times, with an empty caption and 8 samples. The two sets of scores correlate
at **r = 0.9988**, with **no systematic offset**:

- the mean difference per image is +0.0004 for the final score and 0.0000 for the bias term;
- ours is the higher one on 46–56% of images, which is close to a coin flip.

Before running, we set a strict pass rule: at least 90% of images must agree within 3
*standard errors* (SE: the expected random wobble of each score). D and κ pass (100% and
96%). The final score and the bias term do not (78%). Their typical gap is about 1.9 SE, which
suggests 3 repeats underestimate each image's noise rather than a real difference in code.
Copying the official image resizing exactly changes little (80% and 84%). CLIP's own image
preprocessing is identical (embedding cosine 1.0000). The strict test therefore formally
fails, and we report that instead of loosening the rule afterwards.

### Limits

- Only Tiny-GenImage (7 generators, no SD1.4). The paper tests on more.
- Each ablation (a run with one part changed) uses 840 images, so its CIs are wider.
- The main run uses one shared set of random directions for all images. Each image's score
  still has the same expected value.
- We planned to swap in Stable Diffusion 2 as the base model, but did not run it (compute
  budget).

## The three detectors

| Detector | How it works | Trained? |
|---|---|---|
| **Manifold criterion** (`detectors/manifold.py`), the paper's | Encode the image into Stable Diffusion v1.4's latent space. Nudge it in random directions on a sphere of radius √d (d = 16,384, the latent's size). Decode both the UNet's predicted noise and the added noise, and embed them with CLIP. Combine three terms: C = 1 + (√512·bias − D + κ)/(√512 + 2) | no |
| **RIGID** (`detectors/rigid.py`) | Add a little noise to the image and see how much DINOv2's embedding moves: 1 − cos(DINOv2(x), DINOv2(x + 0.05ε)). Real photos tend to move less | no |
| **Trained** (`detectors/trained.py`), ours | CLIP ViT-L/14 with a linear layer on top: either a frozen probe or a LoRA fine-tune | **yes** (`train/`) |

How each detector decides "fake": its threshold is set so that only 5% of real photos are
wrongly flagged (a 5% *false positive rate*), using a separate set of real photos (`calib`).
Whether a high score means "fake" or "real" comes from the method itself or from a separate
`dev` set, never from the test set.

## Reproduce

**Rebuild all tables and figures from the stored scores (CPU only, a few minutes):**

```bash
bash scripts/reproduce_tables.sh
```

GitHub Actions (`.github/workflows/ci.yml`) runs the unit tests and this rebuild on every
push, then offers the tables and figures as a download.

**Run everything from scratch:**

```bash
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -e ".[gpu,app,dev]"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python scripts/make_manifests.py
.venv\Scripts\python scripts/analyze.py metadata
```

The GPU work runs on Kaggle (two T4 GPUs working in parallel). You can launch all of it from
here:

```bash
.venv\Scripts\python kaggle/push.py --user <kaggle-username> --smoke
.venv\Scripts\python kaggle/push.py --user <kaggle-username> --session 1
.venv\Scripts\kaggle kernels output <kaggle-username>/authidiocy-v2-run1 -p kaggle_out/run1
```

`kaggle/run_pipeline.py` lists every experiment. The two parallel jobs save scores as they
go and pick up where they stopped. Each new session reuses the outputs of the earlier ones.
`notebooks/authentic_idiocy_v2.ipynb` runs the same steps by hand in Colab.

## App

```bash
.venv\Scripts\python app/gradio_app.py
```

Upload an image and the app shows all three detectors side by side. Each one gives its
verdict and its measured AUC on every generator, including the 2024–26 holdout. The app does
not merge the three into one answer. When they disagree, it says so.

## Licences and rules

Code: MIT. Data: Tiny-GenImage (CC BY-NC-SA 4.0) and OpenFake (CC BY-NC 4.0), so the project
is non-commercial. The repository stores image ids and hashes only, never the images. The
official Brokman et al. script has no licence. It is downloaded at run time outside this
repository, used only for the comparison above, and never copied.

## AI-use statement

The code in this repository was written with AI coding agents (Claude) under my direction. I
chose the paper, the claims and the questions, ran and supervised the GPU experiments, checked
every reported number against `results/`, and wrote the interpretation; the derivations in the
report are my own. Any venue submission will carry this disclosure.
