# Submission Guide: Zenodo DOI + TMLR (OpenReview)

Everything is built and verified. Follow these 3 steps in order.

---

## Step 1: Mint Your Zenodo DOI Today (5 minutes)

You have **two ways** to upload to Zenodo (Option A is fastest and auto-syncs with GitHub):

### Option A (Recommended — GitHub ↔ Zenodo Auto-Sync)
1. Go to [https://zenodo.org](https://zenodo.org) → Log in with GitHub.
2. Go to **Account → GitHub** (`https://zenodo.org/account/settings/github/`) and toggle **ON** for `chai314/authentic-idiocy-v2`.
3. On GitHub (`https://github.com/chai314/authentic-idiocy-v2/releases/new`):
   - **Tag:** `v2.0.0`
   - **Release title:** `v2.0.0 — Sanity Checks for Training-Free Diffusion Detectors (TMLR Preprint & 11-Detector GPU Audit)`
   - Click **Publish release**.
4. Zenodo automatically mints your permanent DOI within ~2 minutes using `.zenodo.json`!
   *(Tip: before publishing the release, edit `CITATION.cff` or edit the Zenodo record's "Creators" field to add your full name and ORCID.)*

### Option B (Direct Manual Upload to Zenodo)
If you prefer uploading the ZIP directly at `https://zenodo.org/uploads/new`, upload **`dist/authentic-idiocy-v2-v2.0.0-zenodo.zip`** (built from `git archive` + compiled `main.pdf`) and copy-paste these exact fields:

- **Resource type:** `Software` (or `Publication → Preprint` if uploading `paper/tmlr/main.pdf` alone)
- **Title:** `Sanity Checks for Training-Free Diffusion Detectors: Null-Operator Auditing, Spectral Confounding, and Exact Score Geometry`
- **Publication date:** `2026-12-15`
- **Creators:** *Your Full Name* (Affiliation: *Independent Researcher* or your institution; optional ORCID)
- **Description:**
  > Reproducible code, mathematical proofs (`docs/THEORY.md`), 15 GPU score stores (Tiny-GenImage `jpeg96` n=3,750 and 2024–2026 OpenFake n=1,985 across 10 modern generators), and TMLR manuscript for *Sanity Checks for Training-Free Diffusion Detectors: Null-Operator Auditing, Spectral Confounding, and Exact Score Geometry*. Audits 11 detectors (Brokman et al. ICLR 2025 on SD v1.4 and SD 2.0-base, single-step pixel DIRE, latent LaRE²-Step, AEROBLADE CVPR 2024, DID 2026, RIGID DINOv2-Large/Base, CLIP Linear Probe, and ExactScore Spherical Antithetic Hutchinson-Laplacian & DSM/ELBO) against structure-matched null operators with automated verification (210/210 result files verified to 1e-6).
- **License:** `MIT License`
- **Version:** `2.0.0`
- **Keywords:** `AI-generated image detection`, `diffusion models`, `null-operator auditing`, `score geometry`, `conformal calibration`, `media forensics`

*(Note: For a **preprint PDF** with your name on it, open `paper/tmlr/main.tex`, change `\usepackage{tmlr}` to `\usepackage[preprint]{tmlr}`, put your real name/email in `\author{...}`, and recompile. Keep `\usepackage{tmlr}` anonymous for OpenReview!)*

---

## Step 2: Create Your OpenReview Profile NOW (Before Jan 4, 2027)

1. Go to [https://openreview.net/signup](https://openreview.net/signup).
2. If you do not have an institutional `.edu` / university email, OpenReview manually moderates new accounts (which can take **1–2 weeks**). Register **today** so your account is active before TMLR reopens on **January 4, 2027**.
3. Fill in your profile (Name, Emails, GitHub/Homepage, Affiliation).

---

## Step 3: Submit to TMLR on OpenReview (Opens January 4, 2027)

Go to [https://openreview.net/group?id=TMLR](https://openreview.net/group?id=TMLR) → **Submit** and copy-paste each field below:

- **Title:**
  `Sanity Checks for Training-Free Diffusion Detectors: Null-Operator Auditing, Spectral Confounding, and Exact Score Geometry`

- **Authors:** *Select your OpenReview profile* (do NOT list any AI tool as an author).

- **PDF:** Upload **`paper/tmlr/main.pdf`** (already compiled in **double-blind anonymous** `\usepackage{tmlr}` format — zero author names, zero GitHub links inside the PDF).

- **Abstract:**
  > Training-free AI-generated image detectors claim zero-shot generalization across unseen generators by probing geometric invariants of pretrained diffusion models, autoencoders, or vision foundation models—such as score-manifold curvature (Brokman et al., 2025), autoencoder reconstruction error (Ricker et al., 2024; DID Authors, 2026), diffusion reconstruction error (Wang et al., 2023; Luo et al., 2024), or perturbation sensitivity (He et al., 2024). Drawing inspiration from sanity checks for saliency maps (Adebayo et al., 2018), we introduce a four-axis Null-Operator and Confounder Audit Suite with strict split hygiene (calib/dev/test disjointness, dev-selected null comparisons, and Holm–Bonferroni family-wise error control) and apply it to 11 detectors across all 3,750 format-controlled (jpeg96) Tiny-GenImage test images and 1,985 images spanning 10 modern 2024–2026 OpenFake generators under size-matched (>=1024 px) real controls. Our audit cleanly separates spurious shortcuts from genuine mechanisms and predicts out-of-distribution (OOD) generalization: both Brokman et al. (SD v1.4 and SD 2.0-base) and single-step pixel-space DIRE fail the mechanism audit (Grade F; null operators beat the pretrained UNet with p_Holm <= 3.7e-31 and R^2_null >= 0.834) and collapse to 0.401 and 0.502 on OpenFake. Conversely, AEROBLADE (0.904) and DID (0.913) pass overall (Grade A) via matched-VAE fingerprinting while losing to a zero-parameter Gaussian blur on 4/4 unseen decoders (Theorems 2–3), and exact latent score geometry (LaRE^2-Step: 0.729; our finite-radius Spherical Antithetic Hutchinson-Laplacian ExactScore, Theorem 4: 0.719; DSM/ELBO: 0.710) ranks #1–#3 across 10/10 modern OpenFake generators with ~5% OOD FPR. Finally, real-only null-residualization with Mondrian split-conformal calibration (Theorem 5) reduces OpenFake large-real FPR from 89.6%->4.3% and 34.7%->5.3% while lifting size-matched AUROC by up to +0.098 using zero fake images.

- **TL;DR (1 sentence):**
  `We introduce a four-axis null-operator audit suite and exact score-geometry theory across 11 AI-image detectors, showing that audit-failing diffusion detectors collapse on 2024–2026 generators while exact latent score geometry ranks #1–#3 OOD.`

- **Keywords:**
  `AI-generated image detection, diffusion models, null-operator auditing, score geometry, Hutchinson estimator, conformal prediction, reproducibility`

- **Suggested Action Editors (pick 3 from the dropdown matching these research areas — check live OpenReview list on Jan 4):**
  - Look for TMLR Action Editors specializing in *generative models / diffusion / computer vision / trustworthy ML*, for example: **Enzo Tartaglione** (Télécom Paris — multimedia, debiasing, deep learning), **Pin-Yu Chen** (IBM — adversarial/trustworthy ML, vision), **Arnaud Doucet** (Google DeepMind — diffusion/score models), **Laurent Dinh** (Apple — generative models), **Matthew Blaschko** (KU Leuven — computer vision / statistical ML).

- **Code / Supplementary Material:**
  - During double-blind review, either upload a ZIP of the anonymized repo (without `.git/` or author handles) in the Supplementary Material field, or state that full code and all 15 GPU score stores will be released upon acceptance. *(Do NOT paste your non-anonymous GitHub URL or Zenodo link into the blind PDF or form!)*

- **Certifications to check (optional):**
  - Check **Reproducibility Certification** if TMLR's submission form asks — this paper has 210/210 automated CI-verified result files and a 1-click Colab GPU notebook, which is a strong candidate!
