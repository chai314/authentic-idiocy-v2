# Sanity Checks for Training-Free Diffusion Detectors

Official code, mathematical proofs, GPU score stores, and manuscript for **Sanity Checks for Training-Free Diffusion Detectors** ([PDF](paper/tmlr/main.pdf) · [LaTeX source](paper/tmlr/main.tex) · [Full proofs & derivations](docs/THEORY.md)).

> **Summary.** Training-free AI-image detectors claim to generalize across unseen generators by probing geometric properties of pretrained diffusion models, autoencoders, or vision encoders. Inspired by sanity checks for saliency maps (Adebayo et al., 2018), we replace each detector's claimed learned network with structure-matched **null operators** (an all-zero UNet, an identity noise echo, freshly initialized random weights, a plain autoencoder without diffusion, or a Gaussian blur) and audit **12 detectors** across **3,750** format-controlled (`jpeg96`) Tiny-GenImage test images and **1,985** deduplicated images from **10 modern 2024–2026 OpenFake generators** under size-matched ($\ge 1024$\,px) real controls.

---

## Key Findings

1. **Several prominent pixel-decoded diffusion detectors perform strictly worse with their pretrained UNet than without it.**
   - On **Brokman et al. (ICLR 2025)** across both Stable Diffusion v1.4 and v2.0-base, replacing the pretrained UNet (`0.718` / `0.723` AUROC) with an all-zero UNet (`0.762` / `0.777`), an echo UNet (`0.731`), or random-init UNets (`0.774 ± 0.003` / `0.780`) significantly *improves* AUROC ($p_{\text{Holm}} \le 3.7 \times 10^{-31}$, $R^2_{\text{null}} \ge 0.834$). Because `VAE.decode(0)` is a neutral-gray image with nonzero CLIP embedding $e_0$, the zero-UNet score collapses to $\cos(\text{CLIP}(x), e_0)$, while the real UNet's off-manifold restoring force pulls real photographs in the opposite direction—inverting to **0.401** AUROC on size-matched 2024–2026 OpenFake.
   - On zero-shot latent-diffusion **DIRE**, removing the diffusion UNet completely (`vae_only`) beats both 1-step pixel DIRE-Step (`0.795` vs `0.715`, beating the real UNet on 7/7 GenImage generators, $R^2_{\text{null}} = 0.976$) and full 20-step SD v1.4 DDIM inversion/reconstruction (`LDM-DIRE-20Step`: `0.783` vs `0.721` L1 in aggregate).

2. **Autoencoder detectors pass overall via matched-VAE fingerprinting, but lose to Gaussian blur on unseen decoders.**
   - **AEROBLADE** (`0.904`) and **DID** (`0.913`) earn Grade **A** on the aggregate audit because the SD v1.4 VAE strongly fingerprints matched latent-diffusion generators (SD15, Wukong, Midjourney: `0.944–0.984`).
   - On all **4/4 unseen-decoder GenImage generators** (ADM, BigGAN, GLIDE, VQDM), a zero-parameter Gaussian blur ($\sigma=1.5$) beats both AEROBLADE and DID (e.g., `0.897` vs `0.733` / `0.700` on VQDM).

3. **Rankings invert on 2024–2026 generators, and native latent score geometry ranks #1–#3.**
   - Removing pixel decoding and computing score divergence in native latent space with spherical antithetic sampling (**ExactScore**, unbiased at every finite radius $\rho > 0$ via Gauss–Green with $36{,}419\times$ variance reduction over one-sided differences) rescues score-curvature detection from **0.401 → 0.719** (+0.318 OOD AUROC).
   - On size-matched 2024–2026 OpenFake, while supervised CLIP probing (`0.978 → 0.511`, 90% FPR), RIGID (`0.833 → 0.536`, 35% FPR), pixel DIRE (`0.502` / `0.555`), and Brokman (`0.401`) collapse, latent score detectors (**LaRE²-Step** `0.729`, **ExactScore Laplacian** `0.719`, **ExactScore DSM/ELBO** `0.710`) rank **#1–#3** across all 10 modern generators with **4.8%–6.3%** OOD FPR.

4. **Real-only residualization + Mondrian split-conformal calibration restores 5% FPR with zero fake data.**
   - Using only unlabeled target-domain real photographs, heteroscedastic nuisance residualization plus Mondrian split-conformal calibration cuts OpenFake large-real FPR from **89.6% → 4.3%** (CLIP Probe), **34.7% → 5.3%** (RIGID-Large), and **32.4% → 5.2%** (RIGID-Base), while simultaneously lifting size-matched AUROC by **+0.054 to +0.098**.

---

## 12-Detector Audit Scorecard

Full table and per-generator breakdowns are in [`results/audit_scorecard/audit_scorecard.md`](results/audit_scorecard/audit_scorecard.md) and [`paper/tmlr/main.pdf`](paper/tmlr/main.pdf).

| Detector | Grade | GenImage AUC (`jpeg96`) | Dev-Selected Null (AUC) | $\Delta_{\text{mech}}$ | $R^2_{\text{null}}$ | OpenFake AUC ($\ge 1024$\,px) | OOD FPR @ 5% |
|---|---:|---:|---|---:|---:|---:|---:|
| Manifold-Bias (SD v1.4) | **F** | 0.718 | `rand_s2` (0.774) | −0.056 | 0.933 | 0.401 | 7.6% |
| Manifold-Bias (SD 2.0-base) | **D** | 0.723 | `zero` (0.777) | −0.053 | 0.834 | — | — |
| DIRE-Step (Pixel, $t=0.05$) | **F** | 0.715 | `vae_only` (0.795) | −0.080 | 0.976 | 0.502 | 12.8% |
| LDM-DIRE-20Step (SD v1.4 L1) | **F** | 0.721 | `vae_only` (0.783) | −0.062 | 0.500 | 0.555 | 4.5% |
| RIGID (DINOv2-Large) | **D** | 0.833 | — | — | — | 0.536 | 35.0% |
| RIGID (DINOv2-Base) | **D** | 0.772 | — | — | — | 0.522 | 33.2% |
| CLIP Linear Probe (all-7) | **D** | 0.978 | — | — | — | 0.511 | 90.0% |
| AEROBLADE (o=1, SD v1.4 VAE) | **A** | 0.904 | `jpeg_q75` (0.722) | +0.182 | 0.462 | 0.622 | 6.3% |
| DID (o=2, SD v1.4 VAE) | **A** | 0.913 | `jpeg_q75` (0.722) | +0.191 | 0.304 | 0.655 | 6.0% |
| LaRE²-Step (Latent, zero-shot) | **C** | 0.564 | `zero` (0.507) | +0.057 | 0.083 | **0.729** | **4.8%** |
| ExactScore Laplacian ($s=8$) | **C** | 0.553 | `rand_init` (0.518) | +0.035 | **0.002** | **0.719** | **5.4%** |
| ExactScore DSM/ELBO ($s=8$) | **C** | 0.576 | `zero` (0.500) | +0.076 | 0.109 | **0.710** | 6.3% |

![Theory verification](paper/tmlr/figures/F_theory_verification.png)

---

## Repository Layout

- `paper/tmlr/` — Publication-ready TMLR manuscript (`main.tex`, `main.pdf`, `references.bib`, `figures/`).
- `src/authidiocy/` — Core audit engine (`audit.py`), calibration, and all detector/null-operator wrappers (`detectors/manifold.py`, `aeroblade.py`, `dire_step.py`, `exact_score.py`, `rigid.py`, `trained.py`).
- `scripts/` — Deterministic analysis, theory verification (`verify_theory.py`), scorecard generation (`run_audit_scorecard.py`), and CI reproducibility check (`check_results.py`).
- `results/` — Committed parquet score stores and CSV/JSON summaries (219/219 files verified against `HEAD` to `1e-6`).
- `notebooks/` — Self-contained Colab GPU notebooks (`colab_sanity_checks_suite.ipynb`, `colab_audit_followups.ipynb`) for reproducing the GPU score stores.
- `docs/` — Extended proofs (`THEORY.md`), Zenodo upload guide (`ZENODO_UPLOAD_GUIDE.md`), and original project notes (`notes/AUDIT.md`).

---

## Reproducing All Results (CPU Only)

Every table, number, and figure in the paper can be deterministically reproduced on CPU from the committed score stores in a few minutes:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run unit tests (80 passed, 7 GPU-only skipped on CPU)
pytest -q

# Verify all 219 committed result files match regeneration (tol 1e-6)
python scripts/check_results.py

# Run theoretical verification (Theorems 1-5) and rebuild the 12-detector scorecard
python scripts/verify_theory.py
python scripts/run_audit_scorecard.py
```

To recompile the manuscript PDF:

```bash
cd paper/tmlr
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## Citation & Licenses

If you use this audit suite, theory, or score stores, please cite the metadata in [`CITATION.cff`](CITATION.cff).

- **Code:** MIT License.
- **Data:** Image IDs and SHA-1 hashes only (no raw images are stored in this repository). Tiny-GenImage (CC BY-NC-SA 4.0) and OpenFake (CC BY-NC 4.0) are non-commercial.
