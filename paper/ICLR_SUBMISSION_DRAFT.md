# Sanity Checks for Training-Free Diffusion Detectors: Null-Operator Auditing, Nonlinear & Spectral Confounding, and Exact Score Geometry

*(Paper Submission Draft — Target: ICLR / NeurIPS / CVPR Main Track or Workshop)*

## Abstract

Training-free AI-generated image detectors promise zero-shot generalization to unseen generators by probing geometric invariants of pretrained diffusion models, autoencoders, or vision foundation models—such as score-manifold curvature (Brokman et al., ICLR 2025), autoencoder reconstruction error (AEROBLADE, CVPR 2024; DID, 2026), single-step diffusion reconstruction (DIRE, ICCV 2023; LaRE², CVPR 2024), or perturbation sensitivity (RIGID, 2024). Inspired by *Sanity Checks for Saliency Maps* (Adebayo et al., NeurIPS 2018), we introduce a **general four-axis Null-Operator & Confounder Audit Suite** with strict split hygiene (`calib` / `dev` / `test` disjointness, selection-bias-free `dev`-selected null comparisons, and Holm–Bonferroni family-wise error control) that grades **11 detectors** across all **3,750 format-controlled (`jpeg96`) Tiny-GenImage test images** and **10 modern 2024–26 OpenFake generators** (`n = 1,985`, size-matched $\ge 1024$px reals) against structure-matched null operators (`zero`, `random_init`, `echo`, non-learned low-pass filters, and `vae_only`).

Auditing **Brokman et al. (ICLR 2025)** across two independent diffusion backbones (SD v1.4 and SD 2.0-base), every null UNet—all-zero (`0.762 / 0.777`), echo (`0.731`), and multi-seed random initialization (`0.774 ± 0.003 / 0.780`)—statistically significantly **beats** the pretrained UNet (`0.718 / 0.723`; Holm–Bonferroni $p = 3.7 \times 10^{-31}$ and $6.7 \times 10^{-39}$), and the detector **inverts** (`0.401`) on size-matched 2024–26 OpenFake. Auditing **pixel-space single-step DIRE** (`t=0.05`) reveals the **exact same mechanistic failure**: removing the diffusion UNet entirely (`vae_only`: `0.795`) beats the real UNet (`0.715`) on **7/7 GenImage generators** ($\Delta_{\mathrm{mech}} = -0.080$, $p_{\mathrm{Holm}} = 2.5 \times 10^{-193}$, $R^2_{\mathrm{null}} = 0.976$), and pixel DIRE collapses to a coin flip (`0.502`) on 2024–26 OpenFake.

We prove (**Lemma 1.1, Proposition 1.2 & Theorem 1**) that non-homogeneity of `VAE.decode` $\to$ `CLIP` ($\Phi(0) = e_0 \neq 0$) breaks Green's identity and collapses Brokman's score to $\cos(\mathrm{CLIP}(x), e_0)$, predicting the real-world AUROC degradation to within **0.0038** (SD v1.4) and **0.0017** (SD 2.0-base). We then establish **distribution-free nonlinear** (**Theorem 2A**) and **sub-Gaussian Hanson–Wright** (**Theorem 2B**) bounds explaining why **AEROBLADE (`0.904`) and DID (`0.913`)** pass our audit overall (**Grade A**) on matched-VAE generators (`SD15`, `Wukong`: `0.944–0.984` vs blur `0.34–0.36`), yet are **beaten by a zero-parameter Gaussian blur ($\sigma=1.5$) on all 4/4 unseen-decoder generators** (`ADM`: `0.931` vs `0.853`, `BigGAN`: `0.992` vs `0.986`, `GLIDE`: `0.990` vs `0.986`, `VQDM`: `0.897` vs `0.733`) and drop to `0.622 / 0.655` on 2024–26 OpenFake.

Next, we derive what **is** mathematically exact for diffusion score geometry (**Lemma 3.1 & Theorem 3**): a dimension-normalized **Spherical Antithetic Hutchinson-Laplacian** estimator (`ExactScore`) that is **strictly unbiased at every finite radius $\rho > 0$** (including the exact DDPM training shell $\rho = \sigma_t$ via Gauss–Green) while cutting variance by `36,419×`. Stripping away pixel/CLIP shortcuts reveals a striking **ranking inversion on 2024–26 OpenFake**: whereas `CLIP Probe` (`0.978 → 0.511`, `90%` FPR), `RIGID-L` (`0.833 → 0.536`, `35%` FPR), `DIRE-Pixel` (`0.715 → 0.502`), and `Manifold-Bias` (`0.718 → 0.401`) collapse, **latent-space `LaRE²-Step` (`0.729`, `4.8%` FPR) and our `ExactScore` Laplacian (`0.719`, `5.4%` FPR) & DSM/ELBO (`0.710`, `6.3%` FPR)** rank **#1, #2, and #3 overall across all 10/10 modern 2024–26 generators** with zero inversions and near-exact 5% calibration transfer. Finally, we prove (**Theorem 4**) that **Real-Only Null-Residualization** ($S_\perp$) + **Mondrian Split-Conformal Calibration** eliminates the `90% / 35%` high-resolution real false-alarm catastrophe (`→ 4.3%–5.3%` FPR, zero fakes seen) while lifting size-matched AUC by up to `+0.098`.

---

## 1. Summary of Main Theoretical Contributions (Full Proofs in `docs/THEORY.md`)

1. **Remark 1.1, Lemma 1.1, Proposition 1.2 & Theorem 1 (Non-Homogeneous Blank-Anchor Collapse & Off-Manifold Sign Reversal):**
   - Proves unit-normalized score divergence $-\nabla \cdot \frac{\nabla \log p}{\|\nabla \log p\|}$ has a $1/r \to -\infty$ singularity at modes (unlike smooth $\Delta \log p$), and any map $\Phi$ with $\Phi(0) = e_0 \neq 0$ breaks spherical zero-mean cancellation.
   - Proves off-manifold real images induce a deterministic restoring residual $\delta_\perp(z_0) \propto z_0 - \Pi_{\mathcal{M}}(z_0)$ in $\epsilon_\theta$, reversing the sign of **all 6/6** UNet term increments across both backbones ($\mathrm{AUC} \in [0.393, 0.426]$).
   - Derives the exact iff condition $\frac{\Delta_\eta}{\Delta_A} < \sqrt{1 + 2 r_{A\eta}\sqrt{v_\eta / v_A} + v_\eta / v_A} - 1$ for $\mathrm{AUC}(C_{\mathrm{real}}) < \mathrm{AUC}(C_{\mathrm{zero}})$, verified to **0.0038** (SD v1.4) and **0.0017** (SD 2.0-base) on 3,750 photographs.
2. **Theorems 2A & 2B (Distribution-Free Nonlinear $\varepsilon$-Tube & Sub-Gaussian Hanson–Wright Inversion):**
   - **Theorem 2A (Zero linearity or Gaussianity assumed):** Bounds $|\mathrm{AUC}(S_\theta) - \mathrm{AUC}(S_{\mathrm{LP}})| \le 2 M_L \varepsilon + \delta_0 + \delta_1$ on unseen decoders and proves a distribution-free Cantelli inversion bound $\mathrm{AUC}(S_\theta) < \frac{1}{2}$ whenever $|\beta_1|\Delta_L > \Delta_\perp + \sqrt{V_{\mathrm{pair}}}$.
   - **Theorem 2B:** Exact non-Gaussian Parseval expectation identity for $k$-th order differencing ($k=1$ AEROBLADE/DIRE, $k=2$ DID), exponential sub-Gaussian Hanson–Wright tail collapse, and exact $O(\lambda^4)$ RIGID tangential-Jacobian law.
3. **Lemma 3.1 & Theorem 3 (Exact Finite-Radius Ball-Averaged Score Divergence & Typical-Set Obstruction):**
   - Proves via Gauss–Green on $B_{\rho\sqrt{d}}(\mu_t)$ that $\hat{\mathcal{L}}_{t,\rho}^{\mathrm{anti}}(z_0)$ is **identically unbiased at every finite $\rho > 0$** (verified to `3e-6` error on a cubic non-Gaussian score field at $\rho = 0.4$).
   - Proves the exact finite-$d$ spherical 4th-moment variance $\frac{2}{s d(d+2)\sigma_t^2}\|J_\epsilon^{\mathrm{sym}} - \frac{\mathrm{tr}\,J_\epsilon}{d}I_d\|_F^2$ (`36,419×` below one-sided; `7.8×` below Gaussian Hutchinson) and the Gaussian **Typical-Set Obstruction** explaining why latent score geometry inverts on GAN/VQDM (`0.33–0.40`) while excelling on diffusion/flow-matching generators (`0.71–0.73`).
4. **Theorem 4 (One-Class Identifiability, Minimax Shift-Invariance & Mondrian Split-Conformal FPR Control):**
   - Proves $\beta = \Sigma_0^{-1}\mathrm{Cov}_{P_{\mathrm{real}}}(\mathbf{n}, S)$ is identifiable from real photos ($Y=0$) alone, is the **unique minimax-optimal shift-invariant linear functional** over adversarial generator-era confounder shifts, and satisfies finite-sample concentration + exact Mondrian split-conformal coverage $\mathbb{P}(\tilde{S}_\perp > \hat{q}_{1-\alpha,g} \mid Y=0, G=g) \le \alpha$.

---

## 2. Full Empirical Verification & 11-Detector Audit Scorecard

### Table 1: Real-Data Quantitative Verification of Theorem 1 & Proposition 1.2 (`n = 3,750`, `jpeg96`)
| Backbone | Meas. $\mathrm{AUC}_{\mathrm{zero}}$ | Meas. $\mathrm{AUC}_{\mathrm{real}}$ | Meas. $\Delta\mathrm{AUC}$ | **Thm 1(b) Pred. $\Delta\mathrm{AUC}$** | **$\lvert\text{Err}\rvert$** | UNet $\Delta\bar{b}$ AUC | UNet $-\Delta\bar{D}$ AUC | UNet $+\Delta\bar{\kappa}$ AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SD v1.4** | 0.7616 | 0.7178 | −0.0438 | **−0.0400** | **0.0038** | 0.4261 | 0.4066 | 0.3925 |
| **SD 2.0-base** | 0.7769 | 0.7235 | −0.0534 | **−0.0518** | **0.0017** | 0.4012 | 0.4008 | 0.4160 |

### Table 2: Complete 11-Detector 4-Axis Audit Scorecard (`results/audit_scorecard/audit_scorecard.md`)
| Detector | Paper | Grade | Main AUC (`jpeg96`) | Dev-Sel Null (AUC) | $\Delta_{\mathrm{mech}}$ | $p_{\mathrm{Holm}}$ | $R^2_{\mathrm{null}}$ | Resid $S_\perp$ (+ / Dev-±) | **OpenFake ($\ge 1024$px)** | **OOD FPR@5%** |
|---|---|---|---:|---|---:|---:|---:|---|---:|---:|
| Manifold-Bias (SD v1.4) | Brokman et al., ICLR 2025 | **F** | 0.718 | `random_init_s2` (0.774) | −0.056 | $3.7\times 10^{-31}$ | 0.933 | 0.406 / 0.594 | 0.401 | 7.6% |
| Manifold-Bias (SD 2.0-base) | Brokman et al., ICLR 2025 | **D** | 0.723 | `zero` (0.777) | −0.053 | $6.7\times 10^{-39}$ | 0.834 | 0.353 / 0.647 | — | — |
| **DIRE-Step (Pixel, $t=0.05$)** | Wang et al. / LaRE² family | **F** | 0.715 | **`vae_only` (0.795)** | **−0.080** | **$2.5\times 10^{-193}$** | **0.976** | 0.222 / 0.778 | **0.502** | 12.8% |
| RIGID (DINOv2-Large) | He et al., 2024 | **D** | 0.833 | — | — | — | — | — | 0.536 | 35.0% |
| RIGID (DINOv2-Base) | He et al., 2024 | **D** | 0.772 | — | — | — | — | — | 0.522 | 33.2% |
| CLIP Probe (trained, all-7) | Ojha et al. / Ours | **D** | 0.978 | — | — | — | — | — | 0.511 | 90.0% |
| **AEROBLADE (SD1.4 VAE, o=1)** | Ricker et al., CVPR 2024 | **A** | 0.904 | `jpeg_roundtrip` (0.722) | +0.182 | $2.0\times 10^{-181}$ | 0.462 | 0.781 / 0.781 | 0.622 | 6.3% |
| **DID (SD1.4 VAE, o=2)** | DID, 2026 | **A** | 0.913 | `jpeg_roundtrip` (0.722) | +0.191 | $<10^{-300}$ | 0.304 | 0.809 / 0.809 | 0.655 | 6.0% |
| **LaRE²-Step (Latent, $t=0.05$)** | Luo et al., CVPR 2024 family | **C** | 0.564 | `zero` (0.507) | +0.057 | $1.6\times 10^{-14}$ | 0.083 | 0.549 / 0.549 | **0.729** | **4.8%** |
| **ExactScore Laplacian (Thm 3, $s=8$)** | Ours (Theorem 3) | **C** | 0.553 | `random_init` (0.518) | +0.035 | $1.3\times 10^{-8}$ | **0.002** | 0.556 / 0.556 | **0.719** | **5.4%** |
| **ExactScore DSM/ELBO (Thm 3, $s=8$)** | Ours (Theorem 3) | **C** | 0.576 | `zero` (0.500) | +0.076 | $5.2\times 10^{-21}$ | 0.109 | 0.556 / 0.556 | **0.710** | **6.3%** |

### Table 2b: Theorem 2A/2B Split on GenImage (Matched-VAE vs Unseen-Decoder) & 2024–26 OpenFake
On **all 4 unseen-decoder GenImage generators** (`ADM`, `BigGAN`, `GLIDE`, `VQDM`), a zero-parameter Gaussian blur ($\sigma=1.5$) beats both AEROBLADE and DID; on **matched-VAE generators** (`SD15`, `Wukong`, `Midjourney`), the learned VAE dominates while blur inverts (`0.34–0.36`):

| Detector / Null Operator | GenImage Unseen Decoders (`ADM / BigGAN / GLIDE / VQDM`) | GenImage Matched-VAE (`SD15 / Wukong / Midjourney`) | OpenFake Pooled | **OpenFake Size-Matched ($\ge 1024$px)** | OpenFake Generators $>0.50$ |
|---|---|---|---|---:|---:|
| AEROBLADE (`real_vae`, o=1) | `0.853 / 0.986 / 0.986 / 0.733` | **`0.944 / 0.952 / 0.872`** | 0.636 | 0.622 | 7 / 10 |
| DID (`real_vae`, o=2) | `0.836 / 0.984 / 0.985 / 0.700` | **`0.984 / 0.984 / 0.919`** | 0.673 | 0.655 | 9 / 10 |
| Non-learned Gaussian Blur ($\sigma=1.5$) | **`0.931 / 0.992 / 0.990 / 0.897`** | `0.362 / 0.343 / 0.576` | — | — | — |
| DIRE-Step (Pixel, `real` vs `vae_only`) | `0.797 / 0.925 / 0.945 / 0.719` *(vae_only beats 7/7)* | `0.489 / 0.406 / 0.722` | 0.548 | 0.502 | 6 / 10 |
| **LaRE²-Step (Latent, `real`)** | `0.530 / 0.399 / 0.789 / 0.340` | `0.544 / 0.627 / 0.722` | **0.781** | **0.729** | **10 / 10** |
| **ExactScore Laplacian (Thm 3, $s=8$)** | `0.532 / 0.408 / 0.774 / 0.335` | `0.531 / 0.625 / 0.667` | **0.776** | **0.719** | **10 / 10** |
| **ExactScore DSM/ELBO (Thm 3, $s=8$)** | `0.541 / 0.434 / 0.800 / 0.361` | `0.545 / 0.625 / 0.725` | **0.769** | **0.710** | **10 / 10** |

### Table 3: Constructive Remedy on 2024–26 OpenFake (`n = 1,985`, 50 Real-Only Splits, Zero Fakes Seen, Zero Retraining)
Applying **Theorem 4(d) (Heteroscedastic Real-Only Null-Residualization $\tilde{S}_\perp$ + Exact Finite-Sample Mondrian Split-Conformal Thresholding)** on observable crop-zoom / geometry covariates $\mathbf{n}_{\mathrm{geom}}(x)$ eliminates the 90% / 35% high-resolution real false-alarm catastrophe while recovering up to **`+0.098`** of masked size-matched detection AUROC:

| Detector | Baseline Large-Real FPR | **Mondrian Conformal $\tilde{S}_\perp$ Large-Real FPR** | **All-Real FPR** | Baseline Large-Real AUC | **$\tilde{S}_\perp$ Large-Real AUC** | **$\Delta\text{AUC}$ (Deconfounded)** |
|---|---:|---:|---:|---:|---:|---:|
| **`probe-all8` (`jpeg96`)** | 89.6% | **4.3%** | **4.8%** | 0.511 | **0.566** | **+0.054** |
| **`RIGID-Large` (`raw`)** | 34.7% | **5.3%** | **4.6%** | 0.537 | **0.629** | **+0.092** |
| **`RIGID-Base` (`jpeg96`)** | 32.3% | **5.2%** | **4.6%** | 0.527 | **0.625** | **+0.098** |
| **`Manifold-Bias` (Brokman)** | 7.1% | **4.1%** | **4.3%** | 0.402 | **0.321** | **−0.081** |
