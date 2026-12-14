# Sanity Checks for Training-Free Diffusion Detectors: Null-Operator Auditing, Nonlinear & Spectral Confounding, and Exact Score Geometry

*(Paper Submission Draft & Technical Skeleton — Target: ICLR / NeurIPS / CVPR Main Track or Workshop)*

## Abstract

Training-free AI-generated image detectors promise zero-shot generalization to unseen generators by probing geometric invariants of pretrained diffusion models, autoencoders, or vision foundation models—such as score-manifold curvature (Brokman et al., ICLR 2025), autoencoder reconstruction error (AEROBLADE, CVPR 2024; DID, 2026), diffusion inversion error (DIRE, ICCV 2023), or perturbation sensitivity (RIGID, 2024). Inspired by *Sanity Checks for Saliency Maps* (Adebayo et al., NeurIPS 2018), we introduce a **general four-axis Null-Operator & Confounder Audit Suite** with strict split hygiene (`calib` / `dev` / `test` disjointness, selection-bias-free `dev`-selected null comparisons, and Holm–Bonferroni family-wise error control) that grades any training-free detector $S(x; \mathcal{T}_\theta, \phi)$ against structure-matched null operators (`zero`, `random_init`, `echo`, non-learned low-pass filters, and `vae_only`).

Auditing Brokman et al. (ICLR 2025) across all **3,750 format-controlled (`jpeg96`) Tiny-GenImage test images** and **two independent diffusion backbones** (SD v1.4 and SD 2.0-base), every null UNet—all-zero (`0.762 / 0.777`), echo (`0.731`), and multi-seed random initialization (`0.774 ± 0.003 / 0.780`)—statistically significantly **beats** the pretrained UNet (`0.718 / 0.723`; Holm–Bonferroni $p = 3.7 \times 10^{-31}$ and $6.7 \times 10^{-39}$). We prove (**Lemma 1.1, Proposition 1.2 & Theorem 1**) that non-homogeneity of `VAE.decode` $\to$ `CLIP` ($\Phi(0) = e_0 \neq 0$) breaks Green's identity and collapses the score to $\cos(\mathrm{CLIP}(x), e_0)$, while off-manifold restoring forces reverse the sign of **all 6/6** UNet term increments across both backbones ($\mathrm{AUC} \in [0.393, 0.426] < 0.5$); our closed-form Theorem 1(b) equation predicts the real-world AUROC degradation to within **0.0038** on SD v1.4 and **0.0017** on SD 2.0-base.

We then establish **distribution-free nonlinear** (**Theorem 2A**) and **sub-Gaussian Hanson–Wright** (**Theorem 2B**) bounds proving why reconstruction, DID, perturbation, and anchor detectors collapse to non-learned complexity probes on unseen decoders and **invert** (`AUC < 0.5`) when modern 2024–26 generators exceed real photos in high-frequency detail. Next, we derive what **is** mathematically exact for diffusion score geometry (**Lemma 3.1 & Theorem 3**): a dimension-normalized **Spherical Antithetic Hutchinson-Laplacian** estimator that is **strictly unbiased at every finite radius $\rho > 0$** (including the exact DDPM training shell $\rho = \sigma_t$ via Gauss–Green, zero truncation error!) while cutting variance from $O(\rho^{-2})$ to the exact constant $\frac{2}{s d(d+2)\sigma_t^2}\|J_\epsilon^{\mathrm{sym}} - \frac{\mathrm{tr}\,J_\epsilon}{d}I_d\|_F^2$ (`36,419×` variance reduction at $\rho=0.01$; `7.8×` below Gaussian Hutchinson), alongside a **Typical-Set Obstruction** for exact diffusion ELBOs. Finally, we prove (**Theorem 4**) that **Real-Only Null-Residualization** ($S_\perp$, fitted strictly on real calibration photos) is one-class identifiable (unlike biased unsupervised test-mixture whitening) and is the **unique minimax-optimal shift-invariant linear functional** across adversarial generator-era confounder shifts.

---

## 1. Summary of Main Theoretical Contributions (Full Proofs in `docs/THEORY.md`)

1. **Remark 1.1, Lemma 1.1, Proposition 1.2 & Theorem 1 (Non-Homogeneous Blank-Anchor Collapse & Off-Manifold Sign Reversal):**
   - Proves unit-normalized score divergence $-\nabla \cdot \frac{\nabla \log p}{\|\nabla \log p\|}$ has a $1/r \to -\infty$ singularity at modes (unlike smooth $\Delta \log p$), and any map $\Phi$ with $\Phi(0) = e_0 \neq 0$ breaks spherical zero-mean cancellation.
   - Proves off-manifold real images induce a deterministic restoring residual $\delta_\perp(z_0) \propto z_0 - \Pi_{\mathcal{M}}(z_0)$ in $\epsilon_\theta$, leaking $x_0$ features into $\Phi(\epsilon_\theta)$ more strongly on real images than on fakes ($\Delta_\eta < 0$).
   - Derives the exact iff condition $\frac{\Delta_\eta}{\Delta_A} < \sqrt{1 + 2 r_{A\eta}\sqrt{v_\eta / v_A} + v_\eta / v_A} - 1$ for $\mathrm{AUC}(C_{\mathrm{real}}) < \mathrm{AUC}(C_{\mathrm{zero}})$, verified to **0.0038** and **0.0017** AUC on 3,750 photographs, and explains why `real` UNet inverts deeper than `zero` (`0.310` vs `0.484`) on 2024–26 OpenFake once $\Delta_A \to 0$.
2. **Theorems 2A & 2B (Distribution-Free Nonlinear $\varepsilon$-Tube & Sub-Gaussian Hanson–Wright Inversion):**
   - **Theorem 2A (Zero linearity or Gaussianity assumed):** Bounds $|\mathrm{AUC}(S_\theta) - \mathrm{AUC}(S_{\mathrm{LP}})| \le 2 M_L \varepsilon + \delta_0 + \delta_1$ on unseen decoders and proves a distribution-free Cantelli inversion bound $\mathrm{AUC}(S_\theta) < \frac{1}{2}$ whenever $|\beta_1|\Delta_L > \Delta_\perp + \sqrt{V_{\mathrm{pair}}}$.
   - **Theorem 2B:** Exact non-Gaussian Parseval expectation identity for $k$-th order differencing ($k=1$ AEROBLADE/DIRE, $k=2$ DID), exponential sub-Gaussian Hanson–Wright tail collapse $\mathrm{AUC}(S_k) \le 2\exp(-c' d_{\mathrm{hi}}\min(\delta^2, \delta))$, and exact $O(\lambda^4)$ RIGID tangential-Jacobian law.
3. **Lemma 3.1 & Theorem 3 (Exact Finite-Radius Ball-Averaged Score Divergence & Typical-Set Obstruction):**
   - Proves via Gauss–Green on $B_{\rho\sqrt{d}}(\mu_t)$ that $\hat{\mathcal{L}}_{t,\rho}^{\mathrm{anti}}(z_0)$ is **identically unbiased at every finite $\rho > 0$** (specifically at the in-distribution training shell $\rho = \sigma_t$, eliminating the "$\rho \to 0$ is OOD for the UNet" critique), verified to `3e-6` error on a cubic non-Gaussian score field at $\rho = 0.4$.
   - Proves the exact finite-$d$ spherical 4th-moment variance $\frac{2}{s d(d+2)\sigma_t^2}\|J_\epsilon^{\mathrm{sym}} - \frac{\mathrm{tr}\,J_\epsilon}{d}I_d\|_F^2$ (identically **zero** on isotropic fields even at $s=1$, strictly dominating Gaussian Hutchinson).
   - Proves the exact Stein–DSM decomposition and Gaussian **Typical-Set Obstruction** ($\Delta \mathbb{E}[\hat{E}_t] \propto \mathrm{tr}(\Sigma_t^{-2}(\Sigma_G - \Sigma_{\mathrm{real}}))$).
4. **Theorem 4 (One-Class Identifiability & Minimax Optimality of Real-Only Null-Residualization $S_\perp$):**
   - Proves $\beta = \Sigma_0^{-1}\mathrm{Cov}_{P_{\mathrm{real}}}(\mathbf{n}, S)$ is identifiable from real photos ($Y=0$) alone, whereas unsupervised test-mixture regression suffers exact signal-cancellation bias $\pi(1-\pi)\Delta_m\Sigma_{\mathrm{mix}}^{-1}\Delta_{\mathbf{n}}$.
   - Proves that over unconstrained generator confounder shifts $\Delta_{\mathbf{n}}(G) \in \mathbb{R}^p$, **every** linear combination with $w_n \neq -w_S\beta$ has worst-case $\inf_{P_G} \mathrm{AUC} = 0$, making $S_\perp^*$ the **unique minimax-optimal shift-invariant score**, with non-asymptotic $O(\sigma_\xi\sqrt{(p + \log(1/\delta))/n_{\mathrm{cal}}})$ finite-sample concentration.

---

## 2. Selection-Bias-Free Empirical Scorecard & Verification

### Table 1: Real-Data Quantitative Verification of Theorem 1 & Proposition 1.2 (`n = 3,750`, `jpeg96`)
| Backbone | Meas. $\mathrm{AUC}_{\mathrm{zero}}$ | Meas. $\mathrm{AUC}_{\mathrm{real}}$ | Meas. $\Delta\mathrm{AUC}$ | **Thm 1(b) Pred. $\Delta\mathrm{AUC}$** | **$\lvert\text{Err}\rvert$** | UNet $\Delta\bar{b}$ AUC | UNet $-\Delta\bar{D}$ AUC | UNet $+\Delta\bar{\kappa}$ AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SD v1.4** | 0.7616 | 0.7178 | −0.0438 | **−0.0400** | **0.0038** | 0.4261 | 0.4066 | 0.3925 |
| **SD 2.0-base** | 0.7769 | 0.7235 | −0.0534 | **−0.0518** | **0.0017** | 0.4012 | 0.4008 | 0.4160 |

### Table 2: Selection-Bias-Free 4-Axis Audit Scorecard (`results/audit_scorecard/audit_scorecard.md`)
| Detector | Paper | Grade | Main AUC | Dev-Sel Null (AUC) | $\Delta_{\mathrm{mech}}$ (Dev-Sel) | $p_{\mathrm{Holm}}$ | $R^2_{\mathrm{null}}$ | Resid $S_\perp$ (+ / Dev-±) | Holdout ($\ge 1024$px) | OOD FPR@5% |
|---|---|---|---:|---|---:|---:|---:|---|---:|---:|
| Manifold-Bias (SD v1.4) | Brokman et al., ICLR 2025 | **F** | 0.718 | `random_init_s2` (0.774) | −0.056 | $3.7\times 10^{-31}$ | 0.933 | 0.406 / 0.594 | 0.401 | 7.6% |
| Manifold-Bias (SD 2.0-base) | Brokman et al., ICLR 2025 | **D** | 0.723 | `zero` (0.777) | −0.053 | $6.7\times 10^{-39}$ | 0.834 | 0.353 / 0.647 | — | — |
| RIGID (DINOv2-Large) | He et al., 2024 | **D** | 0.833 | — | — | — | — | — | 0.536 | 35.0% |
| RIGID (DINOv2-Base) | He et al., 2024 | **D** | 0.772 | — | — | — | — | — | 0.522 | 33.2% |
| CLIP Probe (trained, all-7) | Ojha et al. / Ours | **D** | 0.978 | — | — | — | — | — | 0.511 | 90.0% |

### Table 3: Constructive Remedy on 2024–26 OpenFake (`n = 1,985`, 50 Real-Only Splits, Zero Fakes Seen, Zero Retraining)
Applying **Theorem 4(d) (Heteroscedastic Real-Only Null-Residualization $\tilde{S}_\perp$ + Exact Finite-Sample Mondrian Split-Conformal Thresholding)** on observable crop-zoom / geometry covariates $\mathbf{n}_{\mathrm{geom}}(x)$ eliminates the 90% / 35% high-resolution real false-alarm catastrophe while recovering up to **`+0.098`** of masked size-matched detection AUROC:

| Detector | Baseline Large-Real FPR | **Mondrian Conformal $\tilde{S}_\perp$ Large-Real FPR** | **All-Real FPR** | Baseline Large-Real AUC | **$\tilde{S}_\perp$ Large-Real AUC** | **$\Delta\text{AUC}$ (Deconfounded)** |
|---|---:|---:|---:|---:|---:|---:|
| **`probe-all8` (`jpeg96`)** | 89.6% | **4.3%** | **4.8%** | 0.511 | **0.566** | **+0.054** |
| **`RIGID-Large` (`raw`)** | 34.7% | **5.3%** | **4.6%** | 0.537 | **0.629** | **+0.092** |
| **`RIGID-Base` (`jpeg96`)** | 32.3% | **5.2%** | **4.6%** | 0.527 | **0.625** | **+0.098** |
| **`Manifold-Bias` (Brokman)** | 7.1% | **4.1%** | **4.3%** | 0.402 | **0.321** | **−0.081** |

*(Remaining GPU rows — AEROBLADE CVPR 2024, DID 2026, DIRE-step, and ExactScore Theorem 3 — execute in one click via `notebooks/colab_sanity_checks_suite.ipynb` with GitHub auto-checkpointing.)*
