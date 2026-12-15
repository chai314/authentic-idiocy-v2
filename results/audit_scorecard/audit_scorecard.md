| Detector | Paper | Grade | Main AUC | Dev-Sel Null (AUC) | Δ_mech (Dev-Sel) | p_Holm | R²_null | Resid S_⊥ (+ / Dev-±) | Holdout (≥1024px) | OOD FPR@5% | Axes (M/P/D/C) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Manifold-Bias (SD v1.4) | Brokman et al., ICLR 2025 | **F** | 0.718 | random_init_s2 (0.774) | -0.056 | 3.7e-31 | 0.933 | 0.406 / 0.594 | 0.401 | 7.6% | F/F/F/P |
| Manifold-Bias (SD 2.0-base) | Brokman et al., ICLR 2025 | **D** | 0.723 | zero (0.777) | -0.053 | 6.7e-39 | 0.834 | 0.353 / 0.647 | — | — | F/N/P/N |
| RIGID (DINOv2-Large) | He et al., 2024 | **D** | 0.833 | — | — | — | — | — | 0.536 | 35.0% | N/F/P/F |
| RIGID (DINOv2-Base) | He et al., 2024 | **D** | 0.772 | — | — | — | — | — | 0.522 | 33.2% | N/F/P/F |
| CLIP Probe (trained, all-7) | Ojha et al. / Ours | **D** | 0.978 | — | — | — | — | — | 0.511 | 90.0% | N/F/P/F |
| AEROBLADE (SD1.4 VAE, o=1) | Ricker et al., CVPR 2024 | **A** | 0.904 | jpeg_roundtrip (0.722) | +0.182 | 2.0e-181 | 0.462 | 0.781 / 0.781 | 0.622 | 6.3% | P/~/P/P |
| DID (SD1.4 VAE, o=2) | DID, 2026 | **A** | 0.913 | jpeg_roundtrip (0.722) | +0.191 | 0.0e+00 | 0.304 | 0.809 / 0.809 | 0.655 | 6.0% | P/P/P/P |
| DIRE-Step (Pixel, t=0.05) | Wang et al. / LaRE² family | **F** | 0.715 | vae_only (0.795) | -0.080 | 2.5e-193 | 0.976 | 0.222 / 0.778 | 0.502 | 12.8% | F/F/F/~ |
| LaRE²-Step (Latent, t=0.05) | Luo et al., CVPR 2024 family | **C** | 0.564 | zero (0.507) | +0.057 | 1.6e-14 | 0.083 | 0.549 / 0.549 | 0.729 | 4.8% | ~/P/F/P |
| ExactScore Laplacian (Thm 3, s=8) | Ours (Theorem 3) | **C** | 0.553 | random_init (0.518) | +0.035 | 1.3e-08 | 0.002 | 0.556 / 0.556 | 0.719 | 5.4% | ~/P/F/P |
| ExactScore DSM/ELBO (Thm 3, s=8) | Ours (Theorem 3) | **C** | 0.576 | zero (0.500) | +0.076 | 5.2e-21 | 0.109 | 0.556 / 0.556 | 0.710 | 6.3% | ~/P/F/P |
| LDM-DIRE-20Step (SD1.4 scalar L1) | Wang et al. (LDM zero-shot) | **F** | 0.721 | vae_only (0.783) | -0.062 | 3.5e-17 | 0.500 | 0.561 / 0.561 | 0.555 | 4.5% | F/F/F/P |
| SpecCross-SDXL (Raw, Thms 5-6) | Ours (Theorems 5-6) | **C** | 0.587 | random_init (0.450) | +0.137 | 1.3e-28 | 0.015 | 0.593 / 0.593 | 0.835 | 0.9% | ~/P/F/P |
| SpecCross-SDXL (S_perp, Thms 4-6) | Ours (Theorems 4-6) | **C** | 0.593 | random_init (0.450) | +0.143 | 6.1e-25 | 0.007 | 0.593 / 0.593 | 0.859 | 1.2% | ~/P/F/P |
