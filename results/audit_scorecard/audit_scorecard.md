| Detector | Paper | Grade | Main AUC | Dev-Sel Null (AUC) | Δ_mech (Dev-Sel) | p_Holm | R²_null | Resid S_⊥ (+ / Dev-±) | Holdout (≥1024px) | OOD FPR@5% | Axes (M/P/D/C) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Manifold-Bias (SD v1.4) | Brokman et al., ICLR 2025 | **F** | 0.718 | random_init_s2 (0.774) | -0.056 | 3.7e-31 | 0.933 | 0.406 / 0.594 | 0.401 | 7.6% | F/F/F/P |
| Manifold-Bias (SD 2.0-base) | Brokman et al., ICLR 2025 | **D** | 0.723 | zero (0.777) | -0.053 | 6.7e-39 | 0.834 | 0.353 / 0.647 | — | — | F/N/P/N |
| RIGID (DINOv2-Large) | He et al., 2024 | **D** | 0.833 | — | — | — | — | — | 0.536 | 35.0% | N/F/P/F |
| RIGID (DINOv2-Base) | He et al., 2024 | **D** | 0.772 | — | — | — | — | — | 0.522 | 33.2% | N/F/P/F |
| CLIP Probe (trained, all-7) | Ojha et al. / Ours | **D** | 0.978 | — | — | — | — | — | 0.511 | 90.0% | N/F/P/F |
