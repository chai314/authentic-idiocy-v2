# Does the manifold-bias criterion measure what it says? A reproduction and stress test of Brokman et al. (ICLR 2025)

Draft for a 4–6 page report. Every number is from `results/`, and the figures are in
`results/figures/`. Sections marked ✍️ are yours to write (DIRECTION.md §8); everything else
is a draft you should rewrite in your own voice.

## Abstract (draft)

Brokman et al. propose a training-free detector of generated images. It scores an image by
how the denoiser of a pretrained diffusion model (Stable Diffusion v1.4) behaves on a small
sphere of perturbations around it, and the paper attributes its success to biases induced by
the learned data manifold. We reimplement the criterion, match the official code (r = 0.999),
and test six of the paper's claims on seven GenImage generators under a format-controlled
protocol with real-image-only thresholds. The generator ranking reproduces but the level does
not (AUC 0.74 vs 0.80), and the training-free baseline RIGID is stronger (0.85). Null-model
controls show that the diffusion model is not the source of the signal: replacing its
prediction with zeros or a randomly initialised network raises AUC to 0.80 and 0.83. With a
zero network the criterion reduces to a single CLIP similarity to a fixed VAE decoding, which
explains 76% of the full criterion's variation across images. On ten generators released in
2024–26 the criterion inverts (AUC 0.31). We also train a CLIP probe that generalises best to
these generators (0.81) and quantify how many labels training needs to beat zero-shot.

## 1. Introduction
- Why zero-shot detection matters (new generators appear faster than training sets).
- Contribution list: reimplementation with parity, a 6-claim test table, null-model mechanism
  result, modern holdout, trained-vs-zero-shot curve.

## 2. The criterion
- Definition (manifold.py docstring), the three terms, the aggregation.
- ✍️ **Paper-to-code mapping**: which equation corresponds to which line of the official
  script, and where they differ (d_clip = 512 vs the 768-d features; bias in the main text vs
  the appendix; α·√d = 1.28 vs time_frac = 0.01).
- ✍️ Tweedie's formula and why ε̂ ≈ −σ∇log p.

## 3. Protocol
- Data (Tiny-GenImage: 7 generators, 2,000 test reals), OpenFake holdout.
- Format-bias control and the metadata-only baseline (Q1: AUC 1.000) as motivation. Figure F6.
- Thresholds from reals only (5% FPR); direction from dev, never test; bootstrap CIs.

## 4. Results
- 4.1 Reproduction and parity: F1, F7, claim table.
- 4.2 Where the signal comes from (C4 + Q2): F2, `results/c4_mechanism.json`.
- 4.3 Robustness and modern generators: F5, F3.
- 4.4 The Monte Carlo budget (C3 + Q3): F8.
  - ✍️ **Derivation**: AUC(s) = Φ(Δ / √(B + W/s)) under a binormal model; the antithetic
    variance ratio 2·Var_even / (Var_even + Var_odd); orthogonal gain (s−1)/(d−1).
- 4.5 Trained vs zero-shot (Q4): F4.

## 5. Limitations
- Tiny-GenImage only, no SD1.4, 840-image ablations, shared sphere directions in the main run,
  unexplained bias-term parity offset, SD 2 swap not run.

## 6. Conclusion
- Some claims held (ranking, budget, corruption robustness) and some did not (level, baseline
  comparison, mechanism, modern generators).

## AI-use statement
Code was written with AI coding agents under my direction. I designed the questions, wrote the
derivations in §2 and §4.4, checked every number against `results/`, and wrote the
interpretation. Workshop and journal venues require this disclosure.
