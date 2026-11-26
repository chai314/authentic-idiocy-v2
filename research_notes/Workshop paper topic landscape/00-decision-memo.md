# Decision memo v2: the problem we will work on (2026-11-26, after the novelty check)

Supersedes v1. Evidence is cited from the notes in this folder and from our own runs. Anything
not marked VERIFIED is a second-hand claim. Final numbers are from our own 5-seed runs.

## 1. The problem

The Nature 2021 paper by Davies et al. ("Advancing mathematics by guiding human intuition with
AI", Nature 600, 70-74) is the standard example of AI-guided mathematical discovery. In its knot
experiment a network predicts the **signature** of a hyperbolic knot from 17 geometric
invariants; saliency singles out three cusp features (longitudinal translation, real and
imaginary part of the meridional translation); a human combines them into the **natural slope**
`Re(lambda/mu)`; the authors prove `|2 sigma - slope| <= c * vol * inj^-3` (Geometry &
Topology 28, 2024, arXiv 2111.15323).

**Question (v2).** Does the "the three salient features carry the signal" story survive proper
training and leak-free evaluation? Concretely:

- **Q1 Reconcile.** Published accuracies on this one CSV range from 78% (Nature) to 96% (arXiv
  2611.10186). Which of protocol (duplicate leakage, how the test set is weighted), training
  (early stopping) and model size explains the range? Give one leak-free protocol.
- **Q2 Decompose.** What does a well-trained network use *beyond* the natural slope? Is the
  Nature saliency ranking an artefact of under-training? Do the extra features match the
  correction terms of the paper's refined theorem (short-geodesic terms)? This is the
  mathematical core.
- **Q3 Symmetry.** The signature is odd under mirror image. Does a mirror-odd model gain sample
  efficiency, and how large is the oddness violation of the plain network?

## 2. What the novelty check changed (honest summary)

A researcher ran 102 arXiv queries, 13 abstract-field sweeps and 27 web searches (notes:
`novelty-check-knot-audit.md`). No forward-citation index was reachable, so this is not
exhaustive.

| earlier claim | verdict now |
|---|---|
| Swapped Re/Im labels in the notebook and figure | **Already published**: footnote 14 of arXiv 2611.10186 (NeurIPS 2026, 6 Nov 2026). We confirmed it independently in the notebook source and on the data; we cite that paper and do not claim it |
| Calibrated slope rule ties the network | **True only within the 3 cusp features.** The 17-feature network is clearly better on leak-free splits (see 3). Nature's own text already says a linear slope model gets 78% |
| Duplicates leak the standard split | Probably novel for this dataset (nobody reports it; two papers use random row splits on this CSV) |
| Attribution reliability | Partly done (the Nature paper retrains 10 times; 2611.10186 compares ranking methods); a stability study with corrected labels and a well-trained network is still open |
| Mirror-odd model | Probably novel |
| Theory-aligned shift; search for the constant `c` | Partly done by the original authors / highest scooping exposure; treat as outlook |

Closest competitors, all re-using this CSV: 2611.10186 (Phan et al., NeurIPS 2026; interpretable
additive networks; 95.8%; random row split; does not mention duplicates), 2502.02417 (92.3%),
2404.19756 (KAN, 81.6%), and Davis, 2112.04324 (a critique without data). Scooping risk:
moderate.

## 3. What we verified ourselves (released DeepMind CSV, 243,746 rows)

Scripts: `scratch_scripts/davies_audit/`. Data from the official repository
`google-deepmind/mathematics_conjectures` (data licence CC BY 4.0 per its README).

- Only **70,842 distinct feature vectors**; duplicates never have conflicting signatures; all
  signatures even; 14 classes from -12 to 14. VERIFIED.
- Under a random row split like the notebook's, **76.5% of test rows have an exact duplicate in
  training**. VERIFIED (a researcher measured 76.9-77.2%).
- The natural slope correlates **r = 0.973** with the signature. VERIFIED.
- The data columns are consistent with their names (swapping them gives r = -0.002); the
  notebook's display-name table (code cell 3) exchanges the two labels. VERIFIED.
- Other notebook pitfalls, VERIFIED in its source: output layer one unit short (cell 4); early
  stopping returns the worse parameters after the first validation rise (cell 6); default
  random row split.
- **FINAL (5 seeds)** test accuracy, our network = 3x300 sigmoid, Adam 1e-3, batch 64,
  best-parameter early stopping, up to 40 epochs; features standardised with training
  statistics; mean +/- sd over seeds; "diff" = paired difference to the calibrated rule with a
  95% interval (t, 4 degrees of freedom). Script: `scratch_scripts/davies_audit/exp1_baselines.py`.

  | model | grouped split (no leakage) | diff vs rule | random row split (leaky) |
  |---|---|---|---|
  | uncalibrated rule (slope / 2) | 73.5 +/- 3.5 | | 73.8 |
  | calibrated one-parameter rule | 84.2 +/- 2.2 | | 84.6 |
  | network, slope only | 82.6 +/- 2.4 | -1.5 +/- 1.1 | |
  | network, 3 cusp features | 85.9 +/- 3.1 | +1.8 +/- 1.8 | 91.8 |
  | network, 17 features | **93.9 +/- 0.5** | **+9.8 +/- 2.5** | 96.6 |
  | network, 17 features + slope | 94.1 +/- 1.2 | +9.9 +/- 1.5 | |

  Every model and rule is within +-2 of the true signature on essentially all test rows
  (matching the Nature paper's "no error beyond +-2").
  Leakage: on the random row split 76.4% of test rows have a training duplicate; the 17-feature
  network gets 99.2% on those rows and 88.4% on the rest. Leakage inflates the cusp-only network
  by about 6 points and the full network by about 3 points.
  Reading: the slope carries about 84%; **within the three cusp features the network adds
  little (+1.8, interval touches 0) and on the slope alone it is worse than the rule; the full
  network is clearly better (+9.8) and the slope as an extra input adds nothing.** This falsifies
  our v1 prediction for the full feature set and sharpens Q2: the extra accuracy comes from the
  other 14 features. Caveats: the grouped test set counts each vector with its multiplicity, so
  single high-multiplicity vectors move the numbers (note the +-2-3 point seed spread for the
  rule and the cusp-only network); a once-each weighting must be reported next to it.
- **Exp 2 (residual by feature group; 5 grouped splits, 75/25, no validation split).** Script:
  `scratch_scripts/davies_audit/exp2_residual.py`. A gradient-boosted regressor predicts the
  residual `r = 2 sigma - slope` from a feature set; then `sigma_hat = even_round((slope + r_hat)/2)`.

  | features | R^2 of r (test) | accuracy |
  |---|---|---|
  | calibrated slope rule (no learning) | n/a | 84.5 +/- 0.6 |
  | cusp 3 only | 0.546 | 89.1 +/- 1.2 |
  | cusp 3 + short geodesic (Re, Im) + injectivity radius | **0.692** | **93.8 +/- 0.5** |
  | cusp 3 + torsion degrees | 0.584 | 90.2 +/- 0.9 |
  | cusp 3 + Chern-Simons / cusp volume / volume / symmetry | 0.544-0.560 | 89.0-89.5 |
  | all 17 | 0.711 | 94.8 +/- 0.2 |

  Reading: (i) almost all of the full model's gain over the cusp features comes from the
  **short-geodesic group** (93.8 of 94.8); torsion adds about 1 point; the other groups add
  nothing. This matches the structure of the refined theorem of arXiv 2111.15323, whose
  correction term is built from short geodesics (to be confirmed against its Thm 1.3). (ii) The
  three cusp features alone carry a learnable correction worth +4.6 points when the learner is a
  residual regressor, versus +1.8 for the MLP classifier in exp 1: **"the network adds little
  within the cusp features" depends on the learner** and must be stated with that qualifier.
  (iii) About 30% of the residual variance stays unexplained; the theorem's correction uses
  quantities (such as geodesic linking numbers) that are not columns of the released file.
  Caveat: different split sizes from exp 1, so the two tables are not directly comparable to
  the decimal.
- **Exp 3 (the theorem's correction term; script `exp3_kappa.py`).** Theorem 1.3 of arXiv
  2111.15323 says `sigma(K)` differs from `slope(K)/2 - sum kappa(tw(g))` by at most `c4 vol(K)`,
  the sum running over geodesics `g` shorter than `eps/2` with ODD linking number with K;
  `tw(g)` is the twisting parameter of the complex length (Def. 1.2) and `kappa` the explicit
  recursion of Def. 4.2 (we implemented both from the paper and checked the recursion on
  T(2,3), T(2,5), T(3,4)). Heuristic feature: `kappa~ = kappa(tw(shortest geodesic))`, with **no
  parity gating** (linking numbers are not in the released file, and the theorem's `eps/2` is far
  below the shortest-geodesic length of most knots), so this is a test of the mechanism, not of
  the theorem's hypotheses. About 91% of rows get `tw = (+-2, 1)`, i.e. `kappa~ = -+1`, a sign
  flag of Im(complex length).
  - Without any learning, `corr(sigma - slope/2, -kappa~)` is **+0.72** for the shortest 10% of
    shortest-geodesic lengths (Re cl in [0.05, 0.48]), +0.61 for the next 15% ([0.48, 0.72]), +0.29,
    +0.16, and **-0.26** for the longest quarter ([1.25, 2.30]); +0.31 over all rows. The effect is
    strongest where the theorem says it should be and reverses where it does not apply.
  - Gradient-boosted residual regression, 5 grouped splits (mean +/- sd): cusp 3 only R^2 0.546,
    acc 89.1 +/- 1.2; **+ kappa~: R^2 0.588 +/- 0.024, acc 90.5 +/- 0.7**; + shuffled kappa~
    (control): 0.547, 89.2; + raw short-geodesic features: 0.692, 93.8 +/- 0.5; raw + kappa~:
    0.693, 94.0. So one theorem-derived scalar recovers about 29% of the raw short-geodesic gain
    (R^2 and accuracy alike), the shuffled control gives nothing, and kappa~ adds nothing once
    the raw features are present. The remaining ~70% is not explained by this scalar; candidates
    are parity gating by linking number, the sum over several geodesics, and the dependence on
    length. Those need fresh SnapPy data with linking numbers (full-paper extension).
- **Exp 7 (the theorem's own hypotheses on fresh SnapPy knots; full report
  `theorem-hypothesis-test.md`, code `scratch_scripts/davies_audit/theorem_test/`).** A subagent built
  21,119 distinct hyperbolic braid-closure knots (isometry signature; volume <= 20, 12-48 crossings;
  deliberately enriched with twist-heavy generators to get short odd-linking geodesics) with
  signature, slope, geodesics below length 1.5, and each geodesic's linking number (abelianisation of
  the unsimplified fundamental group), tw and kappa. Its own validation: 6_1 reproduces the paper's
  values; linking numbers agree with drilling in 70/70 cases and an independent length-spectrum
  algorithm in 224/224; `corr(slope, sigma)` = 0.9974 once the Seifert signature's sign is calibrated.
  **I re-checked the headline numbers from the compressed table with my own script** (not the
  agent's code): the stored kappa matches my recursion in 51,764 of 51,764 values; the
  odd-gated predictor `slope/2 - sum_{odd, len<t} kappa(tw)` on knots that have an odd geodesic
  below t gives
  - t = 0.05 (n = 48): MAE change **-1.97** [-2.25, -1.69], exactly-right share +0.50;
  - t = 0.3 (n = 2,072): **-1.00** [-1.06, -0.95], +0.36; t = 0.5 (n = 3,642): -0.90, +0.37
    (the agent counts 2,094 at t = 0.3; my filter needs all geodesics below 1.5 to be among the 5 stored);
  - flipped sign: +1.6 to +2.5 *worse*; even-linking-only: no change. The stated sign is right.
  **Parity (the odd-linking hypothesis) is supported, but it is not a clean switch.** On the strictest
  stratum (knots having both parities below t, where the parity label changes the prediction),
  MAE change for true parity / ungated / parity shuffled / even-only:
  t = 0.5 (n = 308): -0.53 / -0.35 / -0.21 / +0.15; t = 1.0 (n = 2,997): -0.34 / -0.23 / -0.05 /
  +0.32; at t = 0.3 (n = 74) gating and no gating tie (-0.44 vs -0.42) and only the shuffle is
  clearly worse (-0.03). (The agent's wider stratum gives larger gaps, -0.86 vs -0.44 at t = 0.5; I
  use my stricter numbers.)
  **On typical knots the correction does almost nothing.** In the unenriched generators
  (uniform + reduced words, 10,639 knots) only 1.6% have an odd geodesic below 0.5; the odd-gated
  correction is neutral up to t = 0.5, harmful from t = 0.75 (MAE +0.03 at t = 1.0, +0.13 and exactly-right
  share -6 points at t = 1.5), while the ungated sum helps slightly (-0.03 to -0.04 against a base
  MAE of 1.08, exactness +2 to +3 points). The agent also reports (not re-checked) that
  even-linking short geodesics carry a bounded shift of about -sign(kappa) x 1 and that a
  parameter-free rule using it beats the odd-gated rule on held-out knots from its own generator;
  that rule was chosen after seeing the data and needs a derivation and a second generator.
  **Reading.** The theorem's correction is a quantitatively accurate predictor (R^2 about 0.7,
  fitted coefficient 0.94-1.14) in the regime it describes, which is rare in the data; it cannot by
  itself explain the network's short-geodesic gain on typical knots (compare Exp 3: about 29%).
  Limits: a finite-size usefulness test, not a test of the bound; the theorem-scale (t = 0.05)
  evidence is 48 knots from enriched generators; floating-point geodesic lists; braid closures only;
  the released knots' linking numbers are not available, so the population of the Nature file is
  not tested directly.
- **Exp 8 and 9 (the ML-side test: does linking-number parity add information the released file
  cannot see?; scripts `exp8_ml_parity_feature.py`, `exp9_mlp_parity_feature.py`,
  `summarize_exp9.py`, tables in `scratch_scripts/davies_audit/theorem_test/results/`).** On the
  21,119 fresh knots, BASE = lambda, Re/Im mu, volume, Re/Im of the shortest geodesic (what the
  released file offers and SnapPy can compute here; the file's Chern-Simons, torsion degrees,
  injectivity radius and symmetry columns are NOT in BASE). Extra inputs: the odd-gated theorem
  sums S_odd(t) for t in {0.3, 0.5, 1.0, 1.5}, against controls with the same shape: ungated sums,
  parity labels shuffled within each knot, kappa permuted across knots, kappa of the shortest
  geodesic only (no parity).
  - **Gradient boosting on the residual sigma - slope/2 (exp 8; 5 repeats of 5-fold CV over knots;
    exactly-right share, paired difference vs BASE with 95% bootstrap interval, points):**
    all knots (BASE 90.0): odd-gated **+2.12 [1.85, 2.41]**, ungated +0.93, parity-shuffled +0.48,
    kappa-permuted +0.20, kappa(shortest) +0.05 [-0.02, +0.12]; all per-geodesic information
    (length, parity, kappa of the 5 shortest) +2.47. Unenriched generators (BASE 92.9):
    odd-gated **+0.76 [0.45, 1.00]**, ungated +0.32, shuffled +0.04 [-0.13, +0.20], permuted +0.08.
    Knots with an odd geodesic < 0.5 (BASE 84.5): odd-gated **+5.29 [4.40, 6.21]**, ungated +1.95,
    shuffled +1.05, permuted +0.37. (This last stratum is defined through the parity label itself.)
  - **Paper-style network (3x300 sigmoid, Adam 1e-3, batch 64, cross-entropy, 8 random splits;
    mean +- 95% t-interval over seeds):** all knots (BASE 86.4): odd-gated **+2.50 +- 0.63**, ungated
    +0.75 +- 0.66, parity-shuffled -0.13 +- 0.52; unenriched (BASE 91.7): odd-gated **+0.90 +- 0.39**,
    ungated +0.24 +- 0.38, shuffled -0.09 +- 0.39; odd geodesic < 0.5 (BASE 71.7): odd-gated
    **+7.11 +- 2.16**, ungated +1.05 +- 2.51, shuffled -0.65 +- 2.08.
  - **Reading.** Linking-number parity is information the 17 released features do not contain, the
    network uses it, and a parity-shuffled copy of the same numbers gives nothing; the gain is
    +2.5 points on a sample that is enriched for the theorem's regime, +0.9 on typical braid
    closures, +7 on knots with a short odd geodesic. So part of the ceiling of the Nature setup is
    an information ceiling, and the missing piece is exactly the one the proved theorem names.
    Modest in size, controlled, and mechanistically grounded.
  - **Caveats.** Accuracies are not comparable with the Nature file (different distribution, no
    Chern-Simons/torsion/injectivity radius in BASE: the gain over all 17 features could be
    smaller, unmeasured); the fresh sample is enriched by construction; linking numbers of the
    released knots are unavailable, so this does not show that the Nature knots would benefit; the
    odd < 0.5 stratum is conditioned on the parity label. Novelty: three targeted searches
    (2026-11-26) found no ML use of geodesic linking numbers for the signature task; no citation index.
- **Mirror symmetry verified from the data alone** (`mirror_check.py`, coordinator). The mirror
  map `tau` negates exactly three features: Re(meridional translation), Chern-Simons, and
  Im(complex length of the shortest geodesic). For **22,774 of the 70,842 distinct feature
  vectors (32.1%) the vector `tau x` is also in the file, and in 22,774 of 22,774 cases its
  signature is exactly `-sigma`**. Negating any other subset of those features, or Im(mu) instead
  of Re(mu), gives about zero matches. Hence 68% of rows lack their mirror partner, and
  mirror augmentation is an exactly labelled doubling of the data (note: it creates signature -14
  examples from the signature 14 knots).
- **Exp 4 (mirror symmetry; 8 seeds; `exp4_mirror.py`, `summarize_exp4.py`).** Same 3x300
  sigmoid body, grouped splits, 15 signature classes (-14..14, so mirror is the exact map
  `c -> 14 - c`). "aug" = trained on the training set plus its mirror images; "odd" = logits
  `g(x) + rev(g(tau x))`, exactly mirror-equivariant by construction, same parameter count as
  "plain". Test set = original grouped test rows, scored two ways: "weighted" counts each row (a
  vector with many copies counts many times), "once-each" counts each distinct feature vector
  once. Differences are paired by seed, 95% intervals from a t distribution (7 degrees of freedom).

  | training data (rows) | plain, weighted | aug - plain, weighted | odd - plain, weighted | aug - plain, once-each | odd - plain, once-each |
  |---|---|---|---|---|---|
  | 5% (9k) | 82.0 +/- 2.3 | +3.15 [+2.20, +4.11] | +1.62 [-0.50, +3.75] | +2.13 [+0.28, +3.98] | +0.20 [-1.67, +2.07] |
  | 10% (18k) | 85.8 +/- 2.6 | +3.36 [+1.55, +5.16] | +2.54 [+0.55, +4.53] | +2.35 [+1.22, +3.48] | +1.84 [+0.64, +3.03] |
  | 25% (45k) | 89.3 +/- 1.5 | +2.44 [+1.34, +3.55] | +1.47 [-0.04, +2.99] | +0.64 [-0.11, +1.39] | +0.64 [-0.19, +1.48] |
  | 100% (182k) | 94.1 +/- 1.3 | **+2.55 [+1.62, +3.48]** | **+2.64 [+1.65, +3.62]** | **+1.61 [+1.28, +1.94]** | **+1.80 [+1.53, +2.06]** |

  At 100% the aug and odd models are better than plain in 8 of 8 seeds under both weightings
  (full-data accuracies, weighted: plain 94.1, aug 96.7, odd 96.7; once-each: plain 89.2, aug
  90.8, odd 91.0), and their seed-to-seed spread is about a third of the plain network's (sd 0.4
  vs 1.3). The plain network contradicts its own mirror image on 4.8-11.2% of test rows (7.1% at
  full data under once-each weighting); aug still does on 2.0-4.8% (5.5% once-each at full
  data); odd on exactly 0. Reading: **with the full training set, enforcing mirror symmetry gives
  a robust gain of about +1.6 to +1.8 points (once-each) or +2.6 points (weighted)**; the earlier
  3-seed claim of a size-independent +2-3 points was weighting-dependent and is withdrawn. A
  small-data sample-efficiency advantage is **not** established: for the equivariant model the
  intervals at 5% and 25% include zero, while plain augmentation helps more at small sizes
  (+2.1 to +2.4 once-each at 5-10%).
- **Exp 5 (saliency versus training length; 8 seeds; `exp5_saliency_vs_training.py`,
  `summarize_exp5.py`).** Paper-style network, grouped splits, no early stopping, 60,000 steps
  (about 21 epochs; the notebook stops after about 700 steps), 16 checkpoints. Saliency = the
  notebook's mean |d loss / d x_i| (max-normalised), plus permutation importance on 10k validation
  rows; feature names are the CSV column names. Our v2 prediction was that the three-feature
  ranking appears only while the network is under-trained. **That prediction is falsified.**
  - The top 3 by saliency are exactly {Re(mu), lambda, Im(mu)} in **8 of 8 seeds at every
    checkpoint from 100 to 60,000 steps**, while validation accuracy rises from 83% (700 steps) to
    94.7%. Re(mu) is first at all but the first 100 steps.
  - The rest of the ranking does move: Spearman correlation of the full 17-feature saliency with
    the final one is 0.63 at 700 steps, 0.88 at 3,000 and 0.92 at 12,000; volume and torsion
    saliency rise from 0.08 (700 steps) to 0.32 and 0.27 (60,000), still below the cusp features
    (0.47-1.00). Permutation importance at 60,000 steps: Re(mu) 0.58, lambda 0.35, Im(mu) 0.33,
    volume 0.16, torsion 0.10, Re(short geodesic) 0.09 (accuracy drop when shuffled).
  - **Attribution versus information (to be confirmed with the same learner).** Both saliency and
    permutation importance rank *volume* above the short-geodesic features, yet in exp 2 adding
    volume to the cusp features gives nothing (R^2 0.544 vs 0.546) while the short-geodesic group
    gives +4.7 accuracy points. Exp 2 used boosted residual regression, exp 5 an MLP classifier, so
    the clean test (add-one-group with the MLP) is still to run. If it holds, it is a concrete
    case where gradient and permutation attribution point at a feature that carries no extra
    information while missing the one that does.
- **Exp 6 (information test with the same MLP; 6 seeds; `exp6_group_ablation_mlp.py`,
  `summarize_exp6.py`).** Paper-style network, grouped splits, best-parameter early stopping; add one
  feature group to the 3 cusp features, or drop one group from all 17. Test accuracy in points,
  mean over 6 seeds; differences paired by seed with 95% intervals (t, 5 degrees of freedom).
  Once-each weighting (stable; each distinct vector counted once):

  | group | added to cusp 3 | dropped from all 17 |
  |---|---|---|
  | (reference) | cusp 3 = 82.05 | all 17 = 88.92 |
  | short geodesic (Re, Im) + injectivity radius | **+5.12 +/- 0.57** | **-4.15 +/- 0.70** |
  | torsion degrees | +1.31 +/- 0.45 | -1.65 +/- 0.57 |
  | volume | +0.72 +/- 0.20 | -0.78 +/- 0.59 |
  | Chern-Simons | +0.10 +/- 0.45 | not run |
  | cusp volume | -0.04 +/- 0.23 | not run |

  Under the multiplicity weighting the same ordering holds but the intervals are wide (short
  geodesic +5.4 +/- 2.9 added, -1.2 +/- 2.1 dropped; torsion +2.3 +/- 2.4 and -2.0 +/- 1.9),
  because a few high-multiplicity vectors dominate the test set. Reading: for the MLP too, the
  short-geodesic group carries by far the most information beyond the cusp features, torsion
  comes second, volume adds under one point and Chern-Simons and cusp volume nothing. This
  agrees with the boosted-regressor result of exp 2 and rules out that exp 2's ordering was a
  learner artefact.
- **Exp 5b + exact redundancy: attribution measures reliance, not information** (8 seeds;
  group-level permutation in `exp5_saliency_vs_training.py`; identity check
  `redundancy_check.py`). At 60,000 steps, shuffling a WHOLE feature group at once (so correlated
  members cannot hide each other) costs the network, in accuracy points on the validation rows:
  cusp 3: 76.9 +/- 1.3; **volume 15.8 +/- 1.8**; short geodesic + injectivity radius 12.2 +/- 1.4;
  torsion 10.4 +/- 1.2; **cusp volume 5.2 +/- 1.2**; symmetry 3.0; Chern-Simons 1.4. The
  information tests of exp 6 (once-each) rank the same groups differently: short geodesic
  +5.1 added / -4.2 dropped; torsion +1.3 / -1.7; volume +0.7 / -0.8; cusp volume -0.04 (added).
  **The released file has an exact redundancy: `cusp_volume = longitudinal_translation x
  Im(meridional translation)` on all 243,746 rows (maximum error 0).** So cusp volume carries
  exactly zero information beyond the cusp features, yet the network relies on it enough that
  shuffling it costs 5.2 points, and volume (information +0.7) costs 15.8, more than the short
  geodesic group (information +5.1). Hence both gradient saliency and permutation importance
  rank groups by reliance, and that ranking does not match information content. This is a
  ground-truth example for the attribution-reliability study; to be tested next: whether
  retraining without cusp volume leaves accuracy unchanged (exp 6 says the added value is ~0) and
  whether a conditional or retraining-based attribution recovers the information ordering.
- Researcher runs (sklearn, not re-checked by us): 17-64-32-14 network gets 95.8-96.0% on a row
  split, 92.7-93.6% grouped, 88.6-89.2% when each distinct vector is counted once; calibrated
  rule 82.5-82.9% and cusp-only network 82.6-83.0% on the once-each set; the 14 non-cusp features
  alone score 25.6%; adding Im(short geodesic) to the cusp features gives +2.5 points, torsion
  degree +1.3, Re(short geodesic) +0.8 (one seed). **Test-set weighting matters** (multiplicity
  vs once-each) and must be reported both ways.
- **Nature Methods read in full** (SI unreachable): a linear model on the slope alone also
  reaches 78%; error bars only from 10 retrainings; split sizes, steps, learning rate and batch
  size not stated; saliency is the mean absolute gradient of the loss (Eq. 3), while the main
  text says "derivative of outputs".
- A guess we tested and **rejected**: the injectivity-radius column is not simply half the real
  part of the shortest geodesic. SnapPy 3.3.2 has no injectivity-radius method, so computing it
  on fresh knots is a technical risk (matters only for the full-paper extension).

## 4. Plan and falsifiable predictions

1. **Protocol study (Q1).** Grid over split type (row / grouped / once-each), early stopping rule
   (notebook-style vs best-parameters), model size, 5+ seeds; paired differences with intervals.
   Prediction: split type shifts accuracy by a few points, under-training by more than ten.
2. **Saliency vs training (Q2).** Reproduce the notebook's saliency on an under-trained network,
   then on a well-trained one, with corrected labels; track the ranking over epochs; add
   permutation and drop-column importance. Prediction: the top-3 cusp ranking appears only
   while the network is under-trained; short-geodesic and torsion features rise with training.
3. **Theory link (Q2).** Regress the residual `2 sigma - slope` on the features of the refined
   theorem's correction term (arXiv 2111.15323, Thm 1.3, to be read in full); test whether
   slope + correction reproduces the network's extra accuracy.
4. **Mirror-odd model (Q3).** Derive and verify with SnapPy how mirroring acts on the 17 features;
   odd parametrisation `f(x) - f(mirror x)`, augmentation, oddness-violation diagnostic,
   sample-efficiency curves.

**Status of this plan after experiments 1-4 (honest):** item 1 (protocol study) partly done:
split type and weighting measured, early-stopping rule not yet varied, once-each weighting not
yet reported. Item 2 is run (exp 5): the Nature top-3 ranking is **not** an artefact of under-training
(stable in 8 of 8 seeds from 100 to 60,000 steps); the mismatch between attribution (gradient, permutation, also at
group level) and information (exp 6) is now established with an exact ground-truth case (cusp volume). Item 3 has a first positive test (one theorem-derived scalar
recovers about 29% of the short-geodesic gain; control passes) and the theorem's own hypotheses
were then tested on 21,119 fresh SnapPy knots (exp 7): the odd-gated correction is accurate where it
applies (R^2 about 0.7, right sign, parity matters) but that regime is about 1.6% of typical knots, so
it does not explain the typical short-geodesic gain. The ML-side test (exp 8-9) then showed that
handing a network the odd-gated sums raises exact accuracy by 2.5 +- 0.6 points (MLP, 8 seeds) with a
parity-shuffled control at about zero: linking-number parity is missing information, not noise.
Item 3 of the plan is therefore done in a first, controlled form (to be extended to the released
knots only if their linking numbers can be computed). Item 4 is
done at 8 seeds with both weightings (robust at full data; small-data advantage not established).

**4-page workshop version:** items 1, 2 and a short version of 4; **full paper:** add item 3 in
depth, a second target (slice genus or s-invariant), the theorem-aligned shift on fresh SnapPy
data, and the search for the constant `c`.

## 5. Why this fits the four "brownie point" criteria

| criterion | how |
|---|---|
| Mathematical ML | mirror symmetry (Z2-odd models); testing a proved inequality's correction term against what a network learns; attribution against a known ground truth |
| Original work, beyond a workshop | reconciled evaluation protocol plus a mathematical explanation of what the network learns; a route to TMLR first, then ICLR/AISTATS |
| Knot theory + ML | signature, hyperbolic and cusp geometry, SnapPy-generated data |
| Base paper in a reputed journal | Nature 2021 (experiment) and Geometry & Topology 2024 (proofs) |

It does not overlap with the lattice-knot project in `srinjoysom11/-K-NOT_THEORY`.

## 6. Risks

- Competitors re-use the same CSV (above). Mitigation: frame the paper as an audit plus a
  mathematical explanation, cite 2611.10186 for the label swap, repeat the searches in the week
  of submission.
- Part of the story (well-trained networks reach 92-96%) is already visible in 2611.10186 and
  2502.02417; our contribution must be the leak-free protocol, the decomposition and the theory
  link, not the accuracy number.
- Q2's prediction may fail (the cusp ranking may persist); that is then a clean negative result
  about robustness, still reportable.
- The original JAX notebook has not been executed (we read its source); the Nature
  Supplementary Information could not be reached.
- Disclosure: ICLR 2027 (and ICML) require an AI-use disclosure section; formulating math claims
  and assisting proofs are listed as required items. We must disclose the use of an AI coding
  assistant and rerun every reported experiment ourselves.

## 7. What we need from the owner

1. Redirect if you prefer another problem; otherwise we execute this plan.
2. The Nature **Supplementary Information** and **Peer Review File** (PDFs
   `41586_2021_4086_MOESM1_ESM.pdf` and `..._MOESM2_ESM.pdf` on the article page; their host is
   blocked here): split sizes, training details, short-geodesic theorem.
