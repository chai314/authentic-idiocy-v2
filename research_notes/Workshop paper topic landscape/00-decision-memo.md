# Decision memo: the problem we will work on (2026-11-26)

Status: proposal for the owner to approve. Evidence is cited from the notes in this folder and
from our own checks. Anything not marked VERIFIED is a second-hand claim.

## 1. The problem

The Nature 2021 paper by Davies et al. ("Advancing mathematics by guiding human intuition with
AI", Nature 600, 70-74) is the standard example of AI-guided mathematical discovery. In its knot
experiment a network predicts the **signature** of a hyperbolic knot from 17 geometric
invariants; saliency points at three features (longitudinal translation, real and imaginary
part of meridional translation); a human combines them into the **natural slope**
`Re(lambda/mu)`, and the authors prove `|2 sigma - slope| <= c * vol * inj^-3` (Geometry &
Topology 28, 2024, arXiv 2111.15323).

**Question.** What does the network add beyond what a human-derived formula already gives, and
can its attributions be trusted? Reproduce the experiment from scratch, audit it with
leak-free splits and calibrated baselines, then add mathematically principled models and tests
that the original study did not run.

## 2. Why this fits the four "brownie point" criteria

| criterion | how this fits |
|---|---|
| Mathematical ML | signature is odd under mirror image, so a Z2-odd (equivariant) model is natural; the paper's theorem makes quantitative predictions we can test; attribution is checked against a known ground truth |
| Original work beyond a workshop | audit + equivariance + theory-aligned out-of-distribution tests + extremal search for the constant `c` give a path to a full paper (TMLR first, then ICLR/AISTATS) |
| Knot theory + ML | signature, hyperbolic geometry, cusp geometry, SnapPy-generated data |
| Base paper in a reputed journal | Nature 2021 (ML experiment) and Geometry & Topology 2024 (proofs) |

It does not overlap with the lattice-knot project in `srinjoysom11/-K-NOT_THEORY`.

## 3. What we verified ourselves (released DeepMind CSV, 243,746 rows)

Script: `scratch_scripts/davies_audit/verify_dataset.py`. Data came from the official repository
`google-deepmind/mathematics_conjectures` (data licence CC BY 4.0 per its README).

- Only **70,842 distinct feature vectors** exist; duplicated vectors never have conflicting
  signatures; all signatures are even; 14 classes from -12 to 14. VERIFIED.
- Under a random row-level split (like the released notebook's), **76.5% of test rows have an
  exact duplicate in the training set**. VERIFIED.
- The natural slope correlates with the signature at **r = 0.973**. VERIFIED.
- On a duplicate-free (grouped) split, rounding `a * slope` to an even integer reaches
  **84.7% +/- 0.6** (3 seeds; `a` fitted on training groups only, `a` = 0.422); the
  uncalibrated rule (slope / 2) reaches **74.1% +/- 1.5**. VERIFIED. Note: another researcher
  measured 82.6% for a similar rule, so the number is sensitive to quantisation and clipping
  choices. We must fix one protocol and report it.
- **Not verified:** the network's own accuracy (second-hand: about 78-82%); the researcher's
  scikit-learn replica gave 80.5-82.0% on duplicate-free splits, but we have no matching run of
  our own yet. Our gradient-boosting baselines were unstable (41-48%) and are discarded.
- A guess we tested and **rejected**: the injectivity-radius column is not simply half the real
  part of the shortest geodesic (fails by up to 0.32 on some rows). SnapPy 3.3.2 has no
  injectivity-radius method, so computing that feature on fresh knots is an open technical risk.

**Verified by reading the official notebook source** (`google-deepmind/mathematics_conjectures`,
`knot_theory.ipynb`) and by our own test:

- **Swapped display labels.** The notebook's display-name table (code cell 3) labels the column
  `meridinal_translation_imag` as "Re(Meridional translation)" and `meridinal_translation_real`
  as "Im(Meridional translation)". The data columns themselves are correct: using them as named,
  the slope correlates r = +0.973 with the signature, and with the two swapped r = -0.002
  (script: `scratch_scripts/davies_audit/`, run by the coordinator). The notebook's own slope
  function (cell 11) also uses them as named. So the saliency plot's labels for these two
  features are exchanged. The Nature paper's Fig. 3a labels its top bar "Im(Meridional
  translation)", which is consistent with that swapped table (the replica's most salient column is
  the one named `...real`). We have not seen the Supplementary Information, so we cannot say
  whether the printed figure itself was made from that table.
- **Output layer one unit short.** The last layer has `(max - min) / 2` units, but there are
  `(max - min) / 2 + 1` signature classes (cell 4).
- **Early stopping returns the worse parameters.** The loop returns the current parameters at the
  step where validation loss first rose, not the best ones (cell 6).
- **Split.** Default 75% / 12.5% / 12.5% random row split (cell 3), so duplicates leak (see above).
- Notebook comments say test accuracy "should be in the low 80%s"; the paper says 78%.

**Verified by reading the Nature Methods in full** (Supplementary Information not readable):
the paper itself reports that a **linear model on the slope alone also reaches 78%**, the same
as the network, and says the three-feature network reaches "the same level"; the only error
bars are 95% intervals over 10 retrainings; the train/validation/test split, number of steps,
learning rate and batch size are not stated in the main text or Methods; saliency is the mean
absolute gradient of the **loss** (Eq. 3), while the main text says "derivative of outputs".
Dataset construction: Regina census up to 16 crossings (about 1.7 million knots) and
`random_link` diagrams with 80 crossings (about 1 million, de-duplicated); the released CSV is a
much smaller, heavily duplicated file (reason unexplained).

**Researcher findings not re-checked by us:** each split is standardised with its own
statistics; the dataset is not mirror-closed (about 32% of distinct rows have their mirror image
present); the theorem's bound is vacuous on most rows of this dataset (median bound about 41
against a spacing of 4 between admissible values of 2 sigma), so the released data barely probes
the regime where the theorem matters.

## 4. Research questions (each falsifiable)

1. **Baselines and leakage.** With duplicate-free splits and 5+ seeds, does the MLP beat a
   calibrated one- or two-parameter slope rule? Prediction: it does not, by more than noise.
2. **Attribution reliability.** Do saliency rankings stay the same across seeds, architectures,
   normalisation and attribution methods (gradient, integrated gradients, permutation,
   drop-column)? Prediction: the top feature is stable, ranks 2-3 are not.
3. **Mirror-odd models.** Does enforcing `f(mirror(x)) = -f(x)` improve sample efficiency, and
   how large is the oddness violation of the plain MLP? Needs the exact action of mirroring on
   the 17 features (to be derived and checked with SnapPy).
4. **Theory-aligned shift.** Train on low volume or large injectivity radius, test on the
   opposite regime; does the error scale like the theorem and Conjecture 7.4 predict
   (square root of volume)? Needs fresh SnapPy data (about 0.33 s per knot while the machine
   was loaded; roughly 4-5 core-hours for 50,000 knots, to be re-timed on a quiet machine).

## 5. Scope

- **4-page workshop version:** questions 1-3 plus a short pitfalls list; 5 seeds, confidence
  intervals, one CPU-only pipeline.
- **Full paper:** add question 4, extremal search for the constant `c` and for Conjecture 7.4,
  symbolic regression of the residual, and a second target (slice genus or s-invariant).

## 6. Risks

- Novelty is "probably novel", based on web searches without a forward-citation index. Two
  prior works touch parts of it: Davis (arXiv 2112.04324, a qualitative critique) and the KAN
  paper (arXiv 2404.19756, a small symbolic model at 81.6%). Re-run the search in the week we
  submit; an active group publishes repeatedly in this area.
- The original JAX notebook has not been executed (we read its source). The Nature main text
  and Methods have been read; the Supplementary Information and Peer Review File could not be
  reached (blocked host), and they hold the split sizes and the short-geodesic theorem.
- Result could be a clean null (the network adds nothing). That is still publishable as an
  audit, but the framing must say so honestly.
- Disclosure: ICLR 2027 and ICML 2026 require an AI-use disclosure; we must disclose the use of
  an AI coding assistant and rerun every reported experiment ourselves.

## 7. What we need from the owner

1. Approve (or redirect) this problem.
2. The Nature **Supplementary Information** and **Peer Review File** (PDFs `41586_2021_4086_MOESM1_ESM.pdf`
   and `..._MOESM2_ESM.pdf` on the article page; their host is blocked here). We need the
   split sizes, training details and the short-geodesic version of the theorem.
3. Optional: free-tier GPU access is not required for questions 1-3.
