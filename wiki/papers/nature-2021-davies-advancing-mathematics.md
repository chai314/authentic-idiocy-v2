---
doi: 10.1038/s41586-021-04086-x
title: Advancing mathematics by guiding human intuition with AI
authors: Davies et al.
date: 2021-12
venue: Nature 600 (2021), pp. 70-74
url: https://www.nature.com/articles/s41586-021-04086-x
code: https://github.com/google-deepmind/mathematics_conjectures
topics: [knot theory, signature, hyperbolic geometry, AI-guided discovery]
verified: true
---
# Advancing mathematics by guiding human intuition with AI

## One-line summary
A DeepMind / Oxford / Sydney collaboration proposes a loop of hypothesis, supervised learning, gradient attribution and human conjecturing, and applies it to two problems; the knot-theory case yields the "natural slope" and a proved inequality between twice the signature and that slope, bounded by volume times the cube of the inverse injectivity radius.

## Key claims (numbered)
1. A supervised model can detect a relationship between hyperbolic-geometry invariants of a knot and its signature (78% test accuracy against a 25% chance baseline, no error above +/-2).
2. Gradient-based attribution points to the cusp shape (real and imaginary parts of the meridional translation, and the longitudinal translation) as the relevant inputs; a model on those alone matches the full model.
3. A new quantity, the natural slope Re(lambda/mu), is linearly related to the signature; a linear model on slope alone also scores 78%.
4. A first conjecture, |2 sigma - slope| < c1 vol + c2, was refuted by braid-closure counterexamples.
5. Theorem (proved in the companion paper): |2 sigma - slope| <= c vol inj^-3 for every hyperbolic knot; empirically c >= 0.23392, and c <= 0.3 is conjectured.
6. Consequences: the signature controls non-hyperbolic Dehn surgeries; the natural slope controls surface genus in the 4-dimensional half-space bounded by the knot.
7. The second case study (Kazhdan-Lusztig polynomials, combinatorial invariance for symmetric groups) is out of scope for this repo.

## Method
Framework: pick a hypothesised relation between objects X(z) and Y(z), generate data from a chosen distribution, train a network, compute attribution, let the mathematicians conjecture and prove, optionally change the sampling distribution. Attribution is gradient saliency (Methods Eq. 3: mean absolute gradient of the loss with respect to each input feature, averaged over a dataset; the main text describes it as the gradient of the outputs).

## Setup (data, features, model, training)
- Data (SnapPy): (1) all knots up to 16 crossings from the Regina census, about 1.7e6; (2) random 80-crossing diagrams from SnapPy `random_link`, about 1e6, de-duplicated by identical computed invariants; (3) braid closures (4-, 5-, 6-braids; n = 11,756 / 13,217 / 10,897; 10-60 crossings) built to refute the first conjecture. Hyperbolic knots only. SnapPy failures: triangulation 0.6-1.7%, injectivity radius 2.8-7.8% (5.2% on Regina), 5-minute time-out per invariant. No total dataset size is printed (the two generic sets sum to about 2.7e6 by my arithmetic).
- Features (Fig. 3a): Re/Im meridional translation, longitudinal translation, Re/Im short geodesic, injectivity radius, cusp volume, volume, Chern-Simons, symmetry group (categorical, one-hot), torsion degree, adjoint torsion degree. Complex numbers become two reals; z-scoring is described as subtracting the mean and dividing by "the variance". Total input dimension not stated.
- Target: signature as a multi-class label (distinct signature values), cross-entropy loss.
- Model: MLP, hidden sizes [300, 300, 300], sigmoid, Adam, "fixed number of steps". Steps, learning rate, batch size, split ratio, number of classes not stated.
- Saliency CIs: 95% intervals over 10 retrainings with different train/test split and seed. Compute: "several hours" on one GPU.

## Key reported results
- Main model: 78% test accuracy, no errors beyond +/-2, chance 25% (no error bar given).
- Fig. 3a (pixel-measured, +/-0.01): Im(meridional translation) 0.99, longitudinal translation 0.66, Re(meridional translation) 0.485; every other feature at most 0.07.
- Slope-only linear model: 78%. Three-feature MLP: "same level" (no number).
- Theorem constant: c >= 0.23392 observed; c <= 0.3 conjectured.
- Fig. 2 sanity rows: volume 2.0299 / CS 0 / meridional translation i / signature 0; volume 2.8281 / -0.1532 / 0.7381+0.8831i / -2; volume 3.1640 / 0.1560 / -0.7237+1.0160i / 0.

## Caveats / suspicious points
- Read: main text, Methods, Extended Data, references, from nature.com. NOT read: Supplementary Information and Peer Review File (host blocked), so protocol details that live there are missing.
- The 78% has no error bar, seed count or split size; the chance baseline (25%) is undefined; the only non-trivial comparator is the slope-only linear model. Which dataset (random, Regina or union) the 78% refers to is not stated.
- Main text and Methods describe the saliency differently (gradient of outputs vs mean absolute gradient of the loss); the dataset it is averaged over is not stated; the normalisation of the "Normalized attribution score" is not stated.
- Fig. 3a ranks Im(meridional) above the longitudinal and real-meridional bars, while Fig. 3b and the slope definition emphasise Re(meridional); no Re/Im swap is mentioned by the authors, but the figure labels versus the released code are unchecked.
- The paper's "conjecture" (linear in volume) is a different and refuted statement from the proved inj^-3 theorem; do not conflate them.
- Data/code availability names only the organisation URL https://github.com/deepmind; no repository name, dataset sizes or licence. The released CSV described elsewhere in this repo (243,746 rows, 70,842 distinct feature vectors, from another wiki entry) cannot be matched to any size in the paper.

## Reproduction notes
- SnapPy plus the Regina census (or `random_link`) gives all inputs and the signature on CPU; training the 3x300 sigmoid MLP is cheap on 4 CPU cores.
- Decide and report explicitly: split ratio, steps, learning rate, batch size, class set, handling of rows with failed injectivity radius, std versus variance in z-scoring, sign and orientation convention of SnapPy cusp translations (whether the longitudinal translation is real), and which saliency definition is used (implement Eq. 3 literally; also report output-gradient saliency).
- Fig. 2's three rows are good unit-test vectors (the volumes look like the 4_1, 5_2 and 6_1 knots; the paper does not name them, my identification, unverified).
- Beyond the paper: add error bars over seeds for the accuracy, stronger non-NN baselines, held-out-by-crossing-number or volume splits, and attribution stability across seeds and methods.

## Related papers (arXiv IDs)
- 2111.15323: "The signature and cusp geometry of hyperbolic knots" (Davies, Juhasz, Lackenby, Tomasev; Geometry & Topology 2024), the mathematics companion with the proofs. It is the Geometry & Topology companion paper, NOT this Nature paper (the Nature paper cites it as ref. 27, "in the press").
- Cited by the Nature paper in the knot area: 1610.05744 (Hughes, neural network for knot invariants), 1912.10086 (Levitt, Hajij, Sazdanovic, Jones polynomial big-data), and Jejjala, Kar, Parrikar, "Deep learning the hyperbolic volume of a knot" (Phys. Lett. B 799, ref. 24; no arXiv ID is given in the Nature reference list).
- Other entries in this wiki that discuss or re-test the Nature paper (IDs taken from those entries, not verified here): 2112.04324, 2404.19756, 2211.01404, 2502.12243, 2111.15161.
