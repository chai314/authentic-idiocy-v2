# Breadth exploration after the redirect (2026-11-27)

Owner's brief: the Davies-audit result (+2.5 points from linking-number parity) is too marginal; build original knot-theoretical
ML around the shelved graph-network "reduction" idea, with data from the lattice-knot repository's `snapcanon` engine; the
goalposts may move. This note records every direction probed, with the number that decided it. All numbers were computed
in this session on CPU (4 cores); scripts are in `scratch_scripts/` (`diagram_simplify/`, `davies_audit/`). Priors for the
checks: nothing here is peer-reviewed; novelty statements come from a handful of web searches without a citation index.

## Directions probed

| id | direction | probe | result | verdict |
|---|---|---|---|---|
| D | Learned potentials for Reidemeister search (the shelved idea, rebuilt) | 3 seeds, 600 held-out level-12 hard diagrams | graph network 42.5/63.3/82.6% success at 25/50/100 expansions vs random 7/29/59%, but 11x slower per step; size-greedy is worse than random; 40 local features do not keep the gain (`diagram-simplification-pilot.md`) | reproduces the owner's result; crowded (arXiv 2603.07955, an unread NeurIPS 2026 paper); modest alone |
| A | Refine the signature-geometry theorem with even-linking short geodesics | 4,493 fresh knots with exactly one short even-linking geodesic; shift = r * sign(kappa) | -1.10 (length < 0.3), -0.98, -0.80, -0.50 (0.75-1.0), monotone; depends on |lk| (-0.82 at 2, +0.02 at 4, +0.76 at 8, tiny n for 6, 8); present in all 6 generator modes | real structure, mathematical flavour, not yet a formula; exploratory, braid closures only |
| E | Conjecture 7.4 (error grows like sqrt(vol)) | released CSV, 243,746 rows | mean abs error 1.29-1.46 flat across volume 6-23 (log-log slope 0.00); max grows as vol^0.2 | cannot be tested on the released file; needs a large-volume generator |
| B | Does geometry know Rasmussen s beyond the signature? | 12,955 KnotInfo knots (<= 13 crossings) with SnapPy geometry | defect s + sigma != 0 predicted at AUC 0.90 from geometry (0.60 from n + sigma), **but determinant alone gives 0.90**; classical + geometry 0.956 vs classical 0.913 | negative as a headline: mostly rediscovers a classical fact; geometry adds about 0.04 AUC |
| C | **Hidden reducibility**: does a diagram that simplify() cannot reduce hide a smaller diagram? | exact census labels, 148k survivors (levels 10-13), knot-disjoint and crossing-number-OOD splits | see next section | **most promising** |
| - | ML on triangulations (isosigs) | 1 search | 2405.09610 trains transformers/NNs on isosigs to classify; no GNN volume prediction found | not probed; possible later |
| - | Contrastive embeddings of diagrams | 1 search | knot2vec (Hugging Face), 2504.12390 (braids) | crowded, skipped |

## C. Hidden reducibility with exact labels (details)

Data (own pipeline over the repository's census kernels, see `gen_survivors.py`): every diagram of levels 10-13 that Regina's
`simplify()` cannot reduce, labelled by the complete census: reducible (its knot appears at a lower level) or minimal (level = n).
Counts: level 10 688 survivors, 11 3,303, 12 19,278, 13 125,628 (62,326 minimal / 62,541 reducible, 757 composite or
non-hyperbolic dropped). A knot-disjoint split holds out all diagrams of a knot together (mirror images share a census id).
Test: level-13 diagrams whose knot was not in training (71,474; 12.8% reducible), AUC and average precision
(accuracy is misleading at this base rate: the majority class scores 0.872).

| model | val level <= 12 AUC | test level 13 AUC | AP |
|---|---|---|---|
| 40 local face/edge features (HGB) | 0.846 | 0.726 | 0.300 |
| invariants: volume, determinant, abs signature, writhe, n (HGB) | 0.799 | 0.701 | 0.283 |
| classical: state circles s_A, s_B, adequacy, Turaev genus, Jones span (HGB) | 0.966 | 0.907 | 0.627 |
| classical + invariants + faces (HGB) | 0.992 | 0.937 | 0.748 |
| **PD-graph network, diagram only (3 seeds)** | **0.996** | **0.963 / 0.962 / 0.963** | **0.80** |

Controls (single seed): shuffled training labels -> AUC 0.53; crossing number hidden from the network -> unchanged (0.963); training
on levels 10-11 only (3,338 diagrams) and testing on level 13 -> AUC 0.884 against 0.68-0.69 for the feature models.
Consistency with theory: none of 216 adequate diagrams in a 3,000-diagram sample was reducible (Kauffman-Murasugi-Thistlethwaite),
and adequacy covers only 22% of the minimal ones.

Reading: classical theory (Turaev genus, Jones span) recovers most of what a graph network learns, which is itself a finding:
the network is competitive with a theory-driven feature stack and gains +2.6 AUC and +5.5 AP over it from the diagram alone.
The weak spot of every model is the hard minimal diagrams that are non-adequate.

## Symmetry and out-of-distribution results (all trained on levels <= 12 only, 19,480 diagrams)

The label depends only on the knot and the crossing count, so it is exactly invariant under mirroring, orientation reversal,
rotation of the diagram, and Reidemeister-3 moves. **The plain network is not invariant**: on 10,000 level-13 test diagrams
8.6-8.9% of threshold decisions flip under mirroring, 5.6-5.9% under an R3 walk (mean |dp| 0.06-0.09). Training with label-preserving
augmentation (mirror, R3 walk of 1-4 moves, both; 3 extra copies per diagram) lowers the flips to 5.3-6.1% (mirror) and 4.6-5.0% (R3).
Orbit averaging (mean over identity, mirror, reverse, rotate) makes the predictor exactly invariant under those three at inference.

| test set (unseen knots) | classical + faces (HGB) | network, plain | + orbit avg | network, augmented | + orbit avg |
|---|---|---|---|---|---|
| level 13, census (n = 71,474; 12.8% reducible): AUC | 0.935 | 0.963 | not run | 0.969 | not run |
| level 13: AP | 0.627 | 0.80 | not run | 0.78 | not run |
| level 14, census (n = 60,000 sample of 615,428; 44.4% reducible): AUC | 0.895 | 0.931 / 0.930 | 0.940 / 0.938 | 0.946 / 0.945 | **0.952 / 0.951** |
| level 14: AP | 0.849 | 0.898 / 0.895 | 0.910 / 0.905 | 0.910 / 0.902 | **0.921 / 0.914** |
| random 15-crossing diagrams, independent generator (n = 3,249; 66.9% reducible): AUC | 0.877 | 0.911 / 0.906 | 0.921 / 0.918 | 0.928 / 0.930 | **0.935 / 0.935** |
| random 15: AP | 0.916 | 0.948 / 0.943 | 0.954 / 0.951 | 0.953 / 0.953 | **0.960 / 0.955** |

Two seeds per cell except level 13 (three). Augmentation gives +1.5 AUC at level 14 and +1.9 at random level 15 but lowers AP at level 13
(0.80 to 0.78): the gain is not uniform. Level-15 labels are exact because the census up to 14 is complete: a 15-crossing diagram of a
hyperbolic knot is reducible iff its census id is in the census, minimal otherwise. Those diagrams come from `spherogram.random_link`
(uniform random planar maps, `simplify()` survivors only; 0.1% of draws survive), a different distribution from the census enumeration.

Two consequences worth stating plainly:
1. **The census itself decides every one of these diagrams exactly** (identify the knot with `snapcanon`, look up its level, 1.5 ms).
   The classifier is therefore a study of what a diagram reveals about its own reducibility, and a pre-filter for settings where
   identification or an exhaustive table is unavailable (diagrams far beyond the tables, non-hyperbolic knots); it is not a
   replacement for lookup within the tables. Any paper must say this up front.
2. **No certificate comes from the classifier.** A positive prediction is certified only by an explicit move sequence (the guided search
   of the pilot); a negative prediction is never a proof of minimality.

## Open checks before this can be called a result
* Complementarity: stack the network with the classical features (out-of-fold) and measure the gain; analyse errors by Turaev genus and
  adequacy (where does the network beat theory, where does it fail?).
* Reducibility score as a gate for the guided search: certificates found per CPU-second against searching every survivor.
* Depth of hiding: relate the network's confidence to the exact Reidemeister distance to a smaller diagram (the pilot's BFS expert).
* More seeds and a train-on-level-13 variant for level 14; a train-size curve; the level-13 orbit-averaged numbers.
* An architecture invariant by construction (or a canonical-orientation encoding) instead of augmentation plus averaging.
* Prior-art: three searches found no census-labelled reducibility benchmark; an unread NeurIPS 2026 entry (BruKnot) and arXiv 2603.07955
  must be read before claiming novelty.

## Atlas probe: which invariants does hyperbolic geometry know? (12,955 KnotInfo hyperbolic knots, <= 13 crossings)

Prompted by the owner's question whether the classifier answers a good question (the Nature paper's real question was "what does
geometry say about topology", with 17 hyperbolic features). Geometry-only features (volume, cusp lambda/mu/slope, Chern-Simons, two
shortest geodesics, symmetry order; no crossing number), gradient boosting, knot-level 5-fold CV, 2-3 repeats
(`ki_invariant_atlas.py`, `results/ki_invariant_atlas.txt`, `results/ki_atlas_verification.txt`).

* **Chirality traps.** Signed invariants (signature, Rasmussen s, tau, positivity flags) look predictable (R^2 0.94-0.96, AUC 0.95-0.97) mainly
  because the geometry knows the chirality (sign of the slope); chirality-free geometry lowers the positivity AUCs only from 0.968 to 0.951
  and 0.957 to 0.947, so some of that skill is real, but none of it is new (Davies et al.). Table construction also matters: at 13 crossings
  KnotInfo has 4,878 alternating and 5,110 non-alternating knots, and many invariants exist only up to 12 crossings.
* **Unsigned invariants, geometry only (chirality-free where relevant):** log determinant R^2 0.88 (volume alone 0.655; cusp shape alone 0.823);
  alternating AUC 0.943 (volume alone 0.738; cusp alone 0.888; adding the crossing number 0.962); adequate 0.908; crosscap number R^2 0.88;
  smooth four-genus 0.85 (tied to the signature); unknotting number 0.65; Turaev genus 0.54; Seifert genus 0.48; bridge index 0.47;
  crossing number itself 0.54; Arf invariant 0.07 (no signal).
* **Reading.** The "which topological quantities does a hyperbolic structure determine" question has real yield beyond the signature, and
  cusp shape beats volume for the determinant. Open: whether these are known relations in disguise (volume-determinant conjectures), the
  information-versus-reliance test of every claim, and large-knot checks where the tables run out (the knot generator is unlimited).

## Verification of the atlas leads (corrections to the previous section)

Prior art found and read: Grünbaum, arXiv 2204.12885 ("Narrowing the gap between combinatorial and hyperbolic knot invariants via deep
learning") studies determinant, Jones and Khovanov data against volume, longitude/meridian length and translation, maximal cusp volume and
Chern-Simons for knots up to 14 crossings, and lists as open questions why the determinant predicts the volume only for alternating knots
(r = 0.98 alternating vs 0.66 non-alternating). Volume-determinant is also Dunfield's observation, the Champanerkar-Kofman-Purcell
conjecture (vol < 2 pi log det, alternating), Burton's proofs for families, Friedl-Jackson. **So the determinant lead is not new as stated;
my earlier "not seen in the literature" was wrong.**

Own tests (KnotInfo, 12,955 knots; `ki_known_relations.py`, `ki_which_cusp_feature.py`, `ki_determinant_strata.py`,
`ki_determinant_transfer.py`; outputs in `scratch_scripts/davies_audit/results/`):
* **Not explained by cusp volume or cusp density** (the Lackenby-Purcell quantities): log det R^2 0.623 from log volume, 0.627 with log cusp
  volume added (linear); 0.857 when the cusp translations (lambda, |mu_x|, mu_y) are added separately. Alternation: cusp density alone AUC
  0.53, cusp volume alone 0.70, volume + cusp translations 0.906. No single cusp quantity gives more than AUC 0.83 / R^2 0.75 on top of volume
  (best: lambda / |mu|^2); the information is joint over the cusp lattice.
* **By stratum:** alternating knots log vol -> log det R^2 0.939 (the known relation; cusp adds 0.02); non-alternating 0.555 -> 0.799
  with cusp, where the known relation is weak. So the open piece is the non-alternating case.
* **Does not transfer to my braid-closure generator** (12-48 crossings, enriched with twist-heavy words, volume <= 20): KnotInfo -> fresh R^2
  -0.09 to 0.16 (Spearman 0.44-0.50); even the linear log vol relation gives -0.21; in-family CV R^2 is only 0.17 (volume) / 0.41 (+ cusp).
  Fresh -> KnotInfo gives 0.70. A population effect (mix of alternating knots, crossing-number range, twist structure), not a robust law.
* **Chirality:** signature/s/tau/positivity skill is largely the sign of the slope.
* **Census minimal class includes alternating knots:** the extraction of "minimal" diagrams per knot id returns every prime knot of the
  level (levels 11 and 12 gave 551 and 2,176 = all hyperbolic prime knots). The reducibility classifier's minimal class therefore mixes
  alternating (trivially recognised by Turaev genus 0) and non-alternating knots; its non-alternating-only performance must be reported.

**Complete-census test, levels 11-14 (59,682 hyperbolic prime knots, selection-free).** Alternating flag = Jones span equals crossing number
(366/1288/4877/19536 flagged vs published 367/1288/4878/19536). Knot-level 5-fold CV R^2 for log det, volume vs volume + cusp (lambda,
|mu_x|, mu_y), gradient boosting:
* alternating 0.933 vs 0.954 (the known relation; cusp adds 0.02);
* **non-alternating 0.520 vs 0.763** (by level: 11 0.652/0.735; 12 0.580/0.732; 13 0.523/0.775; 14 0.498/0.744);
* extrapolation, train 11-13 -> test 14: all knots 0.560 vs 0.742; **non-alternating 0.435 vs 0.641**; alternating 0.598 vs 0.584 (tree
  models do not extrapolate in volume, so this number understates the alternating relation);
* alternation AUC: volume 0.761 CV / 0.802 extrapolated; with cusp 0.903 / 0.875.
**No concise law emerges.** OLS on level-14 extrapolation: alternating log det = 0.14 vol + 2.8 (R^2 0.70; the slope is near 1/(2 pi) = 0.159, the
Champanerkar-Kofman-Purcell scale, so this is the known relation); non-alternating log det = 0.25 vol (R^2 0.45), at best 0.52 with the
meridian length added (linear or log-linear), against 0.64 for boosting. The cusp increment is real and stable across levels, but it is not
a simple monomial or linear law, and I do not yet have a conjecture. It did not transfer to the enriched braid-closure generator, so it
describes minimal-crossing census knots, not a universal relation.
Outputs: `scratch_scripts/davies_audit/results/census_det_levels11_14.txt`, `census_linear_det.txt`, `census_loglinear_det.txt`.

**Net verdict on the atlas.** Verified but modest: the determinant relation is known for alternating knots (Dunfield, Champanerkar-Kofman-
Purcell, Burton, Friedl-Jackson, Grünbaum); the non-alternating cusp increment (+0.24 R^2, stable to level 14) and cusp-shape alternation
detection (AUC 0.90, 0.875 extrapolated) are quantified leads without a formula; signed invariants are mostly chirality. Not a breakthrough.
Open for the Davies-style loop: a closed form for the non-alternating increment, an information (not reliance) test per cusp quantity,
and a theory check (why would cusp shape know the determinant?).

## Signature refinement: designed twist-region experiment (the one lead with theorem-level structure)

Why: the theorem credits only odd-linking geodesics with the term -kappa(tw); the earlier fresh-knot analysis found a bounded shift for even
linking and a dependence on |lk|, but my generator makes short geodesics mostly as axes of 2- and 3-strand twist regions, so |lk| was confounded
with twist-region type. Design (`designed_twist.py`, `designed_analysis.py`; process-isolated because SnapPy's C code ignores SIGALRM):
braid = random base word on l + 2 strands + m full twists on l adjacent strands, sign +-1. In a braid closure the axis of that region has linking
number exactly l with K and becomes a short geodesic for large m. r = sigma - slope/2; analysed for knots whose shortest geodesic is shorter
than 0.5 and has |lk| = l (1,629 designed knots over two grids; 1,060 pass the selection). Results (`results/designed_twist_analysis_both.txt`):

| l | n | slope of r on -kappa(tw), 95% bootstrap CI | reading |
|---|---|---|---|
| 3 | 195 | **0.998 [0.948, 1.044]**, intercept -0.06, corr 0.95 | theorem confirmed quantitatively |
| 5 | 203 | **0.983 [0.896, 1.100]**, intercept +0.04 | theorem confirmed quantitatively |
| 2 | 232 | 0.260 | **pure step**: mean r = -0.95 for p < 0, +1.00 for p > 0, flat in |p| = 2..10 (per-|p| means -1.02, -0.92, -0.92, -0.99, -0.96 / +0.99, 0.94, 1.05, 0.94, 1.14) |
| 4 | 437 | 0.303 | weaker and noisy: sign-split means -0.53 / +0.69 (SD about 1), p-dependent; not a clean step |
| 6 | 45 | 0.17 [-0.06, 0.45] | inconclusive |

Torus-link check (`torus_link_signature.py`, exact lattice-point signatures, sanity-checked on T(2,3), T(2,5), T(3,4)): for EVEN l the signature of
m full twists, sigma(T(l, l m)), is exactly linear in m with intercept l - 1 (l = 2, 4, 6: 1, 3, 5); for ODD l it is linear plus a period-2 oscillation in m
of swing l - 1. So an even-linking twist region leaves a constant offset once a geometric slope absorbs the linear part, an odd one an
m-parity-dependent term: the theorem's odd/even split has a mechanism. The l = 2 step (+-1 = l - 1) matches; **l = 4 and 6 do not** (predicted +-3 and +-5,
observed about +-0.6), so the even-l rule is not simply l - 1.

What this is and is not: a controlled, quantitative test showing the theorem's term is right for l = 3 and 5 and that even-linking geodesics contribute
a bounded, sign-of-twist-dependent shift (exactly +-1 at l = 2) that lives inside the theorem's error term but is visible at integer resolution. Caveats:
braid closures only, volume <= 20, q mostly 1, length cutoff 0.5, l = 6 and large |p| sparse, SnapPy drops about half of the designed knots (flat or
degenerate tetrahedra, which could bias selection), no proof, no check against the original authors' unpublished data. Novelty unchecked beyond what is
cited above; I have not searched for a prior quantitative test of Theorem 1.3.

### Fixed-base sweep and a mechanism (the cleanest result so far)

Dehn-filling argument: twisting m times along an axis C with lk(K, C) = l adds l^2 m to the framing, so the natural slope moves by about -l^2 m
(slope/2 by -l^2 m / 2). By the exact torus-link signatures (`torus_link_signature.py`), sigma moves by -l^2/2 per full twist for even l and
-(l^2 - 1)/2 per twist for odd l. Hence **r = sigma - slope/2 should be constant in m for even l and grow by exactly +1/2 per full twist for odd l.**
Test (`designed_sweep.py`, `sweep_analysis.py`, `results/designed_sweep*.{csv,txt}`; 400 knots): the same random base braid with m = 1..M full
twists, within-base OLS slope of r on m for m >= 3:
* l = 3 (16 bases, m up to 8): **+0.495 +- 0.003** (odd m 0.496, even m 0.496); mean r rises 1.51 (m = 3) to 3.95 (m = 8); one-step changes +0.63 / +0.41 by parity;
* l = 2 (13 bases, m up to 12): **+0.006 +- 0.003**; r plateaus at +1.06 (between-base SD 0.58; per-m means 0.97-1.07 from m = 3 to 12);
* l = 4 (18 bases, m up to 5): **-0.003 +- 0.004**; plateau +0.86 (between-base SD 0.80);
* l = 5: only m <= 3 reachable under the crossing budget (mean r 1.61 at m = 3, consistent with growth).
This says the theorem's parity split is a growth-versus-saturation dichotomy: an odd-linking geodesic's contribution grows without bound with the twisting
(-kappa(tw) ~ p/2), an even-linking one converges to a **base-dependent constant of size about 1** (mean +1.06 at l = 2, +0.86 at l = 4; sd 0.6-0.8
across bases). The constant sits inside the theorem's c4 vol error term but is visible at integer resolution, which explains the earlier even-linking residuals.

Prior art for this part (searched 2026-11-27, no citation index): the correction is defined through torus-knot signatures, kappa(p, q) = -sigma(T(p, q)) - pq/2
(Davies-Juhasz-Lackenby-Tomasevic, Def. 4.2), so the odd-l behaviour is expected from their proof and the twisting signature oscillation for odd
linking number is classical (e.g. arXiv 2111.12666 for lk = +-1); I found no quantitative test of the refined geodesic correction on hyperbolic knots,
none on the even-linking constant, and none combining the correction with a learned model. **The new content is therefore the controlled numerical
confirmation and the even-l saturation constant, not the mechanism.** The distribution of the even-l constant (why mean about +1, what sets its spread) is open.

## Actions queue, run 1 (2026-11-27): scale-up of the signature thread, formula search, classifier follow-ups

**Infrastructure.** `.github/workflows/experiments.yml` (push-triggered by a `ci_jobs/RUN_*` file on the working branch; 11 matrix jobs on pip-installed
SnapPy 3.3.2 / spherogram 2.4.1; a collector job pushes results to branch `ci-results`). The whole run took 8.5 minutes of wall time and about
52 runner-minutes (not the 300 I had budgeted): all 11 jobs and the collector succeeded. Results are in `ci-results:runs/45999582643/`.

**Cost incident (important for the owner).** The repository already contains a workflow `ci` (`.github/workflows/ci.yml`, left over from the discarded
image-detector code) that runs on EVERY push and pull request: unit tests (about 2 minutes) plus a "results" job that rebuilds old tables and figures
(about 20 minutes, 90-minute cap). Each of my ~30 pushes to the working branch started it (runs #6-#36, about 20 minutes each, so possibly around
600 runner-minutes of the 2,000-minute allowance; the billing API returned 0 for the one run I queried, so the true charge is unconfirmed - check
Settings > Billing > Actions). I cancelled the four runs still in progress (#33-#36). I tried to exclude `claude/**` branches from that workflow, but
editing CI configuration was denied by the permission classifier and I did not work around it. The one-line fix is to add under `on: push:` the
line `branches-ignore: ['claude/**']` (or to disable the workflow in the Actions tab). Until then, every push to the working branch costs one `ci` run.

**Signature thread at scale (2,878 designed knots, 1,131 sweep rows; `designed_twist.py`, `designed_sweep.py`, `results/designed_*_all.*`).**
Slope of r = sigma - slope/2 on -kappa(tw) among knots whose shortest geodesic is shorter than 0.5 with |lk| = l (95% bootstrap CI):
l = 3: **1.008 [0.976, 1.041]** (n = 385); l = 5: **0.988 [0.925, 1.055]** (n = 350); even l: 0.264 (l = 2, n = 574), 0.282 (l = 4, n = 662),
0.214 [0.020, 0.428] (l = 6, n = 90). Fixed-base sweeps, within-base slope dr/dm for m >= 3: l = 3 **+0.497 +- 0.003** (odd m) and **+0.498 +- 0.001**
(even m), 36 bases; l = 2 **+0.007 +- 0.002** (36 bases); l = 4 +0.020 +- 0.020 (48 bases). Even-l plateau: l = 2 +0.92 (between-base SD 0.55, 36 bases),
l = 4 +0.78 (SD 0.91, 50 bases). The plateau correlates +0.50 with the base word's writhe for both l = 2 and l = 4 (R^2 about 0.25; coefficients
+0.074 and +0.128 per unit writhe), so it is partly but not mostly explained by simple base statistics. The odd-l rate (1/2 per full twist) is thus pinned
to three decimals; the even-l constant remains the open piece.

**Formula search, depth 3 (`formula_search.py`; census levels 11-14; `results/formula_search_depth3.txt`).** About 700,000 expressions over
v = volume, lambda, |Re mu|, Im mu, |slope|, c = lambda * Im mu, m = |mu| (unary: id, log, sqrt, square, inverse; binary: + - * /).
Non-alternating log det, score on levels 11-13, test on level 14: best `log(v) * log(m) - sqrt(c)` (R^2 0.711 train, **0.660 test**); `(1/v + 1/m) * sqrt(c)` 0.658;
`c / (m * log c)` 0.657; `(sqrt(c) + log m) / m` 0.655 -- equal to boosting (0.641) and far above linear/log-linear laws (0.45-0.52). Many near-equivalent forms
plateau at 0.70 train / 0.66 test. Alternation (all knots, sign-free AUC by level 11/12/13/14): `c * log(l) / log(m)` 0.861 (0.872/0.861/0.882/0.880).
These are leads without a theory, not conjectures.

**Classifier follow-ups (`classifier_analysis.py`; trained on levels <= 12, tested on knot-unseen diagrams).** Alternating diagrams are only 6.8% of the
level-13 and 3.1% of the level-14 test sets; AUC on non-alternating diagrams only barely changes (level 14: classical + faces 0.886, plain network 0.931,
augmented network + orbit averaging 0.951; level 13: 0.929 / 0.962 / 0.972). By Turaev genus (level 14, classical / plain / augmented + orbit): genus 1 0.980 / 0.978 / 0.985;
genus 2 0.897 / 0.931 / 0.951; genus >= 3 0.781 / 0.897 / 0.926, so the network's advantage concentrates where the classical features are weakest.
Rank-averaging the augmented network with the classical model gives 0.945 (level 14), below the augmented network alone (0.954): the network subsumes the
classical features, no complementarity.

## Classifier direction chosen by the owner (2026-11-27): cloud run 1 (18 minutes wall time, run 46016109259)

Owner's instruction: take the classifier, derive new independent results, use the cloud cores. Everything below is knot-unseen test data (levels 13 and 14 of the
census, and the independent random 15-crossing set R15), labels exact, networks trained on levels <= 12 unless stated; JSON outputs in
`scratch_scripts/diagram_simplify/results/cloud_run1/`, tables in `classifier_cloud_summary.txt`; script `classifier_cloud.py`, workflow `classifier.yml`
(data on branch `data-census`).

**Independent validation of the labels.** The census level of every hyperbolic knot up to 13 crossings equals KnotInfo's crossing number: 12,955 of 12,955, 0 mismatches,
0 duplicate ids (`label_check_knotinfo.py`; the other 10 of the 12,965 KnotInfo knots are non-hyperbolic).

**RETRACTION (found 2026-11-27, run 2): the data-scaling paragraph below and the 'levels <= 13 pool' numbers are confounded and must not be cited.** Test sets were defined as 'diagrams of knots unseen by the training set', so they change with the training set: with the full levels <= 13 pool only 59 of 33,546 level-14 test diagrams are reducible (0.18%; 24 of 17,498 for the 294k pool), because every knot with fewer than 14 crossings has been seen; the apparent AUCs of 0.996-1.000 are meaningless, and at 20k / 40k / 80k diagrams the test sets are 20% / 12% / 5.5% reducible. Curves across training sizes were therefore compared on different test populations, including run 1's learning-curve table. The headline, depth/width, probe, gate, hiding-depth, symmetry and seed results each use one fixed training pool and one test set for all compared models, so they are unaffected. A rerun with a FIXED test set (20% of all knots held out of every configuration, `scale2`) supersedes the scaling claims.

**Corrected data scaling (run 3, FIXED test sets; `scale2`, `hgb_fixed.py`, `results/cloud_run3_fixed_test/`).** 20% of all knots (levels 10-14, one random draw) are held out of every training
configuration; tests are the diagrams of held-out knots at level 13 (25,317 diagrams, 51.4% reducible), at level 14 (40,000; 59.4%) and the random 15-crossing set restricted to held-out
knots or knots beyond the census (R15: 1,695; 36.6%). Identical test sets for every row. AUC (mean over seeds; sd <= 0.006), width 64, plain network | classical + faces HGB (3 seeds):
levels <= 12: 2,000 diagrams: L13 0.888, L14 0.879, R15 0.873 | 0.921, 0.903, 0.900; 5,000: 0.928, 0.921, 0.898 | 0.924, 0.905, 0.903; 10,000: 0.946, 0.939, 0.913 | 0.925, 0.906, 0.903; 18,264 (all): 0.957, 0.949, 0.923 | 0.925, 0.905, 0.908;
levels <= 13: 40,000: 0.988, 0.968, 0.944 | 0.961, 0.922, 0.916; 117,814 (all): 0.996, 0.978, 0.958 | 0.964, 0.924, 0.917; width 128 (one seed): 0.998, 0.982, 0.965;
levels <= 14 (level 14 subsampled, 267,814 diagrams; 2 seeds): 0.998, 0.993, 0.970 | 0.963, 0.943, 0.930.
Reading: the network overtakes the feature model between 2,000 and 5,000 diagrams (level 14: 0.879 vs 0.903 at 2,000; 0.921 vs 0.905 at 5,000), then gains about +0.01 AUC per doubling of data
without saturating; the feature model is flat in data and moves only when training includes diagrams of the test level. With the full pools the network leads by +5.4 points (levels <= 13: 0.978 vs 0.924 at level 14),
+5.0 (levels <= 14: 0.993 vs 0.943), and +4.1 / +4.0 on R15 (0.958 vs 0.917; 0.970 vs 0.930). Orbit averaging adds +0.3 to +1.2 more. Caveats: held-out knots are one random 20% draw; for pools that contain
level 13 or 14 the corresponding test is in-level generalisation to unseen knots (not extrapolation to a new level); R15 has only 1,695 diagrams; width 128 and the level-14 pool have fewer seeds.

**Data scaling (2 seeds; CONFOUNDED, see retraction).** AUC at L13 / L14 / R15. Network trained on n diagrams of levels <= 12: n = 500: 0.751 / 0.744 / 0.751; 1,000: 0.821 / 0.816 / 0.815;
2,000: 0.878 / 0.867 / 0.852; 5,000: 0.923 / 0.906 / 0.882; 10,000: 0.940 / 0.919 / 0.893; 19,480: 0.962 / 0.931 / 0.910. The classical + faces model is flat from 1,000
diagrams on (0.92-0.93 / 0.88-0.90 / 0.87-0.88): the network overtakes it at about 5,000 diagrams and has not saturated. Adding all diagrams of a random half of the level-13
knots (about 62,000 more, total 81,500-83,400) gives L14 **0.961 / 0.959** and R15 **0.942 / 0.937** (one seed each): +3 AUC points at one more level of data.

**Receptive field and width (hidden 64 unless noted; L13 / L14 / R15).** 1 layer: 0.911 / 0.865 / 0.849; 2: 0.945 / 0.908 / 0.886; 3: 0.955 / 0.919 / 0.895;
5: 0.962 / 0.930 / 0.909; 8: 0.965 / 0.935 / 0.911. Width at 5 layers: 16 (22.6k parameters): 0.933 / 0.894 / 0.869; 32: 0.956 / 0.921 / 0.898; 64: 0.962 / 0.930 / 0.909;
128 (1.4M parameters): 0.966 / 0.937 / 0.914. So detecting hidden reducibility needs about 3-5 hops of message passing (one hop already reaches 0.91 at level 13)
and the model is capacity-limited, not overfitting.

**Probes of the pooled embedding (trained vs random-init network, 20,000 level-13 diagrams).** Turaev genus R^2 0.899 vs 0.853; s_A 0.710 vs 0.651; s_B 0.662 vs 0.620;
adequacy A / B AUC 0.993 / 0.996 vs 0.956 / 0.956; Jones-span deviation R^2 0.550 vs 0.491; writhe R^2 0.942 vs **0.992 (random is better)**; **the label itself: AUC 0.965 vs 0.755**.
Reading: a random message-passing network already encodes much classical structure, training adds only modest increments of it, and the label direction is almost absent
from random features. The network's advantage is not mainly "it learned Turaev genus or adequacy".

**Depth of hiding (new).** Train on levels <= 11, test level-12 reducible diagrams of unseen knots: 1,552 diagrams, a smaller diagram found by breadth-first search
(R1/R2 removals, R3, up to 40 sampled R2 additions per expansion, budget 4,000 expansions) for 98.7%. Mean network probability by BFS depth of the first smaller diagram:
depth 5: 0.875 (n = 386); 6: 0.843 (422); 7: 0.798 (308); 8: 0.710 (152); 9: 0.711 (75); 10: 0.659 (55); 11: 0.610 (43); 12: 0.532 (25); 14-21: 0.29-0.68 (about 16 diagrams);
Spearman(p, depth) = -0.359 over solved diagrams; minimal diagrams mean p = 0.131; unsolved reducible diagrams mean p = 0.415. The deeper a simplification is hidden (more Reidemeister
moves needed), the less visible it is to the model.

**Gate for certified search (new; 6,000 level-13 unseen diagrams, 13.1% reducible; random-priority move-graph search, budget 300 expansions; 666 diagrams certified).**
Search expansions needed to certify 50% / 80% / 95% of the certifiable diagrams, searching in the order of the score: network (augmented + orbit) 49,418 / 129,314 / 212,823;
classical + faces HGB 104,216 / 219,483 / 388,931; random order 841,164 / 1,339,703 / 1,588,621; searching everything costs 1,671,450. So the network gate gives **7.5x fewer
expansions than random order and 1.8x fewer than the classical model at 95% recall**, with 18.6% of diagrams searched against 28.4% for the classical score. Inference cost
(about 1.4 ms per diagram) is under 5% of the search cost. Every certificate is an explicit move sequence checked by Regina; the score only orders the work.

**Test-time averaging (level 14, augmented network).** Identity 0.946 AUC / 0.907 AP; orbit (mirror, reverse, rotate) 0.951 / 0.917; identity + k random R3 walks: k = 1: 0.948,
k = 2: 0.949, k >= 4: 0.950 (saturates); orbit + all R3 walks 0.952 / 0.917. Symmetry averaging is close to saturated.

**Headline numbers (2 seeds, sd <= 0.001), AUC at L13 / L14 / R15.** Classical + faces HGB 0.933 / 0.895 / 0.875; network plain 0.962 / 0.930 / 0.909; plain + orbit 0.966 / 0.938 / 0.920;
augmented 0.969 / 0.944 / 0.928; augmented + orbit **0.973 / 0.951 / 0.934** (AP at L14: 0.844 classical, 0.895 plain, 0.913 augmented + orbit).

**Caveats to carry into any paper.** (1) The census decides every diagram of these sizes by lookup in 1.5 ms; the gate and the classifier matter where tables or identification
are unavailable, and the experiments measure learnability, not a replacement for lookup. (2) The move-graph search is restricted (no R1 additions, at most n + 2 crossings, 40 sampled
R2 additions), so "certified" means reachable inside that space and "unsolved" does not mean minimal. (3) One architecture family, one split protocol, 2-3 seeds; the 13-pool result is one seed per
size. (4) R15 is a different generator but still small (3,249 unseen diagrams) and 67% reducible. (5) Probes use one trained network and one random initialisation. (6) The old CI workflow
still runs on every push (see the cost incident above).

## Provenance
The repository `srinjoysom11/-K-NOT_THEORY` (another person's, unpublished) supplied the census kernels (`shadows`, `gen`,
`snapcanon`, built here from its sources against Regina 7.4.1; `snapcanon` is GPL-2.0-or-later), the census id file
(`census/evidence/census_ids_levels_le14.json.gz`) and the pilot's start diagrams. All models and analyses are my own code.
Before publication the repository's author must agree and be credited, or the data must be regenerated from public tools.
