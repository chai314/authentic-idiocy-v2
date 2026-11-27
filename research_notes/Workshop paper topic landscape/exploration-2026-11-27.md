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

## Next checks (in progress when this note was written)
* Invariance of the label under mirror, orientation reversal, rotation and Reidemeister-3 moves (the label depends only on the
  knot and the crossing count): measure the network's invariance violation and whether augmentation improves OOD
  (`symmetry_eval.py`).
* Level 14 as a two-level out-of-distribution test (828,425 survivors generated; labelling in progress).
* Stacking the network with the classical features; reducibility score as a gate for the guided search of the pilot.
* Interpretation: where does the network beat the classical stack (non-adequate, which Turaev genus)?

## Provenance
The repository `srinjoysom11/-K-NOT_THEORY` (another person's, unpublished) supplied the census kernels (`shadows`, `gen`,
`snapcanon`, built here from its sources against Regina 7.4.1; `snapcanon` is GPL-2.0-or-later), the census id file
(`census/evidence/census_ids_levels_le14.json.gz`) and the pilot's start diagrams. All models and analyses are my own code.
Before publication the repository's author must agree and be credited, or the data must be regenerated from public tools.
