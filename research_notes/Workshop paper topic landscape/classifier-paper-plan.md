# Classifier paper: problem statement, claims, evidence, non-claims (v0, 2026-11-27)

Owner's choice (2026-11-27): "Let's do classifier, derive new independent results." This note turns that choice into a precise problem statement so
that it can be accepted or changed in one line. It is a proposal until the owner accepts it. Numbers refer to
`exploration-2026-11-27.md` (sections "Symmetry and out-of-distribution results" and "Classifier direction chosen by the owner").

## Working title
How hidden is a simplification? Learning to see reducible knot diagrams with exact labels.

## The question (one sentence)
For a knot diagram that a standard simplifier cannot reduce, can a model tell from the diagram alone whether its knot has a diagram with fewer crossings, and how does
this depend on the amount of data, the architecture, the label's exact symmetries, and the number of Reidemeister moves at which the simplification is hidden?

## Why it is a question worth asking
* Hardness of simplifying diagrams is a live theme (hard unknot diagrams; learned simplifiers; non-learned re-embedding methods), but the field lacks a benchmark in
  which "hidden simplification" has exact ground truth at scale. The prime-knot census supplies one: a diagram is reducible exactly when its knot appears at a lower level.
* It is a clean test of what message-passing networks can learn about a global, symmetry-invariant property, against the classical combinatorial certificates
  (state circles, adequacy, Turaev genus, Jones span) that explain minimality for adequate diagrams.

## Claims the evidence supports now (each with its caveat)
1. **Benchmark.** About 1.0 million labelled diagrams (levels 10-14; level 14 has 823,391 labelled diagrams) plus 4,088 independent random 15-crossing diagrams; labels cross-checked
   against KnotInfo (census level = crossing number for 12,955 of 12,955 hyperbolic knots up to 13 crossings). Knot-disjoint splits (mirror images share an id).
2. **A graph network beats a theory-driven feature stack out of distribution.** Trained on levels <= 12: AUC 0.962 / 0.930 / 0.909 (level 13 / level 14 / random 15) against
   0.933 / 0.895 / 0.875 for gradient boosting on state-circle, adequacy, Turaev-genus, Jones-span and face features; 0.973 / 0.951 / 0.934 with symmetry augmentation and orbit averaging (2 seeds, sd <= 0.001).
   Caveat: one architecture family, a hand-built baseline of my own design, 2 seeds.
3. **Where it wins.** The advantage grows with Turaev genus (level 14, genus >= 3: 0.926 vs 0.781) and survives restricting to non-alternating diagrams (0.951 vs 0.886).
4. **Data scaling (fixed held-out knots).** The network overtakes the feature model between 2,000 and 5,000 training diagrams and then gains about 0.01 AUC per doubling without saturating; the feature model is flat. At level 14: 0.949 (18k diagrams of levels <= 12), 0.978 (118k, levels <= 13), 0.993 (268k, levels <= 14) against 0.905 / 0.924 / 0.943 for the feature model; R15 (independent generator): 0.923 / 0.958 / 0.970 against 0.908 / 0.917 / 0.930. (An earlier version of this claim used test sets that changed with the training pool and is retracted.) Caveats: one random 20% knot hold-out; 2-3 seeds.
5. **Receptive field.** One message-passing hop reaches 0.91 (level 13); 3-5 hops suffice (8 layers 0.965); wider is monotonically better (1.4M parameters 0.966).
6. **Label symmetries.** The label is exactly invariant under mirroring, orientation reversal, rotation and Reidemeister-3 moves; the plain network violates this (flip rates 5-9%); augmentation lowers the
   violations by about 40% and adds +1.5 to +2.1 AUC out of distribution; orbit averaging makes it exactly invariant under the first three.
7. **Hiding depth.** Mean confidence falls with the number of moves needed to reach a smaller diagram (0.875 at 5 moves, 0.61 at 11, below 0.45 beyond 14; Spearman -0.36; 1,552 diagrams).
8. **Use as a gate.** Ordering a certified search by the score certifies 95% of certifiable diagrams with 7.5x fewer expansions than random order and 1.8x fewer than the classical score (6,000 level-13 diagrams).

## Non-claims (must appear in the paper)
* The census decides every diagram of these sizes by lookup (1.5 ms); this is a study of learnability and of search ordering, not a replacement for tables.
* A positive prediction is certified only by an explicit move sequence; a negative prediction proves nothing; "unsolved" means "not found in the restricted move space" (no R1 additions,
  at most n + 2 crossings, 40 sampled R2 additions, budget 300 or 4,000 expansions).
* Probes show that a random network already encodes much classical structure; the result is not "the network rediscovered Turaev genus".
* No theorem; the contribution is empirical, with controls (shuffled labels 0.53, crossing number hidden unchanged, knot-disjoint splits, independent label source, independent generator).
* Prior art: three searches (2026-11-27) found no census-labelled reducibility benchmark. arXiv 2603.07955 (v6) is now read in full: a PPO agent on unknot diagrams whose network sees a
  6-number feature vector, not the diagram graph; it has no supervised classification, census labels, held-out-knot splits, scaling or symmetry study and reports its crossing numbers
  as uncertified upper bounds (see `wiki/papers/2603.07955.md`). The NeurIPS 2026 entry (BruKnot) is still unread (host blocked here) and must be read before any novelty statement.

## Four-page structure
1. Introduction and task (0.5 page): hidden simplification, why exact labels, contributions.
2. Benchmark (0.75): generation from the census, labels, knot-disjoint and out-of-distribution protocols, independent label check, the random-15 set.
3. Models and symmetry (0.75): PD-graph network; classical baseline; the label's invariances, augmentation, orbit averaging.
4. Results (1.5): headline table with controls; scaling and depth; Turaev-genus strata; hiding depth figure; gate table.
5. Limits, disclosure and reproducibility (0.5): non-claims above; AI-use disclosure (required at ICLR and ICML 2027); code and data branch.

## Still to do before drafting (cloud, CPU)
* Done: fixed-test scaling (run 3). Still to do: more hold-out draws (the 20% knot split) for error bars.
* More seeds for the scaling and depth tables; a second random generator for the independent test; the hiding-depth experiment with a model trained on all lower levels.
* Read arXiv 2603.07955 in full and obtain the BruKnot paper; re-run the prior-art searches in the week of submission.
* Decide the figure set: scaling curve, hiding-depth curve, gate curve, symmetry flip rates.

## Owner decisions needed
1. Accept (or edit) the question above.
2. Apply the CI fix (`branches-ignore: ['claude/**']`) so that pushes to the working branch stop starting the old 20-minute workflow.
