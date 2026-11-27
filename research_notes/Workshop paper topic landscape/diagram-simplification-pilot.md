# Pilot: learned guidance for Reidemeister simplification (2026-11-27)

Redirect from the owner: drop the Davies-audit framing as too marginal; build original knot-theoretical ML around the
graph-network "reduction" technique that the lattice-knot repository (`srinjoysom11/-K-NOT_THEORY`, `census/ml/`) tried and
shelved, with data from that repository's `snapcanon` engine. This note records what the repository did, what I rebuilt,
and the first measurements. Everything below was computed in this session on CPU; scripts are in
`scratch_scripts/diagram_simplify/`.

## 1. What the shelved technique is (from the repository's own notes and code)
* Task: a knot diagram (PD code) with `n` crossings whose knot has a smaller diagram, but where Regina's `simplify()` fails
  ("hard survivor"). Find a Reidemeister-move sequence to a diagram with fewer crossings. Every state is reached by
  Regina-checked moves, so a success is a certificate of reducibility regardless of any model.
* Expert: exhaustive BFS over R1/R2 removals, R3, and sampled R2 additions (at most 40 per expansion, never above `n+2`
  crossings) until a smaller diagram is found; each visited state is labelled with its exact move-distance to the nearest
  smaller diagram inside the explored graph (capped at 10).
* Model: graph network on the PD graph (node = crossing with its sign, edge typed by the ordered pair of slots it joins),
  trained to regress that distance; used as the priority in best-first search.
* Owner's recorded outcome: trained on level 11, tested on unseen level 12 (120 diagrams): success within 25/50/100
  expansions 48/69/81% against random 7.5/32/55% and BFS 0/0/18%, but 1.39 ms against 0.15 ms per expansion in Python,
  so "a sample-efficiency win only". An RL fine-tune at smoke-test scale showed no gain.

## 2. What I rebuilt, and what I used from the repository
* Rebuilt independently (own code): search (`pilot_heuristics.py`), PD-graph network (`pdnet.py`), training
  (`train_value_net.py`), evaluation (`eval_guided.py`), local-feature extractor (`features.py`), distillation
  (`distill_eval.py`). The architecture follows the repository's description (same representation idea), not its code.
* Used from the repository: the two start-diagram files `census/ml/starts_train.txt` (2,500 level-11 starts) and
  `starts_test.txt` (600 level-12 starts), and the compiled `kernel/expert` (labeller) and `kernel/snapcanon/snapcanon_cli`.
  `snapcanon` is GPL-2.0-or-later (SnapPea kernel). **Before anything is published, the owner must confirm that the
  repository's author agrees and is credited; alternatively regenerate the starts with the census generator.**
* Build notes: Regina 7.4.1's headers are under `regina/engine`, not `regina/src/engine` as the repository's `BUILD.md`
  says, so `REGINA_SRC` must be `regina/engine`; then `build_native.sh` builds in about 40 s (the engine itself takes
  about 25 minutes on 3 cores). `snapcanon_cli` and SnapPy's `isometry_signature` give identical strings on 296 of 296
  diagrams that both call hyperbolic (300 test diagrams; 4 not hyperbolic on one side).

## 3. Results (600 held-out level-12 starts, budget 400 expansions, success = certified reduction)
Expert labels: 183,919 states from 2,489 solvable level-11 starts (distance histogram 0..10+: 2501, 2489, 88225, 41024,
2035, 2211, 6954, 9915, 8245, 5351, 14969). Models trained on level 11 only; the test diagrams have 12 crossings.

| priority | @10 | @25 | @50 | @100 | @200 | @400 | ms per expansion |
|---|---|---|---|---|---|---|---|
| BFS (depth) | 0.3 | 0.3 | 0.8 | 19.7 | 40.3 | 66.3 | 0.11 |
| random | 0.3 | 7.0 | 29.0 | 59.0 | 83.0 | 95.5 | 0.13 |
| size (fewest crossings first) | 2.5 | 3.5 | 10.3 | 46.8 | 72.8 | 90.8 | 0.16 |
| size + 0.25 depth | 2.5 | 3.5 | 8.8 | 44.5 | 71.2 | 90.3 | 0.16 |
| ridge on 40 local features | 1.2 | 13.3 | 25.8 | 50.8 | 69.8 | 85.8 | 0.35 |
| gradient boosting on the same features | 8.3 | 24.7 | 45.2 | 60.8 | 82.5 | 92.8 | 1.68 |
| graph network, seed 0 | 19.7 | 41.2 | 62.8 | 83.0 | 94.0 | 98.0 | 1.42 |
| graph network, seed 1 | 21.3 | 46.2 | 64.5 | 84.0 | 93.8 | 97.7 | 1.42 |
| graph network, seed 2 | 15.7 | 40.0 | 62.5 | 80.7 | 93.3 | 97.7 | 1.41 |
| **graph network, mean of 3 seeds** | 18.9 | 42.5 | 63.3 | 82.6 | 93.7 | 97.8 | 1.42 |

Findings:
1. **The shelved gain reproduces** (graph network, mean of 3 training seeds, 42.5/63.3/82.6% at 25/50/100 expansions against random 7/29/59%; the owner's
   120-diagram numbers were 48/69/81 against 7.5/32/55). My random and BFS baselines match the owner's within a few
   points, which supports the independent implementation.
2. **Crossing count is a misleading potential.** Always expanding the smallest diagram is *worse than random* at every
   budget (3.5% against 7.0% at 25 expansions; 46.8% against 59.0% at 100). The landscape is deceptive in exactly the way
   that hard unknot diagrams suggest: progress needs detours through larger diagrams. (Not in the owner's notes: their
   baselines were BFS and random only.)
3. **Cheap local features do not retain the gain.** A model on 40 face and edge features (faces of size 1..4 by number of
   over-over and under-under boundary edges, crossings, writhe) ranks held-out states about as well as the network
   (validation Spearman 0.82 for gradient boosting, 0.73 for ridge, against 0.83) but guides search no better than random
   beyond about 100 expansions. Ranking all states well is not the same as ranking the few states near a reduction.
4. **No wall-clock win.** 1.4 ms per expansion against 0.13 ms: random search needs about 200 expansions (26 ms) to reach
   the 83% that the network reaches in 100 expansions (142 ms). The owner's conclusion stands.

## 4. Caveats (read before using any number)
* Three training seeds but a single train/test split (level 11 to level 12) and a single set of 600 test diagrams; the "hard survivor" notion is
  defined by one simplifier (Regina's `simplify()`); the search space is the owner's (R2 additions sampled, at most 40 per
  expansion; no R1 additions; at most `n0 + 2` crossings), so "success" is relative to that space.
* Labels are exact only inside the explored graph and capped at 10.
* The 40 features are my first attempt; no feature selection, no R-move-availability counts. The negative result in
  finding 3 says these features are not enough, not that no local feature set is.
* Per-expansion times are single-process Python on a shared 4-core machine.

## 5. Prior art, and what it leaves open (searches on 2026-11-27, no citation index)
* Dranowski, Kabkov, Tubbenhauer, arXiv 2603.07955 (arXiv only): RL unknotter with a learned value on PD codes; reward and
  value estimate the distance to simplification. Closest; uses RL rather than expert imitation; I have read the abstract.
* "BruKnot: Learning Verifiable Constructions in the Reidemeister Graph" (NeurIPS 2026 listing found by search; the host
  `neurips.cc` is not reachable from this session and no arXiv version was found): reported to use a language model to
  propose crossing additions for hard unknot diagrams with a symbolic simplifier. **UNVERIFIED; must be read before any
  claim about proposing up-moves.**
* Applebaum et al., Experimental Mathematics 2025 (arXiv 2409.09032): RL for unknotting number, 2.6M hard unknots.
* Cantarella et al., arXiv 2607.28772 (arXiv only): non-learned ReAPR simplifier; hard unknots from ML are easy for
  triangulation-based tools.
* Burton et al., Experimental Mathematics 33(3) 2024, pp. 482-500 (arXiv 2104.14076): hard unknot diagrams; difficulty
  measure m(D) = Top(D) - cr(D) (extra crossings needed); three diagrams need at least three extra crossings, standard
  examples need at most one.
* Not found in these searches: a study of which potentials guide Reidemeister search (size, local structure, learned),
  or of extrapolation of a learned potential across crossing number.

## 6. Open questions this pilot suggests
1. Does the learned potential's advantage over random grow with diagram size (train <= 11, test 12, 13, 14 and 16+)?
2. What does the network use that local features do not: depth ablation (receptive field), probes against non-local
   quantities (ReAPR-type height variation, alternation structure), mechanism for the deceptive size landscape.
3. Is the potential symmetric under the diagram's symmetries (mirror, orientation reversal)? Invariant architecture
   against augmentation (the mirror result of the signature audit suggests a measurable gain).
4. Certified output on published hard diagrams (Burton et al.'s 21): move counts or peak crossings obtained with a learned
   potential against the published bounds.
