# Novelty and scooping check: audit and extension of the Davies et al. knot-signature experiment (claims C1-C7)

Date of search: 2026-11-26. Scope: arXiv (search pages, abs pages, PDFs), the Nature article page, the official DeepMind notebook (raw GitHub), and WebSearch snippets. Everything labelled "own run" was computed this session on the released CSV (`knot_theory_invariants.csv`) with scripts in `/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/novelty/scripts/` (not in the repo). Anything I saw only as a search snippet is labelled SNIPPET. Anything I could not open is in the last section.

**Important limits of this check.** arXiv's search indexes titles, abstracts, comments and authors, not full text. A paper that merely uses the DeepMind CSV in an experiments section, without saying "knot" in its abstract, cannot be found that way (the three data re-users I found all say "knot theory" in their abstracts, which is why metadata search caught them; a re-user that does not would be missed). No forward-citation index (Semantic Scholar, Google Scholar, OpenAlex, Crossref, ADS, Connected Papers) was reachable. So "not found" below means "not found by metadata search plus WebSearch", not "does not exist".

---

## 1. Claim-by-claim novelty verdicts (C1-C7)

### Takeaway
- C4 (swapped Re/Im labels) is already published as a footnote in a NeurIPS 2026 paper (arXiv 2611.10186, posted 6 Nov 2026): treat it as scooped. C3 (attribution reliability) is partly done in the same paper's appendix, and the original Nature figure already carries error bars over 10 retrainings. C2 as worded is **partly pre-empted and partly wrong on the data**: the Nature Methods already state that a linear model on the slope alone reaches 78%, "equivalent to the predictive power of the original model"; my runs show a calibrated slope rule ties a 3-feature MLP and the notebook-protocol MLP, but a 17-feature MLP trained to convergence beats it by about 6 points on a duplicate-free split. C1, C5, C6, C7 have no direct prior work that I could find; C7 is the most exposed to the DeepMind/Oxford group, who have the tooling and wrote the theory.
- Newly found and important for C1: two later papers that reuse the released CSV report accuracies far above 78% (CVKAN 92.3%, PNAM 95.8%) with random row splits and never mention duplicates. My replication of the PNAM protocol gives 95.8-96.0% on a row split but 92.7-93.6% on a grouped split and 88.6-89.2% on a deduplicated split. So a "reconcile every published accuracy on this data" table is novel and quantitatively strong.

### Summary table

Query numbers (Q#) refer to the query log at the end of this section; W# are WebSearch queries listed there.

| Claim | Queries run (examples) | Closest prior work (verified) | Verdict | Most dangerous competitor |
|---|---|---|---|---|
| C1 duplicates (243,746 rows, 70,842 distinct) and leaky row split | Q12-Q18 (data), Q28-Q33 (duplicates, leakage, reproducibility), W5, W23, W25; own-run replication | None reports duplicates in the Davies release. Related: Hughes [1610.05744](https://arxiv.org/abs/1610.05744) keeps all braid representatives of a knot on one side of the split (different data); general leakage literature [2207.07048](https://arxiv.org/abs/2207.07048), [2308.07832](https://arxiv.org/abs/2308.07832); shortcut learning in polymer-knot data [2602.17350](https://arxiv.org/abs/2602.17350) | **Probably novel** for this dataset (the idea is textbook; the audit of this release is new). Measured effect on a well-trained MLP is about 2-3 points (grouped split) and the effect on the notebook-protocol number is about 1 point (previous notes) | PNAM [2611.10186](https://arxiv.org/abs/2611.10186) (same CSV, random 80/20 split, remarks accuracy "appears sensitive to the random data split" but misses duplicates). Low barrier: one `df.duplicated()` call, so anyone could add it |
| C2 calibrated rounding rule ties the MLP on a duplicate-free split | Q1-Q4, Q34-Q35, Q40-Q42, Q52-Q58, Q62-Q63, Q65-Q67, Q93-Q95, W1, W3, W15, W18, W21, W25; own-run | Nature Methods themselves: "training a linear model on this data results in a test accuracy of 78%, which is equivalent to the predictive power of the original model" ([Nature](https://www.nature.com/articles/s41586-021-04086-x)); Davis [2112.04324](https://arxiv.org/abs/2112.04324) (qualitative); KAN [2404.19756](https://arxiv.org/abs/2404.19756) Sec. 4.3 (tiny KAN 81.6%, formula A 83.1%); PNAM Table A.5 (formula A re-evaluated at 73.8-74.5%, fitted KAN formula E at 79.3%); unpublished 60-parameter MLP at about 80% (KAN Table 3 caption) | **Partially done (the equivalence claim at 78% is in the original paper), and the claim as worded is not supported against a well-trained MLP.** A calibrated one-parameter rule (82.5-82.9%) ties a 3-feature MLP (82.6-83.0%) but is about 6 points below a 17-feature MLP trained 50-200 epochs (88.6-89.5% on a duplicate-free split). The calibrated rule itself and the "within three cusp features nothing is added" statement are new | The Nature Methods sentence itself, then PNAM Table A.5, Davis and the KAN formula table. Re-word before writing |
| C3 reliability of saliency ranking across seeds, architectures, normalisations, methods | Q8-Q11, Q36-Q39, Q64-Q65, W10, W12, W13, W24, W25 | Nature Fig. 3a caption: "95% confidence interval error bars are across 10 retrainings" ([Nature](https://www.nature.com/articles/s41586-021-04086-x)); PNAM App. A.2 (permutation importance Spearman 0.939, gradient sensitivity 0.977, greedy selection, group-lasso baseline, 10 runs); KAN Sec. 4.3 (different architecture, different top feature); CVKAN Table VI (relevance, retrain on top-k / without top-k); Lindsay-Ruehle [2502.12243](https://arxiv.org/abs/2502.12243) (saliency cosine similarity, not reliability); general critiques [1810.03292](https://arxiv.org/abs/1810.03292), [1711.00867](https://arxiv.org/abs/1711.00867), [2202.01602](https://arxiv.org/abs/2202.01602), [2212.11870](https://arxiv.org/abs/2212.11870) | **Partially done** (seed and split stability of the gradient saliency is in the Nature Methods/Fig. 3a; method agreement is in PNAM). A grid over architectures x normalisations x five attribution methods with the known three-feature ground truth is not found, so breadth is novel | PNAM Appendix A.2, then the Nature figure's own 10-retrain error bars |
| C4 swapped Re/Im display names in notebook (and Fig. 3a top bar) | W6, W22, W25, Q24-Q25; notebook read directly from raw GitHub | PNAM footnote 14: Davies et al. "swap the nomenclature for the real and imaginary parts of the meridional translation in their source code ... and figure". KAN Sec. 4.3 saw the symptom (found Re mu dominant where DeepMind reported Im mu) but called it "subtle algorithmic choices" | **Scooped** (footnote-level, 6 Nov 2026). I independently verified the notebook mapping (below). What remains is evidence quality: cell-level proof, a corrected saliency plot, and showing the swap reconciles KAN's discrepancy. The Fig. 3a part is unverified by me (image host blocked) | PNAM [2611.10186](https://arxiv.org/abs/2611.10186) |
| C5 mirror-odd (Z2-equivariant) model/augmentation, oddness-violation diagnostic | Q43-Q48, W7, W20 | Nothing on mirror symmetry for this task. Adjacent: Jaretzki [2305.16808](https://arxiv.org/abs/2305.16808) (graph encoding cannot tell chirality; augmentation is Reidemeister moves); Lindsay-Ruehle (suggests equivariant networks for R^3 symmetries, says isotopy-equivariance is out of reach); Halverson-Ruehle [2504.12390](https://arxiv.org/abs/2504.12390) (invariance vs equivariance of learned embeddings). Theory for the benefit: [2102.10333](https://arxiv.org/abs/2102.10333), [1907.10905](https://arxiv.org/abs/1907.10905), [2005.00178](https://arxiv.org/abs/2005.00178) | **Probably novel** for signature prediction. Risk is "obvious and small effect", not scooping | None direct. Closest in spirit: Lindsay-Ruehle (Sec. on equivariance, one remark) |
| C6 theory-aligned distribution shift (low vol / large injectivity radius vs the opposite; bound and sqrt(vol) scaling) | Q49-Q51, Q69-Q76, Q84-Q85, W8, W14, W16, W17 | The Nature paper already used several training distributions (Regina census up to 16 crossings, random 80-crossing diagrams, and special 4/5/6-braid families built to break the first conjecture); 2111.15323 Figs 10-13 plot c1 and (2 sigma - slope)/sqrt(vol) on census knots; Jaretzki trains on <= 11 crossings and tests on 12 and >= 70 crossings (other inputs); Hughes et al. [2502.18575](https://arxiv.org/abs/2502.18575) compare 15 vs 16 crossing training sets (other task) | **Partially done by the original authors for the mathematics; probably novel for network OOD tests on volume / injectivity radius**. Note my own earlier finding that the released CSV residual does not grow with volume, so the CSV barely tests the shifted regime | The Davies-Juhasz-Lackenby-Tomasev paper itself ([2111.15323](https://arxiv.org/abs/2111.15323)), Sec. 7 |
| C7 extremal / computational search for c or counterexamples to Conjecture 7.4 | Q77-Q83, Q86-Q92, Q96-Q102, W9, W17 | No search targeting this inequality found. Same-group RL/search work: Applebaum et al. [2409.09032](https://arxiv.org/abs/2409.09032) (Davies, Juhasz, Lackenby coauthors), Dai-Hayman-Juhasz-Morellato [2610.10206](https://arxiv.org/abs/2610.10206), Dranowski et al. [2603.07955](https://arxiv.org/abs/2603.07955); generic extremal search Wagner [2104.14516](https://arxiv.org/abs/2104.14516), PatternBoost [2411.00566](https://arxiv.org/abs/2411.00566), AlphaEvolve [2506.13131](https://arxiv.org/abs/2506.13131) and its large-scale study [2511.02864](https://arxiv.org/abs/2511.02864) (no knot content found in the text) | **Probably novel**; highest scooping exposure because the authors of the theorem coauthor RL-for-knots work and could run the search in-house | 2610.10206 and 2409.09032 (same method family, overlapping authors); 2111.15323 authors themselves |

### Query log

arXiv search pages (field "all" unless marked; sorted newest first; "relevant" = on-topic knot-ML or Davies-reuse paper from a fixed list of 35 IDs). Counts are results parsed from the first page.

| # | Query | Results | Relevant | Relevant IDs (first 8) |
|---|---|---|---|---|
| 1 | `"natural slope" signature` | 1 | 1 | 2111.15323 |
| 2 | `"natural slope" hyperbolic knots` | 1 | 1 | 2111.15323 |
| 3 | `signature hyperbolic knots neural network` | 0 | 0 |  |
| 4 | `cusp geometry machine learning knot` | 1 | 1 | 2111.15323 |
| 5 | `"Advancing mathematics by guiding human intuition"` | 0 | 0 |  |
| 6 | `"guiding human intuition" knot signature` | 0 | 0 |  |
| 7 | `"Davies" "Juhasz" "Lackenby" signature cusp geometry` | 1 | 1 | 2111.15323 |
| 8 | `knot signature saliency` | 1 | 1 | 2405.09610 |
| 9 | `knot invariants saliency attribution` | 0 | 0 |  |
| 10 | `integrated gradients knot invariants` | 2 | 0 |  |
| 11 | `hyperbolic invariants knot signature interpretability` | 0 | 0 |  |
| 12 | `knot signature machine learning` | 3 | 2 | 2405.09610, 2111.15323 |
| 13 | `knot signature neural network` | 1 | 1 | 2305.11722 |
| 14 | `hyperbolic knot machine learning` | 9 | 8 | 2605.26234, 2502.18575, 2502.12243, 2409.09032, 2405.09610, 2211.01404, 2111.15323, 2012.03955 |
| 15 | `hyperbolic knots deep learning` | 3 | 3 | 2204.12885, 2012.03955, 1902.05547 |
| 16 | `knot invariants machine learning` | 14 | 11 | 2611.10186, 2607.20657, 2510.06284, 2504.12390, 2502.12243, 2305.16808, 2211.01404, 2201.08846 ... |
| 17 | `knot invariants neural network` | 12 | 11 | 2607.20657, 2510.06284, 2504.12390, 2502.12243, 2305.16808, 2305.11722, 2212.11822, 2211.01404 ... |
| 18 | `knot theory deep learning` | 12 | 7 | 2305.16808, 2204.12885, 2112.04324, 2112.00016, 2012.03955, 2011.03498, 1902.05547 |
| 19 | `knot theory interpretability` | 50 | 3 | 2611.10186, 2504.12390, 2502.02417 |
| 20 | `knot theory AI mathematics discovery` | 0 | 0 |  |
| 21 | `"mathematics_conjectures"` | 0 | 0 |  |
| 22 | `DeepMind knot signature` | 0 | 0 |  |
| 23 | `"cusp geometry" signature` | 1 | 1 | 2111.15323 |
| 24 | `"meridional translation"` | 1 | 0 |  |
| 25 | `"longitudinal translation"` | 13 | 0 |  |
| 26 | `"signature" "hyperbolic volume" learning` | 1 | 1 | 2111.15323 |
| 27 | `"human intuition" mathematics AI knot` | 0 | 0 |  |
| 28 | `knot dataset duplicates` | 2 | 0 |  |
| 29 | `knot data leakage` | 1 | 0 |  |
| 30 | `knot invariants "data leakage"` | 0 | 0 |  |
| 31 | `knot "train-test" leakage neural` | 0 | 0 |  |
| 32 | `knot signature reproducibility` | 9 | 0 |  |
| 33 | `"knot theory" reproducibility machine learning` | 0 | 0 |  |
| 34 | `critique "Davies" mathematical intuition deep learning` | 0 | 0 |  |
| 35 | `"mathematical intuition" deep learning review` | 1 | 1 | 2112.04324 |
| 36 | `saliency mathematics conjecture` | 2 | 1 | 2511.20019 |
| 37 | `feature attribution mathematical discovery` | 4 | 0 |  |
| 38 | `interpretability conjecture generation mathematics` | 41 | 0 |  |
| 39 | `"machine learning" "mathematical conjectures" attribution` | 0 | 0 |  |
| 40 | `"Kolmogorov-Arnold" knot signature` | 0 | 0 |  |
| 41 | `"Kolmogorov-Arnold" "knot theory"` | 1 | 1 | 2502.02417 |
| 42 | `symbolic regression knot invariants` | 1 | 1 | 2611.10186 |
| 43 | `equivariant knot invariants` | 50 | 0 |  |
| 44 | `knot mirror image neural network` | 0 | 0 |  |
| 45 | `chirality knot invariants machine learning` | 1 | 0 |  |
| 46 | `"mirror image" signature network` | 0 | 0 |  |
| 47 | `sign equivariant neural network` | 10 | 0 |  |
| 48 | `"Z2" equivariant "knot"` | 1 | 0 |  |
| 49 | `knot out-of-distribution generalization` | 9 | 0 |  |
| 50 | `crossing number generalization neural knot` | 2 | 0 |  |
| 51 | `extrapolation knot invariants network` | 0 | 0 |  |
| 52 | `KAN 2.0 Kolmogorov-Arnold science` | 11 | 0 |  |
| 53 | `Kolmogorov-Arnold knot` | 16 | 1 | 2502.02417 |
| 54 | `Kolmogorov-Arnold "knot"` | 16 | 1 | 2502.02417 |
| 55 | `interpretable "knot theory" benchmark` | 0 | 0 |  |
| 56 | `"knot theory" "symbolic regression"` | 2 | 1 | 2611.10186 |
| 57 | `"knot" "neural additive"` | 2 | 1 | 2611.10186 |
| 58 | `"mathematical discovery" "knot theory" machine learning` | 0 | 0 |  |
| 59 | `AI-assisted mathematics knot` | 0 | 0 |  |
| 60 | `"guided by AI" mathematics knot` | 0 | 0 |  |
| 61 | `AI conjecture knot theory DeepMind` | 0 | 0 |  |
| 62 | `machine learning pure mathematics review knot signature` | 0 | 0 |  |
| 63 | `"deep learning" "pure mathematics" knot` | 0 | 0 |  |
| 64 | `"signature" knot "gradient saliency"` | 1 | 1 | 2405.09610 |
| 65 | `knot "feature importance"` | 0 | 0 |  |
| 66 | `"knot invariants" "feature selection"` | 0 | 0 |  |
| 67 | `knot "hyperbolic invariants" prediction` | 1 | 1 | 2211.01404 |
| 68 | `signature "Chern-Simons" hyperbolic knot` | 0 | 0 |  |
| 69 | `"signature" "injectivity radius"` | 5 | 1 | 2111.15323 |
| 70 | `"cusp shape" signature` | 2 | 0 |  |
| 71 | `"slope" "signature" hyperbolic knot volume Lackenby` | 1 | 1 | 2111.15323 |
| 72 | `knot signature "Dehn surgery" hyperbolic slope bound volume` | 1 | 1 | 2111.15323 |
| 73 | `"4-ball genus" hyperbolic geometry volume` | 1 | 1 | 2111.15323 |
| 74 | `length generalization knot` | 50 | 1 | 2405.09610 |
| 75 | `random knots SnapPy hyperbolic volume distribution` | 0 | 0 |  |
| 76 | `random knots hyperbolic volume` | 3 | 0 |  |
| 77 | `AlphaEvolve knot` | 0 | 0 |  |
| 78 | `AlphaEvolve counterexamples inequality constants` | 0 | 0 |  |
| 79 | `PatternBoost knot` | 0 | 0 |  |
| 80 | `reinforcement learning counterexamples knot invariants` | 0 | 0 |  |
| 81 | `counterexample machine learning knot theory conjecture` | 0 | 0 |  |
| 82 | `Wagner constructions counterexamples reinforcement learning` | 3 | 0 |  |
| 83 | `knot signature bound geometry volume machine` | 1 | 1 | 2111.15323 |
| 84 | `hyperbolic knot "signature" "volume" asymptotic random` | 0 | 0 |  |
| 85 | `signature "random knots" distribution crossings` | 0 | 0 |  |
| 86 | `Gordon-Litherland signature hyperbolic volume bound` | 0 | 0 |  |
| 87 | `"slope" "signature" "cusp" Lackenby` | 1 | 1 | 2111.15323 |
| 88 | `signature Dehn filling hyperbolic knot geometry` | 0 | 0 |  |
| 89 | `machine learning knot "slice genus" hyperbolic` | 0 | 0 |  |
| 90 | `Rasmussen invariant hyperbolic geometry machine learning` | 0 | 0 |  |
| 91 | `"unknotting number" "signature" neural hyperbolic features` | 0 | 0 |  |
| 92 | `tau invariant hyperbolic volume cusp learning` | 0 | 0 |  |
| 93 | `mathematics benchmark datasets "knot" machine learning conjecture discovery` | 0 | 0 |  |
| 94 | `"AI for Math" knot theory dataset benchmark release` | 0 | 0 |  |
| 95 | `KnotInfo machine learning dataset` | 0 | 0 |  |
| 96 | `Lackenby` [field=author] | 50 | 2 | 2409.09032, 2111.15323 |
| 97 | `Juhasz, Andras` [field=author] | 37 | 3 | 2610.10206, 2409.09032, 2111.15323 |
| 98 | `Tomasev, Nenad` [field=author] | 46 | 2 | 2409.09032, 2111.15323 |
| 99 | `Davies, Alex` [field=author] | 34 | 2 | 2409.09032, 2111.15323 |
| 100 | `Ruehle, Fabian` [field=author] | 50 | 6 | 2608.18570, 2504.12390, 2502.12243, 2404.19756, 2402.13321, 2304.09304 |
| 101 | `Jejjala` [field=author] | 50 | 6 | 2502.18575, 2211.01404, 2201.08846, 2112.00016, 2012.03955, 1902.05547 |
| 102 | `Michieletto` [field=author] | 50 | 3 | 2607.20657, 2602.17350, 2305.11722 |

arXiv advanced search, abstract field, submitted 2024-01-01 to 2026-12-01 (records totals): `knot AND "machine learning"` (29 results), `knot AND "neural network"` (35), `knot AND "deep learning"` (9), `knot AND "reinforcement learning"` (7), `knots AND transformer` (82, almost all irrelevant), `"knot invariants" AND learning` (11), `hyperbolic AND knot AND learning` (5), `knot AND saliency` (2), `signature AND knot AND network` (2), `knot AND interpretab*` (0), `knot AND Kolmogorov` (19; only CVKAN relevant), `"knot theory" AND AI` (2), `knot AND "language model"` (17). New relevant items from this sweep: 2611.10186 (PNAM), 2502.02417 (CVKAN), 2405.05272 (bridge numbers), 2504.04179 (VAEs on polymer knots), 2501.12780 (molecular knots). Nothing else in 2024-2026 uses the DeepMind signature data in its abstract.

WebSearch queries (W#; results are summaries, labelled SNIPPET when used as evidence):
- W1 `"natural slope" knot signature neural network hyperbolic Davies reproduction`; W2 `"mathematics_conjectures" knot_theory signature DeepMind dataset github`; W3 `Davies "Advancing mathematics by guiding human intuition with AI" replication critique knot signature`; W4 `"The signature and cusp geometry of hyperbolic knots" cited by`; W5 `knot signature dataset duplicate rows train test leakage DeepMind 243,746 knots`.
- W6 `swapped real imaginary meridional translation Davies knot theory notebook label error saliency`; W7 `equivariant neural network knot signature mirror image sign change data augmentation hyperbolic invariants`; W8 `knot signature slope injectivity radius out-of-distribution volume shift neural network extrapolation`; W9 `counterexample search knot signature volume inequality reinforcement learning "natural slope" OR "cusp geometry" constant 0.3`; W10 `OpenReview workshop AI for math knot signature saliency attribution reliability Davies`.
- W11 `DeepMind knot theory dataset signature 14 classes 17 invariants benchmark interpretable neural network accuracy 2026`; W12 `"knot" signature "meridional translation" "longitudinal translation" interpretable machine learning symbolic formula discovered`; W13 `saliency maps unreliable mathematical discovery conjecture "Davies et al." attribution sensitivity seeds architecture critique`; W14 `random knots signature slope "square root" volume conjecture hyperbolic cusp "normalised signature"`; W15 `blog Davies DeepMind knot signature natural slope "is it really" neural network not needed linear regression`.
- W16 `NeurIPS OR ICML OR ICLR workshop 2025 2026 AI for mathematics knot invariants signature neural network hyperbolic features reproduce DeepMind`; W17 `improved bound OR proof "Conjecture 7.4" signature slope hyperbolic knots Davies Juhász Lackenby Tomašev random knots volume`; W18 `reproducibility audit "AI-guided" mathematical discovery Davies Nature 2021 knot dataset flaws baseline linear model`; W19 `Williamson "Is deep learning a useful tool for the pure mathematician" knot signature saliency attribution comments`; W20 `machine learning knot invariants "mirror" OR "chirality" signature odd symmetry network architecture "sign" knot hyperbolic Chern-Simons`.
- W21 `MLP 60 parameters 80% accuracy knot signature Georgia Tech Shi KAN DeepMind dataset`; W22 `pykan GitHub issue knot dataset signature meridinal real imaginary DeepMind mathematics_conjectures label`; W23 `data leakage duplicate examples random split machine learning mathematics datasets knot invariants inflated accuracy`; W24 `SHAP integrated gradients permutation importance comparison knot theory signature hyperbolic invariants DeepMind saliency robustness`; W25 `"Projected Neural Additive Models" knot signature Davies swap real imaginary meridional translation`; W26 `AI4Math workshop ICML 2026 accepted papers knot theory signature hyperbolic neural network`; W27 `MATH-AI workshop NeurIPS 2025 knot invariants machine learning openreview.net forum signature` (restricted to openreview.net).

Relevant WebSearch hits: W1, W3, W11, W12, W21, W22 returned the Nature/2111.15323/Davis/KAN set only (plus the 2604.11504 lecture book in W1, W2, W11, W12 and PNAM in W8, W12, W25). W5, W23 returned no knot-specific leakage report. W6, W7, W9, W16, W17, W18, W19, W20 returned no paper on the specific claim. W10 surfaced a philosophy paper (Duede, [2206.00520](https://arxiv.org/abs/2206.00520); SNIPPET says it treats saliency as an interpretive step in AI-driven discovery). W13 and W24 returned only general ML attribution critiques. W26 (SNIPPET): the 3rd AI for Math workshop at ICML 2026 was held 10 July 2026 in Seoul, is non-archival, and its call for papers does not mention knot theory; no accepted-paper list was returned. W27 (SNIPPET): OpenReview pages of the NeurIPS 2025 MATH-AI workshop were returned but a partial listing showed no knot paper. Neither is a systematic check of workshop papers (see last section).

Author-listing queries (Q96-Q102 in the table) and PDFs read in full or in part: 2611.10186, 2502.02417, 2604.11504, 2404.19756, 2112.04324, 2305.16808, 2502.12243 (grep-level), 2211.01404 (grep-level), 2511.02864 (grep for knot terms), 2408.10205 (grep: no knot content).

---

### C1. Duplicates and a leaky split

#### Takeaway
No paper I could find reports that the released CSV contains only 70,842 distinct feature vectors, and the two later papers that reuse it with random splits (CVKAN, PNAM) report 92-96% accuracy without noticing. My runs show the leak is real (about 77% of test rows have an exact copy in training under an 80/20 row split) but modest for a well-trained MLP (95.8-96.0% row split vs 92.7-93.6% grouped).

#### Cited Findings
- The Nature Methods say the random-diagram dataset was deduplicated: "remove any samples that have identical invariants to a previous sample". Datasets described: Regina census up to 16 crossings (about 1.7 million knots), 80-crossing random diagrams (about 10^6), and 4-, 5- and 6-braid closures (n = 11,756, 13,217, 10,897) — [Nature](https://www.nature.com/articles/s41586-021-04086-x). The released CSV (243,746 rows) is far smaller than these sets and its provenance is not documented, so C1 must be phrased "in the released CSV", not "in the Nature experiment".
- Nature reports 78% on a held-out test set "with no errors larger than +-2" and a 25% chance baseline — [Nature](https://www.nature.com/articles/s41586-021-04086-x).
- Own run: 243,746 rows, 70,842 distinct 17-feature vectors (rounded to 12 decimals); under a random 80/20 row split 76.9% (seed 0) and 77.2% (seed 1) of test rows have an exact copy in the training set; a grouped split (all copies of a vector on one side) has 0% overlap — [leak_check.py](file:///tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/novelty/scripts/leak_check.py), [leak_check.log](file:///tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/novelty/out/leak_check.log). The earlier notes found 76.2-76.8% under the notebook's 75/12.5/12.5 split.
- Own replication of the PNAM protocol (ReLU MLP 17-64-32-14, Adam lr 1e-3, batch 256, 50 epochs, no early stopping, train-statistics standardisation): row-level 80/20 split 95.82% / 95.98% (seeds 0/1); grouped split 92.68% / 93.55% (test sizes 49,529 / 46,361); dedup-then-80/20 88.61% / 89.19% (test size 14,169) — same logs. PNAM reports 95.8 +- 0.1% for the same architecture on a random split — [PNAM Table 1](https://arxiv.org/abs/2611.10186).
- Published accuracies on this CSV: DeepMind MLP 78.0% and a [17,1,14] KAN 81.6% — [KAN Table 3](https://arxiv.org/abs/2404.19756); CVKAN 92.3 +- 0.1% with all features — [CVKAN Table VI](https://arxiv.org/abs/2502.02417); PNAM's own MLP 95.8%, NAM 92.4% — [PNAM Table 1](https://arxiv.org/abs/2611.10186). None of the three mentions duplicates (I searched the PNAM text for duplic/leak/distinct/unique/identical, the CVKAN text for duplic, and the KAN text for duplicate/leak; the only hits were unrelated).
- PNAM footnote 12 says the original notebook early-stops after one validation evaluation, "which likely leads to underfitting" — [PNAM](https://arxiv.org/abs/2611.10186). My runs agree: the 17-feature MLP reaches 88.6-89.2% on a duplicate-free split when trained 50 epochs, versus about 80.5-82.0% with the notebook's early-stopping protocol in the earlier notes.
- Precedent for group-aware splits in knot ML (not for this data): "make sure to include all other representatives of K in the test data" — [Hughes 2016, 1610.05744](https://arxiv.org/abs/1610.05744). General leakage guidance: [Kapoor & Narayanan, 2207.07048](https://arxiv.org/abs/2207.07048); [REFORMS, 2308.07832](https://arxiv.org/abs/2308.07832).
- Shortcut/bias in other knot datasets (polymer MD, not this data): [2602.17350](https://arxiv.org/abs/2602.17350).

#### Inferences
- The new, defensible contribution is a reconciliation: published numbers on this data span 78% to 96% mostly because of (a) early stopping/underfitting in the notebook, (b) duplicate leakage (about 3 points for a well-trained MLP on a grouped split), and (c) training-set size, not because of different knowledge extracted.
- Caution: the grouped split keeps full multiplicities in training and puts whole groups in test, so its test set is composed differently from a random split; the dedup-then-split number (88.6-89.2%) also loses training data. Report all three.
- Phrase the claim as "the released CSV"; the Nature Methods describe deduplication of at least one dataset, so the mismatch itself (identical 17-feature vectors survive) is something to ask the authors about. It may be that deduplication used a different invariant set, mirror images, or diagrams of the same knot; I cannot tell.

#### Gaps
- No forward-citation tool, so papers using the CSV without saying "knot" in the abstract may exist.
- I did not read the Nature supplementary PDF or peer-review file (links on the Nature page; not fetched).

---

### C2. Calibrated rounding rule versus the MLP

#### Takeaway
A one-parameter calibrated rule (sigma_hat = nearest even integer to 0.433 x slope) gets 82.5-82.9% on a duplicate-free split (two seeds), the same as an MLP given only lambda, Re mu and Im mu (82.6-83.0%), and as the notebook-protocol 17-feature MLP (about 80-82%), but about 6 points below a 17-feature MLP trained 50-200 epochs (88.6-89.5%). The claim "the network adds little beyond the human formula" is true within the three cusp features and false for the full feature set on this data.

#### Cited Findings
- Nature Methods: "To confirm that the slope is a sufficient aspect of the geometry ... training a linear model on this data results in a test accuracy of 78%, which is equivalent to the predictive power of the original model. This implies that the slope linearly captures all of the information about the signature that the original model had extracted" — [Nature](https://www.nature.com/articles/s41586-021-04086-x). So the qualitative C2 statement is the authors' own; what is new is the calibrated rounding rule, the duplicate-free protocol, and the observation (below) that the equivalence holds only because the original MLP was under-trained.
- Davis: "the role of DL was small, and a conventional statistical analysis would probably have sufficed"; he also argues simple conventional methods or an SVM would suit better than a 200,000-parameter network, with no experiments — [Davis, 2112.04324](https://arxiv.org/abs/2112.04324).
- KAN Sec. 4.3 and Table 4: [17,1,14] KAN 81.6% (about 200 parameters) vs DeepMind MLP 78.0%; symbolic formulas of sigma in (mu_r, mu_i, lambda) with test accuracy 62.6-84.0% (formula A = natural slope, 83.1%); Table 3 caption cites an unpublished 60-parameter MLP at about 80% — [KAN](https://arxiv.org/abs/2404.19756).
- PNAM Table A.5 re-evaluates the KAN-paper formulas on its own split: formula A (human, slope/2) 74.5% on their test split and 73.8% on all data against 83.1% reported by KAN; formula E (KAN plus Pade, fitted constants) 79.3%; they note the accuracy "appears sensitive to the random data split" — [PNAM](https://arxiv.org/abs/2611.10186).
- Own run, dedup-then-80/20, seed 0 (test n = 14,169): uncalibrated round-to-even(0.5 x slope) 73.74%; calibrated a = 0.433 (grid-fitted on training part) 82.50%, within +-2: 99.99%; MLP on lambda, Re mu, Im mu only 82.55%; same plus the slope as an explicit extra input 82.58%; 17-feature MLP 88.61% (50 epochs) and 89.03% (200 epochs); the 14 non-cusp features alone 25.58% (near the majority-class rate of 26.8% on the full file) — [leak_check2.log](file:///tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/novelty/out/leak_check2.log), [ablate.log](file:///tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/novelty/out/ablate.log). Seed 1 (a different split and initialisation) gives: uncalibrated rule 73.47%, calibrated rule 82.91% (a = 0.434), 3-feature MLP 82.99%, 17-feature MLP 89.19% (50 epochs) and 89.53% (200 epochs). So over two seeds: calibrated rule 82.5-82.9%, 3-feature MLP 82.6-83.0%, 17-feature MLP 88.6-89.5%; the ordering is the same in both. Seed 2 was stopped before finishing and is not reported. Single-seed (seed 0) ablation (3 cusp features plus one other feature, 50 epochs, same split): + Im(short geodesic) 85.09% (+2.5 points over 82.55%), + hyperbolic torsion degree 83.81% (+1.3), + Re(short geodesic) 83.32% (+0.8), + injectivity radius 83.05% (+0.5), + volume 82.94% (+0.4); every other single addition (adjoint torsion degree, Chern-Simons, cusp volume, the six symmetry indicators) is within +0.3 of the base, i.e. likely noise — [ablate.log](file:///tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/novelty/out/ablate.log).
- A tree ensemble with default settings (sklearn HistGradientBoosting, 300 iterations) reached only 37.4% (seed 0) and 57.5% (seed 1) on the 17 features (unstable and untuned; trees approximate the ratio lambda x Re mu / |mu|^2 poorly, and I did not investigate the seed-to-seed swing) — same log. Do not present this as a tuned baseline.
- Earlier notes (own run, notebook-style protocol): calibrated rule 82.6% on a deduplicated split vs 17-feature MLP 80.5-82.0% (early stopping at the first validation increase) — see `knot-davies-nature2021.md` Sec. 3.

#### Inferences
- The defensible reformulation: "within the cusp features, a network learns nothing the slope rule does not (82.5-82.9% vs 82.6-83.0%); the additional 6 points of a full-feature MLP come from non-cusp features that are useless alone (25.6%) but help in combination with the cusp features" (the largest single contributions are the imaginary and real parts of the shortest geodesic and the torsion degree, which is the kind of correction Theorem 1.3 of 2111.15323 describes; single seed, so treat the ordering as provisional). That is a sharper and more checkable claim than "the network adds little", and it connects to Theorem 1.3 (short-geodesic corrections).
- The Nature sentence "equivalent to the predictive power of the original model" is true only relative to an under-trained original (78%, notebook early stopping); a 17-feature MLP trained 50 epochs reaches 88.6-89.2% on a duplicate-free split (89.5% at 200 epochs), and the extra points come from features outside the slope (short-geodesic parts, torsion degree). So "the slope captures all the information the network extracted" is correct for the published 78% model and incorrect for a converged one. This audit-style point looks new: PNAM notes underfitting (footnote 12) but does not connect it to the slope claim.
- PNAM and KAN both tabulate the human formula but neither fits its scale (the 0.433 coefficient, i.e. about 0.87 of 0.5) nor compares on a duplicate-free split.

#### Gaps
- My MLP baselines are sklearn, not tuned; an honest paper needs a small hyperparameter budget for each baseline.
- Which non-cusp features supply the extra 6 points is only partly resolved: single additions explain about 5 of them in total and interactions are untested; one seed only.

---

### C3. Reliability of the saliency ranking

#### Takeaway
Seed stability on the original task is already in Nature Fig. 3a (10 retrainings) and method-agreement checks are in PNAM App. A.2, but a systematic grid with a stated ground truth is not. Treat C3 as "extend and quantify", and cite PNAM's checks as the baseline to beat.

#### Cited Findings
- Nature Methods: "The confidence intervals on the feature saliencies were calculated by retraining the model 10 times with a different train/test split and a different random seed initializing both the network weights and training procedure" — so seed and split variation of the saliency are already in the original paper. Fig. 3a caption: attribution values per input, "95% confidence interval error bars are across 10 retrainings of the model"; the attribution is the mean absolute gradient of the loss w.r.t. each standardised input; categorical saliencies aggregated by max — [Nature](https://www.nature.com/articles/s41586-021-04086-x).
- PNAM App. A.2: ranking by mean |T| agrees on the top two features in 10/10 runs; permutation-importance Spearman 0.939 +- 0.023; gradient-sensitivity 0.977 +- 0.014; greedy forward selection same top-2 in 10/10 and the same third feature in only 5/10 (third alternates between Im mu and cusp volume); a group-lasso MLP baseline picks a different 2nd/3rd feature across runs (top-3 retrain 50.2 +- 3.8% vs 78.1 +- 2.4%) — [PNAM](https://arxiv.org/abs/2611.10186).
- KAN: attribution via a [17,1,14] KAN gives Re mu dominant, DeepMind reported Im mu; ablation Re mu alone 65.0%, Im mu alone 43.8% — [KAN Sec. 4.3](https://arxiv.org/abs/2404.19756).
- CVKAN: relevance by standard deviation of edge outputs; top-7 / top-3 retrains lose 1.2 / 2.8 points; removing them leaves about 30% — [CVKAN Table VI](https://arxiv.org/abs/2502.02417).
- Lindsay-Ruehle use gradient saliency vectors across tasks as a similarity measure, not as a reliability study — [2502.12243](https://arxiv.org/abs/2502.12243). Robinson et al. contrast local gradient sensitivity with global feature relevance on a different dataset (plumbed 3-manifolds) — [2608.18570](https://arxiv.org/abs/2608.18570).
- General attribution-reliability literature to cite: [Adebayo et al., 1810.03292](https://arxiv.org/abs/1810.03292); [Kindermans et al., 1711.00867](https://arxiv.org/abs/1711.00867); [Krishna et al., 2202.01602](https://arxiv.org/abs/2202.01602); [Bilodeau et al., 2212.11870](https://arxiv.org/abs/2212.11870); ROAR [1806.10758](https://arxiv.org/abs/1806.10758).
- Philosophy-of-science discussion of saliency as an interpretive step in AI discovery (SNIPPET only) — [Duede, 2206.00520](https://arxiv.org/abs/2206.00520).
- Earlier notes (own run, 2 seeds): normalised gradient saliency Re mu 1.00, lambda 0.65/0.61, Im mu 0.53/0.49, all others <= 0.09 on the notebook protocol — `knot-davies-nature2021.md` Sec. 3.

#### Inferences
- The "known ground truth" is human-chosen: the theorem (Theorem 1.3 of 2111.15323) says short-geodesic features also matter, and my ablation shows non-cusp features add about 6 points with a 17-feature MLP; so the three features are the dominant, not the only, signal. State the ground truth as "the three cusp features dominate" and treat the rest as a secondary reference.
- Any reliability study must be explicit about correlated features (volume and cusp volume) and about which normalisation PNAM/KAN/notebook use (PNAM and KAN standardise; the notebook standardises each split with its own statistics per earlier notes).

#### Gaps
- Fig. 3a image could not be downloaded, so I cannot say what the bars and error bars look like (see last section).

---

### C4. Swapped Re/Im names

#### Takeaway
Scooped by PNAM footnote 14 (6 Nov 2026), which also states the figure is affected. I verified the notebook mapping directly; I could not view the Nature figure. Residual novelty: a documented demonstration plus the reconciliation with KAN's discrepancy and a corrected plot.

#### Cited Findings
- Notebook cell 4 (read from the raw main-branch file today): `'meridinal_translation_imag': 'Re(Meridional translation)'` and `'meridinal_translation_real': 'Im(Meridional translation)'`; cell 13 builds the complex number correctly as `real + 1j*imag`, so the label dictionary, not the maths, is wrong — [raw notebook](https://raw.githubusercontent.com/google-deepmind/mathematics_conjectures/main/knot_theory.ipynb), [repo](https://github.com/google-deepmind/mathematics_conjectures/blob/main/knot_theory.ipynb). As of 2026-11-26 the main branch still has the swap (no fix upstream).
- PNAM footnote 14: "We note that Davies et al. swap the nomenclature for the real and imaginary parts of the meridional translation in their source code (see footnote 12) and figure." PNAM's own ranking puts Re(meridional translation) first (Table 2) — [PNAM](https://arxiv.org/abs/2611.10186). NeurIPS 2026 status per the arXiv comment ("40th Conference on Neural Information Processing Systems (NeurIPS 2026)"); a search result also listed a neurips.cc poster page (not fetched, blocked).
- KAN reports the opposite dominance to DeepMind and attributes it to "subtle algorithmic choices" — [KAN Sec. 4.3](https://arxiv.org/abs/2404.19756). A web-search snippet repeats this as a disagreement between the original and the KAN re-analysis (SNIPPET, W12).
- The Nature text only says the three invariants "were the real and imaginary parts of the meridional translation mu and the longitudinal translation lambda"; Fig. 3a is the attribution plot — [Nature](https://www.nature.com/articles/s41586-021-04086-x).
- Own replica (earlier notes): the column `meridinal_translation_real` has the top saliency (1.00) — `knot-davies-nature2021.md` Sec. 3; consistent with PNAM and KAN.

#### Inferences
- The chain "notebook dictionary swapped + KAN sees the opposite + PNAM says swapped + own replica ranks the real-part column first" is consistent, but the link from the notebook to the *published* Fig. 3a is only PNAM's assertion. Do not claim it as verified. Obtain the figure (Nature page, direct view in a browser) before the paper says "Fig. 3a".
- As a paper contribution C4 is now a one-paragraph correction note citing PNAM; do not frame it as a finding.

#### Gaps
- Figure image (media.springernature.com, 403) and supplementary files not accessed.

---

### C5. Mirror-odd models

#### Takeaway
Nothing found applies mirror (sign) symmetry to knot-invariant prediction; related remarks are one-line suggestions. Novel in application, trivial in concept; value depends on a measured sample-complexity gain.

#### Cited Findings
- Lindsay-Ruehle: mention equivariant networks for symmetries of R^3 as a possibility and say "a fully equivariant neural network with respect to ambient isotopy is out of reach"; they study learnability across representations — [2502.12243](https://arxiv.org/abs/2502.12243) (text read around the equivariance passage).
- Jaretzki: graph encoding "not possible to differentiate chirality"; data augmentation by random Reidemeister moves (89 shuffles per knot) and tests on <= 11 vs 12 and >= 70 crossings — [2305.16808](https://arxiv.org/abs/2305.16808).
- Halverson-Ruehle discuss that supervised learning may learn equivariance rather than invariance of embeddings — [2504.12390](https://arxiv.org/abs/2504.12390).
- Group-averaging / equivariance generalisation theory: [Elesedy & Zaidi, 2102.10333](https://arxiv.org/abs/2102.10333) (provable benefit for equivariant models), [Chen, Dobriban, Lee, 1907.10905](https://arxiv.org/abs/1907.10905), [Lyle et al., 2005.00178](https://arxiv.org/abs/2005.00178). Sign-equivariant networks in other fields: [2312.02339](https://arxiv.org/abs/2312.02339), [2403.05249](https://arxiv.org/abs/2403.05249).
- Earlier notes (own run): only 32% of distinct rows have their exact mirror image in the file; the natural slope is exactly odd under mirroring — `knot-davies-nature2021.md` Sec. 2, 5.
- Searches Q43-Q48, W7 and W20 found no paper combining mirror symmetry with signature or hyperbolic-invariant prediction (W7's summary says the same).

#### Inferences
- A reviewer's likely objection is "the target is odd, so of course you symmetrise". The answer must be the measured gain curve and the oddness-violation diagnostic on existing models (including PNAM/CVKAN-style models), not the idea itself.

#### Gaps
- Equivariance full-text search not possible; a paper on "sign-flip symmetric tabular networks" in math ML might exist outside arXiv metadata.

---

### C6. Theory-aligned distribution shift

#### Takeaway
The authors of the theorem already evaluated the bound and the sqrt(vol) conjecture across several distributions; a network trained on one volume/injectivity-radius regime and tested on another is not found.

#### Cited Findings
- Nature: "Different datasets involved computing different subsets" of invariants; first conjecture "|2 sigma - slope| < c1 vol + c2" was "supported by an analysis of several large datasets sampled from different distributions" and then refuted using braid-closure families — [Nature](https://www.nature.com/articles/s41586-021-04086-x).
- 2111.15323: Theorem 1.1 bound c1 vol inj^-3 (c1 = 0.3 guessed from observed 0.234), Corollary 5.1 (no linear-in-volume bound), Conjecture 7.4 (|2 sigma - slope| <= b sqrt(vol) + c a.a.s.); census-data plots (Figs 10-13) — [arXiv abs](https://arxiv.org/abs/2111.15323) (details via earlier notes' reading of the v3 PDF).
- Jaretzki trains on <= 11 crossings and tests on 12 and >= 70 crossings for other invariants — [2305.16808](https://arxiv.org/abs/2305.16808). Hughes et al. compare 15 vs 16 crossing training sets for the volume conjecture — [2502.18575](https://arxiv.org/abs/2502.18575) (taken from the earlier notes; I re-verified only the title and date this session). General extrapolation theory: [Xu et al., 2009.11848](https://arxiv.org/abs/2009.11848).
- A 2026 combinatorial paper gives a CLT for signatures of 2-bridge knots (non-hyperbolic-volume scaling, peripheral) — [2604.21107](https://arxiv.org/abs/2604.21107).
- No mathematical follow-up on Conjecture 7.4 or an improved c was found (W17, Q83-Q88).
- Earlier notes (own run): in the released CSV the mean |2 sigma - slope| is flat in volume (1.47 to 1.36 across six bins), so the file does not probe the sqrt(vol) regime.

#### Inferences
- A volume-split on the released CSV tests little; the SnapPy regeneration (about 0.33 s per knot) or the twisted braid families are needed for the experiment that matters, which is where the novelty lies.

#### Gaps
- Not checked: whether the Nature supplementary information contains train-on-one-distribution, test-on-another results for the network.

---

### C7. Extremal search for c or counterexamples to Conjecture 7.4

#### Takeaway
No search aimed at this inequality was found. The group that wrote the theorem also publishes RL/Bayesian-optimisation work on knots, so this is the claim most likely to be covered by someone with a head start.

#### Cited Findings
- Same-group tooling: [2409.09032](https://arxiv.org/abs/2409.09032) (Applebaum, Blackwell, Davies, Edlich, Juhasz, Lackenby et al.; to appear in Experimental Mathematics), [2610.10206](https://arxiv.org/abs/2610.10206) (Dai, Hayman, Juhasz, Morellato; 72 pages; RL and Bayesian optimisation for slice genus and unknotting number of links, 7 Oct 2026), [2603.07955](https://arxiv.org/abs/2603.07955) (Dranowski, Kabkov, Tubbenhauer; v3 dated 22 Nov 2026 in the listing).
- Generic extremal-search methods: [Wagner, 2104.14516](https://arxiv.org/abs/2104.14516); [PatternBoost, 2411.00566](https://arxiv.org/abs/2411.00566); [AlphaEvolve, 2506.13131](https://arxiv.org/abs/2506.13131); [Georgiev, Gomez-Serrano, Tao, Wagner, 2511.02864](https://arxiv.org/abs/2511.02864) (text grep for "knot" and "signature": no hits).
- Searches Q77-Q83, Q86-Q92, Q96-Q102, W9, W17: no hit for the slope-signature inequality in any search context. The Nature paper's own counterexample hunt used hand-chosen 4/5/6-braid families (n = 11,756 / 13,217 / 10,897) — [Nature](https://www.nature.com/articles/s41586-021-04086-x).
- Earlier notes (own run): the released CSV has a maximum c1(K) of 0.137 and a maximum |2 sigma - slope|/sqrt(vol) of 2.55 against the paper's 0.234 and b < 2 — `knot-davies-nature2021.md` Sec. 3, 5.

#### Inferences
- Any positive result (a knot with c1 > 0.3) would be a clear contribution; a negative result is only publishable with a stated budget and a baseline search. Note the 2111.15323 authors' dataset knowledge makes their own such search plausible within months.

#### Gaps
- Could not see unpublished or in-progress work from the Oxford/DeepMind group.

---

## 2. Papers that re-use the DeepMind knot data or the natural slope

### Takeaway
Three papers re-use the released CSV for experiments (KAN, CVKAN, PNAM); the natural slope appears in follow-up text only through those, a textbook-style book, and the original authors' companion paper. No independent re-derivation of the slope on newly generated data and no use of the slope outside this family was found. The arXiv metadata search for "natural slope" returns only 2111.15323.

### Cited Findings

| Paper | Venue / date | What they did with the data or slope | Splits / numbers |
|---|---|---|---|
| Davies, Juhasz, Lackenby, Tomasev, [2111.15323](https://arxiv.org/abs/2111.15323) | Geom. Topol. 28 (2024) 2313-2343; arXiv 30 Nov 2021 (v3 11 Oct 2022) | Defines natural slope, proves the bound, states Conjectures 7.3-7.4 | Census and random data plots only |
| Davis, [2112.04324](https://arxiv.org/abs/2112.04324) | arXiv 8 Dec 2021 | Critique of the Nature framing; no data re-use | Quotes 78% network and slope-only |
| KAN, Liu et al., [2404.19756](https://arxiv.org/abs/2404.19756) | ICLR 2025 (arXiv comment) | Re-runs signature task with 17 inputs; [17,1,14] KAN; symbolic formulas; notes Re/Im discrepancy; unsupervised mode | 81.6% vs 78.0%; [3,1,14] 78.2%; Re mu alone 65.0% |
| CVKAN, Wolff, Eilers, Jiang, [2502.02417](https://arxiv.org/abs/2502.02417) | IJCNN 2025 (arXiv comment; v4 27 Nov 2025) | Complex-valued KAN with mu as one complex input, 15 complex slots; relevance scores; top-k retrain | 92.3% all features; 89.5% top-3 |
| PNAM, Phan, Du, Clayton, Sun, [2611.10186](https://arxiv.org/abs/2611.10186) | NeurIPS 2026 (arXiv comment); arXiv 6 Nov 2026 | Main real-data benchmark: classification and regression; ranking by projection weights; symbolic expressions; evaluates formulas A-F; footnotes on label swap and early stopping | MLP 95.8%; top-3 PNAM 78.1%; formula A 73.8-74.5%; random 80/20 split |
| Lectures on AI for Mathematics, Chen, [2604.11504](https://arxiv.org/abs/2604.11504) | arXiv 13 Apr 2026; book-style | Section 3.2 retells the Nature experiment (dataset composition, saliency); no new experiments seen in the passages I grepped | Retelling only |
| Aliniaeifard & Li, [2511.20019](https://arxiv.org/abs/2511.20019) | arXiv 25 Nov 2025, v2 5 May 2026 | Applies the Nature framework (saliency maps) to Stanley's e-positivity; not the knot data | Different data |
| Lindsay & Ruehle, [2502.12243](https://arxiv.org/abs/2502.12243) | arXiv 17 Feb 2025 | Cites Nature; uses KnotInfo-based data and braid representations, not the CSV; saliency cosine similarity | Not the CSV |
| Craven, Hughes, Jejjala, Kar, [2211.01404](https://arxiv.org/abs/2211.01404) | arXiv 2 Nov 2022 | Calls the theorem "perhaps the most impressive result to date" (earlier notes); own data and 3x100 networks | Not the CSV |
| Williamson, [2304.12602](https://arxiv.org/abs/2304.12602); Gukov-Halverson-Ruehle, [2402.13321](https://arxiv.org/abs/2402.13321) | Perspectives | Discuss the workflow; no data re-use | None |
| Duede, [2206.00520](https://arxiv.org/abs/2206.00520) | Philosophy of Science (arXiv comment) | Philosophical treatment of saliency in AI discovery; connection to the Nature knot case from a search snippet only | None |

Not re-users but nearby (all verified on abs pages): Mihajlovic & Michieletto [2602.17350](https://arxiv.org/abs/2602.17350) (shortcut learning in polymer knots), Robinson et al. [2608.18570](https://arxiv.org/abs/2608.18570) (Z-hat invariants, 19 Aug 2026), Dai et al. [2610.10206](https://arxiv.org/abs/2610.10206), Dranowski et al. [2603.07955](https://arxiv.org/abs/2603.07955), Jaretzki [2305.16808](https://arxiv.org/abs/2305.16808), Halverson-Ruehle [2504.12390](https://arxiv.org/abs/2504.12390).

### Inferences
- The re-users disagree by up to 18 points on "accuracy on this task" without noticing, which makes the reconciliation in C1 a useful hook.
- Only PNAM documents the label swap; KAN found the symptom. If PNAM's footnote is accurate, KAN's "discrepancy" was a labelling artefact, and the story of the field is a mistake propagated for five years.

### Gaps
- Re-users not mentioning "knot" in the abstract (benchmarking papers, tabular/interpretable-ML papers, symbolic regression benchmarks) would be missed by arXiv metadata search. GitHub code search for the CSV name was unavailable (see last section).
- I did not read CVKAN's split description (not stated in the passages read).

---

## 3. Overall scooping-risk assessment and what to cite

### Takeaway
Moderate overall. One claim is already gone (C4), two need rewording (C2, C3), and C1 is the best differentiator but trivially checkable by others and has a time window now that PNAM and CVKAN have published inflated numbers. C7 is exposed to a better-equipped group. A paper built around "reconcile and correct the published numbers on the released data, with duplicate-free protocol, calibrated baselines and a mirror-odd diagnostic" is not scooped by anything I found.

### Cited Findings (risk by claim)
- C1: low direct risk, medium timing risk (one-line check). Strength: replicates 95.8% and shows how much is leakage.
- C2: medium. Must be reworded to "within the three cusp features the network equals the one-parameter rule; remaining gain comes from non-cusp features" because PNAM's MLP (95.8% row split, 92-93% grouped by my run) is a counterexample to the unqualified claim.
- C3: medium; PNAM App. A.2 and the Nature error bars are the baselines.
- C4: scooped; cite PNAM, add evidence only.
- C5: low scooping risk, medium "so what" risk.
- C6: low-medium; theory authors did similar checks by hand.
- C7: medium-high exposure; same-group RL/BO tooling and an ongoing stream (2409.09032, 2610.10206).

### What to cite (all verified on arXiv abs pages this session unless marked)
- Origin and theory: Davies et al., Nature 600:70-74 (2021), [article](https://www.nature.com/articles/s41586-021-04086-x); [2111.15323](https://arxiv.org/abs/2111.15323); notebook and data [repo](https://github.com/google-deepmind/mathematics_conjectures).
- Same-data papers: [2404.19756](https://arxiv.org/abs/2404.19756), [2502.02417](https://arxiv.org/abs/2502.02417), [2611.10186](https://arxiv.org/abs/2611.10186); critique [2112.04324](https://arxiv.org/abs/2112.04324); perspectives [2304.12602](https://arxiv.org/abs/2304.12602), [2402.13321](https://arxiv.org/abs/2402.13321).
- Knot-ML context: [2211.01404](https://arxiv.org/abs/2211.01404), [2502.12243](https://arxiv.org/abs/2502.12243), [2504.12390](https://arxiv.org/abs/2504.12390), [2305.16808](https://arxiv.org/abs/2305.16808), [1610.05744](https://arxiv.org/abs/1610.05744), [2602.17350](https://arxiv.org/abs/2602.17350), [2409.09032](https://arxiv.org/abs/2409.09032), [2610.10206](https://arxiv.org/abs/2610.10206), [2603.07955](https://arxiv.org/abs/2603.07955), [2608.18570](https://arxiv.org/abs/2608.18570).
- Leakage and reporting: [2207.07048](https://arxiv.org/abs/2207.07048), [2308.07832](https://arxiv.org/abs/2308.07832).
- Attribution reliability: [1810.03292](https://arxiv.org/abs/1810.03292), [1711.00867](https://arxiv.org/abs/1711.00867), [2202.01602](https://arxiv.org/abs/2202.01602), [2212.11870](https://arxiv.org/abs/2212.11870), [1806.10758](https://arxiv.org/abs/1806.10758).
- Equivariance: [2102.10333](https://arxiv.org/abs/2102.10333), [1907.10905](https://arxiv.org/abs/1907.10905), [2005.00178](https://arxiv.org/abs/2005.00178).
- Extremal search: [2104.14516](https://arxiv.org/abs/2104.14516), [2411.00566](https://arxiv.org/abs/2411.00566), [2506.13131](https://arxiv.org/abs/2506.13131), [2511.02864](https://arxiv.org/abs/2511.02864).

### Inferences
- Say plainly in the paper that the label-swap observation was first noted in 2611.10186; claim only the independent verification and the corrected analysis.
- Order of emphasis for a 4-page paper: (1) accuracy reconciliation with split protocol, (2) decomposition "cusp features vs rest" with the calibrated rule, (3) attribution agreement with corrected labels, (4) mirror-odd diagnostic as an extension. Leave C6/C7 as a one-paragraph outlook unless the SnapPy regeneration is done.

### Gaps
- The PNAM paper was posted 20 days ago; check for v2 or a response/erratum.
- I did not run a mirror-odd model; the C5 value is untested.

---

## 4. Searches to repeat in the week of submission

### Takeaway
Repeat the forward-citation and OpenReview searches that this environment could not run, plus the arXiv listing sweeps below.

### Cited Findings (what to run)
- Google Scholar / Semantic Scholar "Cited by": the Nature paper (DOI 10.1038/s41586-021-04086-x) and arXiv 2111.15323, sorted by date, last 60 days; also "Cited by" for 2611.10186, 2404.19756 and 2502.02417.
- arXiv listing sweep (newest first, last 60 days): `abs:"natural slope"`; `abs:knot AND abs:signature`; `abs:"hyperbolic knot" AND (abs:learning OR abs:neural)`; `abs:"Davies et al"` AND (`abs:knot` OR `abs:saliency`); `abs:"Kolmogorov-Arnold" AND abs:knot`; `abs:"neural additive" AND abs:knot`; also cs.LG listings for "knot theory" in the title.
- OpenReview: search "knot", "signature", "hyperbolic knot", "Davies et al. 2021", "mathematical discovery saliency" in the NeurIPS 2026 and ICLR 2027 submissions and in the relevant AI-for-math workshop pages; check whether PNAM (NeurIPS 2026) has public reviews or an author discussion mentioning the swap.
- GitHub: issues/PRs/forks of `google-deepmind/mathematics_conjectures` (is the label dictionary fixed? the main branch was unfixed on 2026-11-26); code search for `knot_theory_invariants.csv` and `maths_conjectures/knot_theory`.
- Same-group tracking: arXiv author listings for Lackenby, Juhasz, Davies (Alex), Tomasev, Williamson, Ruehle, Halverson, Jejjala; look for slope/signature/c-constant papers.
- Re-run the specific phrases "duplicate", "distinct feature vectors" with "knot signature dataset"; and "Conjecture 7.4" / "random knots signature volume" on arXiv math.GT.

### Gaps
- Dates of AI-for-math workshop deadlines were not checked here (see `workshops-verified.md`).

---

## Resources I could not access

1. Nature Fig. 3 image: `https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-021-04086-x/MediaObjects/41586_2021_4086_Fig3_HTML.png` and the `lw685` variant — `curl: (56) CONNECT tunnel failed, response 403`. Needed to check the label order of the top bar in Fig. 3a (C4). The article HTML itself was readable via `https://www.nature.com/articles/s41586-021-04086-x?error=cookies_not_supported`.
2. PubMed Central copy `https://pmc.ncbi.nlm.nih.gov/articles/PMC8636249/` — HTTP 000 (proxy refused). Nature supplementary PDF and peer-review file were not requested.
3. Citation indexes: `https://api.openalex.org/works/doi:10.1038/s41586-021-04086-x`, `https://api.semanticscholar.org/graph/v1/paper/DOI:10.1038/s41586-021-04086-x?fields=title,citationCount`, `https://inspirehep.net/api/literature?...`, `https://api.crossref.org/works/10.1038/s41586-021-04086-x`, `https://scholar.google.com/scholar?q=...`, `https://paperswithcode.com/paper/advancing-mathematics-by-guiding-human`, `https://huggingface.co/api/datasets?search=knot`, `https://www.connectedpapers.com/`, `https://ui.adsabs.harvard.edu/abs/2021Natur.600...70D/citations` — all HTTP 000 (blocked). No forward-citation list was obtained.
4. OpenReview search: `https://api2.openreview.net/notes/search?...` and `https://api.openreview.net/notes/search?...` — HTTP 000; `https://openreview.net/notes/search?...` — HTTP 400 "New Version Available" (points to the blocked API host); `https://openreview.net/search?term=knot+signature` — HTTP 200 but a JavaScript shell with no results in the HTML; `https://openreview.net/group?id=NeurIPS.cc/2025/Workshop/MATH-AI` and `https://openreview.net/submissions?page=5&venue=NeurIPS.cc/2025/Workshop/MATH-AI` — HTTP 200 but only a JavaScript shell / "Verifying your browser" check (no paper list in the HTML); `https://ai4math2026.github.io/` — HTTP 000 (blocked). So no OpenReview or workshop-paper listing was searched directly; workshop coverage rests on W10, W16, W26, W27 snippets only.
5. NeurIPS poster page for PNAM: `https://neurips.cc/virtual/2026/poster/155364` — HTTP 000 (seen only as a WebSearch result; acceptance status rests on the arXiv comment field).
6. GitHub: `https://api.github.com/repos/google-deepmind/mathematics_conjectures` — HTTP 403 "GitHub access to this repository is not enabled for this session"; `gh` CLI — "Failed to log in to github.com using token (GH_TOKEN)"; `https://api.github.com/search/repositories?q=knot+signature+neural+network` returned HTTP 200 with total_count 0, which I do not trust. So I could not list forks, stargazers, issues or code-search hits for the DeepMind CSV. (The raw notebook on `raw.githubusercontent.com` was readable.)
7. Papers read only at abstract level: 2608.18570, 2610.10206, 2603.07955, 2602.17350 (wiki entries by earlier work), 2503.15103, 2604.21107, 2405.05272, 2605.06651, 2605.26234, 2606.31856; 2511.20019 and 2206.00520 (abstract plus snippet). Full text of 2111.15323 was not re-read this session (details come from the earlier notes' PDF reading).
8. Not attempted: Lackenby's talk slides (`mat.uab.cat/~rubio/bM2L/Lackenby-bM2L.pdf`), the Cambridge/Oxford/IAS talk pages surfaced by WebSearch, the DeepMind blog and Quanta articles.
