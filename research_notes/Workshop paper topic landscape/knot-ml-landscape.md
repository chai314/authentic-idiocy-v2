# Knot Theory + Machine Learning: Literature Map and Ranked Reproduce-and-Extend Candidates (2018-2026)

Prepared 2026-11-26 by the knot-ml-landscape researcher. Scope: journal-first, reproducible on 4 CPU cores + one T4 (<= ~30 GPU-hours), 4-page workshop target with a path to a conference or TMLR paper.

Verification conventions used throughout:
- VERIFIED (arXiv): arXiv ID, title, first-submission date and DOI come from the arXiv abstract page metadata that I fetched (https://arxiv.org/abs/<id>).
- VERIFIED (venue, search): journal name/volume/DOI seen in a search-result snippet from a publisher, OSTI, IOP, ACS, World Scientific or similar page. The publisher page itself was NOT fetched, because doi.org and publisher hosts returned no connection from this sandbox (HTTP 000 for every DOI I tried).
- SNIPPET: claim taken from a search-result summary, not from the paper text.
- UNVERIFIED: no source I could open confirms it.
- Abstract-level: I read arXiv abstracts, not full texts. No table numbers from any paper are reported here unless labelled as coming from a search summary.
- Wiki entries: 15 files written to /home/user/authentic-idiocy-v2/wiki/papers/ (listed in section (b)). None of them existed before; no other researcher's file was overwritten.

---

## (a) State of the field (short)

**Timeline of the main threads**

1. **Braids and unknot decision (2020-2026).** Gukov, Halverson, Ruehle and Sulkowski, "Learning to Unknot" (arXiv 2010.16263, Machine Learning: Science and Technology 2, 025035, 2021) frames UNKNOT as binary classification on braid words, compares Reformer and shared-QK Transformers with FC nets, and uses RL to find Markov/braid-relation sequences. Lisitsa, Salles and Vernitski (arXiv 2206.05373, 2022; ICAART 2023 supervised version) and Khan, Vernitski and Lisitsa (arXiv 2109.14502) do RL/supervised untangling of short braids. Halverson and Ruehle, "Learning Topological Invariance" (arXiv 2504.12390, 2025) learns embeddings of knot classes with contrastive and generative Transformers.
   - Source: https://arxiv.org/abs/2010.16263 ; https://arxiv.org/abs/2504.12390 ; https://arxiv.org/abs/2206.05373

2. **Volume, signature and Khovanov-type invariants from data (2016-2026).** Hughes (arXiv 1610.05744; JKTR 29(3), 2050005, 2020) uses NNs to predict quasipositivity and then finds 84 new quasipositive 11/12-crossing knots. Jejjala, Kar and Parrikar (arXiv 1902.05547; Phys. Lett. B 799, 2019) predict hyperbolic volume from the Jones polynomial. Craven, Jejjala and Kar (arXiv 2012.03955; JHEP 2021) reverse-engineer that network into a one-parameter root-of-unity formula. Craven, Hughes, Jejjala and Kar (arXiv 2112.00016; SciPost Phys. 14, 021, 2023) predict the Rasmussen s-invariant and slice genus from Khovanov polynomials. Craven et al. (arXiv 2211.01404; Mach. Learn.: Sci. Technol. 2024) scan ~200,000 invariant sets for correlations. Hughes, Jejjala, Ramadevi et al. (arXiv 2502.18575, 2025) do the same with adjoint (3-colored) Jones polynomials and report 99.34% volume accuracy (abstract).
   - Source: https://arxiv.org/abs/1902.05547 ; https://arxiv.org/abs/2012.03955 ; https://arxiv.org/abs/2112.00016 ; https://arxiv.org/abs/2211.01404 ; https://arxiv.org/abs/2502.18575
   - Caveat (SNIPPET, from the 2023 paper): the s-invariant and signature coincide for most knots in the dataset, and the knight-move conjecture (which the paper uses for its explanation) is false in general (Manolescu and Marengon, arXiv 1809.09769, abstract verified).

3. **Signature, cusp geometry and the Davies et al. program.** Davies, Juhasz, Lackenby and Tomasev, "The signature and cusp geometry of hyperbolic knots" (arXiv 2111.15323; Geometry & Topology 28 (2024), 2313-2343, DOI 10.2140/gt.2024.28.2313 from arXiv metadata) found an inequality between signature and a natural cusp slope by ML-guided search. Another researcher covers this paper in depth; it is listed here only for completeness.

4. **Polymers and molecular knots (2018-2026).** Vandans, Yang, Wu and Dai, "Identifying knot types of polymer conformations by machine learning" (no arXiv version found; Phys. Rev. E 101, 022502, 2020, verified from a PDF header at https://www.math.cuhk.edu.hk/~ztwu/PRE.pdf ) classifies five knot types of Monte Carlo polymers. Braghetto, Kundu, Baiesi and Orlandini (arXiv 2212.11822; Macromolecules 56(7), 2023, DOI 10.1021/acs.macromol.2c02555) use LSTMs on confined rings with coarse-graining. Braghetto et al. (arXiv 2504.04179, 2025) add a VAE with a knot classifier (DOI 10.1103/mdpw-lvcy, journal not confirmed). Zhang, Zhu and Dai (arXiv 2501.12780, 2025) use a Transformer classifier (>99% accuracy) and a diffusion generator; the generation follow-up is Communications Chemistry 9, 283 (2026), DOI 10.1038/s42004-026-02082-8 (SNIPPET, 29 May 2026). Beda et al. (arXiv 2607.20657, July 2026) classify polymer links from writhe matrices.
   - Source: https://arxiv.org/abs/2212.11822 ; https://arxiv.org/abs/2501.12780 ; https://arxiv.org/abs/2607.20657

5. **Unknotting, hard unknots and RL (2024-2026).** Applebaum, Blackwell, Davies, Edlich, Juhasz, Lackenby, Tomasev and Zheng (arXiv 2409.09032; Experimental Mathematics, DOI 10.1080/10586458.2025.2542174, online 18 Aug 2025, SNIPPET) use RL to upper-bound unknotting numbers (57k knots) and build 2.6M hard unknot diagrams. Dranowski, Kabkov and Tubbenhauer (arXiv 2603.07955, March 2026, arXiv only) follow with an RL unknotter that yields 15 new upper bounds for prime knots up to 13 crossings and two infinite families. Dai, Hayman, Juhasz et al. (arXiv 2610.10206, October 2026, arXiv only) use RL and Bayesian optimisation for slice genus and unknotting number of links. Cantarella, Schumacher, Shonkwiler et al. (arXiv 2607.28772, July 2026; v3 Oct 2026, arXiv only) give a non-learned simplifier (ReAPR) that handles hard unknots that defeat diagrammatic methods.
   - Source: https://arxiv.org/abs/2409.09032 ; https://arxiv.org/abs/2603.07955 ; https://arxiv.org/abs/2610.10206 ; https://arxiv.org/abs/2607.28772

6. **Ribbons and the 4D Poincare question.** Gukov, Halverson, Manolescu and Ruehle, "Searching for ribbons with machine learning" (arXiv 2304.09304; MLST 6(2), 025065, 2025 per SNIPPET). Gukov, Halverson and Ruehle, "Rigor with machine learning from field theory to the Poincare conjecture" (arXiv 2402.13321; Nature Reviews Physics 6, 310 (2024), SNIPPET) is the review article.
   - Source: https://arxiv.org/abs/2304.09304 ; https://arxiv.org/abs/2402.13321

7. **Learnability, representations and neural similarity (2025).** Lindsay and Ruehle, "On the Learnability of Knot Invariants" (arXiv 2502.12243; arXiv only): braid inputs work best; Arf invariant not learnable; a saliency-based similarity between networks trained on different invariants. This is the most direct recent comparison paper.
   - Source: https://arxiv.org/abs/2502.12243

8. **Diagrams, graphs and images (2020-2026).** Kauffman et al. (arXiv 2011.03498) classify rectangular Dynnikov diagrams with deep nets (venue not verified). Jaretzki (arXiv 2305.16808, May 2023, arXiv only) uses graph neural networks on a knot-to-graph functor. Dranowski, Kabkov and Tubbenhauer (arXiv 2510.06284, Oct 2025) predict crossing number from knot pictures with CNNs and transformers. Mihajlovic and Michieletto (arXiv 2602.17350, Feb 2026; MLST, IOPscience DOI 10.1088/2632-2153/ae622d per SNIPPET) show "shortcut learning" in geometric knot classification and build a Monte Carlo generator GEOKNOT. Dlotko, Gurnari and Sazdanovic (arXiv 2503.15103, 2025) apply TDA to knot invariant data and mention a 7.5-million-knot Khovanov dataset (SNIPPET).
   - Source: https://arxiv.org/abs/2305.16808 ; https://arxiv.org/abs/2602.17350 ; https://arxiv.org/abs/2510.06284 ; https://arxiv.org/abs/2503.15103

9. **Neighbouring ML-for-math and lattice-knot work.** Wagner (arXiv 2104.14516, 2021), Charton, Ellenberg, Wagner and Williamson (arXiv 2411.00566, 2024), and Novikov et al. (AlphaEvolve, arXiv 2506.13131) are general "ML finds constructions" papers, not knot papers. Klotz (arXiv 2611.14234, 10 Nov 2026) reports LLM-assisted ropelength work (arXiv only). Lattice-knot probability work (Janse van Rensburg, Orlandini, Tesi; arXiv 2501.08835 verified-search only, and 2603.07730 from the KB, UNVERIFIED by me) and Blair et al. (arXiv 2601.11481) are not ML but supply ground-truth knotting statistics for lattice data. Random knotting in off-lattice polygons (arXiv 2601.04102, Jan 2026, non-ML) is also relevant as a benchmark.

**Research groups to watch (competition / scooping risk):**
- Jejjala, Kar, Craven, Hughes (Witwatersrand / Cape Town / Oxford-linked), with Ramadevi. Most active on Jones/Khovanov/volume ML (2019-2025).
- Gukov, Halverson, Ruehle (Caltech / Northeastern / Ruehle group), including ribbons, learnability and topological-invariance embeddings.
- Lackenby, Juhasz, Davies (Oxford / DeepMind): RL unknotting and signature/cusp.
- Dai (City University of Hong Kong) and collaborators: polymer knot recognition/generation.
- Braghetto, Baiesi, Orlandini (Padova): LSTM/VAE polymer knots.
- Tubbenhauer, Dranowski, Kabkov (RL unknotter, picture recognition, 2025-2026).
- Cantarella, Schumacher, Shonkwiler (hard unknots, ReAPR, 2026).
- Michieletto (shortcut learning, 2026).
- Janse van Rensburg, Orlandini, Tesi (lattice knot statistics; non-ML).
- Klotz (ropelength; LLM-assisted 2026).

**2025-2026 preprints that overlap the candidate space** (all verified metadata on arXiv abs pages):
- 2603.07955 (RL unknotter; overlaps Applebaum24) ; 2610.10206 (links, RL+BO slice/unknotting) ; 2607.28772 (ReAPR) ; 2602.17350 (shortcut learning, MLST) ; 2607.20657 (polymer link classification) ; 2502.18575 (adjoint-Jones volume ML) ; 2608.18570 (Z-hat invariants ML) ; 2611.30245 (knot embeddings into spherical graphs, non-ML, 23 Nov 2026) ; 2609.31152 (KnottedGraph, Sep 2026) ; 2611.14234 (LLM ropelength).

---

## (b) Table of papers found

Venue column: "verified-arXiv" = arXiv metadata; "verified-search" = publisher/OSTI/IOP/ACS/etc. name+volume+DOI seen in a search snippet, page not fetched; "arXiv only" = no journal found.

| ID | Title (short) | First author / year | Venue | Topic | Code |
|---|---|---|---|---|---|
| 2010.16263 | Learning to Unknot | Gukov 2020 | MLST 2, 025035 (2021), DOI 10.1088/2632-2153/abe91f (verified-search) | UNKNOT, braid Transformers, RL | none found |
| 2504.12390 | Learning Topological Invariance | Halverson/Ruehle 2025 | arXiv only | Embeddings, Goeritz, generative braids | none found |
| 2111.15323 | The signature and cusp geometry of hyperbolic knots | Davies 2021 | G&T 28 (2024), DOI 10.2140/gt.2024.28.2313 (verified-arXiv DOI) | Signature / cusp slope (ML-guided) | none found |
| 2212.11822 | Machine learning understands knotted polymers | Braghetto 2022 | Macromolecules 56(7) (2023), DOI 10.1021/acs.macromol.2c02555 (verified-search) | LSTM, confined rings | none found |
| 2504.04179 | Variational autoencoders understand knot topology | Braghetto 2025 | DOI 10.1103/mdpw-lvcy, journal not confirmed | VAE + classifier, polymers | none found |
| 2409.09032 | The unknotting number, hard unknot diagrams, and RL | Applebaum 2024 | Experimental Mathematics, DOI 10.1080/10586458.2025.2542174 (verified-search) | RL unknotting, 2.6M hard unknots | none found |
| 2603.07955 | RL unknotter, hard unknots and unknotting number | Dranowski 2026 | arXiv only | RL unknotting, 15 new bounds | none found |
| 2607.28772 | Hard unknots are often easy from a different perspective | Cantarella 2026 | arXiv only | ReAPR (non-learned) | none found |
| 2610.10206 | Slice genus and unknotting number of links via ML | Dai 2026 | arXiv only | RL + BO, link invariants | none found |
| 2501.12780 | Recognizing and generating knotted molecular structures by ML | Zhang 2025 | arXiv only (preprint); follow-up Commun. Chem. 9, 283 (2026), DOI 10.1038/s42004-026-02082-8 (SNIPPET) | Transformer recognition, diffusion generation | none found |
| 2607.20657 | Writhe-based polymer link classification using ML | Beda 2026 | arXiv only | Writhe matrix FFNN | not checked |
| 2012.03955 | Disentangling a deep learned volume formula | Craven 2020 | JHEP 2021, DOI 10.1007/JHEP06(2021)040 (verified-arXiv DOI) | Volume from Jones at root of unity | none found |
| 1902.05547 | Deep learning the hyperbolic volume of a knot | Jejjala 2019 | PLB 799 (2019) 135033, DOI 10.1016/j.physletb.2019.135033 (verified-search) | Volume from Jones | none found |
| 2112.00016 | Learning knot invariants across dimensions | Craven 2021 | SciPost Phys. 14, 021 (2023), DOI 10.21468/SciPostPhys.14.2.021 (verified-arXiv DOI) | s and slice genus from Khovanov | none found |
| 2211.01404 | Illuminating new and known relations between knot invariants | Craven 2022 | MLST 5(4) (2024), DOI 10.1088/2632-2153/ad95d9 (verified-search) | Invariant correlations (~200k sets) | none found |
| 2201.08846 | (K)not machine learning | Craven 2022 | review; journal not verified | Review of ML for invariants | n/a |
| 2502.18575 | Colored Jones polynomials and the volume conjecture | Hughes, Jejjala, Ramadevi 2025 | arXiv only (not checked) | Adjoint Jones -> volume, 99.34% | not checked |
| 2204.12885 | Narrowing the gap between combinatorial and hyperbolic invariants | Grunbaum 2022 | JKTR (DOI prefix 10.1142/S0218216522500031 verified-arXiv DOI; journal name inferred from prefix) | Linear regression + DNN, relations | not checked |
| 2502.12243 | On the learnability of knot invariants | Lindsay 2025 | arXiv only | Representations, learnability, similarity | none found |
| 2305.16808 | Geometric deep learning approach to knot theory | Jaretzki 2023 | arXiv only | GNN knot-to-graph functor | GitHub (SNIPPET, not opened) |
| 2305.11722 | Geometric learning of knot topology | Sleiman 2023 | DOI 10.1039/D3SM01199B (verified-arXiv DOI; Soft Matter) | NN on 3D embeddings | not checked |
| 2305.05966 | Graph neural networks and 3-dimensional topology | Putrov 2023 | arXiv only (not checked) | GNN, plumbing graphs | not checked |
| 2011.03498 | Rectangular knot diagrams classification with deep learning | Kauffman 2020 | World Scientific J. Knot Theory (DOI 10.1142/S0218216522500675, SNIPPET) | Dynnikov diagram classes | not checked |
| 1610.05744 | A neural network approach to predicting and computing knot invariants | Hughes 2016 | JKTR 29(3), 2050005 (2020), DOI 10.1142/S0218216520500054 (verified-search) | Quasipositivity, 84 new knots | none found |
| 2304.09304 | Searching for ribbons with machine learning | Gukov 2023 | MLST 6(2), 025065 (2025) (SNIPPET) | BO+RL, ribbon knots | github.com/ruehlef/ribbon (SNIPPET; not opened) |
| 2402.13321 | Rigor with ML from field theory to the Poincare conjecture | Gukov 2024 | Nature Rev. Phys. 6, 310 (2024) (SNIPPET) | Review | n/a |
| 2602.17350 | Shortcut learning in geometric knot classification | Mihajlovic 2026 | MLST, DOI 10.1088/2632-2153/ae622d (SNIPPET) | Shortcuts, GEOKNOT generator | not checked |
| 2608.18570 | Learning topological features of Z-hat invariants | Robinson 2026 | arXiv only | ML on q-series invariants | not checked |
| 2503.15103 | Data driven perspectives on knot theory | Dlotko 2025 | arXiv only | TDA on invariant data | not checked |
| 2510.06284 | On knot detection via picture recognition | Dranowski 2025 | arXiv only | CNN/transformer, crossing number from images | not checked |
| 2206.05373 | Application of NNs to untangling braids | Lisitsa 2022 | arXiv only; ICAART 2023 supervised version (SciTePress, SNIPPET) | RL/supervised braid untangling | not checked |
| 2109.14502 | Untangling braids with multi-agent Q-learning | Khan 2021 | arXiv only | Two-player RL on braids | not checked |
| 1809.09769 | The Knight Move Conjecture is false | Manolescu 2018 | journal not verified | Khovanov counterexample | n/a |
| 2611.30245 | Growing knot embeddings into spherical graphs | Gulmez 2026 | arXiv only | Non-ML graph construction | n/a |
| 2609.31152 | KnottedGraph | Akgun 2026 | arXiv only | Non-ML topology framework | n/a |
| 2611.14234 | LLM-assisted advances in the ropelength problem | Klotz 2026 | arXiv only | LLM-assisted search | n/a |
| 2601.04102 | Random knotting in very long off-lattice SAPs | (not read) 2026 | IOP J. Phys. A (ae55e3, SNIPPET) | Non-ML knotting statistics | n/a |
| 2601.11481 | Entanglement complexity of spanning pairs of lattice polygons | Blair 2026 | arXiv only (abs verified) | Non-ML lattice links | n/a |
| (no arXiv) | Identifying knot types of polymer conformations by ML | Vandans 2020 | PRE 101, 022502 (2020) (verified from PDF header at math.cuhk.edu.hk) | Five-type polymer classifier | not checked |
| 2104.14516 | Constructions in combinatorics via NNs | Wagner 2021 | arXiv (verified) | Not knots; ML-finds-constructions | n/a |
| 2411.00566 | PatternBoost | Charton 2024 | arXiv (verified) | Not knots | n/a |

Notes on rows: the Davies et al. Nature 2021 article is NOT in this table as verified (see section (d)). The 2305.11722 venue is from the DOI prefix 10.1039 (Royal Society of Chemistry), which I did not open; treat it as verified-arXiv DOI only.

**Wiki entries written (15):** 1610.05744, 1902.05547, 2010.16263, 2012.03955, 2111.15323, 2112.00016, 2212.11822, 2304.09304, 2409.09032, 2501.12780, 2502.12243, 2504.12390, 2603.07955, 2607.28772, 2610.10206 (all under /home/user/authentic-idiocy-v2/wiki/papers/). Their claims are abstract-level and labelled as such inside each file.

---

## (c) Ranked candidate projects (8-12; ranked 1 = best)

Ranking criteria: (1) reproducibility on CPU or T4 in the budget; (2) how clear the mathematical content is (provable statements, invariants, symmetries, controlled datasets); (3) novelty margin after the searches below; (4) extension to a conference paper.

All novelty searches were run with WebSearch in this session. Queries are quoted exactly. Verdict scale: clearly novel / probably novel / partially done / scooped.

### Candidate 1: Jones-to-volume ambiguity audit (stratified by Jones-equal pairs and by mutation)
- **Reproduce:** Jejjala, Kar, Parrikar (PLB 2019, arXiv 1902.05547) and Craven, Jejjala, Kar (JHEP 2021, arXiv 2012.03955). Target: the 97.6% (10% training) result and the 2.86% average-error formula on the census.
- **Original extension:** Stratify the volume-prediction error by whether the knot pair sharing a Jones polynomial is a mutant pair or not. Mutation preserves hyperbolic volume (Ruberman's result, as summarised in Morton's survey; SNIPPET, cited from the search), so mutant pairs are a negative control: the Jones polynomial cannot separate them, and the volume is equal. The informative test is Jones-equal, non-mutant pairs, where volume differs (2201.08846 notes differences ~2.8%). Add a crossing-number-held-out split. Output: a provable error floor per Jones-equal class and an empirical check of the formula against it.
- **Novelty queries (3+):**
  1. "neural network hyperbolic volume knot Jones polynomial generalization mutants" -> nearest: 2012.03955, 1902.05547, Morton's mutant survey. No mutant-stratified ML test.
  2. "machine learning hyperbolic volume knots Jones polynomial 2025 2026 arXiv" -> nearest: 2502.18575 (adjoint Jones, 99.34%, 2025). Partially overlaps the general claim.
  3. "Conway mutant knots same Jones polynomial hyperbolic volume complement" -> confirms mutants share Jones and volume (Conway knot and Kinoshita-Terasaka; cited via Wikipedia and Morton survey, SNIPPET).
- **Closest prior work:** 2502.18575 (volume from adjoint Jones, 2025), 2012.03955 (formula), 2201.08846 (ambiguity ~2.83%).
- **Verdict:** partially done. The general volume-from-Jones task is done several times. The mutant-stratified error audit was not found in 3 searches: probably novel as an analysis, but the same group (Hughes/Jejjala/Ramadevi) is active and could extend it fast.
- **Compute:** CPU. Jones polynomials and volumes for 10^5-10^6 knots via SnapPy / spherogram / KnotInfo (exact packages not verified). A few hours on 4 cores (estimate).
- **Math content:** Mutation invariance of volume; Jones-blindness to some mutants; root-of-unity evaluation; an explicit error floor on Jones-equal classes. A proof of a bound on the error for a predictor that sees only the Jones polynomial is plausible but not worked out.
- **Risk:** Medium. Data assembly is standard. Scooping risk from the 2025 adjoint-Jones group. The mutant-stratified claim could be small (the effect may be tiny).

### Candidate 2: Non-thin s-invariant prediction (test whether the Khovanov-to-s learning survives when the knight move fails)
- **Reproduce:** Craven, Hughes, Jejjala, Kar (SciPost Phys. 14, 021, 2023, arXiv 2112.00016): predict s and slice genus from Kh(q, -q^-4) with a two-layer net, >99%.
- **Original extension:** Split the dataset into Khovanov-thin knots and non-thin knots. The knight-move formula Kh(K; q, -q^-4) = q^s (q + q^-1) holds for thin knots (SNIPPET from the (K)not ML paper: it is provable for thin knots; false in general). Hypothesis: prediction error concentrates on non-thin knots, and the net is partly learning the signature. Use a signature-equal vs signature-different stratification (the paper notes s and signature coincide for most knots). Non-thin data exists at small crossing numbers: SNIPPET from the quasi-alternating tables (arXiv 1404.4965) lists non-alternating knots 3, 8, 42, 185, 888 for 8-12 crossings, of which homologically thin are 2, 6, 31, 142, 663 (so ~225 non-thin non-alternating knots at 12 crossings). Alternating knots are all thin.
- **Novelty queries (3+):**
  1. "neural network Rasmussen s-invariant non-thin knots Khovanov knight move" -> nearest: 2112.00016 (no thin/non-thin split).
  2. "knight move conjecture counterexample Khovanov homology non-thin knot Manion" -> finds 1809.09769 (Manolescu-Marengon, the counterexample), not ML. Note: the query's "Manion" is not a name I could confirm in any source; the counterexample is by Manolescu and Marengon.
  3. "machine learning Khovanov-thin knots Rasmussen invariant prediction non-thin" -> no ML study with thin/non-thin breakdown; 2201.08846 says the knight-move conjecture holds for all knots in the dataset but gives no breakdown (SNIPPET).
- **Closest prior work:** 2112.00016, 2201.08846, 1809.09769; 2503.15103 (7.5M non-alternating knots up to 17 crossings, ~3M non-thin, SNIPPET; a large data source).
- **Verdict:** probably novel (3 searches; no thin/non-thin ML study found).
- **Compute:** Khovanov polynomials for ~10^5 knots up to 12-13 crossings on CPU is feasible if a Khovanov package is available (not verified: candidate packages include khoca or the KnotJob/Sage route, to be checked). Net training: minutes on CPU. The 17-crossing dataset in 2503.15103 is a shortcut if it is downloadable (not verified).
- **Math content:** Thin => s determined by Kh; the knight-move failure is a precise, checkable mechanism (nontrivial Lee differential d_2 in the counterexample). A clean conjecture: "prediction error = 0 on thin knots, bounded by a function of the Lee-spectral-sequence page on non-thin knots."
- **Risk:** Medium-high. Non-thin knots are rare at small crossing numbers, so the test set may be small. Khovanov computation cost. Scooping risk is moderate (the Jejjala/Kar group has the software and the interest).

### Candidate 3: Confound-controlled relation discovery (residualise invariants on crossing number)
- **Reproduce:** Craven et al. (MLST 2024, arXiv 2211.01404): ML-based correlations among ~200k invariant sets; and Lindsay and Ruehle (arXiv 2502.12243): the "neural mirroring" similarity between networks (SNIPPET: recovers 2 tau = s ~ -sigma). Grunbaum (JKTR 2022, arXiv 2204.12885): linear regression and DNN relations between volume and combinatorial invariants.
- **Original extension:** Recompute the top relations after partialling out crossing number (or span, or the Jones degree). Report how many relations survive, and whether the neural-similarity score (saliency cosine) survives residualisation. This is a controlled-confound paper: a clean experiment on a fixed census.
- **Novelty queries (3+):**
  1. "partial correlation knot invariants crossing number confound deep learning relations" -> the confound is noted qualitatively in 2211.01404 (SNIPPET: the Jones polynomial tracks crossing number; a network can implicitly estimate crossing number). No residualised / partial-correlation analysis found.
  2. "Grunbaum knot invariants relationships neural network crossing number control correlations" -> nothing specific to Grunbaum's ideas in the results; 2204.12885 uses Pearson correlations on up to 12 crossings (SNIPPET).
  3. "Craven Hughes Jejjala Kar illuminating relations knot invariants crossing number Jones span neural network" -> 2211.01404 reports a network predicts crossing number from the Jones span with 90.47% (SNIPPET, decimals reconstructed from split text, verify) and 99.89% for crossing number minus span difference (SNIPPET).
- **Closest prior work:** 2211.01404 (documents the crossing-number confound), 2502.12243, 2204.12885.
- **Verdict:** partially done. The confound has been noticed; a systematic residualised reanalysis (and a test of the neural-similarity score under residualisation) was not found: probably novel as an analysis.
- **Compute:** CPU, minutes. Requires the invariant tables (KnotInfo / Knot Atlas; not downloaded).
- **Math content:** Partial correlation / conditional independence on invariants; a clean statement like "relation R holds beyond crossing number" is a falsifiable, provable-by-inspection check. A theorem is unlikely, but the statistical framework is sound.
- **Risk:** Medium. Could be read as incremental. Good for a 4-page workshop paper; less obviously a conference main-track paper unless extended with a new invariant or model.

### Candidate 4: Symmetry-aware (Markov-invariant) braid classifiers for unknot detection and invariant learning
- **Reproduce:** Gukov et al. (MLST 2021, arXiv 2010.16263): Transformer vs FC on braid-closure unknot classification. Halverson and Ruehle (arXiv 2504.12390): contrastive/generative embedding over braid representatives.
- **Original extension:** Build an architecture invariant by construction under braid conjugation and stabilisation (Markov moves 1 and 2, per the definition in the search summary of 2504.12390). Test out-of-distribution: braid length beyond training, and held-out move families (pick Markov/braid-relation sequences not seen in training). Report the invariance error directly.
- **Novelty queries (3+):**
  1. "equivariant neural network braid conjugation invariance knot unknot classification" -> nearest: 2504.12390 (conjugation invariance via a periodic 1D convolution, SNIPPET). Partially overlaps.
  2. "equivariant neural network knot invariants ambient isotopy symmetry braid Markov move" -> 2502.12243 says fully equivariant nets for ambient isotopy are "out of reach" and mentions equivariance as future work (SNIPPET).
  3. "Markov move invariant braid word transformer unknot classifier 2026" -> no 2026 paper with stabilisation-invariant architecture found; rf-knots (GitHub, avorozhtsov/rf-knots, SNIPPET) is a braid-word unknotting environment with exact ground truth (useful as a data source).
- **Closest prior work:** 2504.12390 (partial invariance), 2010.16263 (Transformer baseline), 2502.12243 (future-work note).
- **Verdict:** partially done. Conjugation invariance is already in 2504.12390 (CNN variant). Stabilisation invariance plus OOD move-family tests were not found; the extension is probably novel as a full study, but overlaps HR25.
- **Compute:** T4 comfortable; CPU feasible for braids up to ~100 crossings with small models (estimate).
- **Math content:** Invariance under the Markov/braid group relations; exact statement: a model f with f(gbg^-1) = f(b) and f(b s_n^{+-1}) = f(b) for the closure; proof by construction (e.g., a conjugacy-class-level pooling). Harder: whether the architecture can be proven to respect the full braid-group relation set.
- **Risk:** Medium-high. HR25 is the closest prior and is moving. Hard to get a novel *result* beyond an architecture comparison.

### Candidate 5: Lattice-polygon knot-type classifier with exact knotting-probability calibration and length extrapolation
- **Reproduce:** Braghetto et al. (arXiv 2212.11822, LSTM on confined rings, length extrapolation via coarse-graining) and the Transformer length-generalisation claim in arXiv 2501.12780 (SNIPPET: tests on N=80 and N=952). Use a lattice Monte Carlo generator (BFACF / GAS are described in the KB under algorithms/bfacf-and-gas).
- **Original extension:** On the cubic lattice, knot types of self-avoiding polygons have Monte Carlo estimates of knotting probabilities as a function of length (e.g., JvROT25, arXiv 2501.08835; Beaton's lattice tube work, arXiv 1811.12581). Use these as calibration: a classifier's predicted type frequencies should match the known knotting-probability curves at each length. Test extrapolation to lengths beyond training. This connects directly to the KB's lattice-knot research.
- **Novelty queries (3+):**
  1. "neural network classify knot type lattice polygons length generalization Monte Carlo" -> nearest: 2212.11822, 2501.12780, 2501.08835 (non-ML); no lattice-polygon neural classifier found.
  2. "self-avoiding polygon lattice knot type neural network classifier 2025 2026" -> 2601.04102 (off-lattice knotting, non-ML), 2602.17350 (GEOKNOT shortcut paper, off-lattice); no lattice NN classifier.
  3. "Monte Carlo knotted ring confinement machine learning knot classification out-of-distribution 2026" -> 2602.17350 (2026 shortcut learning; GEOKNOT sampler). Closest; off-lattice.
- **Closest prior work:** 2212.11822; 2602.17350; 2501.08835 (lattice knot probabilities).
- **Verdict:** probably novel for the lattice-polygon, calibration-against-exact-probabilities setting. Partially overlaps 2602.17350 in spirit.
- **Compute:** CPU only. Lattice polygon sampling with pivot/BFACF to 10^5-10^6 samples per length (KB has notes on the algorithms); knot typing by a classical invariant (Alexander/Jones via software or a diagram simplifier).
- **Math content:** Known asymptotics of knotting probability in lattice polygons (Sumners-Whittington, KB notes) give exact comparisons; the classifier's failure modes can be stated as geometric shortcuts (lattice writhe, length) vs topology. A theorem is not expected, but the calibration statement is checkable.
- **Risk:** Medium. Requires lattice-knot expertise (available via the KB). The ML part is simple, so the novelty must come from the calibration and the shortcut diagnostics.

### Candidate 6: Generator-shift audit of polymer knot classifiers (shortcut learning)
- **Reproduce:** Braghetto et al. (2212.11822) and Zhang et al. (2501.12780, classifier only). A small Transformer/LSTM on Monte Carlo data.
- **Original extension:** Train on one generator (e.g., confined spherical-cavity rings, as in BKBO22) and test on another (GEOKNOT-type or lattice polygons), quantifying the accuracy drop and checking whether errors track geometry (radius of gyration, writhe) rather than topology. This is a sub-experiment of Candidate 5 and would be a second section of that paper rather than a standalone paper.
- **Novelty queries (3+):** the same three as Candidate 5 (shared). Nearest: 2602.17350 (May 2026 MLST; shortcut learning with GEOKNOT; SNIPPET says models trained on LAMMPS data fail on GEOKNOT).
- **Closest prior work:** 2602.17350 (direct precedent).
- **Verdict:** partially done / scooped in spirit. The generator-shift idea is already published (2026). Only the confined-ring and lattice variants are open.
- **Compute:** CPU for classifiers; generator data is the cost.
- **Math content:** Limited on its own; the invariance-under-ambient-isotopy test is the mathematically relevant statement.
- **Risk:** High as a standalone paper. Use only as part of Candidate 5.

### Candidate 7: RL unknotting: optimality gap against exact search on small diagrams
- **Reproduce:** Applebaum et al. (Exp. Math. 2025, arXiv 2409.09032): RL unknotting on diagrams; target: a subset of the reported unknotting-number upper bounds for small knots and the hard-unknot counts.
- **Original extension:** On diagrams up to ~10-12 crossings, compute the exact minimal number of crossing changes (or Reidemeister-move distance) by BFS / exhaustive search (feasible at small size), and measure the RL agent's optimality gap by crossing number. Compare with the non-learned ReAPR simplifier (2607.28772, arXiv only) on the same diagrams.
- **Novelty queries (3+):**
  1. "untangling braids reinforcement learning compared with breadth-first search optimal moves" -> Lisitsa et al. (2206.05373 / ICAART 2023) use BFS as a data generator, not as a gap measure; no optimality-gap study found.
  2. "knot signature slice genus unknotting number neural network prediction 2025 arXiv" -> finds 2603.07955 and 2610.10206 (2026 RL unknotting extensions), which use RL to find upper bounds rather than measure its gap to exact values.
  3. "Lisitsa Vernitski Salles untangling braids reinforcement learning published journal" -> no journal version; conference versions only.
- **Closest prior work:** 2409.09032, 2603.07955, 2607.28772, 2206.05373.
- **Verdict:** partially done. RL-for-unknotting is covered by 2025-2026 papers; an explicit optimality-gap measurement against BFS was not found.
- **Compute:** CPU for BFS at small size; GPU optional for RL. Full 200-crossing agent is not needed.
- **Math content:** Distance in the Reidemeister/crossing-change graph; the gap is a computable quantity. A proposition about when greedy RL is optimal is unlikely to be easy.
- **Risk:** High. Scooping likely (three 2025-2026 RL unknotting papers). Consider only if the gap study reveals a clear regime.

### Candidate 8: Prediction-guided ribbon / slice search with a discovery-rate study
- **Reproduce:** Hughes (JKTR 2020, arXiv 1610.05744): quasipositivity predictions guide braid search; Gukov, Halverson, Manolescu, Ruehle (MLST 2025, arXiv 2304.09304): BO and RL for ribbon knots up to 70 crossings.
- **Original extension:** Measure discovery rate per unit compute (BO vs RL vs random search) for quasipositive or ribbon knots at 12-14 crossings, with exact verification as the ground truth. Report the false-positive cost of the classifier.
- **Novelty queries (3+):**
  1. "Searching for ribbons with machine learning Gukov Halverson Manolescu Ruehle" -> confirms 2304.09304 and the code link (SNIPPET).
  2. "knot signature slice genus unknotting number neural network prediction 2025 arXiv" -> finds 2610.10206 (2026; RL and BO for slice genus and unknotting number of links): closest; scoops the general approach.
  3. "Mark Hughes neural network predicting computing knot invariants quasipositive journal 2016 published" -> JKTR 2020 journal version (SNIPPET).
- **Closest prior work:** 2610.10206, 2304.09304, 1610.05744.
- **Verdict:** scooped in part (2026 link work uses the same methods on a close invariant). A discovery-rate comparison for ribbons specifically may still be open.
- **Compute:** CPU for search; the ribbon code is public per SNIPPET (not opened).
- **Math content:** Ribbon/quasipositivity are not decidable in general; a statement like "classifier + exact check yields a certificate" is the mathematical value.
- **Risk:** High (recent overlapping 2026 paper).

### Candidate 9: Hard-unknot difficulty vs classifier failure (adversarial benchmark using a combinatorial difficulty measure)
- **Reproduce:** Learning to Unknot (MLST 2021; the "hidden trefoil" hard cases, SNIPPET) and the hard-unknot dataset of Applebaum et al. (2.6M diagrams, arXiv 2409.09032). Train a braid or diagram classifier on easy unknots and measure its error on hard unknots.
- **Original extension:** Use the ReAPR invariant (arXiv 2607.28772): for an n-crossing diagram, the minimum total variation of the height function is 2(n-k), where k is the virtualisation distance to virtually alternating. Test whether a learned unknot classifier's error correlates with n - k rather than with n, and whether adversarial diagrams can be generated by optimising against the classifier while keeping n-k fixed.
- **Novelty queries (3+):**
  1. "hard unknot diagrams benchmark neural network unknot classifier adversarial failure" -> finds the Applebaum dataset and the hard-unknot setter idea; no adversarial study.
  2. "adversarial knot diagrams neural network misclassification unknot" -> 2010.16263 is the closest (hidden trefoil fools the net; SNIPPET). No adversarial-attack paper on unknot classifiers found.
  3. "transformer neural network Reidemeister moves knot diagram equivalence arXiv 2025 2026" -> no transformer that learns Reidemeister equivalence; 2510.06284 (picture recognition) notes the Reidemeister invariance requirement but does not test it.
- **Closest prior work:** 2010.16263 (adversarial-like hard cases), 2409.09032 (hard-unknot dataset), 2607.28772 (combinatorial difficulty invariant).
- **Verdict:** probably novel (no adversarial study of unknot classifiers in 3 searches; the difficulty-vs-classifier-error link is not reported).
- **Compute:** CPU for classifier; ReAPR implementation needed (arXiv only; exact code not verified). Dataset availability for the 2.6M diagrams not verified.
- **Math content:** A checkable relation between a combinatorial difficulty invariant (2(n-k)) and classifier error; a theorem is possible only in a restricted class.
- **Risk:** Medium. Depends on a usable implementation of ReAPR and the hard-unknot data.

### Candidate 10: Out-of-distribution test of topological-invariance embeddings (held-out Reidemeister / Markov move families)
- **Reproduce:** Halverson and Ruehle (arXiv 2504.12390): contrastive embedding and the Goeritz correlation.
- **Original extension:** Train the embedding on one set of move families (e.g., braid relations and conjugation only) and test on held-out families (Reidemeister-type moves that change the crossing count). Measure whether the embedding stays constant on knot classes it has never seen moves for. Compare with a crossing-number and Goeritz-only baseline.
- **Novelty queries (3+):**
  1. "Learning Topological Invariance out-of-distribution held-out Reidemeister moves generalization knot embedding" -> returns 2504.12390 and 2602.17350; the held-out Reidemeister result is not visible in the snippets (UNVERIFIED whether 2504.12390 already has it).
  2. "Markov move invariant braid word transformer unknot classifier 2026" -> 2504.12390 describes generating representatives by random Markov moves; the same paper keeps all representatives of one knot on one side of the train/test split (SNIPPET), which is a partial held-out-move test.
  3. "equivariant neural network knot invariants ambient isotopy symmetry braid Markov move" -> no OOD move-family study found.
- **Closest prior work:** 2504.12390 (may already contain a partial version; full text not read).
- **Verdict:** partially done (possibly scooped by the authors' own paper; verify in full text before committing). Probably novel as a dedicated OOD study if 2504.12390 does not report one.
- **Compute:** T4 comfortable; CPU for smaller models.
- **Math content:** The invariance target is a precise equivalence relation (ambient isotopy); the held-out-move design gives a falsifiable invariance statement.
- **Risk:** Medium-high: the authors are active, and the first thing to check is whether their paper already reports this.

### Summary table of the ranking

| Rank | Candidate | Source paper(s) to reproduce | Novelty verdict | Compute | Risk |
|---|---|---|---|---|---|
| 1 | Jones-volume ambiguity audit, mutant-stratified | 1902.05547, 2012.03955 | partially done (mutant audit probably novel) | CPU | medium |
| 2 | Non-thin s-invariant prediction | 2112.00016 | probably novel | CPU (+ Khovanov software) | medium-high (data, software) |
| 3 | Confound-controlled relation discovery | 2211.01404, 2502.12243, 2204.12885 | partially done (confound noted, no residualised study) | CPU (minutes) | medium |
| 4 | Stabilisation-invariant braid classifiers + OOD move families | 2010.16263, 2504.12390 | partially done | T4 / CPU | medium-high |
| 5 | Lattice-polygon classifier with exact knotting-probability calibration | 2212.11822, 2501.08835 | probably novel | CPU | medium |
| 6 | Generator-shift audit of polymer classifiers | 2212.11822, 2501.12780 | partially done / scooped (2602.17350) | CPU | high (as standalone) |
| 7 | RL unknotting optimality gap vs BFS | 2409.09032 | partially done | CPU | high |
| 8 | Prediction-guided ribbon/slice discovery rates | 1610.05744, 2304.09304 | scooped in part (2610.10206) | CPU | high |
| 9 | Hard-unknot difficulty vs classifier error (ReAPR invariant) | 2010.16263, 2409.09032, 2607.28772 | probably novel | CPU | medium |
| 10 | OOD move-family test of topological-invariance embeddings | 2504.12390 | partially done (check full text) | T4 | medium-high |

**Recommendation for the 4-page workshop paper (not a decision; for the team):** Candidate 2 has the strongest mathematical hook (a provable thin-knot identity versus a documented failure mode), but its data cost is the main unknown. Candidate 1 is the cheapest to start and gives an immediate reproduction (JJK19 / CJK21) with an original stratified analysis. Candidate 3 is the fastest to finish. A reasonable plan is: reproduce Candidate 1's JJK19 baseline in week 1, then decide between 2 and 3 after checking the Khovanov software and the non-thin counts.

---

## Resources I could not access

Every item below matters for the project. The user has offered to fetch resources manually, so I list them with the reason.

1. **Publisher pages (DOI resolvers returned no connection from this sandbox; HTTP 000 for all DOIs tried):**
   - Nature 2021 Davies et al. ("Advancing mathematics by guiding human intuition with AI"; DOI from memory 10.1038/s41586-021-04086-x, UNVERIFIED). Matters for the knot-signature/ML history. Other researcher covers this.
   - Communications Chemistry 9, 283 (2026), DOI 10.1038/s42004-026-02082-8 (ZZD25 journal follow-up; SNIPPET only). Need the full text for numbers and the relation to 2501.12780.
   - Experimental Mathematics, DOI 10.1080/10586458.2025.2542174 (Applebaum et al.): volume/issue not verified; full text needed for the experiments.
   - Machine Learning: Science and Technology 2, 025035 (2021), DOI 10.1088/2632-2153/abe91f (GHRS20; verified via OSTI, but the publisher page and full tables were not read).
   - Macromolecules 56(7), 2899-2909 (2023), DOI 10.1021/acs.macromol.2c02555 (BKBO22; full text not read).
   - Phys. Rev. E 101, 022502 (2020) (Vandans et al.; only the PDF header seen; the paper itself not read). Free PDF at https://www.math.cuhk.edu.hk/~ztwu/PRE.pdf (I saw the header via search, not the body).
   - Journal of Knot Theory and Its Ramifications 29(3), 2050005 (2020) (Hughes 2016): DOI 10.1142/S0218216520500054 (from search URL).
   - Journal of Knot Theory and Its Ramifications (Grunbaum 2022, arXiv 2204.12885): DOI 10.1142/S0218216522500031 (journal name inferred from the World Scientific prefix; not page-verified).
   - Physics Letters B 799 (2019) 135033 (Jejjala et al.): the ScienceDirect page was not opened.
   - JHEP 2021 (Craven et al., 2012.03955): DOI 10.1007/JHEP06(2021)040 from arXiv metadata; not page-verified.
   - SciPost Phys. 14, 021 (2023) (2112.00016): SciPost PDF URL seen in search; not opened.
   - Machine Learning: Science and Technology 5(4) (2024), DOI 10.1088/2632-2153/ad95d9 (2211.01404): IOP URL seen; not opened.
   - MLST, DOI 10.1088/2632-2153/ae622d (2602.17350, shortcut learning): IOP URL seen; not opened.
   - MLST 6(2), 025065 (2025) (2304.09304, ribbons): per SNIPPET only.
   - Nature Reviews Physics 6, 310 (2024) (2402.13321 review): nature.com URL seen; not opened.
   - Geometry & Topology 28 (2024), 2313-2343 (2111.15323): msp.org PDF URL seen; not opened.
   - Soft Matter (2305.11722, DOI 10.1039/D3SM01199B): not opened.
   - World Scientific (2011.03498, DOI 10.1142/S0218216522500675): SNIPPET only.
   - Tandfonline full text of Applebaum et al. (URL seen: https://www.tandfonline.com/doi/full/10.1080/10586458.2025.2542174): not opened.
   - Quasi-alternating tables (arXiv 1404.4965): the thin-knot counts I cite come from a search snippet, not the table itself; verify before use.

2. **Papers I did not read in full (abstract-level only):** every paper in section (b). In particular, the numeric results in GHRS20 (2010.16263), HR25 (2504.12390), BKBO22 (2212.11822), ZZD25 (2501.12780), CHJK23 (2112.00016), LR25 (2502.12243), Applebaum24 (2409.09032), DKT26 (2603.07955), Dai26 (2610.10206), Vandans20 (PRE), and 2602.17350 (shortcut learning). Full text (arXiv PDF) is downloadable from arxiv.org, which I did not do in this session; the PDFs were not saved to the scratchpad. The first thing to do for any chosen candidate is to download the PDF and check the tables.

3. **Code not opened (could be shallow-cloned read-only):**
   - github.com/ruehlef/ribbon (2304.09304 ribbon code; per SNIPPET).
   - github.com/LennartJaretzki/geometricDeepLearningKnotData (2305.16808 code; per SNIPPET).
   - github.com/avorozhtsov/rf-knots (braid-word unknotting environment with exact ground truth; SNIPPET).
   - No official code found for GHRS20, BKBO22, ZZD25, HR25, CHJK23, DKT26, 2610.10206.

4. **Datasets not downloaded:**
   - Knot census and invariant tables (KnotInfo, Knot Atlas): needed for Candidates 1-3; not fetched.
   - Khovanov-homology data for ~7.5 million non-alternating knots up to 17 crossings (2503.15103; SNIPPET only): if available, it would remove the main data bottleneck of Candidate 2; availability not verified.
   - Hard-unknot diagram dataset (2.6M diagrams, 2409.09032): availability not verified.

5. **Software not verified:** Khovanov homology / polynomial software (e.g., khoca, KnotJob, Sage routines), SnapPy, spherogram, and the exact package names used by the cited papers. Needed to decide the feasibility of Candidate 2.

6. **Paywalled or not found:** No paywalled article was specifically identified as essential beyond those in item 1. The Vandans et al. (PRE 2020) full text is free via the CUHK PDF link (not read).

7. **Unread leads that may matter:**
   - 2307.12185 "Machine learning discovers invariants of braids and flat braids" (appeared in search; not read).
   - 2305.05966 (GNN on plumbing graphs for 3-manifolds; not read).
   - 2201.08846 "(K)not machine learning" (review, venue not verified; partial numbers are SNIPPET-only).
   - 2608.18570 (Z-hat invariants with ML; 2026; not read).
   - 2611.30245 and 2609.31152 (2026, non-ML knot-graph constructions; checked only abstracts).
   - 2601.04102 (off-lattice knotting, non-ML; checked only the abstract snippet).

8. **Other researcher's scope (not covered by me):** Davies et al. (Nature 2021 and G&T 2024) detailed analysis is left to the other researcher as instructed.

---

## Notes on process and limits

- Search tool calls: about 40 WebSearch calls and about 30 arXiv abstract fetches. Many snippets were partial or garbled; every number in this file that comes from a search snippet is labelled SNIPPET or UNVERIFIED.
- Two IDs I guessed were wrong and were rejected after fetching: 2307.10248 (a RISC-V barrier paper, not the ribbon paper) and 2401.02517 (a nonperturbative RG paper, not the Nature Reviews Physics review). The correct IDs for the ribbon paper (2304.09304) and the review (2402.13321) come from search, then were confirmed by fetching arXiv abstracts.
- The KB's claims (e.g., "RL success measured only on unknots", [GHRS20] p. 33) were not independently verified; I reference them only as KB claims.
- No wiki entries of other researchers were overwritten; my 15 files did not previously exist in /home/user/authentic-idiocy-v2/wiki/papers/.
