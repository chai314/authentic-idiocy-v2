# Nature 2021 (Davies et al.) knot-theory experiment: reproduction-oriented summary, read from the primary source

Provenance for everything below: I downloaded the article HTML and the 10-page article PDF directly from www.nature.com (see section 5 for how) and read the main text, Methods, Extended Data captions/figure and reference list in full. I did NOT read the Supplementary Information or the Peer Review File (blocked host). Figure readings marked "pixel-measured" come from the PDF rendered at 300 dpi and are accurate to about +/-0.01 on the 0-1 axis. Page numbers are Nature print pages (70-74) or "PDF p. N" for the unnumbered Methods pages. HTML = https://www.nature.com/articles/s41586-021-04086-x ; PDF = https://www.nature.com/articles/s41586-021-04086-x.pdf .

## 1. Bibliographic facts (as seen on the page)

### Takeaway
The paper is Davies et al., "Advancing mathematics by guiding human intuition with AI", Nature 600, 70-74 (2021), published online 1 December 2021, open access under CC BY 4.0. It has two case studies (knot theory; Kazhdan-Lusztig polynomials); the knot mathematics and proofs are in a separate companion preprint (ref. 27, arXiv 2111.15323).

### Cited Findings
- Title: "Advancing mathematics by guiding human intuition with AI"; journal Nature, volume 600, pages 70-74 (2021); DOI https://doi.org/10.1038/s41586-021-04086-x — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), citation block
- Dates: Received 10 July 2021; Accepted 30 September 2021; Published (online, and version of record) 1 December 2021; Issue date 2 December 2021 — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), "About this article"; the PDF title page prints the same received/accepted/published dates — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 70
- Authors (14, in order): Alex Davies, Petar Velickovic, Lars Buesing, Sam Blackwell, Daniel Zheng, Nenad Tomasev, Richard Tanburn, Peter Battaglia, Charles Blundell (all DeepMind, London); Andras Juhasz, Marc Lackenby (University of Oxford); Geordie Williamson (University of Sydney); Demis Hassabis, Pushmeet Kohli (DeepMind). Correspondence: Alex Davies (adavies@deepmind.com) and Pushmeet Kohli (pushmeet@deepmind.com) — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 70 and PDF p. 8 "Additional information"
- Licence: Open Access, Creative Commons Attribution 4.0 International; copyright "(c) The Author(s) 2021" — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), "Rights and permissions"; [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 74
- Funding: "funded by DeepMind"; competing interests: none declared; peer reviewers named: Sanjeev Arora, Christian Stump and other anonymous reviewer(s); a Peer Review File is listed on the page — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 8 (Acknowledgements, Peer review information)
- Author contributions for the knot work: A.D., A.J. and M.L. "discovered the knot theory results", with D.Z. and N.T. running additional experiments; A.D. and P.V. wrote the paper — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 8, Author contributions
- Companion paper: reference 27 is "Davies, Lackenby, Juhasz & Tomasev, The signature and cusp geometry of hyperbolic knots", cited as "Preprint at arxiv.org (in the press)"; the Nature paper defers "a full proof" of the theorem to it — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), reference list and p. 72. The arXiv page 2111.15323 lists authors Davies, Juhasz, Lackenby, Tomasev, submitted 30 Nov 2021, DOI 10.2140/gt.2024.28.2313 (Geometry & Topology) — [arXiv 2111.15323](https://arxiv.org/abs/2111.15323). So 2111.15323 is NOT the Nature paper.
- The abstract of the companion says the inequality "was discovered using machine learning" and also gives a refined version with a bound linear in volume where the slope is corrected by short-geodesic terms (linking the knot an odd number of times); this appears to be the "result that instead relies on short geodesics" which the Nature paper places in its Supplementary Information — [arXiv 2111.15323](https://arxiv.org/abs/2111.15323) abstract; [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Topology section

### Inferences
- The knot experiment occupies only about 1.5 pages of the 5-page main article; every protocol detail is in the Methods "Topology" subsection (PDF pp. 6-7), which is short. The reproduction therefore has real degrees of freedom (see section 2 Gaps).

### Gaps
- I did not check whether any arXiv or other preprint version of the Nature paper exists; the page itself shows none.
- Peer Review File (which may discuss the knot protocol) not read, see section 5.

## 2. Exact experimental protocol for the knot task

### Takeaway
Features are SnapPy hyperbolic invariants, the label is the signature (multi-class), the model is a 3x300 sigmoid MLP with Adam and cross-entropy; the reported accuracy is a single number (78%) with no error bar, and the only error bars in the knot section are 95% CIs on the saliency bars over 10 retrainings. The Methods omit the train/test split ratio, the number of training steps, learning rate, batch size, number of classes, feature count, and which dataset the 78% refers to.

### Cited Findings

**Hypothesis and target**
- Hypothesis: the hyperbolic geometry of a knot is predictive of an algebraic invariant; the specific target is the signature, chosen because it is well understood, easy to compute for large knots and an integer — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Topology > Problem framing
- Only hyperbolic knots are used ("we focus only on hyperbolic knots"); the geometry is summarised by "easily computable invariants" that do not fully define the hyperbolic structure — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Topology > Problem framing

**Data generation (software and generators)**
- Software: SnapPy (ref. 45: Culler, Dunfield, Goerner, Weeks) — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Data generation
- Dataset 1: all knots up to 16 crossings, about 1.7 x 10^6 knots, "taken from the Regina census" (ref. 46, Burton, "The next 350 million knots", SoCG 2020) — same section
- Dataset 2: "Random knot diagrams of 80 crossings" from SnapPy's `random_link` function, about 10^6 knots. Duplicates are removed by computing "a large number of invariants" per diagram and dropping any sample whose invariants equal those of an earlier sample — same section
- Dataset 3 (not generic; built to disprove the first conjecture): closures of braids (sigma_{i1}^{n1} ... sigma_{ik}^{nk})^N. 4-braids n = 11,756; 5-braids n = 13,217; 6-braids n = 10,897 (total 35,870, my sum). Generators i_j uniform at random; exponents n_j uniform in [-10,-3] and [3,10]; N uniform in 1..10; sum|n_i| at most 15 (5- and 6-braids) or 12 (4-braids); total crossings N*sum|n_i| between 10 and 60 — same section
- Invariants computed (each dataset had a subset): signature, slope, volume, meridional translation, longitudinal translation, injectivity radius, positivity, Chern-Simons invariant, symmetry group, hyperbolic torsion, hyperbolic adjoint torsion, invariant trace field, normal boundary slopes, length spectrum including linking numbers of short geodesics — same section
- Failure/filter rates: canonical triangulation fails in SnapPy for 0.6%-1.7% of randomly generated knots (across datasets); injectivity-radius computation fails 2.8% (smaller knots) to 7.8% (more crossings), and 5.2% on the Regina knots up to 16 crossings; a 5-minute time-out per invariant is applied "only for the invariants that were not critical" — same section
- Crossing-number range summary: Regina 1-16 crossings; random diagrams 80 crossings; braid closures 10-60 crossings — same section

**Dataset size and which data the headline result uses**
- The text gives component sizes only (about 1.7 x 10^6 Regina, about 10^6 random, 35,870 braid knots). No single total (such as "2.7 million") is printed anywhere in the main text or Methods I read — searched the HTML text for "million" and "2.7": no hit in the knot sections — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Data generation
- The headline model was trained "on a dataset of randomly sampled knots" and reached 78% on "a held-out test set" — the Methods do not say whether that is dataset 2 alone, dataset 1, or a union — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Topology > Process. Extended Data Fig. 1 plots slope vs signature separately for a "random dataset" (a) and the "Regina dataset" (b) — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), PDF p. 9

**Split**
- No train/validation/test sizes or ratio are stated for the knot task. (The 80%/20% split is stated only for the representation-theory task.) The only split information: for the saliency confidence intervals the model was retrained 10 times "with a different train/test split and a different random seed" for the weights and training — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Topology > Evaluation; compare the 80%/20% statement under Methods > Representation theory > Data generation
- There is no validation set mentioned; the Methods say settings were "chosen as a priori reasonable values and did not need to be optimized" — Methods > Model and training procedure

**Features and encoding**
- Encoding: reals directly; complex numbers as two reals (real and imaginary parts); categoricals as one-hot vectors — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Data encoding
- Normalisation: "All features are normalized by subtracting the mean and dividing by the variance" (the text says variance, not standard deviation) — same section
- Input features visible in Fig. 3a (12 labelled groups, top to bottom): Im(Meridional translation), Longitudinal translation, Re(Meridional translation), Im(Short geodesic), Injectivity radius, Cusp volume, Symmetry group, Torsion degree, Re(Short geodesic), Volume, Chern-Simons, Adjoint torsion degree. Categorical features are collapsed in the figure by taking the maximum saliency over their one-hot columns — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72, Fig. 3a; Methods > Data encoding
- Fig. 2 shows the meridional translation as a complex number (e.g. 0.7381 + 0.8831i) alongside volume and Chern-Simons — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72, Fig. 2. In Fig. 3a "Longitudinal translation" appears as a single bar (not split into Re/Im), whereas short geodesic and meridional translation are split
- The total number of input features is not stated; the number of categories of "symmetry group" is not stated

**Model and training**
- Fully connected feed-forward network, "hidden unit sizes [300, 300, 300] and sigmoid activations"; multi-class classification with the distinct values of the signature as classes; cross-entropy loss; test classification accuracy as the metric; "trained for a fixed number of steps using a standard optimizer (Adam)" — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Model and training procedure
- Not stated: number of steps or epochs, learning rate, batch size, weight initialisation, regularisation, number of classes, deep-learning framework. (References 41-43 cite JAX, TensorFlow and PyTorch as examples of autodiff libraries, not as the framework used.) — same section; reference list
- Compute: the main text says the models in both case studies "can be trained within several hours on a machine with a single graphics processing unit" — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 71

**Accuracy numbers and error bars**
- Main model: "an accuracy of 78% on a held-out test set, with no errors larger than +/-2"; "a baseline accuracy of 25%" for chance — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Process. No error bar, CI, seed count or split size is attached to the 78%; how "baseline" is defined is not stated
- Three-feature model (inputs = Re mu, Im mu, lambda only): described as achieving "the same level of performance as the original model" (Methods) and "a very similar accuracy" (main text); no number is given — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Process; main text, Topology
- Slope-only model: a linear model on slope alone "results in a test accuracy of 78%", called "equivalent to the predictive power of the original model" — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Process. How a linear model's real-valued output is turned into a class prediction is not stated
- Baselines: the only comparators in the knot section are chance (25%) and the slope-only linear model. No other classical baseline (e.g. trees, kNN, linear regression on all features) is described in the main text or Methods; the SI was not read, so this is "none in the parts I read"

**Attribution method**
- Main text description: gradient saliency "calculating the derivative of outputs of f-hat, with respect to the inputs" — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 71
- Methods equation (3) (taken from the HTML TeX, since the PDF text extraction drops the absolute-value bars): r_i = (1/|X|) * sum over x in X of | dL / dx_i |, i.e. the mean absolute gradient of the LOSS L (cross-entropy) with respect to input feature x_i, averaged "over all of the examples x in a dataset X" — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Process, Eq. (3)
- So the main-text description (gradient of outputs) and the Methods formula (gradient of the loss, in absolute value) differ in wording; which dataset X (train, test or all) is averaged over is not stated
- Fig. 3a x-axis is "Normalized attribution score" (0 to 1.0); how it is normalised is not stated. Error bars are 95% confidence intervals across 10 retrainings — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72, Fig. 3 caption

**What Fig. 3a shows (pixel-measured from the PDF render; mean bar values, +/-0.01)**
- Im(Meridional translation) 0.99 (error-bar cap reaches about 1.02); Longitudinal translation 0.66; Re(Meridional translation) 0.485; Im(Short geodesic) 0.07; Injectivity radius 0.06; Cusp volume 0.05; Symmetry group 0.03; Torsion degree 0.02; Re(Short geodesic) 0.02; Volume 0.02; Chern-Simons 0.015; Adjoint torsion degree 0.015 — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72, Fig. 3a (my measurement)
- The text names the three top features as "the real and imaginary parts of the meridional translation mu and the longitudinal translation lambda" — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Topology section
- Fig. 3b: x-axis "Meridional translation (real)" (about -1 to 1), y-axis "Signature" (about -35 to 35), points coloured by longitudinal translation (colour-bar ticks 25 to 200); caption: "the real part of the meridional translation against signature, coloured by the longitudinal translation" — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72
- Fig. 3a label order: the top (largest) bar is labelled Im(Meridional translation), the third is Re(Meridional translation). Whether this matches the released notebook is NOT checkable from the paper

**Data and code availability statements (verbatim substance)**
- Data: generated datasets "have been made available for download at https://github.com/deepmind" — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), PDF p. 8, Data availability
- Code: "Interactive notebooks to regenerate the results for both knot theory and representation theory" are available at the same organisation URL https://github.com/deepmind — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), PDF p. 7, Code availability
- Neither statement names a repository (`mathematics_conjectures` is not mentioned anywhere in the HTML text), gives dataset sizes, or gives a licence. No "Source Data" file is listed on the article page; the only supplementary items are the Supplementary Information PDF ("Supplementary text, Figs. 1-6, hyperbolic knots and references") and the Peer Review File — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), "Supplementary information"

### Inferences
- Plain arithmetic on the Methods numbers: about 1.7 x 10^6 + about 10^6 is about 2.7 x 10^6 knots for the two generic datasets, so a "2.7 million" figure is plausible as the combined generic size, but the paper never says the 78% model used that union (my arithmetic; "about 10^6" is only an order-of-magnitude figure in the paper).
- The three-bar cluster (0.99, 0.66, 0.485) versus everything else (at most 0.07) means the saliency result is a strong, large-margin finding on whatever X and model the authors used. Its stability across recipes is untested in the paper (only 10 retrainings of the same recipe).
- The number of parameters of a 3x300 MLP is not stated; with d inputs and C classes it is about 300d + 180,900 + 301C parameters including biases (my arithmetic), so roughly 2 x 10^5 for d = 17 and C near 30. Any figure for the network size in secondary sources is not derivable from this paper alone.
- Because Methods eq. (3) uses the loss gradient with absolute value, scores depend on labels and on how well each example is fit; a faithful reproduction should implement eq. (3) literally and could additionally report output-gradient saliency, since the two descriptions in the paper differ.
- "Dividing by the variance" is probably a wording slip for the standard deviation, but the paper says variance; a reproduction should state which it used (inference, not stated by the authors).
- The signature of a knot is even, so "no errors larger than +/-2" most likely means at most one class away (background mathematical fact, not stated in this paper; Extended Data Fig. 1b shows points only at even signature values).

### Gaps
- Train/validation/test sizes and split ratio for knots; number of training steps, learning rate, batch size, seeds; number of signature classes; total input dimension and symmetry-group category count; which dataset (or union) the 78% and the saliency figure were computed on; which dataset X the saliency is averaged over; `random_link` parameters (e.g. number of components, whether links were filtered to knots); how hyperbolic knots were selected; how rows with failed injectivity-radius computation were handled (dropped or imputed); the SnapPy convention for cusp translations (sign, orientation, and whether the longitudinal translation is real); the definition of the 25% chance baseline; how the linear slope model yields a class prediction. All may be answered in the Supplementary Information or the released notebook; I could read neither.

## 3. Quantitative claims in the knot section, the conjecture, the ML-found relation and the theorem

### Takeaway
The knot results are: an MLP predicts signature from geometry at 78% (no error bar); gradient saliency singles out the cusp shape (Re mu, Im mu, lambda); the natural slope Re(lambda/mu) is linearly related to the signature; an initial linear-in-volume conjecture was refuted by braid counterexamples; the proved theorem is |2 sigma - slope| <= c vol inj^-3, with empirical c >= 0.23392 and a conjectured c <= 0.3.

### Cited Findings

**Claims with numbers or equations (location in brackets)**
1. Models in both case studies train "within several hours" on a single GPU [p. 71, end of "Guiding mathematical intuition with AI"] — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf)
2. Fig. 2 rows (three hyperbolic knots, drawn but not named): volume 2.0299, Chern-Simons 0, meridional translation i, signature 0, Jones polynomial t^-2 - t^-1 + 1 - t + t^2; volume 2.8281, CS -0.1532, meridional 0.7381 + 0.8831i, signature -2; volume 3.1640, CS 0.1560, meridional -0.7237 + 1.0160i, signature 0 [p. 72, Fig. 2] — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf). Useful as SnapPy sanity-check vectors; from standard volume tables these look like 4_1, 5_2 and 6_1, but the paper does not name them (my identification, unverified)
3. Fig. 3a: three cusp-geometry invariants dominate; 95% CI over 10 retrainings [p. 72] — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf)
4. A model trained on only the three features reaches "a very similar accuracy" (no number) [p. 71; Methods > Process] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
5. Headline accuracy 78% (held-out test, no error beyond +/-2), chance baseline 25% [Methods > Topology > Process] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
6. Linear model on slope alone: 78% test accuracy [Methods > Process; Extended Data Fig. 1] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
7. Extended Data Fig. 1 (pixel/visual reading, approximate): (a) random dataset, slope about -80 to 75 against signature about -32 to 34, a tight linear band consistent with slope approximately 2 x signature; (b) Regina dataset, slope about -25 to 19 against signature about -10 to 8, a staircase at even signature values — [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), PDF p. 9
8. Dataset sizes and failure rates as in section 2 [Methods > Data generation] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
9. Lower bound c >= 0.23392 on the theorem's constant "across the datasets we generated"; "reasonable to conjecture that c is at most 0.3", giving a tight relationship "in the regions in which we have calculated" [p. 72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)

**Definitions and statements**
- Natural slope: slope(K) = Re(lambda/mu), where mu and lambda are the meridional and longitudinal translations of the cusp; geometric reading: shoot a geodesic orthogonally from the meridian geodesic on the Euclidean torus; it returns having travelled "a longitude minus some multiple of the meridian", and that multiple (not necessarily an integer) is the natural slope [p. 72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Conjecture (Eq. 1): there exist constants c1 and c2 such that for every hyperbolic knot K, |2 sigma(K) - slope(K)| < c1 vol(K) + c2. The Methods call this "Conjecture 1" and say the braid dataset was built "specifically ... to disprove" it. The text says it was supported by several large datasets from different distributions but that "we were able to construct counterexamples using braids of a specific form" [p. 72; Methods > Data generation item 3] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- ML-found relation / path to the theorem: the model plus saliency pointed to Re mu, Im mu and lambda, "a nonlinear, multivariate relationship" with signature, then understood via the new quantity slope, "linearly related to the signature"; after the conjecture failed, the authors related slope, signature, volume and "one of the next most salient geometric invariants, the injectivity radius" [p. 71-72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Theorem (Eq. 2): there exists a constant c such that for any hyperbolic knot K, |2 sigma(K) - slope(K)| <= c vol(K) inj(K)^-3. Full proof is deferred to ref. 27 (the companion preprint) [p. 72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Remark on inj^-3: the injectivity radius "tends not to get very small, even for knots of large volume"; a version avoiding inj^-3 and using short geodesics is given only in the Supplementary Information [p. 72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Consequences claimed: signature controls non-hyperbolic Dehn surgeries; natural slope controls the genus of surfaces in R^4_+ with boundary the knot [p. 72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Framing claim: the Methods describe the ML role as hypothesis testing (is accuracy "statistically above chance on further samples") and as guiding intuition; the proof itself is by the mathematicians [p. 71; Methods > Framework] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)

**Limitations the authors state**
- The framework needs the ability to generate large datasets and patterns that are detectable in calculable examples; in some domains the target function may be hard to learn [p. 74, Conclusion] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Results hold only for the sampling distribution P_Z, not the whole space; failure of a model to beat chance does not show that no pattern exists; the setup assumes no known function from X to Y [Methods > Framework > Supervised learning] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- Scope is limited to hyperbolic knots [Methods > Problem framing]; SnapPy invariant computations fail at a few percent and are subject to a 5-minute time-out [Methods > Data generation] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)
- The first conjecture was false (braid counterexamples); the theorem's inj^-3 factor is described as something a better theorem would avoid; the constant 0.3 is a conjecture based on computed regions [p. 72] — [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x)

### Inferences
- The paper's "conjecture" and "theorem" are two different inequalities. Eq. 1 (linear in volume plus constant) was refuted; Eq. 2 (vol times inj^-3) is the proved result. Any write-up that calls Eq. 2 "the conjecture" conflates them.
- The paper reports no accuracy error bars, no baseline stronger than chance and a linear slope model, and no ablation of the attribution method; any audit that adds these is genuinely new relative to what the paper reports (the SI may contain some; unread).
- Eq. 2 is an inequality about the worst case, whereas the 78% accuracy is an average-case classification number; a rounding rule on slope (as the slope-only linear model effectively does) can be compared directly with the MLP.

### Gaps
- Exact statement of the SI short-geodesic theorem (only described qualitatively in the main text; the companion arXiv abstract describes it as a linear-in-volume bound with short-geodesic corrections); the KL formula (not needed here).
- The sampling distributions behind the 0.23392 figure (which of the three datasets, whether braids are included) are not stated.

## 4. Second-hand claims checked against the paper

### Takeaway
The architecture, optimiser, headline 78%, the three dominant features, the natural slope and the inj^-3 theorem all AGREE. The total "2.7 million", the "17 features", the CSV row counts, the dataset split, the 80%+ accuracy and a Re/Im label swap are NOT STATED in the paper; the one wording conflict is that "conjecture" in the paper is a different inequality (Eq. 1, refuted) from the inj^-3 theorem.

### Cited Findings

| # | Second-hand claim | Verdict | Evidence / location |
|---|---|---|---|
| 1 | Dataset has about 2.7 million knots | NOT STATED (consistent by arithmetic) | No total is printed. Components: about 1.7 x 10^6 (Regina, up to 16 crossings), about 10^6 (random 80-crossing diagrams), 35,870 braid knots; 1.7M + 1M is about 2.7M. Which data trained the 78% model is not stated. [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Data generation |
| 2 | Released CSV has 243,746 rows, only 70,842 distinct feature vectors | NOT STATED | Paper says only that datasets are at "https://github.com/deepmind"; no sizes. Note the Methods say duplicates were removed (by identical invariants) for the random dataset, so heavy duplication in a released file would need explaining (inference; check against the repo). [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), PDF p. 8 Data availability; Methods item 2 |
| 3 | 17 input features | NOT STATED (consistent) | No count. Fig. 3a has 12 labelled groups; symmetry group is a categorical collapsed by max over one-hot columns, so the real input dimension exceeds 12. 17 would follow if symmetry group has 6 one-hot entries, which the paper does not state. [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72 Fig. 3a; Methods > Data encoding |
| 4 | Features: torsion degrees, short-geodesic Re/Im, injectivity radius, Chern-Simons, cusp volume, volume, longitudinal translation, meridional Re/Im, symmetry indicators | AGREE (as labels in Fig. 3a) | Fig. 3a shows exactly these labels: torsion degree, adjoint torsion degree, Re/Im short geodesic, injectivity radius, cusp volume, volume, Chern-Simons, longitudinal translation, Re/Im meridional translation, symmetry group. [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72 |
| 5 | Target is the signature | AGREE | "the geometry is predictive of the signature"; classification over distinct signature values. [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Problem framing; Model |
| 6 | MLP, 3 x 300, sigmoid, Adam | AGREE | "hidden unit sizes [300, 300, 300] and sigmoid activations"; Adam; fixed number of steps; cross-entropy. Steps, LR, batch size NOT STATED. [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Model and training procedure |
| 7 | Test accuracy about 78-80%+ | AGREE for 78%; "80%+" NOT STATED | Single number 78% on held-out test, no error beyond +/-2; slope-only linear model also 78%; no error bar or seed count. [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Process |
| 8 | Train/val/test split sizes | NOT STATED | Only "different train/test split" per retraining for saliency CIs; no ratio for knots (80/20 is given only for the representation-theory task). [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Evaluation |
| 9 | Saliency figure: three dominant features = longitudinal translation, Re and Im of meridional translation | AGREE | Text: "the real and imaginary parts of the meridional translation mu and the longitudinal translation lambda"; Fig. 3a pixel-measured scores 0.99 / 0.66 / 0.485 versus at most 0.07 for the rest. [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), pp. 71-72 |
| 10 | A Re/Im label swap may exist in the figure or notebook | NOT STATED | The paper never mentions it. Its Fig. 3a labels the top bar Im(Meridional translation) and the third Re(Meridional translation); Fig. 3b plots the real part against signature. Whether the labels match the code cannot be tested from the paper. [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 72 |
| 11 | Natural slope = Re(lambda/mu) | AGREE | "slope(K) = Re(lambda/mu), where Re denotes the real part". [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Topology section |
| 12 | Theorem |2 sigma - slope| <= c vol inj^-3 | AGREE (theorem) | Eq. 2 exactly this form, c a constant, any hyperbolic knot. [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Topology section |
| 13 | Same inequality is "the conjecture" | DISAGREE | The paper's conjecture (Eq. 1) is |2 sigma - slope| < c1 vol + c2, which was refuted by braid counterexamples; Eq. 2 is the proved theorem. The lower bound c >= 0.23392 and conjectured c <= 0.3 refer to the theorem's constant. [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Topology section; Methods item 3 |
| 14 | (extra) Saliency is the gradient of the output | PARTLY (paper is inconsistent) | Main text: derivative of outputs of f-hat; Methods Eq. 3: mean absolute gradient of the loss L. [Nature PDF](https://www.nature.com/articles/s41586-021-04086-x.pdf), p. 71; [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Process |
| 15 | (extra) Feature normalisation | Paper says mean subtraction and division by "the variance" (not stated as std) | [Nature HTML](https://www.nature.com/articles/s41586-021-04086-x), Methods > Data encoding |

### Inferences
- Claims 2, 3 and 8 are repository-level facts (or reproduction choices) that the paper cannot confirm; they have to be checked against the released notebook and CSV, and any departure from the paper's Methods (for example duplicates surviving in the released file) is itself an audit finding.
- Claim 10 is only decidable with the notebook plus SnapPy conventions; the paper's labelled figure and its Fig. 3b/slope definition are the two internal facts to compare against.

### Gaps
- Claims 1-3, 7 (80%+) and 8 may be addressed in the Supplementary Information or code, which I could not read.

## 5. Resources I could not access

### Takeaway
The main article (HTML and PDF) was readable from www.nature.com once the cookie handshake was avoided; everything on other Springer Nature and mirror hosts (Supplementary Information, Peer Review File, figure images, DOI resolver, PMC, Europe PMC, Crossref) is blocked by the session's agent proxy. The user's offer to fetch the Supplementary Information and PDF manually is worth taking up for the SI and Peer Review File.

### Cited Findings
- How the main text was obtained: a plain request to https://www.nature.com/articles/s41586-021-04086-x (and the .pdf) returns HTTP 303 to https://idp.nature.com/authorize?response_type=cookie&client_id=grover&redirect_uri=... ; the proxy refuses idp.nature.com ("403 Forbidden (agent proxy: no rule or network setting allows this host)"), so a following `curl -L` ends with status 000. Appending `?error=cookies_not_supported` to the same www.nature.com URL returned HTTP 200 for the HTML (394,435 bytes) and for the PDF (application/pdf, 2,401,110 bytes, 10 pages). Only the allowed host www.nature.com was contacted for these downloads. Files were saved in the scratchpad directory only (`/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/nature_davies/`), not in the repo.
- NOT accessible: Supplementary Information PDF (page description: "Supplementary text, Figs. 1-6, hyperbolic knots and references"): https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-04086-x/MediaObjects/41586_2021_4086_MOESM1_ESM.pdf — error: 403 from the agent proxy, host static-content.springer.com not allowed
- NOT accessible: Peer Review File: https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-021-04086-x/MediaObjects/41586_2021_4086_MOESM2_ESM.pdf — same 403
- NOT accessible: article figure images, e.g. https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-021-04086-x/MediaObjects/41586_2021_4086_Fig3_HTML.png — 403 (host media.springernature.com). Not needed: the PDF contains the same figures and I measured Fig. 3a from it
- NOT accessible: https://doi.org/10.1038/s41586-021-04086-x, https://pmc.ncbi.nlm.nih.gov/, https://europepmc.org/, https://api.crossref.org/ — each returned 403 from the agent proxy (hosts not allowed). I did not obtain a PMC ID for the paper, so I do not know whether a PMC copy exists
- NOT accessible via the WebFetch tool: https://www.nature.com/articles/s41586-021-04086-x — error "getaddrinfo ENOTFOUND www.nature.com" (that tool's network does not include nature.com; curl through the proxy does)
- NOT read (out of scope, not blocked): https://github.com/deepmind notebooks and datasets named in the availability statements; the repository `google-deepmind/mathematics_conjectures` was not opened by me
- Read (allowed): https://arxiv.org/abs/2111.15323 abstract page only (to identify the companion paper); the companion's full text was not read by me

### Inferences
- The Supplementary Information is the likeliest place for (a) the short-geodesic version of the theorem, (b) any extra knot-protocol detail, and (c) listings of the "hyperbolic knots" the SI description mentions. The Peer Review File may contain reviewer questions on baselines and on the attribution method.

### Gaps
- Please fetch manually and place outside the repo: MOESM1 (Supplementary Information) and MOESM2 (Peer Review File) at the URLs above, or the equivalent from the "Supplementary information" block of the article page. The two items I would look for first in the SI are: any split sizes/training steps for the knot model, and the exact statement of the short-geodesic theorem.
