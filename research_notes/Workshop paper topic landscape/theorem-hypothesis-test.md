# Does the odd-linking hypothesis of Theorem 1.3 (Davies-Juhasz-Lackenby-Tomasev, arXiv 2111.15323) matter? A test on 21,119 freshly generated hyperbolic knots with geodesic linking numbers

Run date 2026-11-26, CPU only (4 cores), about 80 minutes wall time in total. Everything below was computed in this session; scripts are in `/home/user/authentic-idiocy-v2/scratch_scripts/davies_audit/theorem_test/`, data and full machine-generated tables are under `<scratchpad>/theorem_test/` (nothing large is in the repo). Conventions: `sigma` = signature in the dataset convention (slope/2 ~ sigma), `y = sigma - slope/2` (the quantity the theorem says is about `-sum kappa`), `MAE` = mean `|sigma - sigma_hat|`, `d_MAE` / `d_exact` = paired change relative to the uncorrected `slope/2` on the same knots (negative `d_MAE` = correction helps), brackets = 95% bootstrap CI over knots.

## Headline results (read this first)

1. **In its own regime the theorem works, with the sign as stated, and it needs the odd-gating.** On knots that have an odd-linking geodesic shorter than t, the predictor `slope/2 - sum_odd kappa(tw)` cuts MAE by 0.9-2.0 (about 45-65% of the error of `slope/2` on those knots), raises the exactly-right share by +20 to +50 percentage points, and explains R^2 of about 0.66-0.78 of `y` with the theorem's own coefficient (fitted coefficient 0.94-1.14 for t <= 0.5). Example t = 0.05 (the theorem's own scale, 48 knots): d_MAE -1.97 [-2.23, -1.70], d_exact +0.50 [+0.34, +0.65], R^2 0.78. At t = 0.3 (2,094 knots): d_MAE -1.00 [-1.05, -0.94], d_exact +0.36 [+0.32, +0.39], R^2 0.69. Every control (even-only, parity shuffled, kappa permuted, random coprime tw, sign flipped) is clearly worse (section 5.2).
2. **The parity hypothesis is supported but parity is not a clean switch.** Applying the full kappa correction to even-linking geodesics hurts in the enriched sample (even-only d_MAE +0.2 to +2.2 for t <= 0.5), shuffling parity labels within a knot keeps only about half of the gain (mixed-parity knots at t = 0.5: true parity -0.86 vs shuffled -0.44 +- 0.01), and on all knots with any short geodesic gating beats no gating at every t tested in the enriched sample (e.g. t = 0.3: -0.21 [-0.25, -0.17]). But even-linking geodesics also carry a bounded, signed shift of about -sign(kappa) x (0.6 to 1.3), which the theorem's explicit formula leaves to its `c4 * vol` error term.
3. **It does NOT help on typical (unenriched) knots.** For random braid words (uniform + reduced generators, 10,688 knots, whose shortest-geodesic distribution matches the released CSV: 3.2% below 0.3 vs 3.0%, 12.1% below 0.5 vs 11.0%, median 0.92 vs 0.95) only 1.6% of knots have an odd geodesic below 0.5 and 0.2% below 0.3. The odd-gated correction is neutral for t <= 0.5 (t = 0.5: d_MAE +0.07 [-0.10, +0.23], n = 175) and harmful for t >= 0.75 (t = 1.0: +0.24 [+0.18, +0.30] on its 1,377 knots; all-knot d_MAE +0.031 [+0.022, +0.038]; t = 1.5: all-knot +0.134 [+0.121, +0.146], exact share -6.3 pp). Here the ungated sum is better than the gated one for 0.2 <= t <= 1.0, because most short geodesics are even-linking.
4. **Where it helps / hurts as a function of t:** helps on the knots it fires on for t from 0.05 up to about 1.0 (in the enriched sample all-knot gain peaks at t = 0.75-1.0: MAE -0.19 of 1.08, exact share +8 pp); at t = 1.5 it still helps a little in the enriched sample (-0.09) and hurts in the unenriched one (+0.13). The coefficient that best fits y falls from about 1.0 (t <= 0.3) to 0.59 (t = 1.5): the correction over-shoots as longer geodesics are included.
5. **Exploratory, post hoc (flagged as such):** adding `-sign(kappa)` (weight 1, no fitted parameter) for every even-linking geodesic shorter than t improves substantially on the theorem predictor, including on knots generated after the rule was formulated (section 7).
6. **Versus the ungated heuristic `kappa~ = kappa(tw(shortest geodesic))` used on the released CSV:** corr(y, -kappa~) is +0.59 over all knots (+0.44 in the unenriched sample), falling from +0.67/+0.65 for the shortest geodesics to +0.23/+0.11 for the longest quarter (never negative here, unlike the -0.26 seen on the CSV). As a predictor with coefficient 1 `kappa~` is poor: R^2 +0.04 (all knots) and -0.51 (unenriched); the odd-gated sum at t = 0.5 has R^2 +0.24 (all) but -0.22 (unenriched).

## 1. Setup

### Data generation (`gen_knots.py`)
- Random braid closures on 4-6 strands (the first 1,376 knots also 3 strands), braid-word length 12-40 in the first batch and 16-40 afterwards (twist blocks can overshoot: observed range 12-48); single-cycle permutation test so the closure is a knot. The brief said about 12-45 crossings; the upper end was cut because SnapPy's double-precision Dirichlet construction fails for most knots above volume 20 (below).
- Word generators (the `mode` column): `uniform` (i.i.d. letters), `reduced` (no immediate cancellations, random sign bias 0.5/0.65/0.8), and enriched generators `twist2` (blocks sigma_i^k), `twist3` and `twist3r` (full twists on 3 adjacent strands, i.e. a circle linking the knot 3 times, inside random filler), `mixed`. The enriched modes exist only to obtain enough short geodesics, in particular odd-linking ones (a circle around 2 parallel strands links twice, around 3 strands three times). "Unenriched" below means `uniform` + `reduced`.
- Kept: one cusp, solution type `all tetrahedra positively oriented` (up to 6 `randomize()` retries), volume > 0.5 and volume <= 20; deduplicated by `M.isometry_signature()`. SnapPy's default `ignore_orientation=True` makes this signature identical for a knot and its mirror image (checked: equal to the signature of the orientation-reversed manifold in 22,878 of 22,878 rows), so each knot appears once with an arbitrary chirality, and the "mirror classes" used for the cluster bootstrap are single knots.
- Hard timeouts: 25 s `SIGALRM` per candidate plus a parent watchdog that kills any worker stuck for more than 60 s (4 workers). A first design with a shared `multiprocessing.Queue` stalled (all workers blocked, most likely a queue-lock deadlock after a hung worker was killed; batch f stopped at 2,550 rows); the final batch uses one output file per worker and no shared lock.

### Per-knot computations
- Signature: eigenvalue signature of `V + V^T` from `spherogram.Link.seifert_matrix()`; its raw sign is opposite to the dataset convention (corr(slope, raw) = -0.9974), so `sigma := -(Seifert signature)`, giving corr(slope, sigma) = +0.9974. No knot had a singular `V + V^T`.
- `lambda`, `mu` = `M.cusp_translations()[0]` (fallback `bits_prec` 100/212 after InsufficientPrecisionError); slope = Re(lambda/mu). lambda was real and positive in all rows (max |Im| = 0, min Re = 2.96), so no renormalisation was needed.
- Geodesics: `dirichlet_domain(include_words=True).length_spectrum_dicts(cutoff_length=1.5, full_rigor=True, grouped=False)`, i.e. what `M.length_spectrum(1.5, full_rigor=True, grouped=False, include_words=True)` calls. On Dirichlet failure: up to 6 more attempts on randomised triangulations, then a high-precision attempt (volume <= 14 only); otherwise the knot stays in the raw file with `geo_status = dirichlet_fail` and is EXCLUDED from all tests (1,759 of 22,878 rows).
- What the kernel returns (read from SnapPy's source and checked on data): one item per geodesic when `grouped=False`; complex length (Im in (-pi, pi]); parity, topology, multiplicity, O(3,1) matrix; and a word in the generators of the UNSIMPLIFIED fundamental group `M.fundamental_group(simplify_presentation=False)` (not the simplified group that `M.fundamental_group()` returns; the words contain letters that do not exist there).
- Linking number: phi: G -> Z = primitive integer vector with zero exponent sum on every relator of the unsimplified presentation (exact rational elimination); linking number = sum over the word of +-phi(letter). Because H_1 = Z the primitive solution maps the meridian to +-1 automatically; only parity is used.
- `tw`, `kappa`: `kappa` copied verbatim from `exp3_kappa.py` (memoised). `tw` is an exact search (no grid): any minimiser has |p| Re(cl) <= 2 pi because (0,1) is a candidate, and for each even p the best odd q > 0 is adjacent to -p Im(cl)/(2 pi); ties go to the lexicographically smallest (p, q). Equal to a brute-force search on 400 random complex lengths (`test_tw.py`, 0 differences).
- Predictor: `sigma_hat_t = slope/2 - sum over geodesics with Re cl < t and odd linking of kappa(tw(cl))`; the rounded version is the nearest even integer.

### Controls (same geodesics, thresholds, statistics)
(a) odd linking only = the theorem; (b) all geodesics, no gating; (c) even-linking only; (d) parity labels shuffled within each knot over all its geodesics below 1.5, then thresholded (10 independent shuffles, means reported; CIs from the first shuffle) and (d2) parity drawn independently with the global odd share; (e1) `kappa` permuted across all geodesics of the dataset (keeps its marginal distribution, breaks the link to the geodesic) and (e2) `tw` replaced by a uniformly random coprime pair (p even in [-40, 40], q odd in [1, 21]), both applied to the odd set; (f) `+kappa` instead of `-kappa` (also equals complex-conjugating cl, because tw(conj cl) = (-p, q) and kappa(-p, q) = -kappa(p, q)); (f2) the same ungated; (g) exploratory post hoc rule (section 7).

## 2. Validation

1. **Stevedore 6_1** (`validate_known.py`): SnapPy gives longitude 3.92789 (real), meridian 0.72366 + 1.01604i, slope 1.82674, Seifert signature 0, matching the paper's 3.9279, 0.7237 + 1.0160i, 1.8267, 0.
2. **Abelianisation by hand** (simplified groups of named knots): 3_1 has the single relator `aabbb` (exponent sums (2,3)), so phi = (-3, 2) and the meridian word `BA` maps to -2 + 3 = +1; 4_1: `aaaBAbbAB` (sums (1,0)), phi = (0,1), meridian `Ba` -> -1, longitude `BAbaBabA` -> 0 (checked on paper); 5_2 (`aBBBabbAAbb`) and 6_1 (`aaBBAbbbbbABB`), both sums (0,1), give phi = (1,0), meridian +-1, longitude 0; 7_4 also passes. Every knot in the dataset passes the same two checks automatically: |lk(meridian)| = 1 and lk(longitude) = 0 in 21,119 of 21,119 rows.
3. **Independent linking numbers by drilling** (`validate_known.py --ndrill 70`): for 70 geodesics of random knots (22 odd; |lk| histogram 0:16, 1:14, 2:31, 3:7, 4:1, 5:1) the kernel's word was drilled with `M.drill_word`; filling the new cusp along (1,0) returned M in 70/70 cases, and the coefficient of the geodesic's meridian in the longitude of K (H_1 of the 2-component link exterior) agreed in absolute value with the abelianisation-based number in 70/70 (signs differ in 28; orientation of the geodesic is arbitrary, parity is unaffected).
4. **Words live in the unsimplified group:** `G.complex_length(word)` of `fundamental_group(simplify_presentation=False)` equals the reported complex length for 130/130 checked words (and 47/47 in a first probe).
5. **Independent enumeration** (`validate_geodesics.py`): SnapPy's python `length_spectrum_alt(max_len=1.5)` (a different algorithm without Dirichlet domain, which explicitly removes conjugates, inverses and proper powers). 42 random knots (121 geodesics; 15 of the knots contain two geodesics with identical complex length) and 28 knots chosen to have an odd-linking geodesic below 0.5 (103 geodesics): all 224 geodesics matched within 1e-5 (0 unmatched on either side, equal counts for 70/70 knots) and |linking number| agreed for 224/224 (5 further knots skipped because the alt algorithm raised InsufficientPrecisionError). Logs: `validate1.json`, `validate2.json`.
6. **Double counting / multiplicity.** `grouped=False` lists each geodesic separately. In the final data all 52,061 listed geodesics have multiplicity 1, are orientation-preserving, have topology `circle`, and none has a word that is a proper power. Each unoriented geodesic is listed once, not once per orientation: (i) the independent algorithm, which identifies g with g^-1, finds the same number of geodesics for every one of the 70 knots; (ii) only 989 of 21,119 knots (4.7%) contain two geodesics of identical complex length (it would be 100% if both orientations were listed), in all 1,106 such pairs the two linking numbers have equal parity (equal or opposite sign), consistent with knot symmetries, and the independent algorithm lists both members as well. Every geodesic is therefore counted exactly once.
7. **Plausibility of the odd share.** 36.6% of all listed geodesics are odd-linking. The |lk| histogram is dominated by |lk| = 2 (23,063) and 3 (12,059), then 0 (2,957) and 1 (1,835). In unenriched knots the odd share rises with length (6.8% below 0.3, 16.6% for 0.3-0.6, 20.9%, 24.6%, 28.1% for 1.2-1.5); in enriched knots it is 52% below 0.3 and falls to 40% (circles around 3 strands). I have no external reference for these shares; the drilling check (3) is the real evidence.
8. **Conventions.** The sign of the kappa term was not tuned: the stated sign (`-kappa`) fits, and the flipped sign (f) is clearly harmful in every row (d_MAE +1.1 to +2.5 on the odd-qualifying knots, R^2 about -2.3), so the combination of (signature sign, slope sign, SnapPy's sign of Im cl) is consistent with the theorem as supplied.

## 3. Dataset sanity

- Distinct hyperbolic knots (up to mirror): **22,878 rows, 21,119 with geodesic data used in all tests** (targets: >= 20,000 distinct; >= 3,000 with a geodesic < 0.3 - got 3,944; >= 1,500 with an odd-linking geodesic < 0.5 - got 3,690, of which 2,094 below 0.3 and 48 below 0.05; 3,690 also have an even-linking one below 0.5, by coincidence the same number). Rows by mode: reduced 9,318; twist3r 7,858; uniform 2,332; mixed 1,660; twist2 867; twist3 843. Strands 3/4/5/6: 671 / 10,927 / 7,628 / 3,652.
- Funnel (sum of the logged counters of all runs, approximate because the interrupted early runs only logged every 30 s): about 970,000 candidate words rejected cheaply (closure is not a knot, or length out of range); 45,100 dropped for volume > 20; about 23,100 dropped because the triangulation was not geometric after 6 randomisations (degenerate 15,800, flat 7,000, negatively oriented 170; this includes non-hyperbolic knots such as torus/cable/composite knots, and possibly some hyperbolic knots SnapPy could not make geometric; the code cannot tell them apart); about 38,000 duplicates by isometry signature; 33 hard timeouts/crashes and 17 ValueErrors; 1,759 Dirichlet failures kept in the raw files but excluded from tests (share by volume bin: 0 below 14, 3.9% for 14-16, 8.4% for 16-18, 16.8% for 18-20).
- Volume (all rows) quantiles 5/25/50/75/95/max = 10.2 / 14.0 / 16.3 / 18.2 / 19.7 / 20.0, versus the released CSV 6.0 / 10.2 / 13.0 / 16.6 / 22.5 / 37.7: the sample is shifted to higher volume and truncated at 20. Braid-diagram crossings (not minimal crossing numbers) 0/5/25/50/75/95/100% = 12 / 19 / 25 / 31 / 36 / 40 / 48.
- corr(slope, sigma) = **+0.9974** after negating the Seifert signature (raw -0.9974; the released CSV has +0.973). Baseline `slope/2`: MAE 1.083, exact share 0.546 (released CSV: 0.705 and 0.738; unenriched subset here: 0.823 and 0.665).
- Shortest geodesic (Re), all knots: quantiles 5/25/50/75/95% = 0.13 / 0.37 / 0.69 / 1.03 / 1.37; shares below 0.1/0.3/0.5/1.0/1.5 = 2.8% / 18.7% / 33.5% / 69.6% / 95.3%, i.e. enriched on purpose. Unenriched subset: quantiles 0.34 / 0.65 / 0.92 / 1.18 / 1.42 and shares below 0.3/0.5/1.0/1.5 = 3.2% / 12.1% / 53.4% / 92.2%, versus 3.0% / 11.0% / 55.9% / 95.3% and median 0.949 for the released CSV: **close agreement** (no knot here is shorter than 0.06 in the unenriched subset; the released CSV has a few down to 0.048).
- Share of knots with an odd-linking geodesic below 0.05/0.1/0.3/0.5/1.0/1.5: all knots 0.23% / 1.3% / 9.9% / 17.5% / 35.4% / 56.6%; unenriched 0% / 0% / 0.22% / 1.6% / 12.9% / 37.3%. For the theorem's own scale (eps/2 <= 0.05), only 48 knots qualify and all come from enriched generators.

## 4. Main result: the theorem predictor across thresholds (all 21,119 knots; enriched sample)

Knots with at least one odd-linking geodesic below t (`R^2` = variance of y explained by `-sum kappa` with coefficient fixed to 1; beta = fitted coefficient):

| t | n knots | share of all | base MAE | MAE (a) | d_MAE [95% CI] | base exact | exact (a) | d_exact [95% CI] | R^2 | beta |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 48 | 0.2% | 3.095 | 1.126 | -1.969 [-2.23, -1.70] | 0.021 | 0.521 | +0.500 [+0.34, +0.65] | 0.78 | 1.14 |
| 0.1 | 283 | 1.3% | 2.343 | 1.268 | -1.075 [-1.24, -0.91] | 0.223 | 0.428 | +0.205 [+0.12, +0.29] | 0.66 | 1.05 |
| 0.2 | 1,121 | 5.3% | 2.064 | 1.022 | -1.043 [-1.12, -0.97] | 0.213 | 0.558 | +0.345 [+0.30, +0.39] | 0.70 | 0.98 |
| 0.3 | 2,094 | 9.9% | 1.970 | 0.971 | -0.999 [-1.05, -0.94] | 0.223 | 0.579 | +0.356 [+0.32, +0.39] | 0.69 | 0.96 |
| 0.5 | 3,690 | 17.5% | 1.809 | 0.914 | -0.895 [-0.93, -0.86] | 0.247 | 0.612 | +0.364 [+0.34, +0.39] | 0.69 | 0.94 |
| 0.75 | 5,644 | 26.7% | 1.616 | 0.922 | -0.694 [-0.73, -0.66] | 0.314 | 0.616 | +0.302 [+0.28, +0.32] | 0.61 | 0.87 |
| 1.0 | 7,482 | 35.4% | 1.473 | 0.967 | -0.506 [-0.53, -0.48] | 0.371 | 0.598 | +0.227 [+0.21, +0.24] | 0.50 | 0.77 |
| 1.5 | 11,946 | 56.6% | 1.258 | 1.095 | -0.163 [-0.18, -0.14] | 0.464 | 0.539 | +0.075 [+0.06, +0.09] | 0.16 | 0.59 |

Mean |error| / volume (the theorem's error scale is `c4 * vol`) on the same knots: 0.32 -> 0.11 (t = 0.05), 0.21 -> 0.105 (0.1), 0.165 -> 0.080 (0.2), 0.134 -> 0.068 (0.5), 0.107 -> 0.072 (1.0), 0.089 -> 0.079 (1.5).

Effect on the whole sample (all 21,119 knots, 1.083 baseline MAE, 0.546 baseline exact share, R^2 over all knots):

| t | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.75 | 1.0 | 1.5 |
|---|---|---|---|---|---|---|---|---|
| d_MAE (a) | -0.004 | -0.014 | -0.055 | -0.099 | -0.156 [-0.165, -0.148] | **-0.186** [-0.195, -0.177] | -0.179 | -0.092 |
| d_exact (a), pp | +0.1 | +0.3 | +1.8 | +3.5 | +6.4 | **+8.1** | +8.0 | +4.2 |
| R^2 over all knots (a) | -0.057 | -0.029 | +0.054 | +0.137 | +0.236 | +0.279 | +0.262 | +0.091 |

So on this enriched sample the odd-gated correction removes about 17% of the baseline MAE and raises the exact share from 54.6% to about 62.7% at its best threshold (t = 0.75); R^2 over all knots peaks at 0.28 because only a minority of knots has a qualifying geodesic. Held out (batches generated after the post hoc rule of section 7 was formulated, 15,321 knots): the same pattern (t = 0.5: d_MAE on the 3,026 qualifying knots -0.913 [-0.956, -0.873]; all-knot -0.180, exact +7.4 pp).

## 5. Controls, parity tests, strata

### 5.1 Every variant on its own qualifying subset (d_MAE vs uncorrected slope/2 [95% CI]; n in brackets)

| t | (a) odd | (b) ungated | (c) even only | (d) parity shuffled | (e1) kappa permuted | (e2) tw random coprime | (f) sign flipped | (g) post hoc |
|---|---|---|---|---|---|---|---|---|
| 0.05 | -1.97 [-2.23,-1.70] (48) | +0.12 [-0.43,+0.61] (97) | +2.17 [+1.60,+2.68] (49) | -1.05 [-1.63,-0.44] (36) | -0.32 [-0.63,+0.01] (48) | +1.75 [+0.44,+3.12] (48) | +2.50 [+2.33,+2.68] (48) | -1.22 [-1.46,-1.00] (97) |
| 0.1 | -1.08 [-1.24,-0.91] (283) | +0.31 [+0.13,+0.48] (592) | +1.57 [+1.35,+1.79] (309) | -0.54 [-0.79,-0.27] (221) | +0.06 [-0.07,+0.21] (283) | +1.80 [+1.34,+2.31] (283) | +1.91 [+1.82,+2.00] (283) | -0.70 [-0.79,-0.60] (592) |
| 0.3 | -1.00 [-1.05,-0.94] (2,094) | -0.32 [-0.37,-0.27] (3,944) | +0.44 [+0.37,+0.52] (1,925) | -0.71 [-0.78,-0.63] (1,670) | +0.15 [+0.09,+0.20] (2,094) | +1.92 [+1.75,+2.08] (2,094) | +1.80 [+1.77,+1.83] (2,094) | -0.75 [-0.78,-0.71] (3,944) |
| 0.5 | -0.90 [-0.93,-0.86] (3,690) | -0.36 [-0.39,-0.32] (7,070) | +0.21 [+0.16,+0.26] (3,690) | -0.63 [-0.68,-0.58] (3,092) | +0.19 [+0.14,+0.23] (3,690) | +2.05 [+1.93,+2.19] (3,690) | +1.64 [+1.61,+1.66] (3,690) | -0.72 [-0.74,-0.69] (7,070) |
| 1.0 | -0.51 [-0.53,-0.48] (7,482) | -0.21 [-0.23,-0.18] (14,696) | +0.14 [+0.11,+0.16] (10,299) | -0.27 [-0.30,-0.24] (7,008) | +0.36 [+0.33,+0.39] (7,482) | +2.58 [+2.48,+2.67] (7,482) | +1.32 [+1.29,+1.34] (7,482) | -0.47 [-0.49,-0.45] (14,696) |
| 1.5 | -0.16 [-0.18,-0.14] (11,946) | +0.09 [+0.07,+0.11] (20,130) | +0.36 [+0.34,+0.37] (17,815) | -0.02 [-0.04,+0.00] (11,946) | +0.51 [+0.49,+0.54] (11,946) | +3.17 [+3.09,+3.26] (11,946) | +1.12 [+1.10,+1.14] (11,946) | -0.09 [-0.10,-0.07] (20,130) |

The (d2) variant (parity drawn at random with the global share) is between (d) and 0 (e.g. t = 0.5: -0.29 [-0.34, -0.23]); the full machine tables (all 8 thresholds, all variants, d_exact and R^2 columns) are in `an_all/results.md` and `an_all/compact.md`. Rounded exactness for the same variants: t = 0.5 d_exact (a) +0.364, (b) +0.178, (c) -0.020, (d) +0.246, (e1) +0.048, (e2) -0.041, (f) -0.196.

### 5.2 Direct paired comparison on the odd-qualifying knots: (a) minus control, per-knot |error| (negative = theorem better)

| t | n | (a)-(b) ungated | (a)-(c) even-only | (a)-(d) shuffled | (a)-(e1) kappa permuted | (a)-(e2) random tw | (a)-(f) sign flipped | (a)-(g) post hoc |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 48 | +0.000 | -1.97 [-2.23,-1.70] | -0.89 (sd 0.16) | -1.65 [-2.08,-1.26] | -3.72 [-5.12,-2.47] | -4.47 [-4.85,-4.14] | +0.000 |
| 0.3 | 2,094 | +0.000 [-0.014,+0.013] | -1.01 [-1.07,-0.96] | -0.36 (sd 0.01) | -1.15 [-1.22,-1.08] | -2.92 [-3.08,-2.75] | -2.80 [-2.87,-2.72] | +0.022 [+0.015,+0.029] |
| 0.5 | 3,690 | -0.015 [-0.029,-0.002] | -0.91 [-0.95,-0.87] | -0.32 (sd 0.01) | -1.08 [-1.13,-1.04] | -2.95 [-3.08,-2.82] | -2.53 [-2.59,-2.48] | +0.036 [+0.027,+0.044] |
| 1.0 | 7,482 | -0.042 [-0.060,-0.026] | -0.64 [-0.67,-0.61] | -0.21 (sd 0.01) | -0.87 [-0.90,-0.83] | -3.08 [-3.18,-2.99] | -1.82 [-1.86,-1.78] | +0.075 [+0.062,+0.088] |
| 1.5 | 11,946 | -0.107 [-0.125,-0.087] | -0.48 [-0.51,-0.46] | -0.14 (sd 0.01) | -0.68 [-0.70,-0.65] | -3.33 [-3.42,-3.25] | -1.28 [-1.31,-1.25] | +0.021 [+0.006,+0.039] |

### 5.3 Does parity gating matter? Three views

(i) All knots with at least one geodesic of ANY parity below t (enriched sample, all 21,119 analysed knots; (a) - (b) negative = gating helps):

| t | n | share with an odd one | base MAE | (a) d_MAE | (b) d_MAE | (c) d_MAE | (a)-(b) |
|---|---|---|---|---|---|---|---|
| 0.1 | 592 | 0.48 | 1.772 | -0.514 | +0.306 | +0.820 | -0.820 [-0.951,-0.691] |
| 0.3 | 3,944 | 0.53 | 1.633 | -0.530 | -0.321 | +0.215 | -0.209 [-0.249,-0.173] |
| 0.5 | 7,070 | 0.52 | 1.528 | -0.467 | -0.358 | +0.108 | -0.110 [-0.136,-0.084] |
| 1.0 | 14,696 | 0.51 | 1.261 | -0.258 | -0.205 | +0.097 | -0.053 [-0.068,-0.037] |
| 1.5 | 20,130 | 0.59 | 1.111 | -0.097 | +0.092 | +0.316 | -0.189 [-0.203,-0.174] |

(ii) Knots that have both an odd- and an even-linking geodesic below 1.5 (9,647 knots), subset with an odd geodesic below t, where label shuffling really changes the prediction (d_exact: (a) vs shuffled in the last two columns):

| t | n | base MAE | (a) true parity | (c) even only | (b) ungated | (d) shuffled (mean +- sd over 10) | d_exact (a) | d_exact (d) |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 216 | 2.266 | -1.077 [-1.258,-0.889] | 0.000 | -1.077 | -0.587 +- 0.069 | +0.269 | +0.138 |
| 0.3 | 1,632 | 1.943 | -0.977 [-1.032,-0.916] | +0.015 | -0.978 | -0.522 +- 0.018 | +0.366 | +0.186 |
| 0.5 | 2,866 | 1.793 | -0.862 [-0.903,-0.820] | +0.016 [-0.008,+0.040] | -0.843 | -0.441 +- 0.010 | +0.358 | +0.174 |
| 1.0 | 5,949 | 1.454 | -0.451 [-0.481,-0.419] | +0.163 [+0.136,+0.191] | -0.397 | -0.188 +- 0.006 | +0.201 | +0.092 |
| 1.5 | 9,639 | 1.250 | -0.111 [-0.136,-0.086] | +0.398 [+0.373,+0.424] | +0.022 | +0.057 +- 0.004 | +0.052 | -0.001 |

True parity roughly doubles the gain of shuffled parity and the gap is far outside the shuffle spread, so the labels carry real information.

(iii) The unenriched sample reverses the ordering of gated and ungated predictors for 0.2 <= t <= 1.0 (section 6): there (a)-(b) is positive (+0.38 [+0.12, +0.62] at t = 0.2, +0.26 [+0.20, +0.32] at 0.5, +0.11 [+0.08, +0.14] at 1.0) and only at t = 1.5 is gating better (-0.14 [-0.16, -0.12]).

### 5.4 Dose-response for one short geodesic

Knots whose only geodesic below 0.5 is odd-linking (n = 3,346; corr(y, -kappa) = +0.828; corr(y, +kappa) = -0.828) - mean of y by kappa: -3: +2.70 (n 68); -2: +1.90 (1,179); -1: +1.81 (596); +1: -1.30 (589); +2: -1.57 (875); +3: -2.47 (36). The sign is always as predicted; the magnitude follows kappa for |kappa| >= 2 but is about 1.3-1.8 for |kappa| = 1 (the theorem leaves such offsets to `c4 * vol`). Most short odd geodesics have |kappa| <= 2 (|p| of tw: 2 in 1,362 cases, 4 in 2,384, 6 or more in about 290).

Knots whose only geodesic below 0.5 is EVEN-linking (n = 2,466; corr(y, -kappa) = +0.639): mean y by kappa: -4: +0.94; -3: +1.00; -2: +1.15; -1: +1.12; +1: -0.62; +2: -0.80; +3: -0.92; +4: -0.91. The theorem-style correction would add up to 4; the data show a signed shift saturating near 1 (section 7).

### 5.5 Strata

By the length of the shortest ODD-linking geodesic (odd-gated d_MAE; all rows in the stratum; baseline MAE in brackets):

| shortest odd geodesic | n | base MAE | t = 0.5 odd | t = 1.5 odd | t = 1.5 ungated |
|---|---|---|---|---|---|
| < 0.05 | 48 | 3.10 | -2.05 [-2.32,-1.76] | -2.35 [-2.67,-2.03] | -2.07 |
| 0.05-0.1 | 235 | 2.19 | -0.94 [-1.11,-0.76] | -1.21 [-1.39,-1.01] | -0.91 |
| 0.1-0.2 | 838 | 1.97 | -1.07 [-1.16,-0.99] | -1.07 [-1.15,-0.98] | -0.70 |
| 0.2-0.3 | 973 | 1.86 | -0.96 [-1.03,-0.88] | -0.93 [-1.01,-0.85] | -0.69 |
| 0.3-0.5 | 1,596 | 1.60 | -0.72 [-0.77,-0.67] | -0.62 [-0.68,-0.56] | -0.44 |
| 0.5-0.75 | 1,954 | 1.25 | 0 (no qualifier at t = 0.5) | -0.16 [-0.21,-0.10] | -0.07 |
| 0.75-1.0 | 1,838 | 1.03 | 0 | +0.16 [+0.10,+0.21] | +0.18 |
| 1.0-1.5 | 4,464 | 0.90 | 0 | +0.28 [+0.25,+0.31] | +0.32 |
| none below 1.5 | 9,173 | 0.86 | 0 | 0 | +0.28 |

The gain is stable (-0.7 to -2.0) wherever the shortest odd geodesic is below 0.5, and the benefit disappears once the geodesics that enter the sum are longer than about 0.75 and become harmful beyond 0.75. The odd-gated predictor leaves knots without odd short geodesics untouched, while the ungated one worsens them (+0.28 at t = 1.5).

By volume (odd-gated d_MAE over all knots of the stratum, t = 0.5 / t = 1.5): volume [0,6): -0.27 / +0.27 (n 110); [6,9): -0.24 / +0.07 (517); [9,12): -0.25 / -0.09 (2,057); [12,15): -0.23 / -0.13 (5,387); [15,18): -0.13 / -0.09 (7,676); [18,20]: -0.08 / -0.08 (5,372). The relative gain is therefore largest at low volume, partly because short odd geodesics are a larger share there, and at t = 1.5 the correction is neutral to slightly harmful below volume 9 (+0.27 [-0.02, +0.58] and +0.07 [-0.05, +0.18], not significant). By generator mode (t = 0.5 / t = 1.5): twist3r -0.41 / -0.45 (7,247 knots), twist3 -0.18 / -0.23, mixed -0.12 / +0.05, twist2 0 / +0.02 (no odd geodesics by design), reduced -0.001 / +0.13 (8,518), uniform +0.008 / +0.17 (2,170).

## 6. The unenriched population (uniform + reduced words, 10,688 knots; baseline MAE 0.823, exact share 0.665)

Odd-qualifying knots are rare (n = 4 / 24 / 175 / 644 / 1,377 / 3,987 at t = 0.2 / 0.3 / 0.5 / 0.75 / 1.0 / 1.5), so the evidence for t <= 0.3 is thin there. Overall effect on ALL 10,688 knots:

| t | (a) odd (theorem): d_MAE [CI], d_exact pp | (b) ungated | (c) even only | (g) post hoc |
|---|---|---|---|---|
| 0.3 | -0.001 [-0.002,+0.000], +0.0 | -0.014 [-0.019,-0.010], +0.9 | -0.013, +0.8 | -0.022 [-0.025,-0.019], +1.3 |
| 0.5 | +0.001 [-0.002,+0.004], -0.2 | -0.030 [-0.038,-0.022], +2.0 | -0.030 [-0.037,-0.022], +2.1 | -0.061 [-0.067,-0.054], +3.9 |
| 0.75 | +0.011 [+0.005,+0.016], -0.5 | -0.044 [-0.056,-0.031], +3.2 | -0.045, +3.5 | -0.110 [-0.119,-0.099], +7.2 |
| 1.0 | +0.031 [+0.022,+0.038], -1.3 | -0.026 [-0.042,-0.012], +2.9 | -0.026, +3.5 | -0.113 [-0.126,-0.100], +8.2 |
| 1.5 | +0.134 [+0.121,+0.146], -6.3 | +0.261 [+0.242,+0.282], -11.9 | +0.294, -13.7 | +0.185 [+0.167,+0.205], -8.2 |

On the odd-qualifying subset itself the odd-gated predictor is not significantly different from no correction at t = 0.5 (+0.065 [-0.10, +0.23]) and gets worse beyond (R^2 -0.20 at 0.5, -1.17 at 1.0, -1.55 at 1.5). The single-geodesic table for odd geodesics here (t < 0.5, n = 175, corr(y, -kappa) = +0.54): kappa -2: y = +1.11 (n 28); -1: +1.72 (61); +1: -0.09 (70): the tail of the theorem (kappa = +1) has no effect on y for 0.3-0.5-long geodesics in the unenriched population.

## 7. Exploratory, post hoc: even-linking geodesics carry a bounded signed shift

After looking at sections 5.4 (even table) on batches main..e (the first 6,208 rows, which included unenriched knots) I tried the parameter-free rule (g): `sigma_hat = slope/2 - sum_odd kappa - sum_even sign(kappa)` (weight exactly 1, no fitted constant). It was NOT chosen by optimisation, but it was chosen after seeing the data, so only the held-out numbers below are meaningful as a test. Held-out = the 15,321 knots of batches f and G (generated afterwards by the same generators):

| sample | t | n (any geodesic < t) | (a) theorem: all-knot d_MAE, d_exact | (g): all-knot d_MAE [CI], d_exact |
|---|---|---|---|---|
| held-out, all modes | 0.5 | 5,011 | -0.180 [-0.191,-0.171], +7.4 pp | -0.252 [-0.263,-0.241], +11.4 pp |
| held-out, all modes | 1.0 | 10,676 | -0.217 [-0.230,-0.204], +10.0 pp | -0.349 [-0.363,-0.334], +18.2 pp |
| held-out, unenriched only (7,124 knots) | 0.5 | 864 | +0.000 [-0.003,+0.003], -0.1 pp | -0.069 [-0.078,-0.062], +4.1 pp |
| held-out, unenriched only | 1.0 | 3,800 | +0.023 [+0.013,+0.032], -0.8 pp | -0.143 [-0.159,-0.126], +9.8 pp |
| held-out, unenriched only | 1.5 | 6,579 | +0.122 [+0.107,+0.138], -5.5 pp | +0.136 [+0.112,+0.161], -5.2 pp |

(g) beats the theorem predictor by 0.02-0.08 MAE on the odd-qualifying knots for 0.3 <= t <= 1.0 (0.006 at t = 0.2, 0.02 at t = 1.5), by 0.18-0.25 on the knots with any geodesic below t for 0.1 <= t <= 1.0 (all modes), and by 0.31-0.73 in the held-out unenriched sample for 0.2 <= t <= 1.0; like the others it becomes harmful at t = 1.5 in the unenriched sample. Interpretation (not proven): an even-linking short geodesic, which the theorem treats as contributing at most O(1) per geodesic, contributes a signed O(1) shift of about -sign(kappa) x 1 for lengths up to about 1; the unenriched sample is dominated by such geodesics (|lk| = 2). This is the only part of this note that goes beyond testing the theorem as stated, and it is a lead for the paper's "original contribution", not a result: it needs a principled derivation (e.g. a Litherland-type formula for twisting along a curve with even linking number), a test on independently generated knots from another generator (and on the DeepMind distribution, which would need linking numbers for their knots), and a check that it is not an artefact of braid-closure geometry.

## 8. Comparison with the ungated heuristic kappa~ used on the released CSV

`kappa~ = kappa(tw(shortest geodesic < 1.5))`, no parity gating, one geodesic per knot (shortest-geodesic quantile bins of equal size within each sample):

| shortest Re(cl) bin | all knots: n, corr(y, -kappa~), corr(y, -sum_odd kappa, t = 1.5) | unenriched: n, corr(y, -kappa~), corr(y, -sum_odd kappa, t = 1.5) |
|---|---|---|
| shortest 10% | 2,014: +0.670, +0.746 | 986: +0.650, +0.234 |
| next 15% | 3,020: +0.708, +0.678 | 1,479: +0.531, +0.186 |
| middle 25% | 5,033: +0.638, +0.535 | 2,465: +0.435, +0.197 |
| next 25% | 5,033: +0.425, +0.339 | 2,465: +0.337, +0.189 |
| longest 25% | 5,034: +0.230, +0.224 | 2,465: +0.112, +0.153 |
| all | 20,134: +0.588 | 9,857: +0.442 |

The qualitative decay with length is reproduced (the released CSV: +0.72 for the shortest 10%, -0.26 for the longest quarter; here the longest quarter stays slightly positive, plausibly because the cutoff here is 1.5 and the sample differs). Correlations flatter the heuristic: used with the theorem's coefficient 1, `-kappa~` has R^2 +0.036 over all knots (exact share 0.587 vs baseline 0.546, +4.0 pp) and R^2 -0.510 in the unenriched sample (exact share 0.626 vs 0.665, -3.9 pp), because it adds the full kappa of even-linking geodesics and overshoots. The odd-gated sum at t = 0.5 has R^2 +0.236 over all knots (+6.4 pp exact) but -0.224 in the unenriched sample (-0.2 pp); the ungated sum at t = 1.5 is worse than either (R^2 -0.304 and -1.255; -2.5 pp and -11.9 pp). The earlier "29% of the gain of raw short-geodesic features" for `kappa~` is therefore not evidence for the theorem: it comes from a correlation that is real but does not survive use as a calibrated correction.

## 9. Verdict

- **Does the odd-linking hypothesis matter?** Yes, in the regime where the theorem is supposed to work. For odd-linking geodesics shorter than about 0.5 the formula with its stated sign recovers most of the discrepancy between `slope/2` and `sigma` (R^2 about 0.7, coefficient about 1, exactness +20-50 pp), and all six controls fail by wide margins; true parity labels give about twice the gain of shuffled labels on knots where parity is ambiguous, and applying the full correction to even-linking geodesics hurts. Hypothesis (odd gating) supported; evidence at the theorem's own scale (t = 0.05) rests on 48 knots, all from enriched generators.
- **Effect size.** On knots with an odd geodesic below t in [0.05, 0.5]: MAE reduced by 0.9-2.0 (about 45-65%), exact share +20 to +50 pp. On the enriched sample as a whole: MAE -0.19 (17%), exact share +8 pp at t = 0.75. On an unenriched, released-CSV-like population: about zero (|d_MAE| < 0.005 for t <= 0.5, because under 2% of knots have an odd geodesic below 0.5) and harmful for t >= 0.75.
- **Where it helps and hurts.** Helps for t <= 0.5 (n = 48 to 3,690 enriched knots) and, in the enriched sample, still up to t = 1.0; beyond 1.0, and for t >= 0.75 in unenriched knots, the correction over-shoots (fitted coefficient falls from about 1.0 to 0.6). It hurts knots whose qualifying geodesics are longer than about 0.75 (strata with shortest odd geodesic 0.75-1.5: +0.16 to +0.28 at t = 1.5).
- **Caveats on the interpretation.** The theorem is existential (`c4`, `eps` below the Margulis constant); this is a finite-size usefulness test, not a test of the bound. Parity is not a clean switch: even-linking geodesics shorter than about 1 also shift sigma by about -sign(kappa), more than the odd-gated formula can capture on typical knots. Whether that holds beyond braid-closure knots is untested.
- **For the workshop paper.** A statement supported by this data: "the theorem's correction, restricted to odd-linking geodesics, is accurate (R^2 about 0.7) on knots with short odd geodesics but such knots are rare (about 1.6% below 0.5 in unenriched braid closures); a parity-aware rule that also uses even-linking geodesics improves typical knots by 0.06-0.14 MAE (+4 to +10 pp exactness)". The second half is exploratory and held-out only within my generator.

## 10. Limitations

- Not a proof or refutation: finite-size test of one formula. Only 48 knots lie in the theorem's own length regime (t <= 0.05).
- Convenience sample of random braid closures (volume <= 20, braid diagrams of 12-48 crossings that are not minimal crossing numbers), deliberately enriched for repeated twisting; not the distribution of the released CSV (volume to 37.7, up to 16 crossings). Unenriched generators match the CSV's shortest-geodesic distribution but not its volume distribution (median 17 vs 13).
- Selection effects: knots with non-geometric triangulations (about 23,000 candidates; includes non-hyperbolic knots and possibly some hyperbolic ones), volume > 20 (45,000 candidates) and 1,759 Dirichlet failures are absent; Dirichlet failures concentrate at volume > 16, so the high-volume end is under-represented.
- Geodesic lists are floating point (no verified arithmetic; Sage unavailable). Cross-checked against an independent algorithm on 70 knots (0 discrepancies) and drilling on 70 geodesics (0 discrepancies); completeness for every knot is not certified. Only primitive geodesics occur (no proper powers).
- Sign conventions (signature, slope, Im cl) were calibrated jointly; the stated sign of the kappa term fits and the flipped one is clearly harmful in every row, so the combination is self-consistent with the theorem as supplied, but I did not read the paper's own conventions.
- A knot and its mirror are the same row (SnapPy's default isometry signature); chirality is arbitrary; this does not affect the equivariant predictor.
- (g) is post hoc; it was formulated after seeing batches main..e and evaluated on later batches from the same generators.
- The R^2 values use the theorem's coefficient 1 (no refit); fitted coefficients are reported separately. Bootstrap resamples knots (no dependence between knots is modelled beyond mirror classes).

## 11. Reproduction

All from the `kn` venv with `python -I -u`. `gen_knots.py OUTPREFIX --known A.jsonl,B.jsonl --target N --maxtime S --seed K --lmin 16 --lmax 40 --nmin 4 --nmax 6 --modes twist3r:0.38,reduced:0.37,twist3:0.02,mixed:0.15,twist2:0.08` (batches main..f used earlier option sets and the earlier queue-based design, see `gen_*.log`); `analyze.py FILES OUTDIR --boot 1000 --shuffles 10 [--only_mode uniform,reduced] [--only_batch 5,6,...]`; `compact_tables.py RESULTS.json`; `run_final_analysis.sh SCRATCH`; `validate_known.py --ndrill 70`; `validate_geodesics.py KNOTS OUT --n 30 --ndup 15 [--oddshort]`; `test_tw.py`; `sum_stats.py LOGS`. Outputs: `an_all/`, `an_random/` (uniform+reduced), `an_heldout/`, `an_heldout_random/` (each `results.md`, `results.json`, `compact.md`, `table.csv.gz`); the requested compressed CSV with the 5 shortest geodesics per knot (complex length, linking number, plus tw and kappa) is `<scratchpad>/theorem_test/knots_table_theorem_test.csv.gz` (21,119 rows: braid word, crossing count, strands, mode, volume, signature, lambda, mu real/imag, slope, isometry signature, number of geodesics < 1.5, g1..g5 columns). Raw per-knot geodesic lists (all geodesics < 1.5 with word length and flags) are in the `knots_*.jsonl` / `knotsG.w*.jsonl` files of the same directory.

## Resources I could not access

- The paper itself (arXiv 2111.15323 / Geometry & Topology 2024) was not opened in this session. `tw` and `kappa` come from the supplied tested script `exp3_kappa.py`; the stevedore reference values come from the task brief. Why it matters: the sign conventions of Im(cl) and of the signature were verified only through consistency with the data, not against the paper's text; the paper's own explicit statements about even-linking geodesics (which might explain section 7) were not read. Where it lives: arxiv.org/abs/2111.15323.
- Sage (needed for SnapPy's verified, interval-arithmetic computations such as `length_spectrum_alt(verified=True)` and `verify_hyperbolicity`, and for Spherogram's `signature()`): not installed, so there are no rigorous certificates for the geodesic lists or hyperbolicity, and the signature came from the Seifert matrix.
- KnotInfo / Knot Atlas for an external cross-check of the generated knots' signatures: not used (the earlier tooling note records `knotinfo.math.indiana.edu` and `katlas.org` as unreachable from this container); the signature sign was calibrated only against slope (corr -0.9974 before flipping) and the named-knot checks.
- Linking numbers for the released DeepMind knots: the released CSV has none and no source for them was reachable, so the parity test could not be run on that population; the unenriched random-braid sample is only a proxy matched on the shortest-geodesic distribution.
- No GPU and no compute beyond the 4-core container; sample size (22,878 knots) and enrichment were limited by about 45 minutes of generation wall time.
