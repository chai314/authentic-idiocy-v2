# Twisting, parity of linking number, and the determinant: oracle rounds 1-3 (2026-11-27)

Context: the owner asked (2026-11-27) for a new theorem or invariant. An Opus oracle brainstormed; its top candidate (A) was the "parity dichotomy": short geodesics with odd
linking number feed the signature (Davies-Juhasz-Lackenby-Tomasev, arXiv 2111.15323, Thm 1.3), short geodesics with even linking number (zero included) feed the
determinant and, more generally, the cyclic-branched-cover torsion. Everything below was implemented independently of the oracle's pilot scripts and is in
`scratch_scripts/twist_law/` (e1 to e5, `results/`). All claims carry the status "tested on random families", not "proved".

## Setup
K_m = closure(base * FT_l^(eps m)): m full twists on l coherently oriented strands; C = twist axis, lk(K, C) = l, L = K u C. Alexander data from the reduced Burau
representation at roots of unity (validated against SnapPy knot-Floer Alexander polynomials, 60/60 random knots).

## E1. Gcd law (exact)
For omega^p = 1, omega != 1: |Delta_{K_m}(omega)| is periodic in m with period ord(omega^l) if omega^l != 1, and |a + b m| (eventually) if omega^l = 1.
Hence T_p(m) = |H_1(Sigma_p(K_m))| is eventually a quasi-polynomial of degree <= gcd(p, l) - 1 with period dividing p / gcd(p, l).
200 random families (n = 4..7, l = 1..6, both twist directions, m = 0..30), p = 2..6: 1000 (family, p) pairs, 0 violations, all values integral, degree gcd - 1 attained in most
cells (p = 5, g = 5: degree 4 in 18 of 20; p = 4, g = 4: degree 3 in 29 of 48). It is a corollary of Torres + Turaev's surgery formula; Boninger (arXiv 2403.03754) proves
T-adic stabilisation of the Alexander polynomial and cites Silver-Williams (Mahler measure) but I found no statement of the quasi-polynomial law: status LIKELY-KNOWN IN SPIRIT.

## E2. Determinant versus core-geodesic length (asymptotic constant)
For even l with B = lim (det_m - det_{m-1}) != 0: det(K_m) * sqrt(core length) -> B * sqrt(2 pi) / NL, with NL = |lambda_C| / sqrt(Area of the cusp torus of C in S^3 - L)
(Neumann-Zagier: core length ~ 2 pi Area / |slope|^2). 80 hyperbolic families, l in {2, 4, 6}, both directions, m up to 90: relative error median < 1e-5, max 2.2e-4 over 154
cases; the Neumann-Zagier ratio is 1.0000 (0.9998 to 1.0002). Core length is read from the filled cusp's holonomy (validated against the length spectrum to 10 digits).
Caveat (found and fixed): fitting the limit with a window starting at m = 8 gave one 50% error because A + Bm changes sign late; the fit must start past the sign change.

## E3. Population law for the determinant of census knots (the ML-relevant result)
10,839 census knots (levels 11-14), 7,868 with geodesic data (Dirichlet failures about 27%, concentrated in high-volume and alternating knots). Non-alternating knots, n = 6,563,
5-fold CV R^2 of log det from [volume, cusp volume, log cusp volume, |lambda|, Im mu, |Re mu|, crossing number]:
| model | OLS | HGB |
|---|---|---|
| base | 0.615 | 0.716 |
| + S_even and S_odd (tau = 1.5) | 0.715 | 0.807 |
| + parity-blind total | 0.641 | 0.736 |
| + globally shuffled parity | 0.640 | 0.736 |
S_par = sum over geodesics of real length < tau with lk of that parity of log(tau / length). Coefficients: even +0.91 +- 0.02, odd -0.97 +- 0.04 (tau = 1.5); they move with tau
(tau = 1.2: +1.20 / -0.71), so these are population coefficients, not the asymptotic constants. Alternating knots are already at R^2 = 0.99 and gain nothing.
Out of distribution (train levels <= 13, test the 2,498 level-14 non-alternating knots, crossing number removed from the features): parity-split gain over base +0.097
(OLS; 95% CI +0.085 to +0.111), +0.129 (HGB; CI +0.102 to +0.156); over the parity-blind control +0.066 / +0.108; over the shuffled control +0.067 / +0.118.
Caveats: one random draw of the 10.8k sample; test CIs resample only test knots; features computed to length 1.5 (not the deep regime); the coefficient magnitudes are not those of the
asymptotic theory (+0.5 / 0); survivor bias from the Dirichlet failures.

## E4. Natural slope of the K cusp in S^3 - L
slope(K_m) + eps l^2 m -> s_inf = Re(lambda_K / mu_K) of the K cusp of the unfilled link, for BOTH twist directions (to 1e-3 at m = 40). s_inf is an integer in only 6 of 30 families
(20%), so "integral plateau" is false in general (some values are algebraic, for example -25/8).

## E5. Signature under twisting
(i) For even l, sigma(K_m) - eps l^2 m / 2 is exactly constant for m >= 6 in 74 of 74 families and both directions. (ii) The deviation d_m = sigma_m - sigma_0 - eps l^2 m / 2 takes only the
values {0, -2 eps} for every m = 1..12 (one-sided, bounded by 2); with Murasugi's sigma = 0 mod 4 iff det = 1 mod 4 this gives an exact formula sigma(K_m) = sigma(K_0) +
eps (l^2 m / 2 - 2 b_m) with b_m in {0, 1} fixed by det_m mod 4: 1776 of 1776 exact recoveries. (iii) plateau - sigma(L) is a single value for l = 2 (29 of 29: -1 for eps = -1, -3 for
eps = +1) but takes several values for l = 4 and l = 6, so a function of (l, eps) alone does not exist. For odd l the deviation from (l^2 - 1) m / 2 takes values {-2, 0, 2}.
Status of (ii): the boundedness is plausibly a classical consequence of a 4-manifold (branched cover) argument; not searched for yet.

## Round 2 and 3 additions (oracle conjectures, independently tested)

Convention: raw spherogram signature, positive trefoil = +2; "standard" = negated. k = signed number of full twists on l strands (k > 0 positive); L = K u C, lk(K, C) = l.
Unit-normalised D(k) := (-1)^(l^2 k / 4) * Delta_{K_k}(-1) with Delta Conway-normalised, computed exactly (reduced Burau on a shifted unit-circle grid + FFT; sanity: trefoil -3, 4_1 +5, T(2,5) +5, T(3,4) -3).

### E6. Exact signature law (oracle conjecture T1, my test e6_signature_theorem.py)
* Even l: D(k) = A + B k is exactly affine for all k in [-10, 10] in 85 of 85 families (l = 2, 4, 6, 8, torus controls included; B = 0 in 4) and
  sigma(K_k) = sigma(K_0) + (l^2/2) k - 2 sgn(k) [sign D(k) != sign D(0)]  with 0 violations in 1,667 (family, k) cases (a single step, at the root -A/B of D).
* Odd l: even k: sigma(K_k) = sigma(K_0) + ((l^2 - 1)/2) k, 0 violations in 414 + 270 + 99 + 9 cases (l = 3, 5, 7, 9); odd k: sigma(K_k) = sigma(L) + ((l^2 - 1)/2) k - l EXACTLY
  (368/368, 240/240, 88/88, 8/8 for l = 3, 5, 7, 9).
### E7/E8. Levine-Tristram version and closed forms (oracle T4)
For omega = exp(2 pi i q): (A) omega^l != 1: sigma_omega(K_k) - nu k periodic (period ord(omega^l)): 261/261 and, held out, 979/979; (B) omega^l = 1: single step of size 2: 109/109 and 15/15;
(C) lk = 1 mod d, gcd(l, d) = 1: sigma_omega(K_k) = sigma_omega(L) + nu k + c.  Oracle closed forms (fitted on its torus controls with d <= 7, l <= 6; never fitted on my data):
  nu(l, q) = 2 l^2 q (1 - q) - 2 f (1 - f), f = {l q};   c(l, q) = -l + (l - 1 - 2 floor(l q)) (1 - 2q).
Independent checks: all 30 nu cells and 16 c cells of my random-family tables match exactly; HELD-OUT test (e8_heldout_closed_forms.py, formulas used as written, l = 2..9, denominators 7..13, 79 cells):
(iii) 896/896 exact, periodic 979/979, base-value 870/870, step 15/15, no violation.
### E9. The "unexplained even-linking constant" is explained (e9_plateau_prediction.py, no fitting)
Davies et al.'s residual r = sigma_std - slope/2 for even l tends to  r_inf^(+/-) = sigma_std(K_0) + 2 (+/-1) chi_(+/-) - s_inf / 2,  with chi_+ = [B != 0 and -A/B > 0], chi_- = [B != 0 and -A/B < 0] and
s_inf = Re(lambda_K / mu_K) of the K cusp of S^3 - (K u C).  Test on 80 hyperbolic families (160 family-direction cases, l = 2, 4, 6; `e9_check.txt`): |observed - predicted| at m = 24: median 0.0005, max 0.0056
(m = 16: max 0.0150, so the error falls like 1/m^2); 75 cases involve a step, 10 have B = 0; no case above 0.02.  (A first version of the script had a sign error for the negative direction, found from errors of exactly 4 and fixed; the recomputation used the saved records.)
### E3d/E3e. Corrections to the population story
* The oracle's explanation of the negative odd coefficient (baseline leakage from the longitude features) is FALSIFIED by its own pre-stated criterion: with a longitude-free baseline, beta_odd = -0.75, -0.99, -1.15 (tau = 0.9, 1.2, 1.5),
  beta(lk = 0) = +1.60, +1.21, +0.87, beta(even != 0) = +1.67, +1.28, +0.95; CV R^2 0.524 -> 0.653, OOD (level 14) 0.380 -> 0.510.
* Torsion targets by Fox calculus (validated: T_2 equals the census determinant for 6,563 of 6,563 knots). Coefficient of the class g = gcd(p, lk) = p, tau = 1.5 / 1.2: p = 2: +0.91/+1.25; p = 3: +2.08/+2.77; p = 4: +2.81/+3.71;
  the coprime class is about -1 for every p, and p = 4, g = 2 is -1.7 where the theory predicts growth. So the population model is mis-specified beyond the leading class.
  Contrast ratio (p=3 vs p=2) 1.55 to 1.83 (theory 2), no confidence interval yet.
### Novelty status (honest)
Ingredients are classical: Torres, Turaev, Litherland (torus-knot signatures), Casson-Gordon / Wall non-additivity, Allen-Livingston arXiv 2005.10717 (single-twist signature formulas with +-1 error), Cimasoni-Markiewicz-Politarczyk arXiv 2304.02347,
Neumann-Zagier. Not found stated: the single-step rule for arbitrary base knots with l > 0, the universal constants nu(l, q) and c(l, q) in closed form, and the explicit plateau formula.
Proofs: only sketches (slam-dunk 4-manifold, localisation, calibration on T(l, 1) via Litherland's lattice-point formula). Status: VERIFIED BY COMPUTER, NOT PROVED.

## What is not established
No proof; no literature search beyond the three searches named above; the parity law for det is established on a census sample and on random braid families, not for all knots; the
asymptotic constants (0.5 and 0) are not seen in the population fit.

## Reproduce
`scratch_scripts/twist_law/`: e1_gcd_law.py (validate | run), e2_core_length.py, e3_features.py + e3_analysis.py + e3b_ood.py + e3c_transfer.py, e4_sinf_integrality.py,
e5_signature_plateau.py. Census sample: `data/census_geometry_11_14.csv.gz`; features are recomputed (about 10 minutes on 4 cores).
