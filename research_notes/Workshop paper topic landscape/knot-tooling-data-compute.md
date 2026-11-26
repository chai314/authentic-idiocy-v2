# Knot-theory + ML tooling, data and compute in the CPU container (tested 2026-11-26)

Scope: what installs and works here, how to get invariants and knot datasets, and what is still unverified.
All statements come from commands run in this session (scratch work under the scratchpad venvs `venvs/knot`, `venvs/ml`, `venvs/kh`). No web pages were fetched. Scripts are in `/home/user/authentic-idiocy-v2/scratch_scripts/knot_env_checks/`.

**Timing caveat (important):** the machine was oversubscribed for most of the session (load average about 10-15 on 4 cores, partly from another researcher's sklearn jobs). Every throughput or wall-clock number below marked "(loaded)" is inflated and must be re-timed on a quiet machine before it is used for planning. Relative comparisons inside one run are more reliable than absolute numbers.

---

## Q1. What installs on Python 3.13 here?

### Takeaway
SnapPy 3.3.2, Spherogram 2.4.1, database_knotinfo, knot_floer_homology, snappy_15_knots, Regina 7.4, topoly 1.2.3, pyknotid 0.5.3, and khoca 1.5 all install and import. Nothing needed a system library; pyknotid built from an sdist with the compiler, and everything else came from wheels. Sage-only features are NOT available (see Q2).

### Cited Findings
- `pip install snappy spherogram database_knotinfo` succeeded in about 12 s (wall), resolving to snappy 3.3.2, spherogram 2.4.1, database_knotinfo 2026.11.2, knot_floer_homology 1.2.2, snappy_manifolds 1.4, cypari 2.5.7, plink 2.4.9 (command: pip install, log `logs_core.txt`).
- Extra installs: snappy_15_knots 1.2.1 (3 s), regina 7.4.1 (wheel, <1 s), topoly 1.2.3 (manylinux_2_28 cp313 wheel, 104 s wall, under load), pyknotid 0.5.3 (built from `pyknotid-0.5.3.tar.gz` sdist, 40 s).
- khoca 1.5 installs from a wheel but fails at first use with `ModuleNotFoundError: No module named 'py'`; `pip install py` fixes it. The `py` dependency is not declared (observed in `venvs/kh/.../khoca/__init__.py` line 299).
- Plink prints `UserWarning: Plink failed to import tkinter, GUI will not be available` (harmless; no tkinter in the container).
- Compilers present: `/usr/bin/gcc`, `g++`, `cc`; Java present; Julia absent.
- `topoly` import works; `pyknotid` import works but its top-level `dir()` is empty, so its API was not tested further.

### Inferences
- The only compiled-from-source risk observed is pyknotid; its functionality was not validated, so treat it as unverified.
- Using pinned versions in a venv per project is cheap (the core stack is under 1 GB of site-packages; venv `knot` measured 985 MB including Regina/topoly/pyknotid and their deps).

### Gaps
- pyknotid, topoly functionality beyond import was not tested (topoly exposes `JonesGraph`, `AlexanderGraph`, `HomflyGraph`, etc. per `dir()`, but I did not run them).

---

## Q2. SnapPy / Spherogram: what works without Sage, and what does not

### Takeaway
Hyperbolic geometry (volume, cusp data, Chern-Simons, isometry signature), PD codes, braid closures, Seifert matrices, and knot Floer homology work without Sage. Jones, Alexander, signature (as methods), determinant (as method), HOMFLY and Khovanov are NOT available from Spherogram without Sage. Working replacements: Regina for Jones/Alexander, the Seifert matrix for signature and determinant, khoca for Khovanov.

### Cited Findings
- Sage-only methods in spherogram 2.4.1 (listed by grep of `@sage_method` in `spherogram/links/*.py`): `alexander_matrix, alexander_poly, alexander_polynomial, jones_polynomial, signature, determinant, goeritz_matrix, knot_group, morse_diagram, morse_number, ribbon_concordant_links, black_graph, white_graph`. Calling `Link('4_1').signature()` raises `SageNotAvailable: Sorry, this feature requires using SnapPy inside Sage.`
- `Link.seifert_matrix()` works without Sage; `Link.PD_code()`, `braid_word()`, `Link.exterior()` work (exterior requires `import snappy` first, else `RuntimeError: SnapPy doesn't seem to be available`).
- Regina `Link.fromPD` needs 1-based strand labels: spherogram PD codes are 0-based, so `[tuple(x+1 for x in c) for c in L.PD_code()]`. Without `+1` it fails with `InvalidArgument: fromPD(): strand out of range`.
- Regina methods on Link: `jones()` (variable x with t = x^2; verified on 4_1 against KnotInfo), `alexander()` (variable t), `homflyAZ()`, `simplify()`.
- Seifert-matrix signature `sign-sum eig(V+V^T)` gives -2 for spherogram `Link('3_1')`, 0 for `4_1`, and the determinant `|det(V+V^T)|` matches KnotInfo for 243 of 249 knots up to 10 crossings (the 6 misses are the name-mapping problem in Q5).
- SnapPy 3.3.2: `Manifold.volume()`, `cusp_info()` (shape, holonomies), `cusp_translations()` (meridian, longitude complex), `cusp_areas()`, `chern_simons()`, `canonize()`, `isometry_signature()`, `length_spectrum()`, `num_cusps()`, `identify()`, `solution_type()`. Example: `Manifold('4_1')`: volume 2.0298832128, Chern-Simons ~ 0, isometry signature `cPcbbbiht`, cusp shape `3.4641016151*I`.
- `snappy.Manifold` has NO `injectivity_radius()` method in 3.3.2 (AttributeError). The only related hits are `dirichlet_domain(maximize_injectivity_radius=...)` in the docs. The injectivity radius is therefore NOT computed by any call I tested.
- KnotInfo table (via `database_knotinfo.link_list()`, 12,967 rows, 248 columns; row `Name` is a stray header row, and 0_1 is the unknot): includes `crossing_number`, `three_genus`, `unknotting_number`, `signature`, `braid_index`, `determinant`, `volume`, `chern_simons_invariant`, `meridian_translation`, `longitude_translation`, `maximum_cusp_volume`, `ozsvath_szabo_tau_invariant`, `rasmussen_invariant`, `smooth_four_genus`, `arf_invariant`, `fibered`, `alternating`, `jones_polynomial`, `alexander_polynomial`, `homfly_polynomial`, `khovanov_reduced_integral_polynomial` (and the other Khovanov variants), `hfk_polynomial`, `pd_notation`, `dt_notation`, `braid_notation`, `gauss_notation`, `conway_notation`, `signature_function`, `a_polynomial`, `kauffman_polynomial`, `q_polynomial`, etc. Non-hyperbolic knots have the string `Not Hyperbolic` in the geometric columns. Example row 4_1: volume 2.0298832128, meridian_translation `(0, 1)`, longitude_translation `(3.464101615, 0)`, maximum_cusp_volume 1.732050808. Example 10_139: volume 4.8511707573 (matches the SnapPy value 4.85117 computed here).
- knot_floer_homology 1.2.2 (`pd_to_hfk(PD)`) works: 3_1 gives tau = -1, epsilon = -1, fibered, seifert_genus 1; 4_1 gives tau = 0, total rank 5; 10_139 gives tau = 4, nu = 4, total rank 11.
- Census objects: `snappy.CensusKnots` = 3116 one-cusped knot exteriors (documented as "triangulable by at most 10 ideal tetrahedra", from Callahan-Dean-Weeks-Champanerkar-Kofman-Patterson and Dunfield-Li, per the installed docs). `snappy.HTLinkExteriors` = 433,804 entries (documented as the Hoste-Thistlethwaite tables through 16 crossings), counted by cusp number as {1: 313230, 2: 77331, 3: 34590, 4: 7463, 5: 1101, 6: 85, 7: 4} (loaded run, 173 s).

### Inferences
- For the paper, Jones/Alexander/signature/determinant/HFK/volume for a candidate diagram can be obtained from one PD code: Regina (Jones, Alexander), Seifert matrix (signature, determinant), knot_floer_homology (tau, HFK), SnapPy (volume, Chern-Simons, cusp data, isometry signature).
- Sage is needed only for a few extra polynomials; none was tested because Sage is not available here.

### Gaps
- Sage-based methods (e.g. `Link.homfly...` in Sage, `knot_group`) were not tested; Sage is not installed.
- Injectivity radius: no tested SnapPy call. A possible route (Dirichlet domain with `maximize_injectivity_radius`, or a derivation from the length spectrum) was not implemented or validated.
- `pyknotid` and `topoly` invariant APIs were not exercised.

---

## Q3. Cross-check of SnapPy/Regina against KnotInfo, and conventions

### Takeaway
Volume, Jones, Alexander and determinant agree with KnotInfo once two things are handled: (1) spherogram's named diagrams `Link('name')` are mirror images of KnotInfo's diagrams for about half the knots, and (2) names 10_83, 10_86 and 10_162-10_165 refer to different knots in spherogram than in KnotInfo. The signature has a global sign difference from KnotInfo's convention. Calibrate with KnotInfo braid closures, not with names.

### Cited Findings
- Validation on the 249 KnotInfo knots with crossing number 1..10 (script `validate_invariants.py`, output saved in scratchpad `val10.txt`):
  - All 249 load via `spherogram.Link(name)`.
  - Jones (Regina): 118 identical to KnotInfo; 125 equal to KnotInfo's Jones up to t -> 1/t (mirror); 6 disagree (10_83, 10_86, 10_162, 10_163, 10_164, 10_165).
  - Alexander (Regina): 243 agree up to units; 6 disagree (the same 6 names).
  - Volume (for 243 hyperbolic entries): 237 agree to 1e-6; the same 6 names disagree (e.g. spherogram `10_162` volume 5.6388 vs KnotInfo `10_162` 10.6934; spherogram `10_163` volume 10.6934 equals KnotInfo `10_162`; spherogram `10_165` 12.5067 equals KnotInfo `10_164`).
  - Signature (Seifert eig): 173 equal to KnotInfo, 71 equal to the negative of KnotInfo, 5 other (10_83, 10_86, 10_162, 10_164, 10_165).
- Braid-closure calibration (`convention_test2.py`): for KnotInfo's own `braid_notation` closures (249 knots <= 10 crossings, 1 skipped as nested), spherogram's `braid_closure` gives a Jones polynomial exactly equal to KnotInfo's `jones_polynomial` in 248 of 248 cases tested, and the Seifert signature f satisfies f = -signature_KnotInfo in 170 of 170 cases with nonzero signature (78 had signature 0). Zero exceptions. Conclusion: for the same diagram, Seifert-eig signature = -(KnotInfo signature). Apply this sign flip when comparing with KnotInfo.
- Example: `braid_closure([1,1,1])` gives Jones `t+t^3-t^4` (= KnotInfo 3_1) and Seifert signature +2; KnotInfo lists signature -2 for 3_1 with the same braid `[1,1,1]`.
- Spherogram's named `Link('3_1')` has writhe -3 and Jones `t^-1+t^-3-t^-4` (mirror of the braid closure), so its named diagrams do not match KnotInfo's chirality. This explains the 125 Jones-mirror cases.
- Determinant: `|det(V+V^T)|` equals KnotInfo `determinant` for 243/249 names (checked `bulk <=10 crossings`, 1.4 s); the misses are the same 6 names.
- The local `census/knotml` code in the other researcher's repo reports that its Regina isomorphism signature is byte-identical to SnapPy's `isometry_signature()` on 10,880 diagrams. That is their claim. I did not reproduce it.

### Inferences
- Do not match knots across libraries by name for 10_83, 10_86, 10_162-10_165 (and check chirality for all named diagrams). Identify knots by PD code, braid word, or isometry signature.
- Signature sign and Jones chirality are not linked by a single fixed convention across these tools; always calibrate on a braid closure with a KnotInfo row whose braid is known.

### Gaps
- Which exact KnotInfo chirality convention applies to its Khovanov polynomials was not checked (see Q6).
- I did not verify the 6 name-mismatched entries against Knot Atlas or another source (no access, see final section).

---

## Q4. Throughput and practical crossing range (single core, LOADED machine)

### Takeaway
Random braid closures (3-5 strands) are the workable generator. Per-knot cost is dominated by the knot-Floer and Alexander computations at higher crossing numbers; volume, isometry signature, Seifert signature and Jones are cheap. Numbers below are under heavy load and inflated; re-time before planning.

### Cited Findings (all loaded; from `bench2.py` and `profile_table.py`)
- Braid closures, 3 strands, length 12, 244 knots: build 0.28 ms, Seifert signature 1.0 ms, Regina Jones 0.10 ms, Regina Alexander 0.91 ms, HFK 1.34 ms, exterior 0.40 ms, volume 0.02 ms, Chern-Simons 0.19 ms, isometry signature 0.47 ms. Hyperbolic 67 of 244.
- 4 strands, length 21, 153 knots: Regina Alexander 8.8 ms, HFK 10.4 ms, isosig 0.97 ms; 103 hyperbolic.
- 5 strands, length 40, 119 knots: Regina Alexander 112 ms, HFK 824 ms, volume 0.06 ms, Chern-Simons 0.61 ms, isosig 3.4 ms; 115 of 119 hyperbolic.
- Profile of mixed candidates (3-5 strands, length 12-24): Regina Alexander 6.6 ms per call is the dominant cost; the Seifert-matrix determinant replaces it at ~0.9 ms.
- Failure modes seen in the loops: `isometry_signature()` raises `RuntimeError: SnapPea failed to find the canonical triangulation` (about 10% of hyperbolic candidates at length 12-24 in the profile: 4 of 44); `chern_simons()` raises `ValueError` for degenerate shapes (about 7-15 per 300); `hfk` raises `ValueError: The PD code does not describe a knot projection` (for links).
- Diagram crossing numbers: braid closures give diagrams with crossings = word length; these are NOT minimal crossing numbers (the table column is labelled `diagram_crossings`).
- Table generator `knot_table.py` (4 processes): 200 distinct hyperbolic knots in 87 s wall, i.e. about 2.3 knots/s total under load (5600 candidates tried). A 2000-knot run did not finish; I stopped it at about 00:58 (wall time about 14 min) when the coordinator asked for the machine to be freed. No 2000-knot file was written.

### Inferences (with the load caveat)
- On a quiet 4-core machine the expected rate is much higher than 2.3 knots/s because the per-knot work for 3-strand braids was about 3-4 ms in the unloaded-looking profile. This is an extrapolation and must be measured.
- 100k knots is plausibly a few hours on 4 cores if the expensive HFK step is dropped or limited to crossings <= ~15; 500k-1M knots is likely too slow for HFK and for the Jones/Alexander set at 5 strands, but feasible for signature + determinant + volume only. These are estimates, not measurements.

### Gaps
- No clean, quiet-machine benchmark exists. Re-time `bench2.py 3 12 1000 1`, `bench2.py 5 40 300 1` and `knot_table.py 2000 ...` before any planning numbers are used.
- Random-link generator (`spherogram.random_link`) was not benchmarked for throughput (see Q5 pitfalls).

---

## Q5. Random generation, deduplication, pitfalls, train/test split

### Takeaway
`spherogram.random_link(n)` is unusable for a crossing-number-n dataset: most outputs simplify to 0-5 crossings. Use random braid closures (single component, permutation a single cycle), keep hyperbolic ones, and deduplicate by `isometry_signature()`. Split train/test by the generating distribution or by crossing number, and never by name.

### Cited Findings
- `spherogram.random_link(12, num_components=1, simplify=...)`, 200 samples: simplify='basic': 88 of 200 outputs had 0 crossings, 28 had 3, 18 had 4 (only 7 kept 12 crossings). simplify='global': 113 of 200 had 0 crossings. Crossing counts are heavily reduced, so the requested n is not the crossing number of the output.
- `random_link` also returned multi-component links with num_components=1 in some cases, and `simplify='global'` produced `Didn't generate requested link after 100 tries.` for some n=8 calls.
- Braid closures: for knots, the closure permutation must be one n-cycle. A random word of parity-even length can never be a knot on an even number of strands (4 strands, length 20 gave 0 knots; length 21 gave 153), a parity constraint I observed directly.
- Mirror: `isometry_signature()` of the mirror braid (negated word) is distinct for non-amphichiral knots (`knot_table.py` records `mirror_isosig` and `amphichiral`). Not independently verified against a reference beyond the output flag.
- Isometry signature is a canonical string: identical strings for the same cusped manifold in one run (3 test knots gave strings `cPcbbbiht`, `dLQacccjsnk`, `eLPkbcdddhggcv` for the first CensusKnots entries). Use it for dedup.
- Two dedup-related checks were not completed: duplicate count within a large random set, and whether isometry signature is a complete invariant for orientation-preserving isometry (only the other researcher's claim is available).

### Inferences
- Crossing-number bins: use the diagram crossing number after `simplify('global')` as the bin, and record both the raw braid length and the simplified diagram crossings; do not treat either as the minimal crossing number. Minimal crossing numbers for random knots need census lookup (CensusKnots/HTLinkExteriors) or Kh-based bounds, not tested here.
- For train/test: split by isometry signature groups (never by random seed), and for crossing-number generalisation hold out a whole crossing bin. Leakage risk: the same knot appears as its mirror image and across different braid words; group by `min(isosig, mirror_isosig)` if chirality should be treated as one class.

### Gaps
- Mapping between random diagrams and KnotInfo minimal crossing numbers was not checked.
- Duplicate rate in a large random sample was not measured.

---

## Q6. Khovanov homology

### Takeaway
khoca 1.5 computes Khovanov homology on braid closures in tens to hundreds of ms per knot on this machine. Its output uses a different t/q convention from KnotInfo, so compare only after mapping conventions.

### Cited Findings
- `InteractiveCalculator()('braid')` output for braid (1,1,1): reduced `t^-3q^8 + t^-2q^6 + t^0q^2`; for (1,-2,1,-2) (4_1): `t^-2q^4 + t^-1q^2 + t^0q^0 + t^1q^-2 + t^2q^-4`. Calls took 42-72 ms (first calls).
- Random 3-strand braid closures of length 10, 15, 20, 25 (5 samples each): mean 0.28, 0.48, 0.30, 0.76 s per knot (loaded machine; small sample).
- KnotInfo's `khovanov_reduced_integral_polynomial` for 3_1 is `q^(2)+ t^(2)*q^(6)+ t^(3)*q^(8)`. Khoca gives `t^-3q^8 + t^-2q^6 + t^0q^2` for the braid (1,1,1). These are not identical strings; the t-exponent sign differs. I did not establish the exact mapping, so do not claim agreement.

### Inferences
- Khoca is a practical Khovanov source for a few thousand knots, but a dataset of 100k+ knots would need a multi-hour run.

### Gaps
- Convention mapping between khoca and KnotInfo Khovanov output not established.
- Throughput at 20+ crossings measured with only 5 samples.

---

## Q7. ML stack on CPU

### Takeaway
sklearn, xgboost and lightgbm import and train on CPU. Torch installs from PyPI with CUDA runtime dependencies (about 3-4 GB) and imports on CPU, but the CPU-only index is blocked, so the CUDA libraries come along. PySR installs but cannot import because Julia cannot be downloaded. Timings below are under heavy load and inflated.

### Cited Findings
- torch 2.15.0+cu132 (PyPI wheel, `pip install torch` full deps): `torch.cuda.is_available()` = False, `torch.get_num_threads()` = 4. A `--no-deps` install fails at import with `ValueError: libcublasLt.so.*[0-9] not found`. The CPU index `download.pytorch.org` returned `connect_rejected, HTTP 403` from the agent proxy.
- sklearn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, numpy and pandas from PyPI.
- Smoke test (`ml_smoke.py`, synthetic 20k rows x 20 features, 16k train / 4k test), loaded machine:
  - torch MLP 2x128 ReLU, 20 epochs, batch 256: 199.4 s, test RMSE 0.1547.
  - sklearn MLPRegressor (128,128), 20 iters: 105.6 s, test R2 0.9809.
  - xgboost 300 trees depth 6: 166.3 s, test R2 0.9456.
  - lightgbm 300 trees: still running when this note was written; no result recorded.
  - Note: the first smoke run (pid bympdiikz) was stopped by the coordinator; the rerun is the one logged here.
  - These timings are dominated by oversubscription (load average about 10-15 on 4 cores); they say nothing reliable about speed.
- PySR: `pip install pysr` succeeded; `import pysr` fails with `urllib.error.URLError: <urlopen error Tunnel connection failed: 403 Forbidden (agent proxy: no rule or network setting allows this host)>` because it tries to fetch Julia. `which julia` returns nothing. `install.julialang.org`, `pkg.julialang.org`, `julialang-s3.julialang.org` all return 403.
- Disk: venv `ml` 1.7 GB before CUDA deps (torch-no-deps stage) and grew with the full torch install; check `du` before planning.

### Inferences
- For tabular invariant regression, use xgboost/lightgbm or sklearn; torch is only needed for neural nets, and on this container an MLP is slow compared with the GPU runs planned on Kaggle/Colab.
- Symbolic regression with PySR is not available here. A pure-Python alternative (gplearn) was not tested.

### Gaps
- Clean CPU timings for torch/xgboost/lightgbm on a quiet machine.
- lightgbm smoke result (job still running at write time; re-run `ml_smoke.py` on a quiet machine).
- Symbolic regression alternative not installed or tested.

---

## Q8. Public knot datasets reachable from here

### Takeaway
Reachable offline and via pip: KnotInfo (inside `database_knotinfo`, 12,967 rows) and the SnapPy census objects (CensusKnots 3116, HTLinkExteriors 433,804 entries, Rolfsen/Hoste-Thistlethwaite names via spherogram). Not reachable: knotinfo.math.indiana.edu, katlas.org, zenodo.org, huggingface.co. GitHub clones work for some repos (SnapPy, 85 MB shallow); one test repo clone failed.

### Cited Findings
- KnotInfo via pip: `database_knotinfo` 2026.11.2 ships `csv_data/` and exposes `link_list()` (knots and links; `proper_links=True` for LinkInfo). Licence: the package is GPL-2.0-or-later (stated in its `__init__.py` header). KnotInfo data attribution per its docstring (Livingston and Moore; agreement noted).
- SnapPy census objects: installed with snappy 3.3.2 (no separate download).
- `git clone --depth 1` of `https://github.com/3-manifolds/SnapPy` into the scratchpad worked (85 MB working tree with `GIT_LFS_SKIP_SMUDGE=1`).
- `git clone https://github.com/drorbn/KnotTheory_` failed: `fatal: could not read Username for 'https://github.com': terminal prompts disabled`. Probably a wrong repo name or private repo; not investigated further.
- Curl to `zenodo.org`, `katlas.org`, `huggingface.co`, `www.math.uni-bielefeld.de` returned `000` (no connection). `knotinfo.math.indiana.edu` was rejected by the proxy (HTTP 403).
- Sizes: not measured.

### Inferences
- For a workshop paper, KnotInfo (via pip) plus SnapPy censuses cover the standard benchmark sets. The Knot Atlas data is not reachable.

### Gaps
- Dataset licences beyond KnotInfo/GPL and SnapPy's own licence: not checked.
- Zenodo/HF dataset sizes and licences: unreachable.

---

## Q9. Minimal reproducible table script

### Takeaway
`knot_table.py` generates distinct hyperbolic knots from random braid closures and writes invariants (diagram crossings, Seifert signature, volume, Chern-Simons, meridian and longitude translations, cusp area, isometry signature, mirror isometry signature, amphichiral flag, Jones via Regina, determinant). Injectivity radius is NOT included because SnapPy 3.3.2 has no such method. A test run produced 200 knots; a 2000-knot run did not finish.

### Cited Findings
- Script: `/home/user/authentic-idiocy-v2/scratch_scripts/knot_env_checks/knot_table.py` (usage `python knot_table.py TARGET OUT_CSV --procs 4 --seed S --strands 3 5 --len 12 24`). Test output: `/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/data/test200.csv` (200 rows, 83 KB; header verified).
- Timing: 200 knots, 4 procs, 87 s wall, under load (2.3 knots/s total).
- Validation helper: `validate_invariants.py` (KnotInfo cross-check), `convention_test2.py` (braid calibration), `bench2.py` (throughput), `khoca_probe.py`, `ml_smoke.py`.

### Inferences
- The table script is a starting point; for the paper, add a minimal-crossing-number source (census lookup) and a mirror-aware class key.

### Gaps
- Injectivity radius column: not implemented (no SnapPy method found).
- No clean 2000-knot run or timing.

---

## Practical recommendations (from the tests above)
1. Use one venv per project: `snappy`, `spherogram`, `regina`, `database_knotinfo`, `knot_floer_homology`, `snappy_15_knots`; add `khoca` + `py` only if Khovanov is needed.
2. Do not call `Link.jones_polynomial()`, `signature()`, `alexander_polynomial()`, `determinant()` on Spherogram without Sage. Use Regina (Jones, Alexander, with `+1` PD labels) and the Seifert matrix (signature, determinant).
3. Do not use `random_link(n)` for crossing-number-n datasets; use braid closures and check the knot permutation.
4. Dedupe and identify with `snappy.Manifold.isometry_signature()` after `canonize()`; catch `RuntimeError` (SnapPea canonical triangulation failure) and `ValueError` (Chern-Simons degenerate shapes).
5. Match against KnotInfo only by braid word or isometry signature, not by name; expect 6 name mismatches in 10_xxx.
6. Calibrate the signature sign against a KnotInfo braid closure before comparing (sign flip observed in 170/170 cases).

## Resources I could not access
- **Julia** (needed by PySR for symbolic regression): `install.julialang.org`, `pkg.julialang.org`, `julialang-s3.julialang.org` all refused by the agent proxy (HTTP 403). Why it matters: PySR cannot run here. Where it lives: julialang.org. User could fetch: a Julia binary tarball and the Julia package registry snapshot, or install PySR on Kaggle/Colab where Julia may be installable.
- **PyTorch CPU wheel index** `download.pytorch.org/whl/cpu`: refused (HTTP 403). Why it matters: the CPU-only torch wheel is ~200 MB instead of the multi-GB CUDA stack. User could fetch: the CPU wheel `torch-*+cpu-cp313-*.whl` and place it in a local folder.
- **KnotInfo website** `knotinfo.math.indiana.edu`: refused (HTTP 403). Why it matters: the pip package data is version 2026.11.2 and was used, but the website's current table and its citation were not checked. User could fetch: the KnotInfo CSV from the website.
- **Knot Atlas** `katlas.org`: no connection (000). Why it matters: the name-mismatched entries (10_83, 10_86, 10_162-10_165) need an independent reference. User could fetch: Knot Atlas pages for those knots.
- **Zenodo** `zenodo.org` and **Hugging Face** `huggingface.co`: no connection (000) / refused. Why it matters: any published knot datasets from papers live there and were not reachable. User could fetch: the dataset archives from those hosts.
- **Sage** (needed for Spherogram's Sage-only invariants and for HOMFLY/knot-group methods): not installed; not tested.
- **pyknotid and topoly invariant APIs**: installed but not exercised; functions not verified.
- **GitHub repo** `drorbn/KnotTheory_`: clone failed (`could not read Username`). Why it matters: a Knot Atlas-like reference source. User could fetch: a local copy.
- **Machine time**: the quiet-machine re-benchmark (per the coordinator's note) was not possible within this task. All "(loaded)" numbers must be re-timed.
