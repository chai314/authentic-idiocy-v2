# Audit before going live (2026-11-25)

Read-only audit of commit 1a16d7e: code, results and release readiness. Numbers were recomputed
from `results/scores/`, `manifests/` and cached features, not copied from the README.

**Verdict: not ready.** The core engineering and the stored numbers hold up. Several README
conclusions do not, and the app's default detector is not safe on ordinary photos.

## What holds up

- Headline AUCs recompute exactly (0.7387 / 0.8506 / 0.9780). 29 tests pass. CI is green and
  `results/summary.md` reproduces.
- No duplicate ids or hashes in `main.csv`; no exact train/test overlap (by sha1).
- Every manifold score direction came from dev and is +1, the paper's direction: no null model
  won by flipping its sign.
- The paper's Table 3 as transcribed: its 22 rows average to 0.8350 / 0.4392, exactly the
  paper's printed averages.
- **The null-model result survives format control, for the zero UNet.** e0 = CLIP(VAE.decode(0))
  was recovered from the stored scores (held-out corr 0.9997, norm 1.002), so this is an
  indirect check and not a new GPU run:

  | Regime (420 test images) | Real | Zero UNet | Zero − real |
  |---|---|---|---|
  | jpeg96 | 0.735 | 0.773 | +0.038 [0.013, 0.063] |
  | jpeg96_res256 | 0.743 | 0.785 | +0.042 [0.017, 0.066] |

  On the full 3,750-image test set the zero UNet gets 0.763 [0.748, 0.777] at jpeg96.

## Blockers

**B1. The app's default detector flags real photos.** `probe-all8` at its "5% FPR" threshold
flags 35% of OpenFake reals: 6% at ≤640 px, 90% at ≥1024 px (n = 340). AUC against large reals
is 0.51. Part of the cause is the 512-px centre crop: without it (subsample, threshold still
from jpeg96) FPR on large reals falls from 0.90 to 0.63 and AUC rises from 0.50 to 0.74. RIGID
base also flags 33% of large reals. The app says "about 1 in 20". The sub-threshold verdict
"Consistent with real photos" has the same problem.
*Fix:* resize before cropping, recalibrate on varied large photos, retrain the probe with large
reals, report FPR by size. Until then, show a warning for images above 640 px.

**B2. The holdout headline is confounded by image size.** 62% of holdout reals are ≤640 px and
the fakes are mostly ≥1024 px. Aspect ratio alone gets AUC 0.86, log pixels 0.74.

| Detector | vs small reals | vs large reals | README (pooled) |
|---|---|---|---|
| probe jpeg96 | 0.973 | 0.511 | 0.814 |
| RIGID-L raw | 0.894 | 0.536 | 0.774 |
| RIGID-B jpeg96 | 0.858 | 0.522 | 0.745 |
| manifold raw | 0.259 | 0.401 | 0.310 |

Image size alone (log pixels) separates the *small* reals from the fakes at AUC 0.9999, so the
"good" small-real column is no evidence of detecting AI content either. "The probe is best
there" holds only for the mixture. The manifold inversion holds in both
strata. Detectors also ran in different regimes (raw vs jpeg96). 9 holdout reals are in the
train pool (removing them: 0.8139 → 0.8124). Some generators are tiny (nano-banana-pro n = 9).

**B3. C6 is wrong.** The raw probe-1k score gets 0.9435. The "few-shot" baseline put that one
score through a random forest, which lowered it to 0.928; "fused" (0.934) is below the raw
probe. Logistic fusion: 0.944 (+0.0006 [−0.0003, 0.0015] over the raw probe). No gain. The protocol also used about 3,000 fusion
labels where the paper used 1,000. *Fix:* compare with the raw score and drop the claim.

**B4. The parity explanation is wrong.** With 3 repeats and no real difference, mean |t| ≈ 1.0
and 96% of images fall within 3 SE (simulated). We see 1.83 and 78% for C, 2.05 for bias. There
is a real per-image difference (SD 0.005, about 5% of the between-image SD), unexplained and
not systematic. It is 50 images (46 + 4), not 54; F7 says the same. The pre-registered gate
failed, and the plan said to quote no manifold number before it passed.

**B5. The AI-use statement is not true as written** (drafted by Claude). It says the applicant
chose the claims and questions, wrote the interpretation and derivations, and checked every
number. The plan was written by a model, the README interpretation was written by Claude, and
the derivations are not written. *Fix:* the applicant rewrites it to say what they did.

**B6. Release.** No LICENSE file although the README says MIT. The old commits with the email
address are still fetchable by hash. The weights inherit the CC BY-NC-SA data terms: say so.

## Important

**I1. Sample sizes are overstated.** Ablation AUCs use 420 test images; README, F2 and F5 say
840 (that is dev + test). Monte Carlo: 210 test images (README/F8: 420); orthogonal: 112. The
plan promised 800.

**I2. The C4 wording is too strong.**
- "Reduces exactly" is true only up to a small noise term (zero-UNet kappa std 0.003, D std 0).
- r² = 0.76 is variance of *scores*, not of detection ability.
- One random-init seed, raw files only, so +0.066 is untested under format control.
- Echo (+0.012 [−0.002, 0.026]) matches the real UNet; it does not beat it.
- The gains come mostly from ADM and Midjourney.
- On a balanced holdout subsample (500) zero-bias gets 0.484 and the real criterion 0.356,
  though they correlate at 0.87: the mechanism does not explain the inversion.

**I3. RIGID may not match the paper's.** Our per-generator RIGID ranks oppositely to the
paper's (Spearman −0.79, n = 7). There is no parity check against official RIGID code. The
paper's GLIDE rows come from a different test set (the plan says UnivFD; the paper text does not
confirm it), so "0.05 does not reproduce" is not a fair comparison. Same caveat for C1's GLIDE.

**I4. C1 ranking is weak evidence:** Spearman 0.75, n = 7, p = 0.052.

**I5. C3, C5 and Q3 have little power.** CIs are about ±0.05 to ±0.07. "Binormal inside the CI"
is in-sample and nearly guaranteed. Single-direction noise is only 1.8–2.1% of the
between-image variance, so any s gives the same AUC.
Q3's predicted and measured ratios share the same data; per-image ratios range 0.27–2.29. The
pre-registered 10% tolerance was dropped from the README and should be restored.

**I6. Q4 omits and mixes.** Zero-shot lines are raw and the probe is jpeg96 (RIGID is 0.861 at
jpeg96, not 0.87). LoRA at full data (unseen mean 0.759 over 3 seeds) equals the probe (0.764),
and LoRA-all7 beats the probe in distribution (0.991 vs 0.978); neither is reported. Small-n
LoRA has one seed and as few as 10 optimiser steps, so "LoRA is worse at small n" may only be
undertraining. "all8" has seven generators.

**I7. Format control is partial.** At jpeg96 reals are JPEG-compressed twice and fakes once,
and sizes still differ. Say "reduces", not "removes".

**I8. An unfinished store is published.** `manifold-clip_iid_s8_empty__jpeg96__sub30` has 120 of
210 test fakes (killed by a timeout) and is in `summary.md`.

**I9. The README TL;DR mixes test sets** (0.74 full vs 0.83 ablation) and says "most of its
signal".

## Code

| # | Where | Problem | Fix |
|---|---|---|---|
| K1 | `detectors/trained.py:81` | LoRA head loads on plain CLIP when the adapter is missing, silently | Raise; commit adapters (3.1 MB each) |
| K2 | `app/gradio_app.py` `fetch_url` | Server fetches any URL, including internal ones (SSRF); fine locally, not when hosted | Block private addresses and redirects, or drop URL input |
| K3 | `app/gradio_app.py` `ABOUT` | States the paper's theory as fact; says every image is cropped and re-encoded (the manifold panel uses raw) | Reword |
| K4 | `analyze.py` `cmd_eval` | Exceptions are printed and swallowed, so CI can pass with missing tables | Exit non-zero |
| K5 | `ci.yml` | The reproducibility diff is non-blocking and covers one file | Make it block; compare all tables |
| K6 | `extract.py` | Seeds restart on resume (holdout: 1,344 distinct of 1,994) | Derive the seed from the image id |
| K7 | `pyproject.toml` | No pinned versions | Commit a lock file |
| K8 | `notebooks/` | Uses SD14 (absent) and s = 16; README says it runs the same steps | Update or delete |
| K9 | `docs/ai2_architecture.png`, `summary.md`, `analyze.py` | Old architecture; "UNVERIFIED" label | Delete or update |
| K10 | `.claude/launch.json` | Stray file, untested | Delete or ignore |

Lint: 71 ruff findings, mostly style.

## Proposed order

1. Text only, no compute (B3–B6, I1–I6, I8–I9, K3, K9, K10): README, figures, LICENSE.
2. Code (K1, K2, K4–K8) with tests.
3. Probe and holdout (B1, B2): resize-first regime, new calibration, size-matched holdout.
4. Optional GPU: random-init UNet with 3+ seeds under jpeg96, and RIGID parity.
5. Owner rewrites the AI-use statement. Delete and recreate the repo, push, make it public.
