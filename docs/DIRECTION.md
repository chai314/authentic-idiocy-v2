# DIRECTION: Authentic Idiocy v2

15 Nov 2026. This supersedes `Plan_B_MVA_Authentic_Idiocy_v2.md`, `Architecture_and_Design.md`, `Coding_Plan_and_Visualization.md` and the pick in `FABLE_REVIEW.md` wherever they disagree. Those remain useful as reference only.

## 1. Verdict

Keep Brokman et al. (ICLR 2025) as the paper, but change what the project is: **reproduce the detector faithfully, test five of its published claims on the eight GenImage generators against the paper's own per-generator table, and answer four small questions, one of which is a detector the applicant trains himself and ships in the app.** The variance-reduction "contribution" is demoted to one small question, and the publication plan is dropped as a dependency. This beats the alternatives for an MSML CV because every bullet is a claim checked against a published number: the paper prints per-generator AUCs (its Table 3), has a one-file public reference to check parity against, has no independent reproduction, and was left out of the June 2026 audit of training-free detectors (arXiv 2606.20488). The trained model is not a bolt-on: the paper's second headline claim is few-shot, and its own motivation ("zero-shot avoids retraining") is exactly a trained-versus-training-free comparison. A linear-probe-only project (option 1) is too thin, a pure ablation study (option 2) leaves the "off-the-shelf" worry unanswered, and "both" without a spine is two half-projects. This plan is "both" with one spine: the paper's claims.

Two facts found while deciding shape the plan:

1. **The official script does not compute what the earlier docs assumed.** It VAE-decodes the *predicted noise* and the *injected spherical noise* to 512-px images, embeds both and the original image with CLIP ViT-L/14, and sets `bias = cos(CLIP(x0), CLIP(dec(eps_hat)))`, `kappa = cos(CLIP(dec(eps_hat)), CLIP(dec(u)))`, `D = ‖CLIP(dec(eps_hat))‖`, then `C = 1 + (√512·mean(bias) − mean(D) + mean(kappa)) / (√512 + 2)`. Defaults: `num_noise = 8`, `time_frac = 0.01` (t = 10), latents from `latent_dist.sample()`, LLaVA-1.5-7B captions, resize to 515 then centre-crop 512. The existing `manifold.py` (latent space, different terms) is therefore a variant, not the method. With weights √512 : 1 : 1, the "curvature" term almost certainly contributes little to C. That is a question worth asking (Q2). I read this from a machine summary of the script; the implementer must confirm it line by line in ticket T3.
2. **The paper's own table undercuts its mechanism.** The detector is built on SD v1.4, yet it reports 0.78 on SD v1.4 images and 0.63 on Midjourney, against 0.97 on ProGAN and 0.95 on GLIDE. RIGID is reported at 0.99 on Midjourney and 0.05 on GLIDE. An AUC of 0.05 is a near-perfect detector with the sign flipped, which points to image size, format or smoothness, not learned-manifold geometry. Testing that is cheap (Q1, C4).

**Timing.** The CMU SCS master's final deadline appears to be 9 Dec 2026 (verify on the MLD page; one snippet said 15 Jan). Tickets T0–T4 are ordered so that real, defensible numbers exist by 6 Dec. Everything after that strengthens later applications and interviews.

## 2. Papers and the claims to validate

**Primary:** Brokman, Giloni, Hofman, Vainshtein, Kojima, Gilboa. *Manifold Induced Biases for Zero-shot and Few-shot Detection of Generated Images.* ICLR 2025, arXiv 2504.15470.
**Baselines that carry a claim of their own:** RIGID (He, Chen, Ho, arXiv 2405.20112); UnivFD (Ojha, Li, Lee, CVPR 2023) for the trained detector.
**Method references:** Grommelt et al., *Fake or JPEG?* (arXiv 2403.17608); Zhou & Wang, *How Fragile Are Training-Free AI-Generated Image Detectors?* (arXiv 2606.20488); Cozzolino et al. 2024 (CLIP few-shot detector, the paper's few-shot base).

Test bed for every claim: Tiny-GenImage (`TheKernel01/Tiny-GenImage`, 28k train / 7k validation, CC BY-NC-SA). Generators: ADM, BigGAN, GLIDE, Midjourney, SD1.4, SD1.5, VQDM, Wukong. Fixed manifests from the validation split: 500 calibration reals, a dev set of 50 fakes per generator plus 400 reals (orientation and hyperparameters only), and a test set of 250 fakes per generator plus 2,000 reals. Per-generator counts are not on the dataset card; check them in T0 and shrink to what exists. Every AUC carries a bootstrap 95% CI. At 250 vs 2,000 the half-width is about ±0.03.

Reference numbers below are the paper's Table 3 and Table 2 as extracted from the arXiv HTML by a summariser. **Verify each against the PDF before quoting.** The paper's GLIDE rows come from the UnivFD set, not GenImage, so GLIDE is an approximate comparison.

| # | Claim in the paper | Tested on | Confirmed if | Refuted if |
|---|---|---|---|---|
| C1 | The zero-shot criterion detects generated images across generators. Table 3: ADM 0.68, BigGAN 0.86, GLIDE ≈0.95, Midjourney 0.63, SD1.4 0.78, SD1.5 0.80, VQDM 0.87, Wukong 0.79 (mean of these eight ≈ 0.80). | SD v1.4 UNet + VAE, CLIP ViT-L/14, s = 16, BLIP captions, 4,000 test images, raw files (as the paper appears to use) | Mean within ±0.05 of 0.80 and Spearman rank correlation with the paper's eight values ≥ 0.6 | Mean below 0.70, or ranking uncorrelated |
| C2 | It beats training-free baselines on average (RIGID 0.439 over 20 generators; ≈0.69 on these eight, with 0.95–0.99 on Midjourney/SD/Wukong and ≈0.05 on GLIDE). | RIGID with DINOv2 ViT-L/14, λ = 0.05, same 4,000 images, score direction fixed in advance | Criterion's mean AUC exceeds RIGID's with a paired-bootstrap CI excluding 0, and RIGID's per-generator pattern (high on SD family, inverted on GLIDE) reappears | RIGID wins on average once direction is chosen on the dev set, or the inversion disappears under format control (then the paper's baseline number is a preprocessing artefact) |
| C3 | The Monte Carlo budget barely matters: AUC 0.828 at s = 4, 0.835 at s = 64. | 800 test images, s = 32 stored per perturbation, AUC recomputed on prefixes s ∈ {1, 2, 4, 8, 16, 32} | AUC(32) − AUC(4) ≤ 0.02 and the CI contains the paper's 0.005 | Gap larger than 0.03 |
| C4 | The signal comes from the diffusion model's learned score ("generated images sit at stable maxima of the learned log-density"). | Same 800 images, s = 8, with the UNet output replaced by (a) zeros, (b) the injected noise itself, (c) a randomly initialised UNet | AUC falls to below 0.60 in all three | Any null model keeps at least half of (AUC − 0.5). Then the detector is mostly VAE + CLIP, and that is the headline finding |
| C5 | Robust to corruption: JPEG costs about 4.5 points (0.835 → 0.79), Gaussian blur k = 3 about 1.3. | 800 images, corruption applied to both classes: JPEG q ∈ {90, 75, 50}, blur k = 3, 0.5× downscale. All detectors. | Drop ≤ 0.06 at JPEG q75 and ≤ 0.03 for blur | Drop > 0.10 at q75, or a per-generator sign flip |
| C6 | Few-shot: adding the zero-shot score to a CLIP few-shot detector in a mixture of experts (random forest, 1,000 labelled samples) improves it. | CLIP ViT-L/14 features; few-shot detector = linear classifier on n shots; fusion = random forest on [C, few-shot score]; evaluated in-distribution (paper's protocol) and leave-one-generator-out | Fused AUC exceeds few-shot-alone, paired-bootstrap CI excluding 0, in the paper's protocol | No gain in the paper's protocol. A gain in-distribution that vanishes leave-one-generator-out is reported as a limit of the claim |

A parity gate comes before all of these (T3): on about 50 images with fixed prompts and matched seeds, the reimplementation agrees with the official script, run from a separate, uncommitted clone, to within three Monte Carlo standard errors per image and Pearson r ≥ 0.98 across images. No manifold number is quoted before this passes.

Dropped from the paper's claim list: the base-model swap (SD2-base, Kandinsky), the α grid, and the 20-generator scale. They cost GPU time and teach little. SD2-base is a stretch item if its weights are still hosted.

## 3. The four small questions

**Q1. How much of each detector's AUC is file format and image size rather than content?**
Experiment: (i) a "detector" that never looks at pixels: logistic regression on width, height, file format and bytes per pixel, fitted on the dev set. (ii) Every detector under three regimes: raw files; unified JPEG q96 (existing `format_bias_control`); unified JPEG q96 plus resolution matching (all images brought to a common 256-px short side). Falsifiable statement: "moving from raw to fully controlled changes no per-generator AUC by more than 0.05 for any detector." Cost: mostly CPU. This is the first result of the project and can be run in week one.

**Q2. Which term carries the signal, and are the paper's fixed weights (√512 : 1 : 1) any good?**
Experiment, all from stored per-perturbation terms on CPU: AUC of bias, D and kappa alone; each term's share of Var(C); AUC with each term deleted; a three-weight logistic regression fitted on 100 dev images against the fixed weights. Also run the existing latent-space variant as a fourth comparison. Falsifiable statement: "kappa alone reaches AUC > 0.60 and deleting it changes AUC by more than 0.01." If false, the "curvature" in the title is not doing the work.

**Q3. Can the cost of the Monte Carlo average be predicted from two variances?**
This is the applicant's own mathematics (MA323). He derives: (a) with B the between-image and W the within-image variance of the per-perturbation score, AUC(s) = Φ(Δ/√(B + W/s)) under a binormal model; (b) antithetic pairs cut the variance exactly when the odd part of the integrand in u dominates, with ratio 2·Var_even / (Var_even + Var_odd). Experiment: measure B, W and the odd/even split on 800 images at s = 32 (i.i.d. and antithetic; the samplers already exist and are tested), then compare predicted and measured AUC(s) and variance ratio. Falsifiable statement: "the measured AUC(s) curve lies inside the CI of the binormal prediction, and the measured antithetic variance ratio matches the odd/even prediction within 10%." Orthogonal sampling gets a 200-image, one-hour confirmation of the (s−1)/(d−1) ≈ 0.1% prediction and nothing more. Expected answer: the budget barely matters, and he can say why in two lines. That is a complete answer, not a null result.

**Q4. How many labelled fakes from one generator does a trained detector need to beat the zero-shot criterion on generators it has never seen, and does fine-tuning the backbone help or hurt there?**
Experiment: train on SD1.4 fakes plus reals only (the GenImage protocol), with n ∈ {8, 32, 128, 512, all} fakes × 5 seeds; test on the other seven generators. Two models: the frozen-feature probe and the LoRA fine-tune of section 4. Falsifiable statements: "there is an n below which the zero-shot criterion wins on unseen generators" (the paper's motivation), and "the fine-tuned backbone has lower mean AUC on unseen generators than the frozen probe" (the central claim of Ojha et al.). Either outcome is a clean sentence on the CV.

## 4. The trained component

Yes, one trained detector, in two stages. It is his model, with his training runs and exported weights.

- **Backbone:** `openai/clip-vit-large-patch14` image tower (the same weights the manifold criterion already loads).
- **Stage A, probe:** logistic regression on L2-normalised 768-d image embeddings. Features extracted once on the T4, training in seconds on CPU. This serves Q4's learning curve and C6's few-shot detector.
- **Stage B, fine-tune:** LoRA (rank 8 on the query and value projections of all 24 blocks) plus a linear head, trained end to end. AdamW, lr 1e-4, 5 epochs, batch 32, fp16, 3 seeds. Augmentation before the model sees anything: unified JPEG with random quality 60–100, random-resized-crop to 224, horizontal flip. Roughly 25 minutes per run on a T4 at the SD1.4-only data size.
- **Two trained artefacts, reported separately and never mixed:**
  - `sd14-only`: the experimental model for Q4. Trained on SD1.4 fakes and reals from the Tiny-GenImage train split.
  - `all8`: the app model. Trained on all eight generators' train split. Its numbers on those eight generators are in-distribution and labelled as such; its honest test is the modern holdout (T9).
- **Export:** LoRA adapter + head as safetensors on the Hugging Face Hub (`chai314/authentic-idiocy-v2-detector`), with a model card holding the training config, the per-generator table and the holdout result. Training curves and configs committed under `runs/`.

What to say when asked "did you just use an off-the-shelf model?": the zero-shot detectors are off-the-shelf by design, because that is the claim under test. The model the app defaults to is one he trained, and the project measures when training beats not training.

## 5. The app

Keep one Gradio app. Cut the second app, the legacy CIFAKE tab, the design-token system and dark theme from the old spec.

- **Input:** upload or URL. Images are processed in memory and never stored.
- **Three detectors side by side:** his trained detector (CPU), RIGID (CPU), manifold criterion (GPU; hidden with a one-line explanation when no GPU is present).
- **Per detector it shows:** where this image's score falls on that detector's real-photo calibration histogram; flagged or not at a 5% false-positive rate set on real photos only; and that detector's **track record**, a small table of its measured AUC and TPR at 5% FPR per generator and on the modern holdout, read from the committed results. For the manifold tab, also the three term means.
- **No fused verdict** unless C6's fusion survives leave-one-generator-out. When detectors disagree, the app says so. A detector whose holdout AUC is below 0.70 is labelled "unreliable on recent generators" in its own panel.
- **Hosting:** a Hugging Face Space. Free-tier rules changed during 2026 (reports of free ZeroGPU hosting for up to two Spaces, and of the free CPU tier being withdrawn). Check the pricing page at T10. Fallback: the Colab notebook's share link plus a 30-second screen recording in the README.

## 6. Existing code: keep, change, delete

| File | Decision | What changes |
|---|---|---|
| `src/authidiocy/preprocess.py` | Keep, extend | Add named regimes `raw`, `jpeg96`, `jpeg96_res256`; add corruptions (JPEG q, blur k = 3, 0.5× downscale); add the official `resize(515) → centre-crop(512)` for parity mode. |
| `src/authidiocy/sphere.py` | Keep as is | i.i.d. and antithetic are used in Q3. Orthogonal samplers stay for the one-hour check; they are not a headline. |
| `src/authidiocy/detectors/rigid.py` | Keep, small changes | Default to `facebook/dinov2-large` on GPU (paper backbone), keep base for the CPU app. Add λ as a swept parameter on the dev set ({0.01, 0.05, 0.1}), because the 2026 audit shows the score direction depends on it. |
| `src/authidiocy/detectors/manifold.py` | **Rewrite the core** | New default `space="clip"`: VAE-decode `eps_hat / scaling_factor` and the spherical noise, CLIP-embed, terms `bias`, `kappa`, `D`, official aggregation. Options: `latent="sample"\|"mean"`, `unet_mode ∈ {real, zero, echo, random_init}` for C4, shared-noise caching (decode and embed the s noise images once per run; they do not depend on the image), per-perturbation terms always returned. Keep the current latent-space code as `space="latent"` for Q2. Rename `grad` to `D` and fix the docstring, which currently describes terms the paper's code does not compute. Check whether `get_image_features` is 768-d while the script hard-codes 512; replicate the script and note it. |
| `src/authidiocy/calibration.py` | Keep, fix one flaw | Orientation must not be set from the evaluation split (it is today, in `run_eval.py`). Fix it from the dev set or from the method's stated direction, record which, and report `max(AUC, 1 − AUC)` only in a clearly labelled "oracle direction" column. |
| `src/authidiocy/metrics.py` | Keep, extend | Add paired bootstrap for AUC differences, class-stratified resampling, TPR at 5% FPR with CI. |
| `scripts/run_eval.py` | Split into three | `make_manifests.py` (fixed image ids and file metadata, committed), `extract.py` (writes a score store: one parquet per detector config, resumable every 100 images for 12-hour sessions), `analyze.py` (every table and figure from the store, CPU only). |
| `app/gradio_app.py` | Keep the skeleton | Rebuild panels per section 5; add the trained detector and the track-record tables. |
| `notebooks/authentic_idiocy_v2.ipynb` | Keep, restructure | One section per ticket, each resumable, each ending by zipping its score store for download. |
| `tests/test_core.py` | Keep, extend | Add: aggregation equals the official formula on fixed inputs; `unet_mode` plumbing; probe save/load round trip; manifest determinism. |
| `README.md` | Rewrite after T4 | Lead with the results table, not the method description. Remove "Nothing is trained". |
| `pyproject.toml` | Keep | Add `peft`, `pyarrow`, `safetensors`; description no longer says "training-free". |
| New | Add | `detectors/probe.py`, `train/extract_features.py`, `train/train_probe.py`, `train/finetune_lora.py`, `scripts/parity_official.py`, `notes/` (his derivations), `runs/`, `results/`. |
| `.venv/`, `.pytest_cache/`, `*.egg-info/` | Do not commit | Add a `.gitignore`. |
| Not yet built from the old spec | Do not build | Second app, legacy tab, ONNX conversion, design tokens, figures F7 and F10, α grid, Chameleon, Community Forensics, LLaVA beyond T3/T4 subsets. |

## 7. Build order

Timing assumption: about 4 s per image for the CLIP-space criterion at s = 16 on a T4 with shared-noise caching. T3 measures the real figure; rescale the estimates if it differs. Kaggle's free quota is about 30 GPU-hours a week with 12-hour sessions, so no single ticket needs more than one session.

| # | Ticket | Output | T4 hours | By |
|---|---|---|---|---|
| T0 | Data, manifests, metadata-only baseline (Q1 part i) | Manifests committed; per-generator counts, sizes, formats; AUC of the no-pixels classifier | 0 (CPU on Kaggle) | 20 Nov |
| T1 | Score store + RIGID, three regimes, λ sweep on dev | C2 baseline half; Q1 for RIGID | 1 | 23 Nov |
| T2 | CLIP features for train pool, dev, test; probe; learning curve | Stage A weights; first Q4 curve | 1.5 | 26 Nov |
| T3 | Manifold criterion, paper-faithful, and parity against the official script (fixed prompts, about 50 images) | Parity plot; measured seconds per image; paper-to-code mapping note | 2 | 30 Nov |
| T4 | Main zero-shot run: 4,000 test + 500 calibration + dev, s = 16, BLIP captions, raw regime; then `jpeg96` regime on a 1,600-image subset | C1, C2, Q1 for the criterion | 8 | 5 Dec |
| | **Gate, 6 Dec:** parity passed, C1/C2 table exists. Freeze the "in progress" CV line with real numbers. If parity failed, the line reports RIGID, the probe and Q1 only. | | | |
| T5 | Null-model ablations on 800 images at s = 8; latent-space variant; per-term analysis | C4, Q2 | 4 | 20 Dec |
| T6 | Monte Carlo study: 800 images, s = 32, i.i.d. and antithetic; 200 images orthogonal. His derivation note. | C3, Q3 | 4 | 10 Jan |
| T7 | Robustness: five corruptions × 800 images, all detectors | C5 | 5 | 24 Jan |
| T8 | LoRA fine-tune (`sd14-only` × 3 seeds × learning curve; `all8`), export to the Hub, mixture-of-experts fusion | Q4, C6, trained weights | 4 | 7 Feb |
| T9 | Modern holdout: 1,000 fakes + 1,000 reals from a 2024–26 generator set (OpenFake or Synthbuster; check licence and availability), all detectors | The honest generalisation row for the app and the CV | 3 | 21 Feb |
| T10 | App rebuild and hosting | Live link or recording | 0 | 7 Mar |
| T11 | Write-up: 6–8 page report, README results table, his derivation notes | PDF in the repo | 0 | 31 Mar |
| Stretch | LLaVA-caption subset (400 images), SD2-base swap, AEROBLADE | Caption and base-model rows | 3 + 3 + 2 | after T11 |

Total: about 33 T4-hours without stretch items, spread over four months.

After T11, decide separately whether to submit to a workshop or TMLR. That decision is not part of this plan and must not delay anything above. If it is submitted, venue AI-use policies require disclosing that agents wrote code.

## 8. What the applicant does himself

1. The paper-to-code mapping note in T3: which line of the official script corresponds to which equation, and where they differ.
2. The Q3 derivations (binormal AUC(s); odd/even antithetic result), written before the T6 numbers exist.
3. Reading every results table and writing the one-paragraph interpretation of each claim.
4. Tweedie's formula and the sphere-sampling facts from the old plan's section 7, as viva preparation.
5. Launching the Kaggle runs and the training runs, and choosing the fine-tune hyperparameters from the dev set.

## 9. CV entry once done

> **Zero-shot vs trained AI-image detection: reproducing and stress-testing Brokman et al. (ICLR 2025)** | Independent project | 2026–27 | GitHub / App / Report
> - Reimplemented a diffusion-based zero-shot detector (SD v1.4 + CLIP), matching the official code on [n] images (r = [r]); reproduced [k] of 5 tested claims on 8 GenImage generators: mean AUC [X ± CI] against [0.80] reported, and [Y]% of the signal [survives / vanishes] when the diffusion model is replaced by a null model.
> - Showed that file format and resolution alone give AUC [M] on the benchmark; under format control RIGID's reported failure on GLIDE [persists / disappears]. Predicted the detector's AUC-versus-samples curve from two measured variances (error [E]).
> - Trained a LoRA-fine-tuned CLIP ViT-L/14 detector on one generator: it overtakes the zero-shot method on 7 unseen generators at n ≥ [N] labelled fakes, reaches AUC [Z ± CI] on a 2024–26 holdout, and serves the live demo.

In-progress version for 6 Dec (only what exists by then):

> **Zero-shot vs trained AI-image detection: reproducing Brokman et al. (ICLR 2025)** | in progress | GitHub
> - Reimplemented the detector with per-image parity to the official code; mean AUC [X ± CI] on 8 GenImage generators against [0.80] reported, with RIGID at [R] and a CLIP linear probe trained on SD v1.4 only at [P] on unseen generators.

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Parity with the official script fails (LLaVA captions, fp16 noise, undocumented preprocessing). | Use fixed prompts through the script's `prompts_list` argument so captioning drops out; compare term by term. If a gap remains after two sessions, report both implementations side by side and treat the discrepancy as a finding. |
| C1 does not reproduce on Tiny-GenImage. | That is a result. Check raw against controlled regimes first (Q1), then report. The project does not depend on the paper being right. |
| Tiny-GenImage has too few images per generator, or its files were already re-encoded (which would hide the format bias). | T0 reveals this on day one. Fall back to a seeded sample of GenImage proper for the test set, or state that Q1's format part is untestable on this copy and keep the resolution part. |
| The reference numbers in section 2 were mis-extracted. | Verify against the PDF in T0. Thresholds in the table are relative to the paper's numbers and move with them. |
| Runs take longer than estimated on a T4. | Halve s to 8 (the official default; the paper reports a 0.006 AUC cost) before cutting images. |
| Nothing is ready by 6 Dec. | The CV keeps the v1 entry with one honest line: "v2 in progress: reproduction of Brokman et al. (ICLR 2025)". Do not quote provisional numbers. |
| The fine-tuned model generalises worse than the frozen probe. | That confirms Ojha et al. and is reported as such. The app serves whichever does better on the holdout. |
| All detectors do poorly on the 2024–26 holdout. | Report it; the app's track-record table says so on screen. A demo that states its own error rate is stronger than one that hides it. |
| SD v1.4 or other weights leave the Hub. | Pin revisions now and cache them in a private Kaggle dataset. |
| The modern holdout set is unavailable or its licence forbids the use. | Generate 500 images each from two open recent models on the T4 with COCO captions (about 3 GPU-hours) and pair with COCO reals. |
| Scope creep. | The claim table and the four questions are the scope. Anything else waits until T11 is done. |

## 11. Sources checked today

- Paper: https://arxiv.org/abs/2504.15470 and https://arxiv.org/html/2504.15470v1
- Official script: https://github.com/JonathanBrok/Manifold-Induced-Biases-for-Zero-shot-and-Few-shot-Detection-of-Generated-Images
- Training-free detector audit (June 2026): https://arxiv.org/abs/2606.20488
- RIGID: https://arxiv.org/abs/2405.20112
- Tiny-GenImage: https://huggingface.co/datasets/TheKernel01/Tiny-GenImage
- CMU SCS graduate admissions (deadline to verify): https://www.cs.cmu.edu/education/graduate-admissions
- ZeroGPU documentation (hosting rules to verify): https://huggingface.co/docs/hub/spaces-zerogpu

Not verified: the paper's Table 2/3 numbers against the PDF; the official script's details beyond a machine summary; Tiny-GenImage per-generator counts and file formats; the CMU MSML deadline; current Hugging Face free-tier rules; availability and licence of OpenFake and Synthbuster. Nothing has been run; every expected outcome above is a hypothesis.
