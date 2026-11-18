# Reference numbers: Brokman et al., "Manifold Induced Biases for Zero-shot and Few-shot Detection of Generated Images" (ICLR 2025, arXiv 2504.15470)

Source for all values below: https://arxiv.org/html/2504.15470v1 (read via WebFetch summary, not verified against raw HTML or the PDF). Values were read from a summarizing model's output, so re-check the table cells against the paper before citing them.

## 1. Zero-shot results

### Table 1 (main text): Zero-shot detection comparison

Source: https://arxiv.org/html/2504.15470v1, Table 1 "Zero-shot detection comparison (AUC, AP, Accuracy, Top-10 accuracy)". Dataset: aggregated CNNSpot, Universal Fake Detect, and GenImage, about 200K test images from 20 generators. Real calibration set: 1K images.

| Method | AUC | AP | Accuracy | Top-10 Acc. (RIGID col.) | Top-10 Acc. (AEROBLADE col.) | Top-10 Acc. (Ours col.) |
|---|---|---|---|---|---|---|
| RIGID | 0.439 | 0.519 | 0.555 | 0.666 | 0.569 | 0.482 |
| AEROBLADE | 0.444 | 0.492 | 0.464 | 0.492 | 0.565 | 0.438 |
| Ours | 0.835 | 0.832 | 0.741 | 0.678 | 0.739 | 0.839 |

### Appendix G.4, Table 3: Per-generator AUC (and other metrics)

Source: https://arxiv.org/html/2504.15470v1, Appendix G.4, Table 3 "Performance metrics across different models and methods." Only the AUC columns are listed here. The column order (RIGID, AEROBLADE, Ours) is inferred from the grouping, not directly confirmed. Generator labels are as written in the table.

| Generator (table label) | RIGID | AEROBLADE | Ours |
|---|---|---|---|
| ADM | 0.5715 | 0.5079 | 0.6811 |
| BigGan | 0.5300 | 0.5932 | 0.8575 |
| CRN | 0.0945 | 0.1875 | 0.8637 |
| CycleGan | 0.3760 | 0.5911 | 0.9013 |
| DALL-E | 0.4951 | 0.3852 | 0.8660 |
| GauGan | 0.3181 | 0.6212 | 0.9770 |
| Glide 100 10 | 0.0484 | 0.0588 | 0.9534 |
| Glide 100 27 | 0.0662 | 0.1017 | 0.9462 |
| Glide 50 27 | 0.0471 | 0.0754 | 0.9588 |
| Guided | 0.3513 | 0.5590 | 0.8540 |
| IMLE | 0.0502 | 0.2310 | 0.8699 |
| LDM 100 | 0.3241 | 0.4489 | 0.8781 |
| LDM 200 | 0.3284 | 0.4587 | 0.8758 |
| Midjourney | 0.9890 | 0.3808 | 0.6278 |
| SAN | 0.3516 | 0.3985 | 0.6131 |
| SD v1.4 | 0.9555 | 0.5747 | 0.7818 |
| SD v1.5 | 0.9543 | 0.6027 | 0.7955 |
| Stylegan | 0.5932 | 0.6496 | 0.7225 |
| Stylegan2 | 0.4641 | 0.7125 | 0.7100 |
| ProGan | 0.3216 | 0.5493 | 0.9689 |
| VDQM | 0.4852 | 0.5486 | 0.8744 |
| Wukong | 0.9471 | 0.5502 | 0.7935 |
| **Average** | **0.4392** | **0.4448** | **0.8350** |

Notes on this table:
- The dataset for these rows is not stated in the extracted text. It is presumably the same aggregate benchmark as Table 1, but that is inferred.
- Table 3 gives "VDQM" (not VQDM) and three Glide variants. It is not labeled GenImage or UnivFD.
- Average values match Table 1 (0.439 / 0.444 / 0.835), up to rounding.

### Requested generators, quick view (Ours / RIGID / AEROBLADE)

| Generator | Ours | RIGID | AEROBLADE |
|---|---|---|---|
| ADM | 0.6811 | 0.5715 | 0.5079 |
| BigGAN | 0.8575 | 0.5300 | 0.5932 |
| GLIDE | 0.9534 / 0.9462 / 0.9588 (three variants) | 0.0484 / 0.0662 / 0.0471 | 0.0588 / 0.1017 / 0.0754 |
| Midjourney | 0.6278 | 0.9890 | 0.3808 |
| SD v1.4 | 0.7818 | 0.9555 | 0.5747 |
| SD v1.5 | 0.7955 | 0.9543 | 0.6027 |
| VQDM | 0.8744 (listed as "VDQM") | 0.4852 | 0.5486 |
| Wukong | 0.7935 | 0.9471 | 0.5502 |

### Figure 5 (not read)

Source: https://arxiv.org/html/2504.15470v1, Figure 5 (polar plot of AUC by generator). Values and caption were not extracted.

## 2. Averages

| Method | Average AUC (Table 3, App. G.4) | AUC (Table 1, main text) |
|---|---|---|
| Ours | 0.8350 | 0.835 |
| RIGID | 0.4392 | 0.439 |
| AEROBLADE | 0.4448 | 0.444 |

## 3. Ablations

### Table 2 (main text): Sensitivity and ablation (Ours, AUC)

Source: https://arxiv.org/html/2504.15470v1, Table 2 "Sensitivity and ablation (Ours, AUC)". Base settings: SD v1.4, S=64, alpha=0.01, no corruption.

| Factor | Setting | AUC |
|---|---|---|
| Perturbations S | 4 | 0.828 |
| Perturbations S | 8 | 0.829 |
| Perturbations S | 16 | 0.8308 |
| Perturbations S | 32 | 0.833 |
| Perturbations S | 64 | 0.835 |
| Noise level alpha | 0.01 | 0.835 |
| Noise level alpha | 0.1 | 0.82 |
| Noise level alpha | 1 | 0.815 |
| Corruption | None | 0.835 |
| Corruption | JPEG | 0.79 |
| Corruption | Gaussian blur | 0.822 |
| Base model | SD v1.4 | 0.835 |
| Base model | SD v2 base | 0.831 |
| Base model | Kandinsky 2.1 | 0.826 |

Text vs. table discrepancies:
- The text says the JPEG drop is 3.45%, but the table gives 0.835 to 0.79 (4.5 points). The text's 3.45% comes from a 16,000-image accuracy test, so the two are not the same metric.
- The text says the blur drop is 1.2%, but the table gives 1.3 points.

### Other ablation facts from the text (Appendix)

- Spherical noise radii reduced by 10x and 100x: performance down 1.5% and 2% (16,000-image test set).
- Stable Diffusion v2 base and Kandinsky 2.1: about 2% decrease (text).
- Runtime: 2.1 s per sample for Ours vs 5.4 s for AEROBLADE (one A100).

### Not found

- Caption ablation: not found.
- time_frac ablation: not found.
- Standalone JPEG / blur table: not found (only Table 2 rows).

## 4. Few-shot / mixture-of-experts

Source: https://arxiv.org/html/2504.15470v1, main text (MoE description) and Appendix Fig. 9 caption.

- Labelled samples: 1K (text).
- Classifier: random forest (text). SVM was used only for visualization.
- Fig. 6: qualitative comparison only, no numeric values extracted.
- Fig. 9 caption (quoted fragment): "All combinations outperform Cozzolino significantly." No numeric MoE values were extracted.
- Appendix baselines: Cozzolino et al. (2024a), trained on ProGAN with an SVM; Ojha et al. (2023), KNN with k=9 and cosine similarity. Each averaged over 10 seeds. Cozzolino's numeric few-shot results are not given.

## 5. Criterion direction

- Stated implicitly: generated samples sit at positive-curvature, low-gradient maxima. Higher values mean generated (inferred from this description).
- Text says generated images score higher than real for some generators (e.g. Wukong) and lower for others (e.g. Glide 50). RIGID's global 95th-percentile threshold is described as ineffective for this reason.
- No explicit sign convention for C found. The "higher means generated" reading is inferred.

## 6. Preprocessing

- Captions: generated by LLaVA 1.5 (text).
- Perturbation strength: alpha * sqrt(d) = 1.28, S = 64, delta = 1e-8 (text).
- SD v1.4 latents decoded to image space, then mapped to CLIP (text).
- CLIP embedder: "clip-vit-large-patch14" (text).
- Image size, cropping, and format handling: not stated in the extracted text.

## Could not find / uncertain

- Per-generator numbers for the GenImage / UnivFD split separately. Table 3 does not name a dataset.
- Figure 5 values and caption (polar plot by generator): not extracted.
- Few-shot / MoE numeric AUCs: not in the extracted text (Fig. 6 and Fig. 9 are qualitative).
- Caption ablation and time_frac / alpha-time ablation: not found. Only the alpha noise-level ablation in Table 2 was located.
- Criterion direction: "higher means generated" is inferred, not stated.
- Image size, cropping, format: not stated in the extracted text.
- Table 3 column order (RIGID, AEROBLADE, Ours) is inferred from the header grouping.
- All values come from a summarizing model's extraction of the HTML page. Verify against the raw HTML or PDF (https://arxiv.org/pdf/2504.15470) before citing. The v2 HTML was not checked.
- The v1 vs. v2 version difference was not checked.
