# Modern generator holdout: candidate datasets

Purpose: 1,000 AI-generated images from 2024-26 generators plus 1,000 real photos, for a non-commercial student research project on AI-image detection.

Sources were read from the HF dataset cards, the HF JSON API, and the Zenodo record page. No large files were downloaded and no accounts were created. Some field details come from summarised page fetches and should be confirmed on the first rows returned by `load_dataset`.

---

## A. OpenFake (Hugging Face)

| Item | Finding |
|---|---|
| Repo id / URL | `ComplexDataLab/OpenFake`, https://huggingface.co/datasets/ComplexDataLab/OpenFake |
| Licence | `cc-by-nc-4.0` (compatible with non-commercial research) |
| Gated | No. The API reports `gated: false`. No access request is shown. |
| Configs | `core` (about 2.45M rows), `reddit` (about 36k), `supplement_civitai` (about 121k), `supplement_edit` (about 157k), `supplement_reddit` (about 81k), `supplement_t2i` (about 13k) |
| Splits | `core`: `train` (2.3M), `validation` (58.5k), `test` (91.4k). `reddit` has only `test`. The `supplement_*` configs have only `train`. |
| Columns | `image`, `prompt`, `label`, `model`, `type`, `release_date`, `row_id`, `image_sha256`, `prompt_kind`, `prompt_model`, `prompt_revision`, `prompt_version` |
| Label encoding | `label` is a string: `"fake"` or `"real"`. |
| Generator encoding | `model` is a string with about 75 values (e.g. `flux.1-dev`, `flux.2-dev`, `sd-3.5`, `sd-2.1`, `sdxl-juggernaut`, `imagen-4.0`, `hidream-i1-full`). Real rows put their source here (e.g. `laion`, `pexels`). `type` (12 values, e.g. `base`, `finetune`, `lora`, `image`) gives the model category. `release_date` allows filtering to 2024-26. |
| Image format | Mixed JPEG and PNG (URLs end in `.jpg` and `.png`). Widths range from 87 px to 8,190 px. |
| Size | The `core` config is about 3.42 TB download and 2.45M rows. The whole repo reports about 5.03 TB of storage. The full dataset is far too large to download; streaming or a targeted sample is required. |
| Streaming | Not stated on the card. It is an auto-converted Parquet dataset with a Data Studio viewer, so `streaming=True` should work. Confirm with a short test. |
| Generators | Includes Flux (`flux.1-dev`, `flux.2-dev`), SD 3.5 (`sd-3.5`), Imagen 4 (`imagen-4.0`), HiDream, SDXL fine-tunes, and others. Ideogram and GPT Image 1 are mentioned in secondary coverage. Midjourney is not confirmed. Check the `model` value counts. |
| Real images in same dataset | Yes. Rows with `label == "real"` (sources such as `laion` and `pexels`). |

---

## B. Synthbuster (Zenodo, record 10066460)

| Item | Finding |
|---|---|
| URL | https://zenodo.org/records/10066460 |
| Licence | "Creative Commons Attribution Non Commercial Share Alike 4.0 International" (CC BY-NC-SA 4.0) |
| Gated | No. Public download. |
| Files | One archive, `synthbuster.zip` (12.4 GB). MD5 `0695bd328e16ea21c5c9cc2ae1d994ff`. A `prompts.csv` is mentioned on the record page. |
| Configs / splits | Not applicable (zip archive, not an HF dataset). |
| Labels / generators | Folder or filename encoding is not described on the record page. Listed generators: DALL-E 2, DALL-E 3, Adobe Firefly, Midjourney v5, SD 1.3, SD 1.4, SD 2, SDXL, GLIDE. About 1,000 images per model, so about 9,000 fakes. |
| Real images | **Not included.** The record says the images are loosely based on RAISE-1k, which must be obtained separately from the RAISE site. |
| Modernity | Generators are 2022-23 era. No Flux, SD3.5, Imagen, or gpt-image-1. Does not meet the "2024-26" requirement. |

---

## C. Smaller HF alternatives checked

| Dataset | Licence | Gated | Generators | Real images | Meets brief? |
|---|---|---|---|---|---|
| `Fujitsu-FRE/clide_synthetic_datasets` | cc-by-nc-4.0 | No (not stated) | Dalle, Kandinsky, Midjourney, SDXL, UnCLIP, GPT-Image-1 (5 classes, 6,000 rows, about 5.4 GB) | Not mentioned (synthetic only) | No. No Flux, SD3.5, or Imagen. Evaluation set with domain shift, not a general holdout. |
| `TheKernel01/AIGC-Detection-Benchmark` | apache-2.0 | No (not stated) | 17 generators incl. Midjourney, SD 1.4/1.5, SDXL, DALL-E 2, GAN models. Latest is SDXL. | Yes (`label` 0 = real) | No. No modern generators. |

No smaller HF dataset with Flux, SD3.5, Midjourney v6/v7, gpt-image-1, and Imagen was found. Secondary search results mention `Defactify/MS-COCOAI` (SD3, SD 2.1, SDXL, DALL-E 3, Midjourney v6). It has no Flux or gpt-image-1. It was not verified.

---

## Recommendation

Use **OpenFake**, config `core`, split `test`, streamed. It is the only candidate found that combines recent generators (Flux, SD 3.5, Imagen 4, and others), real images in the same dataset, an open licence compatible with non-commercial use, no gating, and a `release_date` column for filtering to 2024-26. Stream it, keep the fakes whose `release_date` falls in 2024-26, and take a balanced sample of 1,000 fake and 1,000 real rows. Synthbuster is excluded because its generators predate 2024 and its real images are not included. The first step should be a short streamed test to confirm the `label` and `model` values and the `release_date` format.

```python
from datasets import load_dataset

ds = load_dataset("ComplexDataLab/OpenFake", "core", split="test", streaming=True)

def to_detector_row(ex):
    # label is the string "fake" or "real"; model holds the generator name for fakes
    # and the source (e.g. "laion", "pexels") for reals.
    return {
        "image": ex["image"],                 # PIL image when decoded
        "y": 1 if ex["label"] == "fake" else 0,  # 1 = fake, 0 = real
        "generator": ex["model"] if ex["label"] == "fake" else "real",
        "release_date": ex["release_date"],   # filter fakes to 2024-26 on this
    }

ds = ds.map(to_detector_row)
```

Verify before use: the exact `release_date` format, the set of `model` values for 2024-26 fakes, and that `label` values are `"fake"` and `"real"` as stated. The sampling step (1,000 real plus 1,000 modern fake) is not yet written.
