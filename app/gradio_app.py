"""Authentic Idiocy v2: is this picture AI-generated?

Three detectors side by side, each with its own real-photo calibration and its measured
track record from results/:
    trained   CLIP ViT-L/14 probe or LoRA fine-tune (weights/<name>/), CPU-friendly
    RIGID     training-free, DINOv2, CPU-friendly
    manifold  training-free, Stable Diffusion v1.4 + CLIP, GPU only

    python app/gradio_app.py                          # local CPU
    python app/gradio_app.py --share                  # Colab / Kaggle: public link + manifold

Uploaded images are processed in memory and never stored. No fused verdict: when detectors
disagree, the app says so.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr

from authidiocy.calibration import Calibration
from authidiocy.preprocess import prepare
from authidiocy.safe_fetch import UnsafeURL, fetch_bytes

# each detector runs in the exact configuration it was calibrated and evaluated in
REGIME = {"trained": "jpeg96", "rigid": "jpeg96", "manifold": "raw"}
COLORS = {"trained": "#1baf7a", "rigid": "#eb6834", "manifold": "#2a78d6"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
MAX_BYTES = 10 * 1024 * 1024
LARGE_PX = 640  # long side above this, the trained and RIGID verdicts are unreliable
HOLDOUT_TAG = "holdout"  # results keys containing this are the modern 2024-26 holdout (T9)

p = argparse.ArgumentParser()
p.add_argument("--weights", default=None, help="weights dir; default: best available")
p.add_argument("--rigid-model", default="facebook/dinov2-base")
p.add_argument("--manifold", choices=["auto", "on", "off"], default="auto")
p.add_argument("--s", type=int, default=8)
p.add_argument("--share", action="store_true")
p.add_argument("--port", type=int, default=7860)
ARGS, _ = p.parse_known_args()
_DETS: dict = {}


def pick_weights() -> Path | None:
    if ARGS.weights:
        return Path(ARGS.weights)
    # probe-all8 first: it is the trained model with a measured 2024-26 holdout score (0.81)
    for name in ("probe-all8", "lora-all8", "probe-sd15"):
        if (ROOT / "weights" / name / "head.safetensors").exists():
            return ROOT / "weights" / name
    return None


def manifold_enabled() -> bool:
    if ARGS.manifold == "off":
        return False
    try:
        import diffusers  # noqa: F401
    except ImportError:
        return False
    return ARGS.manifold == "on" or torch.cuda.is_available()


def available() -> list[str]:
    out = []
    if pick_weights() is not None:
        out.append("trained")
    out.append("rigid")
    if manifold_enabled():
        out.append("manifold")
    return out


def get_det(name: str):
    if name not in _DETS:
        if name == "trained":
            from authidiocy.detectors.trained import TrainedDetector

            _DETS[name] = TrainedDetector(pick_weights())
        elif name == "rigid":
            from authidiocy.detectors.rigid import Rigid

            _DETS[name] = Rigid(model_id=ARGS.rigid_model)
        else:
            from authidiocy.detectors.manifold import ManifoldCriterion

            _DETS[name] = ManifoldCriterion(s=ARGS.s, caption="blip", shared_noise=True)
    return _DETS[name]


def key_of(name: str, det) -> str:
    return f"{det.key()}__{REGIME[name]}"


def load_calib(key: str) -> Calibration | None:
    f = ROOT / "calib" / f"{key}.json"
    return Calibration.load(f) if f.exists() else None


def track_record(key: str) -> tuple[str, float | None]:
    f = ROOT / "results" / key / "per_generator.csv"
    if not f.exists():
        return "_No measured track record yet for this configuration._", None
    t = pd.read_csv(f)
    lines = ["| test set | AUC [95% CI] | caught at 5% FPR |", "|---|---|---|"]
    for r in t.itertuples():
        lines.append(f"| {r.generator} | {r.auc:.2f} [{r.lo:.2f}, {r.hi:.2f}] | "
                     f"{r.tpr_at_5fpr:.0%} |")
    hold = None
    hf = sorted((ROOT / "results").glob(f"{key.split('__')[0]}*{HOLDOUT_TAG}*/per_generator.csv"))
    if hf:
        h = pd.read_csv(hf[0])
        hold = float(h[h.generator == "ALL"].auc.iloc[0])
        lines.append(f"| **2024–26 holdout, pooled over image sizes** | {hold:.2f} | — |")
    return "\n".join(lines), hold


# ------------------------------------------------------------------ input
def fetch_url(url: str) -> Image.Image:
    try:
        data = fetch_bytes(url, MAX_BYTES)
    except UnsafeURL as e:
        raise gr.Error(str(e)) from e
    except Exception as e:
        raise gr.Error(f"Could not fetch that URL ({type(e).__name__}).") from e
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise gr.Error(f"That URL did not return an image ({e}).") from e


def get_image(upload, url) -> Image.Image:
    if upload is not None:
        return upload
    if url and url.strip():
        if ARGS.share:  # a public server must not fetch URLs for strangers
            raise gr.Error("URL input is disabled when the app is shared; upload the image.")
        return fetch_url(url.strip())
    raise gr.Error("Upload an image or paste an image URL first.")


# ------------------------------------------------------------------ output
def calib_plot(cal: Calibration, raw: float, color: str):
    o, x = cal.oriented, cal.orientation * raw
    fig, ax = plt.subplots(figsize=(4.2, 2.0), dpi=110)
    lo, hi = min(o.min(), x), max(o.max(), x)
    pad = 0.05 * (hi - lo + 1e-12)
    ax.hist(o, bins=35, range=(lo - pad, hi + pad), color=MUTED, alpha=0.45,
            label=f"{len(o)} real photos")
    ax.axvline(cal.threshold, color=INK, ls="--", lw=1, label="5% FPR line (reals only)")
    ax.axvline(x, color=color, lw=2.5, label="this image")
    ax.set_yticks([])
    ax.set_xlabel("score → more AI-like", fontsize=7, color=MUTED)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def large_real_fpr(key: str) -> tuple[float, int] | None:
    """(false-positive rate, n reals) of this detector on large (>=1024 px) real holdout photos,
    from results/holdout_by_real_size.csv; None if that configuration was not measured."""
    f = ROOT / "results" / "holdout_by_real_size.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    r = t[(t.key == f"{key}__{HOLDOUT_TAG}") & (t.stratum == "large")]
    if r.empty:
        return None
    return float(r.fpr_at_main_threshold.iloc[0]), int(r.n_real.iloc[0])


def size_warning(key: str, long_side: int) -> str:
    m = large_real_fpr(key)
    msg = (f"⚠️ **Unreliable at this size ({long_side} px long side).** "
           "The 5% threshold was set on small photos.")
    if m is None:
        return msg + " This configuration has no measured false-positive rate on large photos."
    return msg + (f" On large real photos (≥1024 px) this detector flagged **{m[0]:.0%}** of "
                  f"{m[1]} real photos, not 5%. A flag here says little, and so does a pass.")


def panel(name: str, original: Image.Image):
    det = get_det(name)
    img = prepare(original, REGIME[name])
    out = det.score([img], seed=0)
    raw = float(out.score[0])
    key = key_of(name, det)
    cal = load_calib(key)
    record, hold = track_record(key)
    title = {"trained": f"Trained detector · {det.dir.name}" if name == "trained" else "",
             "rigid": f"RIGID · {ARGS.rigid_model.split('/')[-1]}",
             "manifold": f"Manifold criterion · s={ARGS.s}"}[name]
    unreliable = name in ("trained", "rigid") and max(original.size) > LARGE_PX
    warn = size_warning(key, max(original.size)) if unreliable else ""
    if cal is None:
        verdict, flagged = (f"Raw score {raw:.4f}. ⚠️ **Uncalibrated**: no `calib/{key}.json`.",
                            None)
        fig = None
        if unreliable:
            verdict = warn + "\n\n" + verdict
    else:
        flagged = cal.flagged(raw)
        if unreliable:  # no firm verdict, and the panel stays out of the agree/disagree line
            verdict = warn + "\n\n**No verdict: unreliable at this size.**"
            flagged = None
        else:
            verdict = ("🟠 **Unusual for real photos**" if flagged
                       else "🟢 **Consistent with real photos**")
        verdict += (f"\n\nMore AI-like than **{cal.percentile(raw):.0f}%** of "
                    f"{len(cal.scores)} real calibration photos · {out.seconds:.1f}s")
        fig = calib_plot(cal, raw, COLORS[name])
    if hold is not None and hold < 0.70:
        verdict += "\n\n⚠️ *Unreliable on recent (2024–26) generators.*"
    if name == "manifold":
        b, d, k = out.extras["terms"][0].mean(0)
        verdict += f"\n\nTerm means: bias {b:.3f} · D {d:.2f} · kappa {k:.3f}"
    md = f"### {title}\n{verdict}\n\n**Track record**\n\n{record}"
    return md, fig, flagged


def analyze(upload, url):
    original = get_image(upload, url).convert("RGB")
    img = prepare(original, "jpeg96")
    outs, flags = [], []
    for name in ("trained", "rigid", "manifold"):
        if name in available():
            md, fig, fl = panel(name, original)
            flags.append(fl)
        else:
            md, fig = {"trained": "### Trained detector\nNo weights found in `weights/`.",
                       "rigid": "",
                       "manifold": "### Manifold criterion\nNeeds a GPU: run the Colab/Kaggle "
                                   "notebook with `--share`."}[name], None
        outs += [md, fig]
    known = [f for f in flags if f is not None]
    skipped = len(flags) - len(known)
    if not known:
        agree = "**No detector gives a reliable verdict on this image.**" if skipped else ""
    elif all(known) or not any(known):
        agree = ("**The detectors agree.**" if not skipped else
                 "**The remaining detectors agree.**") if len(known) > 1 else ""
    else:
        agree = ("**The detectors disagree.** Treat this image as uncertain; each panel shows "
                 "how often that detector is right.")
    if skipped and known:
        agree = ((agree + " " if agree else "Only one panel has a verdict. ")
                 + "Panels without a verdict (unreliable at this image size) are left out.")
    return [img, agree] + outs


ABOUT = """
**Trained detector:** a linear head on frozen CLIP ViT-L/14 features (optionally LoRA
fine-tuned), trained on Tiny-GenImage's train split.

**RIGID** (He et al. 2024): real photos have DINOv2 embeddings that barely move under small
noise.

**Manifold criterion** (Brokman et al., ICLR 2025): the paper claims that generated images sit
near peaks of Stable Diffusion's learned density, measured by perturbing on a sphere and
reading the denoiser. That is the paper's claim, not an established fact: our null-model tests
on this benchmark (a zero or random-init UNet does as well or better) contradict it, and on
recent generators the criterion's direction inverts.

Every threshold is set on **real photos only**, at a 5% false-positive rate, so about 1 in 20
real photos is flagged by design. That rate was set on small ImageNet-style photos; on large
photos it is much higher (the trained and RIGID panels warn when the image is above 640 px).
The trained and RIGID panels centre-crop the image to ≤512 px and re-encode it as JPEG q96
first; the manifold panel uses the raw file. Track records are measured on held-out test
images, and the holdout row is pooled over image sizes. A score is evidence, not proof.
"""


def build() -> gr.Blocks:
    with gr.Blocks(title="Authentic Idiocy v2") as demo:
        gr.Markdown("# Authentic Idiocy v2\nIs this picture AI-generated? Three detectors, "
                    "each with its own measured track record.")
        with gr.Row():
            upload = gr.Image(type="pil", label="Upload an image", height=260)
            with gr.Column():
                url = gr.Textbox(label="…or an image URL", placeholder="https://…",
                                 visible=not ARGS.share, interactive=not ARGS.share)
                btn = gr.Button("Analyze", variant="primary")
                seen = gr.Image(label="What the detectors see", height=170, interactive=False)
        agree = gr.Markdown()
        outs = []
        with gr.Row():
            for _ in range(3):
                with gr.Column():
                    outs += [gr.Markdown(), gr.Plot(show_label=False)]
        with gr.Accordion("How this works", open=False):
            gr.Markdown(ABOUT)
        btn.click(analyze, [upload, url], [seen, agree] + outs)
    return demo


if __name__ == "__main__":
    build().queue().launch(share=ARGS.share, server_port=ARGS.port)
