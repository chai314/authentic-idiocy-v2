"""Preprocessing regimes and corruptions, applied identically to real and fake images.

Regimes (DIRECTION Q1):
    raw            the file as stored (whatever format and size it came in)
    jpeg96         centre-crop to <=512 px (never upsample), re-encode JPEG q=96
                   (format-bias control, Grommelt et al., "Fake or JPEG?", arXiv 2403.17608)
    jpeg96_res256  jpeg96, then resize so the short side is 256 (resolution matching)

Corruptions (DIRECTION C5): jpeg{q}, blur3, down0.5, applied after the regime.
"""

from __future__ import annotations

import io

from PIL import Image, ImageFilter

REGIMES = ("raw", "jpeg96", "jpeg96_res256")


def centre_crop_max(img: Image.Image, crop_max: int = 512) -> Image.Image:
    w, h = img.size
    cw, ch = min(w, crop_max), min(h, crop_max)
    left, top = (w - cw) // 2, (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch))


def jpeg_reencode(img: Image.Image, quality: int = 96) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def resize_short(img: Image.Image, short: int) -> Image.Image:
    w, h = img.size
    sc = short / min(w, h)
    return img.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.BICUBIC)


def format_bias_control(img: Image.Image, crop_max: int = 512, jpeg_quality: int = 96):
    return jpeg_reencode(centre_crop_max(img.convert("RGB"), crop_max), jpeg_quality)


def apply_regime(img: Image.Image, regime: str) -> Image.Image:
    if regime == "raw":
        return img.convert("RGB")
    if regime == "jpeg96":
        return format_bias_control(img)
    if regime == "jpeg96_res256":
        return jpeg_reencode(resize_short(format_bias_control(img), 256), 96)
    raise ValueError(f"unknown regime {regime!r}; choose from {REGIMES}")


def apply_corruption(img: Image.Image, corruption: str | None) -> Image.Image:
    if not corruption or corruption == "none":
        return img
    if corruption.startswith("jpeg"):
        return jpeg_reencode(img, int(corruption[4:]))
    if corruption == "blur3":  # Gaussian blur, kernel size 3 (sigma ~ 0.8)
        return img.filter(ImageFilter.GaussianBlur(radius=0.8))
    if corruption == "down0.5":
        w, h = img.size
        return img.resize((max(1, w // 2), max(1, h // 2)), Image.BICUBIC)
    raise ValueError(f"unknown corruption {corruption!r}")


def prepare(img: Image.Image, regime: str = "jpeg96", corruption: str | None = None):
    return apply_corruption(apply_regime(img, regime), corruption)
