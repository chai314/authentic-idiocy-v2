"""The trained detector: CLIP ViT-L/14 image tower + linear head (UnivFD-style, Ojha et al.
CVPR 2023), optionally with a LoRA fine-tune of the backbone (DIRECTION section 4).

Artefacts in a weights directory:
    head.safetensors     {"weight": (1, 768), "bias": (1,)}; logit = w . normalise(f(x)) + b
    adapter/             PEFT LoRA adapter for the vision tower (LoRA stage only)
    meta.json            training config, train set, results pointer

Score = logit; higher = AI.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from . import DetectorOutput

CLIP_ID = "openai/clip-vit-large-patch14"


def load_clip(clip_id: str = CLIP_ID, device: str = "cpu", adapter: str | Path | None = None):
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    model = CLIPVisionModelWithProjection.from_pretrained(clip_id)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return model.eval().to(device), CLIPImageProcessor.from_pretrained(clip_id)


@torch.no_grad()
def clip_features(model, processor, images: list[Image.Image], device: str) -> torch.Tensor:
    """L2-normalised 768-d CLIP image embeddings."""
    inp = processor(images=images, return_tensors="pt").to(device)
    dtype = next(model.parameters()).dtype
    return F.normalize(model(pixel_values=inp["pixel_values"].to(dtype)).image_embeds.float(),
                       dim=-1)


class Head(nn.Module):
    def __init__(self, dim: int = 768):
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def forward(self, f):
        return self.fc(f).squeeze(-1)


def save_head(head_w: np.ndarray, head_b: float, out: str | Path, meta: dict):
    from safetensors.torch import save_file

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({"weight": torch.tensor(np.asarray(head_w, np.float32).reshape(1, -1)),
               "bias": torch.tensor([float(head_b)], dtype=torch.float32)},
              str(out / "head.safetensors"))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))


class TrainedDetector:
    name = "trained"
    orientation = 1

    def __init__(self, weights_dir: str | Path, device: str | None = None,
                 model=None, processor=None):
        from safetensors.torch import load_file

        self.dir = Path(weights_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.meta = json.loads((self.dir / "meta.json").read_text())
        if model is None:
            adapter = self.dir / "adapter"
            if self.meta.get("stage") == "lora" and not adapter.is_dir():
                # without the adapter the LoRA head would silently run on plain CLIP features
                raise FileNotFoundError(
                    f"{self.dir} is a LoRA detector (meta.json stage=lora) but "
                    f"{adapter} is missing; the head is only valid on top of the adapter.")
            model, processor = load_clip(self.meta.get("clip_id", CLIP_ID), self.device,
                                         adapter if adapter.exists() else None)
        self.model, self.processor = model, processor
        h = load_file(str(self.dir / "head.safetensors"))
        self.w, self.b = h["weight"].to(self.device), h["bias"].to(self.device)

    def config(self) -> dict:
        return {"weights": self.dir.name, **{k: self.meta[k] for k in ("stage", "train_set")
                                              if k in self.meta}}

    def key(self) -> str:
        return f"trained-{self.dir.name}"

    @torch.no_grad()
    def score(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        t0 = time.perf_counter()
        f = clip_features(self.model, self.processor, images, self.device)
        logit = (f @ self.w.T).squeeze(-1) + self.b
        return DetectorOutput(score=logit.cpu().numpy(), seconds=time.perf_counter() - t0)
