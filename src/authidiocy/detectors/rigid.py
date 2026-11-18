"""RIGID (He, Chen & Ho, arXiv 2405.20112), training-free.

Score = 1 - cos(f(x), f(x + lam * eps)), eps ~ N(0, I), f = DINOv2 CLS embedding, noise added
after ImageNet normalisation. Higher = less stable under noise = more AI-like (the method's
stated direction; DIRECTION C2 checks whether it holds per generator).

Paper backbone: dinov2-large (default on GPU). The CPU app uses dinov2-base, which has its own
calibration: store keys include the model and lambda.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from PIL import Image

from . import DetectorOutput


class Rigid:
    name = "rigid"
    orientation = 1  # stated by the method

    def __init__(self, model_id: str | None = None, lam: float = 0.05, n_noise: int = 4,
                 device: str | None = None, model=None, processor=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if model_id is None:
            model_id = ("facebook/dinov2-large" if self.device.startswith("cuda")
                        else "facebook/dinov2-base")
        self.model_id, self.lam, self.n_noise = model_id, lam, n_noise
        if model is None:
            from transformers import AutoImageProcessor, AutoModel

            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id)
        self.processor = processor
        self.model = model.eval().to(self.device)

    def config(self) -> dict:
        return {"model_id": self.model_id, "lam": self.lam, "n_noise": self.n_noise}

    def key(self) -> str:
        return f"rigid-{self.model_id.split('/')[-1]}_lam{self.lam:g}"

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=x).pooler_output

    @torch.no_grad()
    def score(self, images: list[Image.Image], seed: int = 0) -> DetectorOutput:
        t0 = time.perf_counter()
        x = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        f = self._embed(x)
        gen = torch.Generator().manual_seed(int(seed))
        sims = []
        for _ in range(self.n_noise):
            eps = torch.randn(x.shape, generator=gen).to(self.device, x.dtype)
            sims.append(F.cosine_similarity(f, self._embed(x + self.lam * eps), dim=-1))
        sims = torch.stack(sims, 1).float().cpu().numpy()  # (B, n_noise)
        return DetectorOutput(score=1.0 - sims.mean(1), extras={"cos": sims},
                              seconds=time.perf_counter() - t0)
