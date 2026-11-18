"""T8 / Q4: LoRA fine-tune of CLIP ViT-L/14 + linear head (GPU).

    python train/finetune_lora.py --train-gens SD14 --tag sd14 --seed 0
    python train/finetune_lora.py --train-gens SD14 --tag sd14-n128 --n-fakes 128 --seed 0
    python train/finetune_lora.py --train-gens all  --tag all8

LoRA rank 8 on q_proj/v_proj of all 24 vision blocks, AdamW lr 1e-4, 5 epochs, batch 32, fp16
autocast. Augmentation: random JPEG q in [60, 100], RandomResizedCrop 224, horizontal flip.
Writes weights/lora-<tag>/ (adapter + head) and the score store
results/scores/trained-lora-<tag>__jpeg96 for calib/dev/test.
Push to the Hub yourself afterwards (see README); this script never uploads anything.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.data import ImageSource  # noqa: E402
from authidiocy.detectors.trained import CLIP_ID, Head, save_head  # noqa: E402
from authidiocy.preprocess import prepare  # noqa: E402
from authidiocy.store import ScoreStore  # noqa: E402


def augment(img: Image.Image, rng: random.Random) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=rng.randint(60, 100))
    img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    w, h = img.size
    sc = rng.uniform(0.5, 1.0)
    cw, ch = max(16, int(w * sc ** 0.5)), max(16, int(h * sc ** 0.5))
    x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x, y, x + cw, y + ch)).resize((224, 224), Image.BICUBIC)
    return img.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-gens", default="SD14")
    p.add_argument("--tag", default="sd14")
    p.add_argument("--n-fakes", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    a = p.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    wdir0 = ROOT / "weights" / f"lora-{a.tag}"
    st0 = ScoreStore(ROOT / "results" / "scores", f"trained-lora-{a.tag}__jpeg96")
    if (wdir0 / "head.safetensors").exists() and len(st0.done_ids()) >= len(
            pd.read_csv(ROOT / "manifests" / "main.csv")):
        print(f"lora-{a.tag}: already trained and scored; skipping")
        return
    assert torch.cuda.is_available(), "LoRA fine-tuning needs a GPU (Colab/Kaggle T4)"
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)

    tr = pd.read_csv(ROOT / "manifests" / "train_pool.csv")
    gens = sorted(set(tr.generator[tr.label == 1])) if a.train_gens == "all" \
        else a.train_gens.split(",")
    fakes = tr[(tr.label == 1) & tr.generator.isin(gens)].sample(frac=1, random_state=a.seed)
    if a.n_fakes:
        fakes = fakes[: a.n_fakes]
    reals = tr[tr.label == 0].sample(len(fakes), random_state=a.seed)
    data = pd.concat([fakes, reals])[["id", "label"]].to_numpy().tolist()
    print(f"train: {len(fakes)} fakes from {gens} + {len(reals)} reals", flush=True)

    base = CLIPVisionModelWithProjection.from_pretrained(CLIP_ID)
    proc = CLIPImageProcessor.from_pretrained(CLIP_ID)
    model = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0,
                                            target_modules=["q_proj", "v_proj"])).to(dev)
    head = Head().to(dev)
    params = [p_ for p_ in model.parameters() if p_.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(data) + a.batch - 1) // a.batch)
    # warm up over >= 2 steps: with tiny n (e.g. 32 fakes, 10 steps) pct_start=0.1 rounds to 0
    # warmup steps and OneCycleLR divides by zero
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps,
                                                pct_start=min(0.3, max(0.1, 2.5 / steps)))
    scaler = torch.cuda.amp.GradScaler()
    src = ImageSource()
    log, t0, step = [], time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(data)
        model.train()
        for i in range(0, len(data), a.batch):
            b = data[i : i + a.batch]
            imgs = [augment(src.get(x), rng) for x, _ in b]
            y = torch.tensor([float(lbl) for _, lbl in b], device=dev)
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                f = F.normalize(model(pixel_values=px).image_embeds.float(), dim=-1)
                loss = F.binary_cross_entropy_with_logits(head(f), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 20 == 0:
                log.append({"step": step, "epoch": ep, "loss": float(loss)})
                print(f"  ep {ep} step {step}/{steps} loss {loss.item():.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    wdir = ROOT / "weights" / f"lora-{a.tag}"
    model.save_pretrained(str(wdir / "adapter"))
    save_head(head.fc.weight.detach().cpu().numpy(), float(head.fc.bias.item()), wdir, {
        "stage": "lora", "clip_id": CLIP_ID, "train_set": f"Tiny-GenImage train, {gens}",
        "n_fakes": len(fakes), "seed": a.seed, "epochs": a.epochs, "lr": a.lr, "rank": a.rank,
        "batch": a.batch, "regime": "jpeg96", "minutes": (time.time() - t0) / 60})
    runs = ROOT / "runs" / f"lora-{a.tag}"
    runs.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(runs / "loss.csv", index=False)
    (runs / "config.json").write_text(json.dumps(vars(a), indent=1))

    # score calib/dev/test into the store with the merged model
    model = model.merge_and_unload().eval().half()
    m = pd.read_csv(ROOT / "manifests" / "main.csv")
    key = f"trained-lora-{a.tag}__jpeg96"
    st = ScoreStore(ROOT / "results" / "scores", key,
                    {"weights": wdir.name, "stage": "lora", "regime": "jpeg96"})
    done = st.done_ids()
    ids = [x for x in m.id if x not in done]
    with torch.no_grad():
        for i in range(0, len(ids), 64):
            imgs = [prepare(src.get(x), "jpeg96") for x in ids[i : i + 64]]
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev).half()
            f = F.normalize(model(pixel_values=px).image_embeds.float(), dim=-1)
            for x, sc in zip(ids[i : i + 64], head(f).cpu().numpy()):
                st.add(x, 0, float(sc))
            st.flush()
    print(f"-> {wdir}, store {key}")


if __name__ == "__main__":
    main()
