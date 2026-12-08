"""Per-image random seeds that do not depend on the order images are processed in.

Old stores (`seed_scheme` missing from config.json) used the image's position in the todo list,
so a resumed run restarted the sequence and reused seeds for different images. New stores use
a hash of the image id, so the same image gets the same seed whatever was already done.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HASHED = "idhash-v1"
POSITIONAL = "positional"


def stable_seed(img_id: str, base: int = 0) -> int:
    h = int.from_bytes(hashlib.sha1(img_id.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF
    return base * 1_000_003 + h


def seed_scheme_for(store_dir: str | Path) -> tuple[str, bool]:
    """(scheme, legacy). An existing store with no recorded scheme keeps the positional one."""
    cfg = Path(store_dir) / "config.json"
    if cfg.exists():
        old = json.loads(cfg.read_text())
        if "seed_scheme" not in old:
            return POSITIONAL, True
        return old["seed_scheme"], False
    return HASHED, False


def chunk_seed(scheme: str, base: int, ids: list[str], start: int) -> int:
    """Seed for the batch `ids` that starts at position `start` of the todo list.

    Per-image detectors (manifold, batch size 1) use seed + j for the j-th image of the batch.
    RIGID draws all of a batch's noise from ONE generator, so a per-image seed does not exist
    for it; its batch is seeded from the first image's id. Every batch then gets a fresh,
    never-repeated seed, which is what matters (the old resume bug reused seeds), but RIGID
    noise for an image still depends on which images share its batch.
    """
    if scheme == POSITIONAL:
        return base * 1_000_003 + start
    return stable_seed(ids[0], base)
