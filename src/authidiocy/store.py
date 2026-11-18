"""Resumable score store: results/scores/<key>/part-*.parquet.

One row per (image id, seed): score, plus per-perturbation terms (flattened list + shape) when
the detector has them. A Kaggle session can die at any point; rerunning skips finished ids.
Everything downstream (metrics, prefixes, variances) is computed from the store on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class ScoreStore:
    def __init__(self, root: str | Path, key: str, config: dict | None = None):
        self.dir = Path(root) / key
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg = self.dir / "config.json"
        if config is not None:
            if cfg.exists():
                old = json.loads(cfg.read_text())
                # keys added to a detector later (new options at their defaults) must not
                # orphan earlier sessions' stores: only shared keys have to agree
                clash = {k for k in old.keys() & config.keys() if old[k] != config[k]}
                if clash:
                    raise ValueError(f"store {self.dir} was written with a different config: "
                                     f"{sorted(clash)}")
                config = {**old, **config}
            cfg.write_text(json.dumps(config, indent=1, sort_keys=True))
        self._buf: list[dict] = []

    def done_ids(self) -> set[str]:
        df = self.load(columns=["id"])
        return set(df["id"]) if len(df) else set()

    def add(self, img_id: str, seed: int, score: float, terms: np.ndarray | None = None,
            **extra):
        row = {"id": img_id, "seed": int(seed), "score": float(score), **extra}
        if terms is not None:
            row["terms"] = np.asarray(terms, dtype=np.float32).ravel().tolist()
            row["terms_shape"] = list(np.shape(terms))
        self._buf.append(row)

    def flush(self):
        if not self._buf:
            return
        n = len(list(self.dir.glob("part-*.parquet")))
        pd.DataFrame(self._buf).to_parquet(self.dir / f"part-{n:05d}.parquet", index=False)
        self._buf = []

    def load(self, columns: list[str] | None = None) -> pd.DataFrame:
        parts = sorted(self.dir.glob("part-*.parquet"))
        if not parts:
            return pd.DataFrame(columns=columns or ["id", "seed", "score"])
        return pd.concat([pd.read_parquet(p, columns=columns) for p in parts],
                         ignore_index=True)

    def terms(self, df: pd.DataFrame | None = None) -> np.ndarray:
        """(N, s, k) array of per-perturbation terms in the row order of `df`."""
        df = self.load() if df is None else df
        return np.stack([np.asarray(t, dtype=np.float32).reshape(sh)
                         for t, sh in zip(df["terms"], df["terms_shape"])])

    def config(self) -> dict:
        f = self.dir / "config.json"
        return json.loads(f.read_text()) if f.exists() else {}
