"""AUC with class-stratified bootstrap CIs, paired differences, TPR at a real-only threshold."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _strat_idx(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def auc_ci(y, s, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """AUC (label 1 = AI, higher score = AI) with a class-stratified percentile bootstrap CI."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    boots = [roc_auc_score(y[i], s[i]) for i in (_strat_idx(y, rng) for _ in range(n_boot))]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return auc, float(lo), float(hi)


def paired_auc_diff(y, s_a, s_b, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """AUC(a) - AUC(b) on the same images, with a paired stratified bootstrap CI."""
    y, s_a, s_b = np.asarray(y), np.asarray(s_a, float), np.asarray(s_b, float)
    d = roc_auc_score(y, s_a) - roc_auc_score(y, s_b)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = _strat_idx(y, rng)
        boots.append(roc_auc_score(y[i], s_a[i]) - roc_auc_score(y[i], s_b[i]))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(d), float(lo), float(hi)


def tpr_at(s_fake, threshold: float) -> float:
    return float((np.asarray(s_fake) > threshold).mean())


def tpr_ci(s_fake, threshold: float, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    s = np.asarray(s_fake, float)
    rng = np.random.default_rng(seed)
    boots = [(rng.choice(s, len(s)) > threshold).mean() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return tpr_at(s, threshold), float(lo), float(hi)
