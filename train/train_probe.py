"""T2 / Q4: frozen-CLIP linear probe. Learning curve + exported heads.

    python train/train_probe.py --train-gens SD14 --tag sd14      # Q4 experiment model
    python train/train_probe.py --train-gens all  --tag all8      # app model (in-distribution)

Training data: Tiny-GenImage *train* split (features/train_pool.npz), n fakes from the
training generators plus n reals, n in {8, 32, 128, 512, all} x 5 seeds.
Evaluation: the test set of manifests/main.csv (validation split), per generator, split into
generators seen and unseen in training.

Writes results/q4_probe_curve__<tag>.csv, weights/probe-<tag>/, and a score store
results/scores/trained-probe-<tag>__jpeg96 (calib/dev/test) so `analyze.py eval` treats the
probe exactly like the other detectors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from authidiocy.detectors.trained import CLIP_ID, save_head  # noqa: E402
from authidiocy.store import ScoreStore  # noqa: E402


def load_feats(name: str, manifest: str) -> pd.DataFrame:
    z = np.load(ROOT / "features" / f"{name}.npz", allow_pickle=True)
    f = pd.DataFrame({"id": z["ids"], "row": np.arange(len(z["ids"]))})
    m = pd.read_csv(manifest).merge(f, on="id")
    return m, z["X"].astype(np.float32)


def fit(X, y, C: float = 1.0):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)


def per_gen_auc(clf, test, Xt, train_gens):
    s = clf.decision_function(Xt[test.row])
    y, g = test.label.to_numpy(), test.generator.to_numpy()
    res = {}
    for gg in sorted(set(g[y == 1])):
        k = (y == 0) | (g == gg)
        res[gg] = roc_auc_score(y[k], s[k])
    seen = [v for k, v in res.items() if k in train_gens]
    unseen = [v for k, v in res.items() if k not in train_gens]
    return res, (np.mean(seen) if seen else np.nan), (np.mean(unseen) if unseen else np.nan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-gens", default="SD14", help="comma list, or 'all'")
    p.add_argument("--tag", default="sd14")
    p.add_argument("--ns", default="8,32,128,512,all")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--final-n", type=int, default=None,
                   help="cap fakes in the exported model (C6 few-shot: 500 -> 1,000 labels)")
    a = p.parse_args()

    tr, Xtr = load_feats("train_pool", str(ROOT / "manifests" / "train_pool.csv"))
    mn, Xm = load_feats("main", str(ROOT / "manifests" / "main.csv"))
    gens = sorted(set(tr.generator[tr.label == 1])) if a.train_gens == "all" \
        else a.train_gens.split(",")
    fakes, reals = tr[(tr.label == 1) & tr.generator.isin(gens)], tr[tr.label == 0]
    test = mn[mn.set == "test"]
    print(f"train gens {gens}: {len(fakes)} fakes, {len(reals)} reals available")

    rows = []
    for n_str in a.ns.split(","):
        n = len(fakes) if n_str == "all" else int(n_str)
        for seed in range(a.seeds if n_str != "all" else 1):
            rng = np.random.default_rng(seed)
            fi = rng.choice(len(fakes), min(n, len(fakes)), replace=False)
            ri = rng.choice(len(reals), min(len(fi), len(reals)), replace=False)
            idx = np.concatenate([fakes.row.to_numpy()[fi], reals.row.to_numpy()[ri]])
            y = np.r_[np.ones(len(fi)), np.zeros(len(ri))]
            clf = fit(Xtr[idx], y, a.C)
            res, seen, unseen = per_gen_auc(clf, test, Xm, gens)
            rows.append({"n_fakes": len(fi), "seed": seed, "auc_seen_mean": seen,
                         "auc_unseen_mean": unseen, **{f"auc_{k}": v for k, v in res.items()}})
            print(f"  n={len(fi):6d} seed={seed}  seen {seen:.3f}  unseen {unseen:.3f}",
                  flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / f"q4_probe_curve__{a.tag}.csv", index=False)

    # final model: all available fakes from the training gens (or --final-n), seed 0
    rng = np.random.default_rng(0)
    if a.final_n:
        fakes = fakes.iloc[rng.choice(len(fakes), min(a.final_n, len(fakes)), replace=False)]
    ri = rng.choice(len(reals), min(len(fakes), len(reals)), replace=False)
    idx = np.concatenate([fakes.row.to_numpy(), reals.row.to_numpy()[ri]])
    y = np.r_[np.ones(len(fakes)), np.zeros(len(ri))]
    clf = fit(Xtr[idx], y, a.C)
    wdir = ROOT / "weights" / f"probe-{a.tag}"
    save_head(clf.coef_[0], clf.intercept_[0], wdir, {
        "stage": "probe", "clip_id": CLIP_ID, "train_set": f"Tiny-GenImage train, {gens}",
        "n_fakes": int(len(fakes)), "n_reals": int(len(ri)), "C": a.C, "regime": "jpeg96"})
    key = f"trained-probe-{a.tag}__jpeg96"
    st = ScoreStore(ROOT / "results" / "scores", key,
                    {"weights": wdir.name, "stage": "probe", "regime": "jpeg96"})
    if not st.done_ids():
        s = clf.decision_function(Xm[mn.row])
        for i, sc in zip(mn.id, s):
            st.add(i, 0, float(sc))
        st.flush()
    print(f"-> {wdir}, store {key}")


if __name__ == "__main__":
    main()
