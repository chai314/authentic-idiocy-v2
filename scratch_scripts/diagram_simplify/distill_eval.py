"""Distil the exact-distance expert into cheap local features and use them as the search priority.

Usage: python -I -u distill_eval.py <starts_test.txt> <out.json> <budget> <procs> <expert_label_files...>
Models: hgb (gradient boosting on features.py features), ridge (linear in the same features).
Reports validation Spearman on held-out starts and guided-search success within E expansions on the test starts.
"""
import sys, json, time, heapq, itertools, random
import numpy as np
import regina
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pilot_heuristics import children
from features import features
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

test_path, out_path, budget, procs, files = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
X, y, sid = [], [], []
for f in files:
    for line in open(f):
        t = line.split(); n0, d, sz = int(t[1]), int(t[2]), int(t[3])
        v = list(map(int, t[4:4 + 4 * sz]))
        X.append(features([tuple(v[4 * i:4 * i + 4]) for i in range(sz)], n0)); y.append(min(d, 10)); sid.append(int(t[0]))
X, y, sid = np.array(X), np.array(y, float), np.array(sid)
starts = np.unique(sid); rng = np.random.default_rng(0); rng.shuffle(starts)
isval = np.isin(sid, starts[:len(starts) // 10])
MODELS = {}
for name, mk in (("hgb", lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=31)),
                 ("ridge", lambda: Ridge(alpha=1.0))):
    m = mk().fit(X[~isval], y[~isval])
    p = m.predict(X[isval])
    print(f"{name}: val Spearman {spearmanr(p, y[isval])[0]:.3f}  val MAE {np.abs(p - y[isval]).mean():.2f}", flush=True)
    MODELS[name] = mk().fit(X, y)          # refit on all training states for the search
if hasattr(MODELS["ridge"], "coef_"):
    names = ["excess", "n", "writhe", "n_oo", "n_uu"] + [f"face(k={k},oo={a},uu={b})" for k in range(1, 5) for a in range(k + 1) for b in range(k + 1 - a)] + ["faces>=5"]
    top = np.argsort(-np.abs(MODELS["ridge"].coef_))[:10]
    print("largest ridge coefficients (features are raw counts):", [(names[i], round(float(MODELS["ridge"].coef_[i]), 3)) for i in top], flush=True)


def search(pd, model, seed):
    rng = random.Random(seed)
    L0 = regina.Link.fromPD([tuple(t) for t in pd]); n0 = L0.size()
    seen, cnt = {L0.knotSig()}, itertools.count()
    heap, expansions = [(0.0, next(cnt), L0, 0)], 0
    while heap and expansions < budget:
        _, _, L, depth = heapq.heappop(heap)
        expansions += 1
        new = []
        for M in children(L, n0, rng):
            if M.size() < n0:
                return True, expansions
            s = M.knotSig()
            if s not in seen:
                seen.add(s); new.append(M)
        if not new:
            continue
        v = model.predict(np.array([features(M.pdData(), n0) for M in new]))
        for i, M in enumerate(new):
            heapq.heappush(heap, (float(v[i]), next(cnt), M, depth + 1))
    return False, expansions


def work(a):
    pd, name, seed = a
    t0 = time.time(); ok, e = search(pd, MODELS[name], seed)
    return ok, e, time.time() - t0


if __name__ == "__main__":
    import multiprocessing as mp
    pds = []
    for line in open(test_path):
        t = line.split(); n = int(t[1]); v = list(map(int, t[2:2 + 4 * n]))
        pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(n)])
    budgets = [b for b in (10, 25, 50, 100, 200, 400) if b <= budget]
    print(f"{len(pds)} test starts, budget {budget}\nmethod   " + " ".join(f"@{b:<5d}" for b in budgets) + "  ms/expansion", flush=True)
    out = {}
    for name in MODELS:
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(work, [(p, name, i) for i, p in enumerate(pds)], chunksize=2)
        succ = lambda B: np.mean([r[0] and r[1] <= B for r in res])
        ms = 1000 * sum(r[2] for r in res) / max(1, sum(r[1] for r in res))
        out[name] = res
        print(f"{name:8s} " + " ".join(f"{100*succ(B):5.1f}%" for B in budgets) + f"  {ms:.2f}", flush=True)
        json.dump(out, open(out_path, "w"))
