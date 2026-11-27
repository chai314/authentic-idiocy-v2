"""Guided best-first search with a learned value, compared with non-learned priorities.

Usage: python -I -u eval_guided.py <value_net.pt> <starts.txt> <out.json> [n_starts] [budget] [procs] [methods]
Success = a diagram with fewer crossings reached by Regina-checked moves (a certificate of reducibility).
"""
import sys, json, time, heapq, itertools, random
import numpy as np
import regina
import torch
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from pilot_heuristics import children
from pdnet import ValueNet, batch_from_pds

_NET = None


def get_net(ckpt):
    global _NET
    if _NET is None:
        torch.set_num_threads(1)
        c = torch.load(ckpt, map_location="cpu")
        _NET = ValueNet(c["hidden"]); _NET.load_state_dict(c["state"]); _NET.eval()
    return _NET


def search(pd, method, budget, seed, ckpt):
    rng = random.Random(seed)
    L0 = regina.Link.fromPD([tuple(t) for t in pd]); n0 = L0.size()
    seen, cnt = {L0.knotSig()}, itertools.count()
    heap, expansions = [(0.0, next(cnt), L0, 0)], 0
    net = get_net(ckpt) if method == "value" else None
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
        if method == "value":
            with torch.no_grad():
                v = net(*batch_from_pds([M.pdData() for M in new], n0)).numpy()
        for i, M in enumerate(new):
            key = {"random": rng.random(), "size": M.size() + 1e-3 * (depth + 1),
                   "value": float(v[i]) if method == "value" else 0.0}[method]
            heapq.heappush(heap, (key, next(cnt), M, depth + 1))
    return False, expansions


def work(a):
    pd, method, budget, seed, ckpt = a
    t0 = time.time(); ok, e = search(pd, method, budget, seed, ckpt)
    return ok, e, time.time() - t0


if __name__ == "__main__":
    import multiprocessing as mp
    ckpt, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    budget = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    methods = sys.argv[7].split(",") if len(sys.argv) > 7 else ["random", "size", "value"]
    pds = []
    for line in open(path):
        t = line.split(); n = int(t[1]); v = list(map(int, t[2:2 + 4 * n]))
        pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(n)])
    pds = pds[:k]
    budgets = [b for b in (10, 25, 50, 100, 200, 400, 800) if b <= budget]
    print(f"{len(pds)} starts ({len(pds[0])} crossings), budget {budget}", flush=True)
    print(f"{'method':8s} " + " ".join(f"@{b:<5d}" for b in budgets) + "  ms/expansion", flush=True)
    res_all = {}
    for m in methods:
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(work, [(p, m, budget, i, ckpt) for i, p in enumerate(pds)], chunksize=2)
        succ = lambda B: np.mean([r[0] and r[1] <= B for r in res])
        ms = 1000 * sum(r[2] for r in res) / max(1, sum(r[1] for r in res))
        res_all[m] = res
        print(f"{m:8s} " + " ".join(f"{100*succ(B):5.1f}%" for B in budgets) + f"  {ms:.2f}", flush=True)
        json.dump(res_all, open(out, "w"))
