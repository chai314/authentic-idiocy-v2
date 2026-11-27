"""Pilot: how strong is a trivial heuristic for Reidemeister simplification search?

Usage: python -I -u pilot_heuristics.py <starts.txt> <out.json> [n_starts] [budget] [procs]

Start file format (one diagram per line): `id n pd...` where pd is 4n integers (Regina PD code order).
Best-first search over Regina-checked Reidemeister moves (R1/R2 removal, R3, and R2 additions up to n0+2 crossings).
A success is a diagram with FEWER crossings than the start: a certificate that the start diagram is reducible.
Methods differ only in the priority of a state:
  bfs       depth                         (uninformed, optimal in moves)
  random    random key
  size      (crossings, depth)            (greedy: always expand the smallest diagram first)
  sizedepth crossings + 0.25 * depth      (A*-like trade-off)
Reports success within E expansions for several budgets, and wall time per expansion.
"""
import sys, json, time, heapq, itertools, random
import numpy as np
import regina


def children(L, n0, rng, adds_cap=40):
    out, m = [], L.size()
    for c in range(m):
        cc = L.crossing(c)
        if L.hasR1(cc):
            M = regina.Link(L); M.r1(M.crossing(c)); out.append(M)
        if L.hasR2(cc):
            M = regina.Link(L); M.r2(M.crossing(c)); out.append(M)
        for side in (0, 1):
            if L.hasR3(cc, side):
                M = regina.Link(L); M.r3(M.crossing(c), side); out.append(M)
    if m + 2 <= n0 + 2:
        adds = []
        for c1 in range(m):
            for t1 in (0, 1):
                a = regina.StrandRef(L.crossing(c1), t1)
                for c2 in range(m):
                    for t2 in (0, 1):
                        b = regina.StrandRef(L.crossing(c2), t2)
                        for s1 in (0, 1):
                            for s2 in (0, 1):
                                if L.hasR2(a, s1, b, s2):
                                    adds.append((c1, t1, s1, c2, t2, s2))
        rng.shuffle(adds)
        for c1, t1, s1, c2, t2, s2 in adds[:adds_cap]:
            M = regina.Link(L)
            M.r2(regina.StrandRef(M.crossing(c1), t1), s1, regina.StrandRef(M.crossing(c2), t2), s2)
            out.append(M)
    return out


def priority(method, M, depth, rng):
    if method == "bfs": return float(depth)
    if method == "random": return rng.random()
    if method == "size": return M.size() + 1e-3 * depth
    if method == "sizedepth": return M.size() + 0.25 * depth
    raise ValueError(method)


def search(pd, method, budget, seed):
    rng = random.Random(seed)
    L0 = regina.Link.fromPD([tuple(t) for t in pd]); n0 = L0.size()
    seen, cnt = {L0.knotSig()}, itertools.count()
    heap, expansions = [(0.0, next(cnt), L0, 0)], 0
    while heap and expansions < budget:
        _, _, L, depth = heapq.heappop(heap)
        expansions += 1
        for M in children(L, n0, rng):
            if M.size() < n0:
                return True, expansions
            s = M.knotSig()
            if s not in seen:
                seen.add(s)
                heapq.heappush(heap, (priority(method, M, depth + 1, rng), next(cnt), M, depth + 1))
    return False, expansions


def work(args):
    pd, method, budget, seed = args
    t0 = time.time()
    ok, e = search(pd, method, budget, seed)
    return method, ok, e, time.time() - t0


if __name__ == "__main__":
    import multiprocessing as mp
    path, out = sys.argv[1], sys.argv[2]
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    pds = []
    for line in open(path):
        t = line.split(); n = int(t[1]); v = list(map(int, t[2:2 + 4 * n]))
        pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(n)])
    pds = pds[:k]
    budgets = [b for b in (10, 25, 50, 100, 200, 400, 800) if b <= budget]
    print(f"{len(pds)} starts ({len(pds[0])} crossings), budget {budget}", flush=True)
    print(f"{'method':10s} " + " ".join(f"@{b:<5d}" for b in budgets) + "  ms/expansion", flush=True)
    res_all = {}
    for m in ("bfs", "random", "size", "sizedepth"):
        jobs = [(p, m, budget, i) for i, p in enumerate(pds)]
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(work, jobs, chunksize=2)
        succ = lambda B: np.mean([r[1] and r[2] <= B for r in res])
        ms = 1000 * sum(r[3] for r in res) / max(1, sum(r[2] for r in res))
        res_all[m] = [(r[1], r[2], r[3]) for r in res]
        print(f"{m:10s} " + " ".join(f"{100*succ(B):5.1f}%" for B in budgets) + f"  {ms:.2f}", flush=True)
        json.dump(res_all, open(out, "w"))
