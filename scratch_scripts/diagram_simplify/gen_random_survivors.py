"""Random n-crossing knot diagrams (not from the census enumeration), exact labels from the complete census up to level n-1.

Usage: python -I -u gen_random_survivors.py <census_dir> <known_ids.json.gz> <n> <count> <out.txt> <seed> [maxtime_s]
For n = 15 the labels are exact: the census up to 14 is complete, so a diagram of a hyperbolic knot is reducible iff the knot's
census id is in the <= 14 census, and minimal otherwise (the diagram has 15 crossings, so c(K) = 15). Only diagrams that
Regina's simplify() cannot reduce (survivors) are kept, as in the census-based data. Output line: label k n knot_id pd...
"""
import sys, os, gzip, json, subprocess, tempfile, time, random, collections
census, known_path, n, count, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
maxtime = float(sys.argv[7]) if len(sys.argv) > 7 else 1e9
import numpy as np, regina, snappy, spherogram
random.seed(seed); np.random.seed(seed)
known = json.load(gzip.open(known_path))["ids"]
CLI = os.path.join(census, "kernel", "snapcanon", "snapcanon_cli")


def recanon(sig):
    cur = sig
    try:
        for _ in range(3):
            nxt = snappy.Manifold(cur).isometry_signature()
            if nxt == cur: break
            cur = nxt
    except Exception: pass
    return cur


cnt = collections.Counter(); rows = []; t0 = time.time(); tried = 0
while len(rows) < count and time.time() - t0 < maxtime:
    batch = []
    for _ in range(400):
        tried += 1
        try:
            L = spherogram.random_link(n, num_components=1, simplify=None, prime_decomposition=False)
            pd = [tuple(t) for t in L.PD_code()]
            if min(x for t in pd for x in t) == 0: pd = [tuple(x + 1 for x in t) for t in pd]   # Regina wants labels 1..2n
            if len(pd) != n: cnt["wrong_size"] += 1; continue
            R = regina.Link.fromPD(pd)
            if R.countComponents() != 1: continue
            S = regina.Link(R); S.simplify()
            if S.size() < n: cnt["simplify_reduces"] += 1; continue
            batch.append(pd)
        except Exception as e:
            cnt["gen_error"] += 1
            if cnt["gen_error"] > 5000:
                raise RuntimeError(f"too many generation errors, last: {e!r}")
    if not batch: continue
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        for i, pd in enumerate(batch):
            f.write(f"{i} {n} " + " ".join(str(v) for c in pd for v in c) + "\n")
        path = f.name
    res = subprocess.run([CLI, path], capture_output=True, text=True).stdout.split("\n")
    os.unlink(path)
    for line in res:
        t = line.split()
        if len(t) < 3: continue
        i, status, sig = int(t[0]), int(t[1]), t[2]
        if status != 0: cnt["nonhyperbolic"] += 1; continue
        idv = "H:" + sig
        lv = known.get(idv)
        if lv is None: lv = known.get("H:" + recanon(sig))
        if lv is None:
            rows.append((0, len(rows), n, idv, batch[i])); cnt["minimal(not in census<=n-1)"] += 1
        elif lv < 0: cnt["composite"] += 1
        elif lv < n:
            rows.append((1, len(rows), n, idv, batch[i])); cnt["reducible"] += 1
        else:
            cnt["level>=n (unexpected)"] += 1
with open(out, "w") as f:
    for lab, k, nn, idv, pd in rows:
        f.write(f"{lab} {k} {nn} {idv} " + " ".join(str(v) for c in pd for v in c) + "\n")
print(f"tried {tried}, kept {len(rows)} in {time.time()-t0:.0f}s;", dict(cnt), flush=True)
