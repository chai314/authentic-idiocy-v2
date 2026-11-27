"""Label every simplify()-survivor diagram of a census level as reducible or minimal, using the census ids.

Usage: python -I -u gen_survivors.py <census_dir> <known_ids.json.gz> <level> <out.txt> [nproc]
census_dir : a built copy of the census code (contains knotml/ and kernel/{shadows,gen,snapcanon/snapcanon_cli}).
Output line: label k n knot_id pd...      label 1 = reducible (its knot has a diagram with fewer crossings), 0 = minimal at this level.
Diagrams whose knot is not hyperbolic, or composite, or unknown to the census file are skipped (counted in the log).
"""
import sys, os, gzip, json, subprocess, tempfile, collections
census, known_path, level, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, census)
os.chdir(census)
from knotml import kernel as K, pipeline as P
from knotml.build3 import read_blocks, parse, SHADOWS
from knotml.diagrams import pd_code
from knotml.native_id import native_ids

known = json.load(gzip.open(known_path))["ids"]
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([SHADOWS, str(level), tmp], check=True, stderr=subprocess.DEVNULL)
    blocks = read_blocks(os.path.join(tmp, f"shadows_{level}.txt"))
    alt_pds = []
    for line in open(os.path.join(tmp, f"altpd_{level}.txt")):
        t = list(map(int, line.split())); alt_pds.append([tuple(t[2 + 4 * c: 6 + 4 * c]) for c in range(t[1])])
    ids = native_ids(alt_pds)
    seen, keep = set(), []
    for i, idv in enumerate(ids):
        if idv not in seen:
            seen.add(idv); keep.append(i)
    reduced = os.path.join(tmp, "reduced.txt")
    with open(reduced, "w") as f:
        f.write(f"{len(keep)}\n")
        for i in keep: f.write("\n".join(blocks[i]) + "\n")
    shadows = [parse(blocks[i]) for i in keep]
    surv, keys, alts, n_c, n_s, *_ = K.candidates_file(reduced)
print(f"level {level}: {len(shadows)} shadows, {n_c} diagrams built, {len(surv)} survivors of simplify()", flush=True)
pds = [pd_code(shadows[int(si)], int(bits)) for si, bits in surv]
sid = native_ids(pds)
cnt = collections.Counter()
import snappy
cache = {}
with open(out, "w") as f:
    for k, (pd, idv) in enumerate(zip(pds, sid)):
        lv = known.get(idv)
        if lv is None and idv.startswith("H:"):
            if idv not in cache:                       # re-canonise to the fixpoint of SnapPy's isometry signature
                cur = idv[2:]
                try:
                    for _ in range(3):
                        nxt = snappy.Manifold(cur).isometry_signature()
                        if nxt == cur: break
                        cur = nxt
                except Exception: pass
                cache[idv] = known.get("H:" + cur)
            lv = cache[idv]
        if lv is None: cnt["unknown"] += 1; continue
        if lv < 0 or not idv.startswith("H:"): cnt["composite_or_nonhyp"] += 1; continue
        lab = 1 if lv < level else 0
        cnt["reducible" if lab else "minimal"] += 1
        f.write(f"{lab} {k} {level} {idv} " + " ".join(str(v) for c in pd for v in c) + "\n")
print(dict(cnt), flush=True)
