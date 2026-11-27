"""Fixed-base sweep: the same random base braid with m = 1..M full twists on l strands. Tests how r = sigma - slope/2 depends on m.

Usage: python -I -u designed_sweep.py <out.csv> <n_bases> [procs]
Prediction from the Dehn-filling picture (twisting m times along an axis C with lk(K, C) = l adds l^2 m to the framing, so slope/2 moves by about
-l^2 m / 2) combined with the exact torus-link signatures (even l: sigma = -(l^2/2) m + (l - 1); odd l: slope -(l^2 - 1)/2 per twist plus a
period-2 oscillation):  for EVEN l, r stabilises to a base-dependent constant as m grows; for ODD l, r drifts by about +1/2 per full twist
(the theorem's -kappa(tw) ~ p/2 growth) with an m-parity effect.
"""
import sys, os, random, warnings, json, subprocess
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor

MMAX = {2: 12, 3: 8, 4: 5, 5: 3, 6: 2}


def make_fixed(l, base_id):
    """Random base (retrying until the closure is a knot; a full twist is a pure braid, so this does not depend on m)."""
    from gen_knots import perm_is_knot
    rng = random.Random(7919 * l + base_id)
    N = l + 2
    for _ in range(500):
        a = rng.randint(1, N - l + 1)
        base = [rng.choice([-1, 1]) * rng.randint(1, N - 1) for _ in range(rng.randint(8, 14))]
        pos = rng.randint(0, len(base))
        block = [(a + i) for i in range(l - 1)] * l
        if perm_is_knot(base[:pos] + block + base[pos:], N):
            return a, base, pos, N
    return a, base, pos, N


def word_for(l, base_id, m):
    from gen_knots import perm_is_knot
    a, base, pos, N = make_fixed(l, base_id)
    block = [(a + i) for i in range(l - 1)] * (l * m)
    w = base[:pos] + block + base[pos:]
    return (w, N) if perm_is_knot(w, N) else (None, N)


def one(l, base_id, m):
    from gen_knots import analyse
    from tk_common import tw, kappa
    w, N = word_for(l, base_id, m)
    if w is None:
        return None
    status, row = analyse(w, 1.0)
    if status != "ok" or row.get("geo_status") != "ok" or not row.get("geo"):
        return None
    lon = complex(row["lam_re"], row["lam_im"]); mer = complex(row["mu_re"], row["mu_im"])
    slope = (lon / mer).real; sigma = -row["sig_raw"]
    g = row["geo"][0]; p, q = tw(g[0], g[1])
    return dict(l=l, base=base_id, m=m, ncross=len(w), volume=row["volume"], sigma=sigma, slope=slope, r=sigma - slope / 2,
                g_len=g[0], g_lk=g[2], tw_p=p, tw_q=q, kappa=kappa(p, q))


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--one":
        r = one(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
        print(json.dumps(r, default=float))
        sys.exit(0)
    out, nb = sys.argv[1], int(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    ls = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [l for l in MMAX if l <= 5]     # which linking numbers
    off = int(sys.argv[5]) if len(sys.argv) > 5 else 0                                                      # base-id offset (new bases)
    jobs = [(l, off + b, m) for l in ls for b in range(nb) for m in range(1, MMAX[l] + 1)]

    def run(job):
        try:
            p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--one", *map(str, job)], capture_output=True, text=True, timeout=90)
            line = [x for x in p.stdout.splitlines() if x.startswith("{") or x == "null"]
            return json.loads(line[-1]) if line else None
        except Exception:
            return None
    with ThreadPoolExecutor(procs) as ex:
        res = [r for r in ex.map(run, jobs) if r]
    pd.DataFrame(res).to_csv(out, index=False)
    print("jobs", len(jobs), "kept", len(res))
