"""Designed experiment: how does the signature residual depend on the linking number of a short geodesic and on its twisting?

Usage: python -I -u designed_twist.py <out.csv> <reps> [procs]
Braid word = random base word on N = l + 2 strands + a block of m full twists on l adjacent strands, (s_a ... s_{a+l-2})^(l*m) with
overall sign eps = +-1. In a braid closure all strands run the same way, so the axis of the twist region has linking number l with K, and
for large m it becomes a short closed geodesic. For each knot we record the signature (Seifert matrix, sign calibrated as in the
generator: sigma = -sig_raw), the natural slope, the shortest geodesic (length, torsion angle, linking number, tw, kappa), and
r = sigma - slope/2.  Everything reuses analyse() of gen_knots.py (validated in theorem-hypothesis-test.md).
"""
import sys, os, random, warnings, signal
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from multiprocessing import Pool
from gen_knots import analyse, perm_is_knot
from tk_common import tw, kappa


def make(l, m, eps, rng):
    N = l + 2
    a = rng.randint(1, N - l + 1)                       # first strand of the twist region
    base = [rng.choice([-1, 1]) * rng.randint(1, N - 1) for _ in range(rng.randint(8, 14))]
    block = [eps * (a + i) for i in range(l - 1)] * (l * m)
    pos = rng.randint(0, len(base))
    return base[:pos] + block + base[pos:], N


class _Timeout(Exception):
    pass


def _alarm(*a):
    raise _Timeout()


def one(args):
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(60)           # per-knot timeout (seconds)
    try:
        return _one(args)
    except _Timeout:
        return None
    finally:
        signal.alarm(0)


def _one(args):
    l, m, eps, seed = args
    rng = random.Random(seed)
    for _ in range(50):
        w, N = make(l, m, eps, rng)
        if perm_is_knot(w, N):
            break
    else:
        return None
    try:
        status, row = analyse(w, 1.0)
    except Exception:
        return None
    if status != "ok" or row.get("geo") in (None, []) or row.get("geo_status") != "ok":
        return None
    lon = complex(row["lam_re"], row["lam_im"]); mer = complex(row["mu_re"], row["mu_im"])
    slope = (lon / mer).real; sigma = -row["sig_raw"]
    g = row["geo"][0]
    p, q = tw(g[0], g[1])
    return dict(l=l, m=m, eps=eps, ncross=len(w), volume=row["volume"], sigma=sigma, slope=slope, r=sigma - slope / 2,
                g_len=g[0], g_tors=g[1], g_lk=g[2], n_geo=len(row["geo"]), tw_p=p, tw_q=q, kappa=kappa(p, q) if p is not None else np.nan,
                braid=" ".join(map(str, w)))


if __name__ == "__main__":
    import json, subprocess
    from concurrent.futures import ThreadPoolExecutor
    if len(sys.argv) == 6 and sys.argv[1] == "--one":          # worker mode: one knot, JSON on stdout
        r = _one((int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])))
        print(json.dumps(r, default=lambda x: None if x is None else float(x)))
        sys.exit(0)
    out, reps = sys.argv[1], int(sys.argv[2]); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    MMAX = {2: 10, 3: 6, 4: 4, 5: 2}                                  # default grid: (l-1)*l*m <= 48 crossings in the twist block
    OFFSET = 0
    if len(sys.argv) > 4:                                             # optional grid "4:6,5:4,6:3" and seed offset
        MMAX = {int(a.split(":")[0]): int(a.split(":")[1]) for a in sys.argv[4].split(",")}
        OFFSET = int(sys.argv[5]) if len(sys.argv) > 5 else 100000
    jobs = [(l, m, eps, OFFSET + 1000 * l + 100 * m + 10 * (eps > 0) + k) for l in MMAX for m in range(1, MMAX[l] + 1) for eps in (1, -1) for k in range(reps)]

    def run(job):                                                    # each knot in its own process with a hard timeout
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
