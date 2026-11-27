"""E8: HELD-OUT test of the oracle's closed forms (no fitting here).
   nu(l,q) = 2 l^2 q (1-q) - 2 f (1-f),  f = {l q}
   c(l,q)  = -l + (l - 1 - 2 floor(l q)) (1 - 2 q)
Claims (raw sign: positive trefoil = +2, k = signed number of full twists on l strands):
 (i)  w^l != 1:  sigma_w(K_k) - nu k periodic in k with period ord(w^l), and = sigma_w(K) when w^(lk) = 1
 (iii) gcd(l,d)=1, l k = 1 mod d:  sigma_w(K_k) = sigma_w(L) + nu k + c
 (ii) w^l = 1:  single step of size 2 on one side of k=0 (nu used as given)
Denominators d in {7,8,9,10,11,12,13} and l in {2,...,9} (the oracle's fit used d <= 7 and l <= 6).
Usage: python -I -u e8_heldout_closed_forms.py gen <n_random> <seed> <kmax> <out.json> | check <out.json>
"""
import sys, json, random, math
from fractions import Fraction as F
from math import floor
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import e7_levine_tristram as e7
from e1_gcd_law import is_knot

e7.QS = [F(3, 8), F(1, 8), F(2, 9), F(4, 9), F(3, 10), F(5, 12), F(4, 11), F(5, 13), F(2, 7), F(3, 7), F(1, 9), F(1, 12), F(1, 10), F(1, 11), F(1, 13)]


def nu(l, q):
    f = l * q - floor(l * q); return 2 * l * l * q * (1 - q) - 2 * f * (1 - f)


def cc(l, q): return -l + (l - 1 - 2 * floor(l * q)) * (1 - 2 * q)


def gen(nrand, seed, kmax, outp):
    rng = random.Random(seed); jobs = []
    for l in range(2, 10): jobs.append(([i for i in range(1, l)], l, l, kmax, True))
    ls = [3, 4, 5, 6, 7, 8, 9]
    while len(jobs) < nrand + 8:
        l = rng.choice(ls); n = rng.choice([l, l + 1, l + 2])
        base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 3, n + 8))]
        if is_knot(base, n): jobs.append((base, n, l, kmax, False))
    res = []
    with ProcessPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(e7.family, jobs, chunksize=1)):
            res.append(r); json.dump(res, open(outp, "w"))
            if i % 10 == 0: print(i, flush=True)


def check(path):
    d = json.load(open(path)); K = max(abs(int(k)) for r in d for k in r['k']); ks = list(range(-K, K + 1))
    tot = {"i_periodic": [0, 0], "i_base": [0, 0], "iii": [0, 0], "ii_step": [0, 0]}; bad = []; byl = {}
    for r in d:
        l = r['l']
        for q in e7.QS:
            den = q.denominator
            seq = {k: (r['k'][str(k)] or {}).get(str(q)) for k in ks}
            ok = [k for k in ks if seq[k] is not None]
            if len(ok) < 0.7 * len(ks): continue
            v = nu(l, q); res = {k: seq[k] - float(v) * k for k in ok}
            wl_is_1 = (q * l).denominator == 1
            if not wl_is_1:
                P = (q * l).denominator
                tot["i_periodic"][1] += 1
                if all(abs(res[k] - res[k + P]) < 1e-9 for k in ok if (k + P) in res): tot["i_periodic"][0] += 1
                else: bad.append(("i_periodic", l, str(q)))
                zk = [k for k in ok if (k % P) == 0]
                s0 = seq.get(0)
                if s0 is not None:
                    tot["i_base"][1] += 1
                    if all(abs(res[k] - s0) < 1e-9 for k in zk): tot["i_base"][0] += 1
                    else: bad.append(("i_base", l, str(q)))
            else:
                tot["ii_step"][1] += 1
                vals = sorted(set(round(res[k], 6) for k in ok)); r0 = res.get(0)
                good = len(vals) <= 2
                if good and len(vals) == 2 and r0 is not None:
                    other = [k for k in ok if abs(res[k] - r0) > 1e-9]; sides = set(1 if k > 0 else -1 for k in other); inc = sorted(abs(k) for k in other)
                    good = len(sides) == 1 and inc == list(range(inc[0], K + 1)) and abs(abs(vals[1] - vals[0]) - 2) < 1e-9
                if good: tot["ii_step"][0] += 1
                else: bad.append(("ii_step", l, str(q), vals))
            if math.gcd(l, den) == 1 and r.get('L') and r['L'].get(str(q)) is not None:
                for k in ok:
                    if (l * k - 1) % den == 0:
                        tot["iii"][1] += 1; byl.setdefault((l, str(q)), 0); byl[(l, str(q))] += 1
                        if abs(seq[k] - (r['L'][str(q)] + float(v) * k + float(cc(l, q)))) < 1e-9: tot["iii"][0] += 1
                        else: bad.append(("iii", l, str(q), k, seq[k], r['L'][str(q)]))
    for k, (a, b) in tot.items(): print(f"{k}: {a}/{b} pass")
    print("(iii) cells (l,q) covered:", len(byl), "| min cases per cell", min(byl.values()) if byl else 0, "| l values", sorted(set(c[0] for c in byl)), "| denominators", sorted(set(F(c[1]).denominator for c in byl)))
    print("violations:", bad[:12])


if __name__ == "__main__":
    if sys.argv[1] == "gen": gen(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else: check(sys.argv[2])
