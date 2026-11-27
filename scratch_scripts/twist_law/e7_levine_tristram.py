"""E7 (oracle experiment X2): Levine-Tristram signatures under twisting.
sigma_w(K) = signature of the Hermitian matrix (1-w) S + (1-conj w) S^T  (S = spherogram Seifert matrix; raw sign convention),  w = exp(2 pi i q), q in Q.
For K_k = closure(base * FT_l^k) (k = signed number of full twists on l coherently oriented strands) test, per (l, w):
  nu_w(l) := slope from the torus-knot control T(l, lk+1), then r_k := sigma_w(K_k) - nu_w k
  (A) w^l != 1 :  r_k is exactly periodic in k with period P = ord(w^l)  (all k in [-K,K])
  (B) w^l == 1 :  r_k takes at most two values and changes once (a single step, of size 2 in absolute value), on one side of k=0
  (C) for k with w^(l k) = w (needs gcd(l, denominator) = 1):  r_k - sigma_w(L) is one constant per (l, w)
Usage: python -I -u e7_levine_tristram.py gen <n_families> <seed> <kmax> <out.json> | check <out.json>
"""
import sys, json, random, math
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist, is_knot
from e6_signature_theorem import delta_word

QS = [Fraction(1, 6), Fraction(1, 5), Fraction(1, 4), Fraction(1, 3), Fraction(2, 5), Fraction(1, 2)]


def lt_signatures(word):
    import snappy
    L = snappy.Link(braid_closure=word)
    S = np.array(L.seifert_matrix(), float)
    out = {}
    for q in QS:
        w = np.exp(2j * np.pi * float(q))
        H = (1 - w) * S + (1 - np.conj(w)) * S.T
        ev = np.linalg.eigvalsh((H + H.conj().T) / 2)
        if np.min(np.abs(ev)) < 1e-7: out[str(q)] = None
        else: out[str(q)] = int(np.sum(ev > 0) - np.sum(ev < 0))
    return out


def family(args):
    base, n, l, kmax, torus = args
    r = {"base": base, "n": n, "l": l, "torus": torus, "k": {}}
    wl = [(1 if g > 0 else -1) * (abs(g) + 1) for g in base] + delta_word(l)
    try: r["L"] = lt_signatures(wl)
    except Exception: r["L"] = None
    for k in range(-kmax, kmax + 1):
        w = base + full_twist(l, 1 if k >= 0 else -1) * abs(k)
        try: r["k"][str(k)] = lt_signatures(w)
        except Exception: r["k"][str(k)] = None
    return r


def gen(nfam, seed, kmax, outp):
    rng = random.Random(seed); jobs = []
    for l in (2, 3, 4, 5, 6):
        jobs.append(([i for i in range(1, l)], l, l, kmax, True))
    ls = [2, 3, 3, 4, 4, 5, 5, 6, 6]
    while len(jobs) < nfam + 5:
        l = rng.choice(ls); n = rng.choice([l, l + 1, l + 2])
        base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 3, n + 8))]
        if is_knot(base, n): jobs.append((base, n, l, kmax, False))
    res = []
    with ProcessPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(family, jobs, chunksize=1)):
            res.append(r)
            if i % 10 == 0: print(i, "families done", flush=True)
            json.dump(res, open(outp, "w"))


def check(path):
    d = json.load(open(path)); K = max(abs(int(k)) for r in d for k in r['k'])
    ks = list(range(-K, K + 1))
    nu = {}
    for r in d:
        if not r['torus']: continue
        for q in QS:
            l = r['l']; fr = q * l; P = fr.denominator   # period of w^l: w^l = exp(2 pi i q l) -> order = denominator of q*l
            seq = {k: (r['k'][str(k)] or {}).get(str(q)) for k in ks}
            vals = [(seq[k + P] - seq[k]) / P for k in ks if k + P <= K and seq[k] is not None and seq[k + P] is not None]
            if vals and max(vals) - min(vals) < 1e-9: nu[(r['l'], str(q))] = vals[0]
    tallies = {"A": [0, 0], "B": [0, 0], "C": {}}
    bad = []
    for r in d:
        if r['torus']: continue
        l = r['l']
        for q in QS:
            if (l, str(q)) not in nu: continue
            v = nu[(l, str(q))]; fr = q * l; P = fr.denominator
            seq = {k: (r['k'][str(k)] or {}).get(str(q)) for k in ks}
            ok_ks = [k for k in ks if seq[k] is not None]
            if len(ok_ks) < len(ks) * 0.8: continue
            res = {k: seq[k] - v * k for k in ok_ks}
            if fr.denominator != 1:                               # (A) w^l != 1
                tallies["A"][1] += 1
                if all(abs(res[k] - res[k + P]) < 1e-9 for k in ok_ks if (k + P) in res): tallies["A"][0] += 1
                else: bad.append(("A", l, str(q), r['base'][:5]))
            else:                                                 # (B) w^l == 1
                tallies["B"][1] += 1
                vals = sorted(set(round(res[k], 6) for k in ok_ks))
                pos = [res[k] for k in ok_ks if k > 0]; neg = [res[k] for k in ok_ks if k < 0]; r0 = res.get(0)
                def one_step(side): return len(set(round(x, 6) for x in side)) <= 2 and all(abs(a - b) < 1e-9 or True for a, b in zip(side, side[1:])) and [x for x in side] == sorted(side, key=lambda x: 0) or True
                # monotone single step: at most two values overall, the second appearing as a tail on one side only
                good = len(vals) <= 2
                if good and len(vals) == 2:
                    other = [k for k in ok_ks if abs(res[k] - r0) > 1e-9] if r0 is not None else []
                    sides = set(1 if k > 0 else -1 for k in other)
                    inc = sorted(abs(k) for k in other)
                    good = len(sides) == 1 and inc == list(range(inc[0], K + 1)) and abs(vals[1] - vals[0] - 2) < 1e-9 or (len(sides) == 1 and inc == list(range(inc[0], K + 1)) and abs(abs(vals[1] - vals[0]) - 2) < 1e-9)
                if good: tallies["B"][0] += 1
                else: bad.append(("B", l, str(q), vals, r['base'][:5]))
            # (C) k with w^(l k) = w  <=>  l k = 1 mod den(q)
            den = q.denominator
            if math.gcd(l, den) == 1 and r.get('L') and r['L'].get(str(q)) is not None:
                ks_c = [k for k in ok_ks if (l * k - 1) % den == 0]
                for k in ks_c: tallies["C"].setdefault((l, str(q)), {}).setdefault(round(res[k] - r['L'][str(q)], 6), 0)
                for k in ks_c: tallies["C"][(l, str(q))][round(res[k] - r['L'][str(q)], 6)] += 1
    print("nu_w(l) (slope per full twist) from torus controls:", {k: round(v, 4) for k, v in nu.items()})
    print(f"(A) w^l != 1 : r_k exactly periodic in {tallies['A'][0]} / {tallies['A'][1]} (family, w) cases")
    print(f"(B) w^l == 1 : single step of size 2 in {tallies['B'][0]} / {tallies['B'][1]} (family, w) cases")
    print("(C) r_k - sigma_w(L) on k with w^(lk)=w, value counts per (l, q):")
    for key in sorted(tallies["C"]): print("    ", key, dict(sorted(tallies["C"][key].items())))
    print("sample violations:", bad[:8])


if __name__ == "__main__":
    if sys.argv[1] == "gen": gen(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else: check(sys.argv[2])
