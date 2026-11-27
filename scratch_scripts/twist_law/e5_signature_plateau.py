"""E5: signature of twisted knots.  For K_m = closure(base * FT_l^(eps m)):
   (i) does sigma(K_m) + kappa*eps*l^2*m/2 become constant (even l) / 2-periodic (odd l)?
   (ii) is the plateau  sigma_inf = sigma(L) + f(l, eps)  for the link L = K u C (C the axis, lk = +l), with f a function of (l, eps) only?
Signature = signature of S + S^T from spherogram's Seifert matrix (raw sign; kappa = +-1 is fitted, not assumed).

Usage: python -I -u e5_signature_plateau.py <n_families> <seed> <out.json> <l list>
"""
import sys, json, random
from collections import defaultdict, Counter
import numpy as np
import snappy
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist, is_knot


def delta(l): return list(range(1, l + 1)) + list(range(l, 0, -1))


def sig(word):
    L = snappy.Link(braid_closure=word)
    S = np.array(L.seifert_matrix(), float)
    ev = np.linalg.eigvalsh(S + S.T)
    if np.min(np.abs(ev)) < 1e-8: return None
    return int(np.sum(ev > 0) - np.sum(ev < 0))


if __name__ == "__main__":
    nfam, seed, outp, ls = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
    rng = random.Random(seed); out = []
    while len(out) < nfam:
        l = rng.choice(ls); n = rng.choice([max(l, 4), max(l, 5), max(l, 6)])
        base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 3, n + 8))]
        if not is_knot(base, n): continue
        wl = [(1 if g > 0 else -1) * (abs(g) + 1) for g in base] + delta(l)
        sL = sig(wl)
        rec = {"l": l, "n": n, "base": base, "sigma_L": sL}
        for eps in (1, -1):
            seq = [sig(base + full_twist(l, eps) * m) for m in range(0, 13)]
            rec[f"seq_eps{eps}"] = seq
        out.append(rec)
        json.dump(out, open(outp, "w"))
        if len(out) % 10 == 0: print(len(out), flush=True)
    # analysis
    print("\nl, eps, kappa-fit : fraction of families whose sigma_m + kappa*eps*l^2*m/2 is constant (even) / 2-periodic (odd) for m=6..12")
    for l in sorted(set(r['l'] for r in out)):
        for eps in (1, -1):
            res = {}
            for kappa in (1, -1):
                good = 0; tot = 0
                for r in out:
                    if r['l'] != l: continue
                    s = r[f"seq_eps{eps}"]
                    if any(x is None for x in s[6:]): continue
                    tot += 1
                    c = [s[m] + kappa * eps * l * l * m / 2 for m in range(6, 13)]
                    if l % 2 == 0: ok = max(c) - min(c) < 1e-9
                    else: ok = all(abs(c[i] - c[i + 2]) < 1e-9 for i in range(len(c) - 2))
                    good += ok
                res[kappa] = (good, tot)
            print(f"l={l} eps={eps:+d}: kappa=+1: {res[1][0]}/{res[1][1]}   kappa=-1: {res[-1][0]}/{res[-1][1]}")
    print("\nplateau - sigma(L)  by (l, eps)  [even l; plateau = sigma_m + kappa*eps*l^2*m/2 at m=12 with the kappa that fits]")
    tab = defaultdict(list)
    for r in out:
        l = r['l']
        if l % 2 or r['sigma_L'] is None: continue
        for eps in (1, -1):
            s = r[f"seq_eps{eps}"]
            if any(x is None for x in s[6:]): continue
            for kappa in (1, -1):
                c = [s[m] + kappa * eps * l * l * m / 2 for m in range(6, 13)]
                if max(c) - min(c) < 1e-9: tab[(l, eps, kappa)].append(c[-1] - r['sigma_L']); tab[(l, eps, kappa, 'raw')].append(c[-1])
    for k in sorted(tab, key=lambda x: (x[0], x[1], x[2], len(x))):
        if len(k) == 3: print(k, "plateau - sigma(L): ", dict(sorted(Counter(tab[k]).items())))
