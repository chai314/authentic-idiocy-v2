"""E1: exact test of the 'gcd law' for cyclic-branched-cover torsion under full twists.

Setup. Base braid beta on n strands closing to a knot; full twist FT_l on strands 1..l; K_m = closure(beta * FT_l^(eps*m)).
The axis of the twist links K l times.  Conjecture (A1):
  for omega^p = 1, omega != 1:
    * omega^l != 1  ->  |Delta_{K_m}(omega)| depends only on m mod ord(omega^l)   (periodic)
    * omega^l == 1  ->  |Delta_{K_m}(omega)| = |a + b m| for m past its sign change (affine)
  hence T_p(m) = |H_1(Sigma_p(K_m))| = prod_{omega^p=1, omega!=1} |Delta(omega)| is a quasi-polynomial in m,
  of degree <= gcd(p,l)-1 and period dividing p/gcd(p,l), eventually.

Independent implementation: reduced Burau representation evaluated numerically at roots of unity
(Delta(t) * (1+t+...+t^(n-1)) = det(I - psi(beta)), up to a unit).  To avoid dividing by zero at
omega^n = 1 the base braid is Markov-stabilised to n' strands with gcd(n', p) = 1.

Usage: python -I -u e1_gcd_law.py validate           (compare with SnapPy's HFK-based Alexander polynomial)
       python -I -u e1_gcd_law.py run <n_families> <seed> <out.json> [M]
"""
import sys, json, math, cmath, random
import numpy as np

PS = [2, 3, 4, 5, 6]


def gen_matrix(N, i, t, inverse=False):
    """Reduced Burau matrix of sigma_i (1-based) on N+1 strands, size N x N."""
    A = np.eye(N, dtype=complex)
    r = i - 1
    if r - 1 >= 0: A[r, r - 1] = t
    A[r, r] = -t
    if r + 1 < N: A[r, r + 1] = 1
    return np.linalg.inv(A) if inverse else A


def word_matrix(word, nstr, t):
    N = nstr - 1
    M = np.eye(N, dtype=complex)
    for g in word:
        M = M @ gen_matrix(N, abs(g), t, inverse=g < 0)
    return M


def alex_abs_from_matrix(M, nstr, t):
    N = nstr - 1
    return abs(np.linalg.det(np.eye(N) - M)) / abs(sum(t ** k for k in range(nstr)))


def full_twist(l, sign):
    w = []
    for _ in range(l): w += [sign * i for i in range(1, l)]
    return w


def is_knot(word, n):
    perm = list(range(n))
    for g in word:
        i = abs(g) - 1; perm[i], perm[i + 1] = perm[i + 1], perm[i]
    seen, c = set(), 0
    for s in range(n):
        if s not in seen:
            c += 1; x = s
            while x not in seen: seen.add(x); x = perm[x]
    return c == 1


def stabilise(word, n, p):
    """Markov-stabilise (positively) until gcd(n', p) = 1.  Returns word', n'."""
    w = list(word); nn = n
    while math.gcd(nn, p) != 1:
        w.append(nn); nn += 1
    return w, nn


def torsion_table(base, n, l, eps, p, M):
    """T_p(m) for m = 0..M and per-omega |Delta| tables."""
    w, nn = stabilise(base, n, p)
    oms = [cmath.exp(2j * math.pi * k / p) for k in range(1, p)]
    Bm = [word_matrix(w, nn, om) for om in oms]
    Fm = [word_matrix(full_twist(l, eps), nn, om) for om, _ in zip(oms, oms)]
    per = [[] for _ in oms]
    Pw = [np.eye(nn - 1, dtype=complex) for _ in oms]
    for m in range(M + 1):
        for j, om in enumerate(oms):
            per[j].append(alex_abs_from_matrix(Bm[j] @ Pw[j], nn, om))
            Pw[j] = Pw[j] @ Fm[j]
    T = [float(np.prod([per[j][m] for j in range(len(oms))])) for m in range(M + 1)]
    return T, per, oms


def finite_diff(seq, order):
    s = list(seq)
    for _ in range(order): s = [s[i + 1] - s[i] for i in range(len(s) - 1)]
    return s


def tail_poly_degree(seq, g):
    """Smallest tail start j0 such that seq[j0:] is a polynomial of degree <= g-1 (all g-th differences zero,
    at least 3 of them).  Returns (j0, observed degree) or None."""
    L = len(seq)
    for j0 in range(0, L - (g + 3) + 1):
        tail = seq[j0:]
        if all(d == 0 for d in finite_diff(tail, g)):
            deg = -1
            for o in range(0, g):
                if any(d != 0 for d in finite_diff(tail, o)): deg = g - 1 if False else o
            # degree = largest o with nonzero o-th difference, i.e. polynomial degree o  (o-th diff constant nonzero)
            deg = max([o for o in range(0, g) if any(d != 0 for d in finite_diff(tail, o))] or [-1])
            return j0, deg
    return None


def test_family(base, n, l, eps, M):
    out = {}
    for p in PS:
        T, per, oms = torsion_table(base, n, l, eps, p, M)
        Ti = [int(round(x)) for x in T]
        integral = all(abs(x - r) < 1e-5 * max(1.0, abs(r)) for x, r in zip(T, Ti))
        g = math.gcd(p, l); P = p // g
        rec = {"g": g, "P": P, "integral": integral, "T": Ti[: min(len(Ti), 16)], "classes": [], "pass": True}
        for r in range(P):
            seq = Ti[r::P]
            res = tail_poly_degree(seq, g)
            if res is None:
                rec["pass"] = False; rec["classes"].append(None)
            else:
                j0, deg = res
                rec["classes"].append({"start_m": r + P * j0, "deg": deg})
        # per-omega statements
        per_ok = True; per_info = []
        for j, om in enumerate(oms):
            k = j + 1
            ordl = None
            wl = om ** l
            # order of omega^l among p-th roots: smallest d with (omega^l)^d == 1
            d = 1
            while abs(wl ** d - 1) > 1e-9: d += 1
            vals = per[j]
            if d == 1:  # omega^l == 1: |Delta| = |a + b m| eventually
                # test: tail where signed affine => second difference of |Delta| zero (sign crossing aside)
                ok = False
                for j0 in range(0, len(vals) - 4):
                    tail = vals[j0:]
                    if max(abs(x) for x in finite_diff(tail, 2)) < 1e-6 * max(1.0, max(tail)): ok = True; break
                per_ok &= ok; per_info.append(("affine", d, ok))
            else:
                ok = all(abs(vals[m] - vals[m + d]) < 1e-6 * max(1.0, vals[m]) for m in range(len(vals) - d))
                per_ok &= ok; per_info.append(("periodic", d, ok))
        rec["per_omega_ok"] = per_ok
        out[p] = rec
    return out


def validate():
    import snappy
    random.seed(7); bad = 0; tot = 0
    t0 = cmath.exp(0.9j)
    for _ in range(4000):
        if tot >= 60: break
        n = random.choice([3, 4, 5, 6])
        w = [random.choice([1, -1]) * random.randint(1, n - 1) for _ in range(random.randint(n + 1, n + 7))]
        if not is_knot(w, n): continue
        K = snappy.Link(braid_closure=w); K.simplify('global')
        h = K.knot_floer_homology()
        co = {}
        for (a, mm), r in h['ranks'].items(): co[a] = co.get(a, 0) + ((-1) ** mm) * r
        ref = abs(sum(c * t0 ** a for a, c in co.items()))
        mine = alex_abs_from_matrix(word_matrix(w, n, t0), n, t0)
        tot += 1
        if abs(ref - mine) > 1e-7 * max(1, ref): bad += 1; print("MISMATCH", w, ref, mine)
    print(f"validated {tot} random knots against HFK Alexander polynomial: {bad} mismatches")


def run(nfam, seed, out, M):
    rng = random.Random(seed); res = []; fams = 0
    while fams < nfam:
        n = rng.choice([4, 5, 6, 7]); l = rng.choice([1, 2, 3, 4, 5, 6])
        if l > n: continue
        base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 2, n + 8))]
        if not is_knot(base, n): continue
        eps = rng.choice([1, -1])
        r = test_family(base, n, l, eps, M)
        res.append({"n": n, "l": l, "eps": eps, "base": base, "by_p": {str(p): v for p, v in r.items()}})
        fams += 1
        if fams % 20 == 0:
            print(fams, flush=True)
    json.dump(res, open(out, "w"))
    # summary
    print(f"\n{nfam} families, M={M}")
    tot = viol = nonint = pervio = 0
    degs = {}
    for rec in res:
        for p, v in rec["by_p"].items():
            tot += 1
            if not v["integral"]: nonint += 1
            if not v["pass"]: viol += 1
            if not v["per_omega_ok"]: pervio += 1
            if v["pass"]:
                for c in v["classes"]:
                    degs.setdefault((int(p), v["g"]), []).append(c["deg"])
    print(f"(family,p) pairs: {tot}; non-integral T: {nonint}; product-law violations: {viol}; per-omega violations: {pervio}")
    print("observed polynomial degree by (p, gcd(p,l)); predicted maximum = gcd-1")
    for k in sorted(degs):
        from collections import Counter
        print(f"  p={k[0]} g={k[1]}: {dict(sorted(Counter(degs[k]).items()))}")


if __name__ == "__main__":
    if sys.argv[1] == "validate": validate()
    else: run(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 30)
