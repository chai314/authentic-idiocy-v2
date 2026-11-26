"""Shared helpers for the Theorem 1.3 test (Davies-Juhasz-Lackenby-Tomasev, arXiv 2111.15323).

* kappa(p, q): Definition 4.2 recursion (copied verbatim from ../exp3_kappa.py, which asserts it on T(2,3), T(2,5), T(3,4)).
* tw(cl): twisting parameter (Definition 1.2): coprime (p, q), p even, q odd and >= 0, minimising |cl*p + 2*pi*i*q|,
  ties -> lexicographically smallest. Exact (not grid-limited) search: |p*Re(cl)| <= |value| <= 2*pi (candidate (0,1)).
* abelianisation of a knot group presentation (generator -> Z) and linking number of a word.
"""
import sys
from fractions import Fraction
from functools import lru_cache
from math import gcd, lcm, pi, floor
import numpy as np

sys.setrecursionlimit(20000)


@lru_cache(maxsize=None)
def kappa(p, q):
    if p == 0 or q == 0:
        return 0
    if p < 0:
        return -kappa(-p, q)
    if q < 0:
        return -kappa(p, -q)
    if p < q:
        return kappa(q, p)                                   # rule (6)
    if p > 2 * q:
        return kappa(p - 2 * q, q) - (1 if q % 2 == 1 else 0)   # rules (1), (2)
    if p == 2 * q:
        return -1                                            # rule (3)
    if p == q:
        raise ValueError("p == q cannot occur for coprime (even, odd) pairs")
    return -kappa(q, 2 * q - p) - (1 if q % 2 == 1 else 2)   # rules (4), (5)


assert -(4 * 3) / 2 - kappa(4, 3) == -6
assert -(2 * 3) / 2 - kappa(2, 3) == -2
assert -(2 * 5) / 2 - kappa(2, 5) == -4


def wrap_im(theta):
    """Wrap an angle to (-pi, pi]."""
    t = (theta + pi) % (2 * pi) - pi
    return pi if t == -pi else t


def tw(re, im):
    """Twisting parameter (p, q) of a geodesic with complex length re + i*im (Im wrapped to (-pi, pi]).
    Exact search: any minimiser has |p|*re <= |p*z + 2*pi*i*q| <= 2*pi (because (0, 1) is a candidate)."""
    z = complex(re, wrap_im(im))
    P = min(int(2 * pi / max(re, 1e-9)) + 2, 20000)
    ps = np.arange(-(P + P % 2), P + P % 2 + 1, 2)      # even integers, includes 0
    qstar = -ps * z.imag / (2 * pi)                       # real minimiser of the imaginary part
    base = (2 * np.floor(qstar / 2) + 1).astype(np.int64)  # an odd integer next to q*
    pp = np.concatenate([ps] * 7)
    qq = np.concatenate([base + off for off in (-6, -4, -2, 0, 2, 4, 6)])
    m = qq > 0                                            # (p,q) ~ (-p,-q): normalise q > 0 (q is odd, never 0)
    pp, qq = pp[m], qq[m]
    g = np.gcd(np.abs(pp), qq)
    m = g == 1
    pp, qq = pp[m], qq[m]
    pp = np.concatenate([pp, [0]]); qq = np.concatenate([qq, [1]])   # (0,1) always allowed
    val = np.abs(z * pp + 2j * pi * qq)
    vmin = val.min()
    tol = 1e-9 * max(1.0, vmin)
    idx = np.nonzero(val <= vmin + tol)[0]
    return min((int(pp[i]), int(qq[i])) for i in idx)


def tw_bruteforce(re, im, PMAX=400, QMAX=400):
    """Slow reference implementation used only for testing."""
    z = complex(re, wrap_im(im))
    best = None
    PMAX -= PMAX % 2
    for p in range(-PMAX, PMAX + 1, 2):
        for q in range(1, QMAX, 2):
            if gcd(abs(p), q) != 1:
                continue
            v = abs(z * p + 2j * pi * q)
            key = (round(v, 9), p, q)
            if best is None or key < best:
                best = key
    return best[1], best[2]


# ---------- abelianisation / linking number ----------

def nullspace_basis(num_gens, relators):
    """Integer basis (over Q) of {a : sum of exponents of a on every relator = 0} = Hom(G, Z)."""
    n = num_gens
    A = []
    for r in relators:
        row = [Fraction(0)] * n
        for x in r:
            row[abs(x) - 1] += 1 if x > 0 else -1
        A.append(row)
    piv = []
    row = 0
    for c in range(n):
        p = None
        for i in range(row, len(A)):
            if A[i][c] != 0:
                p = i
                break
        if p is None:
            continue
        A[row], A[p] = A[p], A[row]
        pv = A[row][c]
        A[row] = [x / pv for x in A[row]]
        for i in range(len(A)):
            if i != row and A[i][c] != 0:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[row])]
        piv.append(c)
        row += 1
    basis = []
    for f in [c for c in range(n) if c not in piv]:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for i, c in enumerate(piv):
            v[c] = -A[i][f]
        L = 1
        for x in v:
            L = lcm(L, x.denominator)
        v = [int(x * L) for x in v]
        g = 0
        for x in v:
            g = gcd(g, abs(x))
        basis.append([x // g for x in v])
    return basis


def abelianisation_vector(num_gens, relators):
    """Primitive integer vector a with sum_{letters x of r} sign(x)*a[|x|-1] = 0 for every relator r.
    For a knot group the solution space is 1-dimensional (H_1 = Z); raises otherwise."""
    n = num_gens
    A = []
    for r in relators:
        row = [Fraction(0)] * n
        for x in r:
            row[abs(x) - 1] += 1 if x > 0 else -1
        A.append(row)
    piv = []
    row = 0
    for c in range(n):
        p = None
        for i in range(row, len(A)):
            if A[i][c] != 0:
                p = i
                break
        if p is None:
            continue
        A[row], A[p] = A[p], A[row]
        pv = A[row][c]
        A[row] = [x / pv for x in A[row]]
        for i in range(len(A)):
            if i != row and A[i][c] != 0:
                f = A[i][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[row])]
        piv.append(c)
        row += 1
    free = [c for c in range(n) if c not in piv]
    if len(free) != 1:
        raise ValueError("H_1 has rank %d (expected 1)" % len(free))
    f = free[0]
    v = [Fraction(0)] * n
    v[f] = Fraction(1)
    for i, c in enumerate(piv):
        v[c] = -A[i][f]
    L = 1
    for x in v:
        L = lcm(L, x.denominator)
    v = [int(x * L) for x in v]
    g = 0
    for x in v:
        g = gcd(g, abs(x))
    return [x // g for x in v]


def linking_number(a, word_list):
    return sum((a[abs(x) - 1] if x > 0 else -a[abs(x) - 1]) for x in word_list)


def word_is_power(wl):
    """True if the cyclically reduced integer word is a proper power u^k, k>=2 (as a free word)."""
    # cyclic free reduction
    st = []
    for x in wl:
        if st and st[-1] == -x:
            st.pop()
        else:
            st.append(x)
    while len(st) >= 2 and st[0] == -st[-1]:
        st = st[1:-1]
    n = len(st)
    for d in range(1, n // 2 + 1):
        if n % d == 0 and st == st[:d] * (n // d):
            return True
    return False
