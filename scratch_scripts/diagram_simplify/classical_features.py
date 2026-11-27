"""Classical combinatorial certificates of minimality from a PD code: Kauffman states, adequacy, Turaev genus, Jones span.

PD tuple (a, b, c, d): A-smoothing joins (a, d) and (b, c); B-smoothing joins (a, b) and (c, d)  (KnotTheory convention).
State circles = connected components of the graph on edge labels whose edges are the joined pairs.
  s_A, s_B       number of circles in the all-A / all-B state
  adequate_A     no crossing has its two A-strands on the same circle of the all-A state (same for B)
  turaev_genus   (2 + n - s_A - s_B) / 2  (connected diagram)
  jones_span_dev (span of the Jones polynomial in t) - n: equals 0 for reduced alternating diagrams, < 0 otherwise
Kauffman-Murasugi-Thistlethwaite: an adequate diagram has minimal crossing number; span V <= c(K) with equality iff alternating.
"""
import numpy as np


def _components(n, pairs):
    parent = list(range(2 * n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v in pairs:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    return find, len({find(x) for x in range(1, 2 * n + 1)})


def state_features(pd):
    n = len(pd)
    pa = [p for (a, b, c, d) in pd for p in ((a, d), (b, c))]
    pb = [p for (a, b, c, d) in pd for p in ((a, b), (c, d))]
    fa, sA = _components(n, pa)
    fb, sB = _components(n, pb)
    adA = all(fa(a) != fa(b) for (a, b, c, d) in pd)      # strands (a,d) and (b,c) on different circles
    adB = all(fb(a) != fb(c) for (a, b, c, d) in pd)      # strands (a,b) and (c,d) on different circles
    return dict(sA=sA, sB=sB, adA=int(adA), adB=int(adB), turaev=(2 + n - sA - sB) / 2.0)


def jones_span_dev(pd):
    import regina
    L = regina.Link.fromPD([tuple(t) for t in pd])
    J = L.jones()                 # Laurent polynomial in sqrt(t)
    if J.isZero():
        return np.nan
    return (J.maxExp() - J.minExp()) / 2.0 - len(pd)
