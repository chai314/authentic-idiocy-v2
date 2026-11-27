"""Cheap local features of a PD diagram (no Regina calls).

Faces are traced from the PD code (slots 0..3 counterclockwise, slots 1 and 3 on the over strand). Every edge joins two
slots; it is 'oo' if both ends are over, 'uu' if both are under, 'ou' otherwise (alternating). A reduced alternating
diagram has no oo/uu edges. A bigon whose two edges are one oo and one uu is an R2 candidate; a triangle with one oo,
one uu and one alternating edge is an R3 candidate (the strand that is over at both corners / under at both corners).
Feature vector: excess crossings, crossings, writhe, number of oo, uu edges, and the histogram of faces over
(size k = 1..4, #oo edges, #uu edges on the boundary), plus counts of faces of size >= 5.
"""
import numpy as np

K_MAX = 4
_COMBOS = [(k, a, b) for k in range(1, K_MAX + 1) for a in range(k + 1) for b in range(k + 1 - a)]
_INDEX = {c: i for i, c in enumerate(_COMBOS)}
NFEAT = 5 + len(_COMBOS) + 1


def faces_and_edges(pd):
    n = len(pd)
    ends = {}
    for c, t in enumerate(pd):
        for s, lab in enumerate(t):
            ends.setdefault(lab, []).append((c, s))
    other = {}
    for lab, e in ends.items():
        (c1, s1), (c2, s2) = e
        other[(c1, s1)] = (c2, s2); other[(c2, s2)] = (c1, s1)
    seen, faces = set(), []
    for c in range(n):
        for s in range(4):
            if (c, s) in seen:
                continue
            face, d = [], (c, s)
            while d not in seen:          # orbit of d -> rotate(opposite(d)); every dart lies on one face
                seen.add(d)
                face.append(d)
                c2, s2 = other[d]
                d = (c2, (s2 + 1) % 4)
            faces.append(face)
    return faces, other


def features(pd, n0):
    n = len(pd)
    faces, other = faces_and_edges(pd)
    assert len(faces) == n + 2, "face tracing failed"

    def etype(cs):
        c, s = cs
        c2, s2 = other[cs]
        a, b = s % 2, s2 % 2           # 1 = over end
        return "oo" if a == 1 and b == 1 else ("uu" if a == 0 and b == 0 else "ou")

    hist = np.zeros(len(_COMBOS) + 1)
    for f in faces:
        k = len(f)
        if k > K_MAX:
            hist[-1] += 1
            continue
        types = [etype(e) for e in f]
        hist[_INDEX[(k, types.count("oo"), types.count("uu"))]] += 1
    noo = nuu = 0
    for (c, s), (c2, s2) in other.items():
        if (c, s) < (c2, s2):
            t = etype((c, s))
            noo += t == "oo"; nuu += t == "uu"
    wr = sum(1 if (l - j) % (2 * n) == 1 else -1 for (i, j, k, l) in pd)
    return np.concatenate([[n - n0, n, wr, noo, nuu], hist])
