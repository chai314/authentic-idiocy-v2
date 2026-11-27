"""Label-preserving transformations of a PD diagram (Regina): mirror, orientation reversal, rotation, Reidemeister-3 walks."""
import random
import regina


def r3_walk(L, steps, r):
    L = regina.Link(L)
    for _ in range(steps):
        moves = [(c, s) for c in range(L.size()) for s in (0, 1) if L.hasR3(L.crossing(c), s)]
        if not moves:
            break
        c, s = r.choice(moves)
        L.r3(L.crossing(c), s)
    return L


def variants(pd, r, kinds):
    L = regina.Link.fromPD([tuple(t) for t in pd])
    outv = {}
    for k in kinds:
        M = regina.Link(L)
        if k == "mirror": M.reflect()
        elif k == "reverse": M.reverse()
        elif k == "rotate": M.rotate()
        elif k == "r3": M = r3_walk(M, r.randint(1, 4), r)
        elif k == "mirror+r3": M.reflect(); M = r3_walk(M, r.randint(1, 4), r)
        outv[k] = [tuple(t) for t in M.pdData()]
    return outv


