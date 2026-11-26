"""Validation of the building blocks on named knots and an INDEPENDENT check of linking numbers by drilling.

Usage: python -I -u validate_known.py [--ndrill 12]

1. Stevedore 6_1: longitude 3.9279, meridian 0.7237+1.0160i, natural slope 1.8267, signature 0 (values stated in the paper).
2. Hand-checkable abelianisations (simplified fundamental group) for 3_1, 4_1, 5_2, 6_1, 7_4: presentation, solution vector,
   meridian -> +-1, longitude -> 0.
3. Independent linking-number check: for sampled geodesics (words from the kernel length spectrum) drill the geodesic,
   M.drill_word(word); the drilled manifold N is the exterior of the 2-component link K u gamma in S^3. In H_1(N) = Z^2 the
   longitude of K equals lk(K, gamma) * (meridian of gamma) (+ 0 * meridian of K). We compute that coefficient from the
   abelianisation of N's fundamental group and compare |lk| with the one obtained from the abelianisation of M's group.
"""
import sys, os, random, argparse, warnings, signal
from fractions import Fraction
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snappy, spherogram
from snappy.SnapPy import word_as_list
from tk_common import abelianisation_vector, linking_number, nullspace_basis

ap = argparse.ArgumentParser()
ap.add_argument("--ndrill", type=int, default=12)
a = ap.parse_args()

print("=== 1. stevedore 6_1 ===")
L = spherogram.Link("6_1")
M = L.exterior()
mer, lon = M.cusp_translations()[0]
lam = complex(lon)
mu = complex(mer)
S = np.array(L.seifert_matrix(), float)
ev = np.linalg.eigvalsh(S + S.T)
print("longitude", lam, "meridian", mu, "slope Re(lambda/mu) =", (lam / mu).real, "signature(Seifert) =", int(np.sum(ev > 0) - np.sum(ev < 0)))
print("paper: longitude 3.9279, meridian 0.7237+1.0160i, slope 1.8267, signature 0")

print("\n=== 2. abelianisation by hand-checkable examples (simplified group) ===")
for name in ["3_1", "4_1", "5_2", "6_1", "7_4"]:
    M = spherogram.Link(name).exterior()
    G = M.fundamental_group()
    ng = len(G.generators())
    rels = G.relators(as_int_list=True)
    av = abelianisation_vector(ng, rels)
    mw, lw = G.peripheral_curves(as_int_list=True)[0]
    print(f"{name}: gens={G.generators()} relators={G.relators()} -> phi={av}; lk(meridian word {G.peripheral_curves()[0][0]})={linking_number(av, mw)}, lk(longitude word)={linking_number(av, lw)}")

print("\n=== 3. independent linking numbers by drilling ===")
rng = random.Random(7)


def rand_knot():
    while True:
        n = rng.randint(3, 5)
        length = rng.randint(14, 26)
        w = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(length)]
        perm = list(range(n))
        for x in w:
            i = abs(x) - 1
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
        seen = {0}
        j = 0
        while True:
            j = perm[j]
            if j in seen:
                break
            seen.add(j)
        if len(seen) == n:
            return w


class TO(Exception):
    pass


def _h(*x):
    raise TO()


signal.signal(signal.SIGALRM, _h)
n_ok = n_bad = n_fail = 0
n_odd = 0
tried = 0
while tried < a.ndrill:
    w = rand_knot()
    M = spherogram.Link(braid_closure=w).exterior()
    if M.solution_type() != "all tetrahedra positively oriented" or float(M.volume()) < 0.5 or float(M.volume()) > 12:
        continue
    try:
        ks = M.length_spectrum(1.5, full_rigor=True, grouped=False, include_words=True)
    except Exception:
        continue
    if not ks:
        continue
    G = M.fundamental_group(simplify_presentation=False)
    ng = len(G.generators())
    av = abelianisation_vector(ng, G.relators(as_int_list=True))
    for g in ks[:3]:
        tried += 1
        lk_ab = linking_number(av, word_as_list(g.word, ng))
        signal.alarm(60)
        try:
            N = M.drill_word(g.word)
            # check that filling the new cusp with (1,0) gives back M
            Nf = N.copy()
            Nf.dehn_fill((1, 0), 1)
            back = Nf.is_isometric_to(M)
            GN = N.fundamental_group(simplify_presentation=False)
            nn = len(GN.generators())
            rels = GN.relators(as_int_list=True)
            B = nullspace_basis(nn, rels)
            assert len(B) == 2, len(B)
            # phi_1, phi_2 : G_N -> Z span Hom(G_N, Z) (up to finite index); evaluate on peripheral words
            per = GN.peripheral_curves(as_int_list=True)
            ev_ = lambda wd: np.array([sum((b[abs(x) - 1] if x > 0 else -b[abs(x) - 1]) for x in wd) for b in B])
            mK, lK = per[0]
            mG, lG = per[1]
            vm, vl, vg = ev_(mK), ev_(lK), ev_(mG)
            # lK = x*mK + y*mG in Z^2; y = linking number with the drilled geodesic
            Mat = np.array([vm, vg], float).T
            x, y = np.linalg.solve(Mat, vl.astype(float))
            ok = abs(abs(round(y)) - abs(lk_ab)) == 0 and abs(y - round(y)) < 1e-9 and abs(x - round(x)) < 1e-9
            print(f"geodesic cl={complex(g.length):.4f} word-len={len(g.word)}: lk via abelianisation of M = {lk_ab}; via drilled link = {round(y)} (x={round(x)}); fill(1,0) gives M back: {back}; agree: {ok}")
            n_ok += ok
            n_bad += (not ok)
        except TO:
            n_fail += 1
            print("drill timeout")
        except Exception as e:
            n_fail += 1
            print("drill failed:", type(e).__name__, str(e)[:100])
        finally:
            signal.alarm(0)
        if tried >= a.ndrill:
            break
print(f"SUMMARY drilling check: agree={n_ok}, disagree={n_bad}, could not drill={n_fail}")
