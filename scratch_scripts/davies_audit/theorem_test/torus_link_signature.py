"""Exact signature of the torus link T(p, q) (Gordon-Litherland-Murasugi / Brieskorn lattice-point count) and the non-linear part of the
signature of m full twists on l strands, T(l, l*m).  Used to ask whether the designed-twist residuals r(l, m) are the 'excess' over a linear law in m.
sigma(T(p,q)) = -( N_plus - N_minus )  with  N counts lattice points (i, j), 1 <= i <= p-1, 1 <= j <= q-1 by whether
i/p + j/q lies in (1/2, 3/2) mod 2 (negative contribution) or not; convention: right-handed torus links have negative signature."""
import numpy as np

def sig_torus(p, q):
    s = 0
    for i in range(1, p):
        for j in range(1, q):
            x = (i / p + j / q) % 2
            s += 1 if (0.5 < x < 1.5) else -1
    return -s            # N_in - N_out with sign so that T(2,3) = -2

assert sig_torus(2, 3) == -2 and sig_torus(2, 5) == -4 and sig_torus(3, 4) == -6, (sig_torus(2,3), sig_torus(2,5), sig_torus(3,4))
print("sanity: sigma(T(2,3)) = %d, T(2,5) = %d, T(3,4) = %d" % (sig_torus(2,3), sig_torus(2,5), sig_torus(3,4)))
print("\nsigma(T(l, l*m)) for m = 1..12, and the deviation from the best straight line in m (fit over m = 4..12):")
for l in range(2, 8):
    ms = np.arange(1, 13); sg = np.array([sig_torus(l, l * m) for m in ms], float)
    A = np.vstack([ms[3:], np.ones(len(ms[3:]))]).T; (a, b), *_ = np.linalg.lstsq(A, sg[3:], rcond=None)
    dev = sg - (a * ms + b)
    print(f"l={l}: slope per full twist {a:+.3f}, intercept {b:+.3f} | sigma = {sg.astype(int).tolist()} | deviation {np.round(dev, 2).tolist()}")
