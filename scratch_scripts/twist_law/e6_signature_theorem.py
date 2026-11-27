"""E6 (oracle experiment X1): exact signature law for twisted knots.
Let k = eps*m be the signed number of full twists on l coherently oriented strands; K_k = closure(base * FT_l^k).
Conway-normalised Alexander polynomial Delta_k (Delta(t)=Delta(1/t), Delta(1)=1) computed EXACTLY (reduced Burau on a shifted unit-circle grid + FFT,
integer coefficients checked).  D(k) := (-1)^(l^2 k / 4) * Delta_k(-1)  (even l).
Claims tested
  (a) even l:  D(k) = A + B k exactly affine over all integers k;  and, with sigma the raw spherogram signature,
               sigma(K_k) = sigma(K_0) + (l^2/2) k - 2 sgn(k) [sign D(k) != sign D(0)]          (kappa' = +1 in the raw convention)
  (b) odd l:   even k: sigma(K_k) = sigma(K_0) + ((l^2-1)/2) k ;   odd k: sigma(K_k) = sigma(L) + ((l^2-1)/2) k - c(l)
Usage: python -I -u e6_signature_theorem.py gen <n_families> <seed> <kmax> <out.json> <l list>   |   check <out.json>
"""
import sys, json, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist, is_knot


def gen_batch(word, n, ts):
    """Reduced Burau matrices psi(word)(t) for all t in ts (batch)."""
    N = n - 1; T = len(ts)
    M = np.broadcast_to(np.eye(N, dtype=complex), (T, N, N)).copy()
    cache = {}
    for g in word:
        key = g
        if key not in cache:
            i = abs(g) - 1
            A = np.broadcast_to(np.eye(N, dtype=complex), (T, N, N)).copy()
            if i - 1 >= 0: A[:, i, i - 1] = ts
            A[:, i, i] = -ts
            if i + 1 < N: A[:, i, i + 1] = 1
            cache[key] = np.linalg.inv(A) if g < 0 else A
        M = M @ cache[key]
    return M


def conway_at_minus1(word, n):
    """Returns (Delta_C(-1) as int, det) for the closure of the braid word on n strands, exact."""
    npos = sum(1 for g in word if g > 0); nneg = len(word) - npos
    R = (n - 1) * max(npos, nneg, 1) + 5
    Npts = 2 * R + 1
    if Npts % 2 == 0: Npts += 1
    rho = np.exp(1j * np.pi / Npts)
    ts = rho * np.exp(2j * np.pi * np.arange(Npts) / Npts)
    M = gen_batch(word, n, ts)
    I = np.eye(n - 1)
    P = np.linalg.det(I - M) * (1 - ts) / (1 - ts ** n)
    F = np.fft.fft(P)
    idx = np.arange(-R, R + 1)
    c = F[idx % Npts] / (Npts * rho ** idx)
    ci = np.rint(c.real).astype(np.int64)
    if np.max(np.abs(c.real - ci)) > 1e-3 or np.max(np.abs(c.imag)) > 1e-3:
        return None
    nz = np.nonzero(ci)[0]
    a, b = idx[nz[0]], idx[nz[-1]]
    if (a + b) % 2: return None
    P1 = int(ci.sum()); Pm1 = int(sum(int(v) * (-1) ** (int(i) % 2) for v, i in zip(ci, idx)))
    if abs(P1) != 1: return None
    s = P1
    return int(s * (-1) ** (((int(a) + int(b)) // 2) % 2) * Pm1)


def sig(word, nstr=None):
    import snappy
    L = snappy.Link(braid_closure=word)
    S = np.array(L.seifert_matrix(), float)
    ev = np.linalg.eigvalsh(S + S.T)
    if np.min(np.abs(ev)) < 1e-8: return None
    return int(np.sum(ev > 0) - np.sum(ev < 0))


def delta_word(l): return list(range(1, l + 1)) + list(range(l, 0, -1))


def family(args):
    base, n, l, kmax, torus = args
    out = {"base": base, "n": n, "l": l, "torus": torus, "k": {}}
    wl = [(1 if g > 0 else -1) * (abs(g) + 1) for g in base] + delta_word(l)
    try: out["sigma_L"] = sig(wl)
    except Exception: out["sigma_L"] = None
    for k in range(-kmax, kmax + 1):
        w = base + full_twist(l, 1 if k >= 0 else -1) * abs(k)
        try:
            s = sig(w)
            d = conway_at_minus1(w, n)
        except Exception:
            s, d = None, None
        out["k"][str(k)] = {"sigma": s, "delta_m1": d}
    return out


def gen(nfam, seed, kmax, outp, ls):
    rng = random.Random(seed); jobs = []
    for l in range(2, 9):
        jobs.append(([i for i in range(1, l)], l, l, kmax, True))     # torus-knot control: base sigma_1..sigma_{l-1}
    while len(jobs) < nfam + 7:
        l = rng.choice(ls); n = rng.choice([l, l + 1, l + 2])
        base = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(rng.randint(n + 3, n + 8))]
        if is_knot(base, n): jobs.append((base, n, l, kmax, False))
    res = []
    with ProcessPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(family, jobs, chunksize=1)):
            res.append(r)
            if i % 10 == 0: print(i, "families done", flush=True)
            json.dump(res, open(outp, "w"))
    print("done", len(res))


def check(path):
    d = json.load(open(path))
    from collections import Counter, defaultdict
    ev_tot = ev_aff_bad = ev_sig_bad = 0; ev_cases = 0; b0 = 0
    odd = defaultdict(Counter); odd_ev_bad = defaultdict(int); odd_ev_tot = defaultdict(int)
    bad_examples = []
    for r in d:
        l = r['l']; ks = sorted(int(k) for k in r['k']); K = {int(k): v for k, v in r['k'].items()}
        s0 = K[0]['sigma']; d0 = K[0]['delta_m1']
        if s0 is None or d0 is None: continue
        if l % 2 == 0:
            if K[1]['delta_m1'] is None: continue
            sgnl = (-1) ** ((l * l // 4) % 2)
            D = {k: (sgnl ** (abs(k) % 2)) * K[k]['delta_m1'] for k in ks if K[k]['delta_m1'] is not None}
            A = D[0]; B = D[1] - D[0]; ev_tot += 1
            if B == 0: b0 += 1
            if any(D[k] != A + B * k for k in D): ev_aff_bad += 1; bad_examples.append(("affine", l, r['base'][:6]))
            for k in ks:
                if K[k]['sigma'] is None or k not in D or D[k] == 0: continue
                pred = s0 + (l * l // 2) * k - 2 * (1 if k > 0 else -1 if k < 0 else 0) * (1 if (D[k] > 0) != (A > 0) else 0)
                ev_cases += 1
                if pred != K[k]['sigma']: ev_sig_bad += 1; bad_examples.append(("sigma", l, k, K[k]['sigma'], pred, r['base'][:6]))
        else:
            sL = r.get('sigma_L')
            for k in ks:
                sk = K[k]['sigma']
                if sk is None: continue
                if k % 2 == 0:
                    odd_ev_tot[l] += 1
                    if sk != s0 + ((l * l - 1) // 2) * k: odd_ev_bad[l] += 1
                elif sL is not None:
                    odd[l][sk - sL - ((l * l - 1) // 2) * k] += 1
    print(f"EVEN l: families {ev_tot} (B=0 in {b0}); D(k) not exactly affine in {ev_aff_bad} families; signature rule violated in {ev_sig_bad} of {ev_cases} (family,k) cases")
    for l in sorted(odd_ev_tot):
        print(f"ODD l={l}: even-k rule (sigma_k = sigma_0 + (l^2-1)/2 k) violated in {odd_ev_bad[l]} of {odd_ev_tot[l]}; odd-k value of sigma_k - sigma(L) - (l^2-1)/2 k: {dict(sorted(odd[l].items()))}")
    print(bad_examples[:10])


if __name__ == "__main__":
    if sys.argv[1] == "gen": gen(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], [int(x) for x in sys.argv[6].split(",")])
    else: check(sys.argv[2])
