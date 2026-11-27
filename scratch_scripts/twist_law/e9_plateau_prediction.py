"""E9: predict the 'unexplained even-linking plateau' of Davies et al.'s residual  r = sigma - slope/2  with NO fitting.
Standard sign: sigma_std = -sigma_raw (positive trefoil -2).  For even l and signed twists k:
   r_inf^(+/-) = sigma_std(K_0) + 2 chi_(+/-) - s_inf / 2,
   chi_(+) = 1 iff B != 0 and k0 = -A/B > 0 ;  chi_(-) = 1 iff B != 0 and k0 < 0,
   A = D(0) = Delta_{K_0}(-1),  B = D(1) - D(0),  D(k) = (-1)^(l^2 k / 4) Delta_{K_k}(-1)  (Conway-normalised),
   s_inf = Re(lambda_K/mu_K) of the K cusp of S^3 - (K u C) in SnapPy's convention (K Seifert longitude).
Observed:  r_obs(m) = -sigma_raw(K_{+-m}) - slope(K_{+-m})/2 at m = 16 and 24.
Usage: python -I -u e9_plateau_prediction.py <n_families> <seed> <out.json> [l list]
"""
import sys, json, random
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from e1_gcd_law import full_twist
from e2_core_length import build
from e4_sinf_integrality import kcusp_shape, slope_of
from e6_signature_theorem import sig, conway_at_minus1

nfam, seed, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ls = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [2, 4, 6]
def process(l, n):
    b = build(rng, n, l)
    if b is None: return None
    base, L, E, ci = b
    sinf = kcusp_shape(E, ci).real
    s0 = sig(base)
    d0 = conway_at_minus1(base, n); d1 = conway_at_minus1(base + full_twist(l, 1), n)
    if s0 is None or d0 is None or d1 is None: return None
    A = d0; B = (-1) ** ((l * l // 4) % 2) * d1 - d0
    k0 = None if B == 0 else -A / B
    chi = {+1: int(B != 0 and k0 > 0), -1: int(B != 0 and k0 < 0)}
    rec = {"l": l, "base": base, "n": n, "A": A, "B": B, "sinf": sinf, "sigma0_raw": s0, "chi": {str(k): v for k, v in chi.items()}, "obs": {}}
    okf = True
    for sgn in (+1, -1):
        pred = -s0 + 2 * sgn * chi[sgn] - sinf / 2
        for m in (16, 24):
            w = base + full_twist(l, sgn) * m
            sg = sig(w); sl = slope_of(w)
            if sg is None or sl is None: okf = False; break
            rec["obs"][f"{sgn}_{m}"] = {"r_obs": -sg - sl / 2, "pred": pred}
        if not okf: break
    if not okf: return None
    return rec


rng = random.Random(seed); out = []; tries = 0
while len(out) < nfam and tries < nfam * 10:
    tries += 1
    l = rng.choice(ls); n = rng.choice([max(l, 4), max(l, 5), max(l, 6)])
    try: rec = process(l, n)
    except Exception as ex: rec = None
    if rec is None: continue
    out.append(rec); json.dump(out, open(outp, 'w'))
    print(len(out), l, {k: round(v['r_obs'] - v['pred'], 4) for k, v in rec['obs'].items()}, flush=True)
if out:
    for m in (16, 24):
        e = np.array([abs(v["r_obs"] - v["pred"]) for r in out for k, v in r["obs"].items() if k.endswith(f"_{m}")])
        print(f"m={m}: {len(e)} (family, direction) cases; |obs - pred|: median {np.median(e):.4f}, 90% {np.quantile(e, .9):.4f}, max {e.max():.4f}; > 0.1: {(e > 0.1).sum()}, > 0.02: {(e > 0.02).sum()}")
