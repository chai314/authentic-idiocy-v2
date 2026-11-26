"""Cross-check SnapPy/Spherogram/Regina invariants against KnotInfo for knots up to a crossing bound.
Usage: python validate_invariants.py MAXC"""
import sys, time, warnings, re
warnings.filterwarnings('ignore')
import numpy as np, sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor
import database_knotinfo as dk, snappy, spherogram, regina
t, x = sp.symbols('t x')
TR = standard_transformations + (implicit_multiplication_application, convert_xor)
LOC = {'t': t, 'q': t, 'a': t, 'm': t, 'v': t, 'z': t, 'x': x}

def parse(s):
    return parse_expr(s.replace(' ', ''), local_dict=LOC, transformations=TR)

def same_up_to_units(p, q):
    """True if p == +-t^k * q for some integer k."""
    p = sp.expand(p); q = sp.expand(q)
    if p == 0 or q == 0: return p == q
    for cand in (q, -q):
        r = sp.simplify(sp.expand(p / cand))
        if r.is_Pow or r == 1 or r.is_Mul or r.is_Symbol or sp.Integer(1) == r:
            num, den = sp.fraction(sp.together(r))
            if den.is_Mul or den.is_Pow or den.is_Symbol or den == 1:
                if sp.Poly(num, t).is_monomial if num.has(t) else True:
                    if not den.has(t) or (den.is_Pow or den.is_Symbol) and sp.Poly(den, t).is_monomial if den.has(t) else True:
                        pass
        # direct robust check: ratio is a monomial in t
        ratio = sp.simplify(p / cand)
        if ratio.is_number and ratio != 0: return True
        if ratio.has(t) and not ratio.has(sp.Symbol('zz')):
            n, d = sp.fraction(sp.together(ratio))
            if sp.Poly(n, t).is_monomial and sp.Poly(d, t).is_monomial if d.has(t) else sp.Poly(n, t).is_monomial:
                return True
    return False

K = [k for k in dk.link_list() if k['name'][:1].isdigit() and k['crossing_number'].isdigit()
     and 1 <= int(k['crossing_number']) <= int(sys.argv[1] if len(sys.argv) > 1 else 10)]
stats = dict(total=0, loaded=0, load_fail=0, jones_ok=0, jones_mirror=0, jones_bad=0,
             alex_ok=0, alex_bad=0, sig_ok=0, sig_neg=0, sig_bad=0, vol_ok=0, vol_bad=0, vol_checked=0)
bad = []; t0 = time.time()
for k in K:
    stats['total'] += 1; name = k['name']
    try:
        L = spherogram.Link(name); stats['loaded'] += 1
    except Exception as e:
        stats['load_fail'] += 1; bad.append((name, 'load', str(e)[:80])); continue
    R = regina.Link.fromPD([tuple(y + 1 for y in c) for c in L.PD_code()])
    # regina Jones is in x with t = x^2 (checked on 4_1 in alt_probe3)
    jr = parse(str(R.jones())).subs(x, sp.sqrt(t))
    jk = parse(k['jones_polynomial'])
    if same_up_to_units(jr, jk): stats['jones_ok'] += 1
    elif same_up_to_units(jr.subs(t, 1 / t), jk): stats['jones_mirror'] += 1; bad.append((name, 'jones-mirror'))
    else: stats['jones_bad'] += 1; bad.append((name, 'jones', str(jr)[:50], k['jones_polynomial'][:50]))
    ar = parse(str(R.alexander()))
    ak = parse(k['alexander_polynomial'])
    if same_up_to_units(ar.subs(x, t), ak): stats['alex_ok'] += 1
    else: stats['alex_bad'] += 1; bad.append((name, 'alex', str(ar)[:50], k['alexander_polynomial'][:50]))
    S = np.array(L.seifert_matrix(), dtype=float)
    sig = int(round(np.sum(np.sign(np.linalg.eigvalsh(S + S.T)))))
    sk = int(k['signature'])
    if sig == sk: stats['sig_ok'] += 1
    elif sig == -sk and sk != 0: stats['sig_neg'] += 1; bad.append((name, 'sig-sign-flipped', sig, sk))
    else: stats['sig_bad'] += 1; bad.append((name, 'sig', sig, sk))
    if k['volume'] not in ('0', 'Not Hyperbolic', ''):
        stats['vol_checked'] += 1
        vol = L.exterior().volume()
        if abs(vol - float(k['volume'])) < 1e-6: stats['vol_ok'] += 1
        else: stats['vol_bad'] += 1; bad.append((name, 'vol', vol, k['volume']))
print('elapsed s', round(time.time() - t0, 2))
print(stats)
for b in bad: print('MISMATCH', b)
