"""Single-core throughput for random braid-closure knots.
Usage: bench2.py STRANDS LENGTH COUNT SEED"""
import sys, time, warnings, signal, random, collections
warnings.filterwarnings('ignore')
import numpy as np, snappy, spherogram, regina, knot_floer_homology as kfh
S_, LEN, COUNT, SEED = map(int, sys.argv[1:5]); random.seed(SEED)
class TO(Exception): pass
def _alarm(*a): raise TO()
signal.signal(signal.SIGALRM, _alarm)
T = collections.defaultdict(float); OK = collections.Counter(); ERR = collections.Counter()
def run(key, f, lim=30):
    t = time.perf_counter(); signal.alarm(lim)
    try:
        r = f(); OK[key] += 1; return r
    except TO: ERR[key+':timeout'] += 1
    except Exception as e: ERR[key+':'+type(e).__name__] += 1
    finally:
        signal.alarm(0); T[key] += time.perf_counter() - t
    return None
stats = collections.Counter(); T_all = time.perf_counter()
for i in range(COUNT):
    word = [random.choice([1, -1]) * random.randint(1, S_ - 1) for _ in range(LEN)]
    perm = list(range(S_))
    for a in word:
        i = abs(a) - 1; perm[i], perm[i+1] = perm[i+1], perm[i]
    seen = {0}; j = 0
    while True:
        j = perm[j]
        if j in seen: break
        seen.add(j)
    if len(seen) != S_: stats['permutation_not_knot'] += 1; continue   # closure not a knot (cycles != 1)
    L = run('build', lambda: spherogram.Link(braid_closure=word))
    if L is None: continue
    if len(L.link_components) != 1: stats['links_skipped'] += 1; continue
    stats['knots'] += 1
    run('sig', lambda: int(round(np.sum(np.sign(np.linalg.eigvalsh(np.array(L.seifert_matrix(), float) + np.array(L.seifert_matrix(), float).T))))))
    pd = [tuple(y + 1 for y in c) for c in L.PD_code()]
    run('regina_jones', lambda: regina.Link.fromPD(pd).jones())
    run('regina_alex', lambda: regina.Link.fromPD(pd).alexander())
    run('hfk', lambda: kfh.pd_to_hfk(L.PD_code()))
    E = run('exterior', lambda: L.exterior())
    if E is None: continue
    v = run('volume', lambda: E.volume())
    if v is None or v < 1e-6: stats['nonhyperbolic_or_volume_fail'] += 1; continue
    stats['hyperbolic'] += 1
    run('chern_simons', lambda: E.chern_simons())
    run('cusp_info', lambda: E.cusp_info())
    run('isosig', lambda: (E.canonize(), E.isometry_signature()))
print(f'strands={S_} len={LEN} count={COUNT} knots={stats["knots"]} hyperbolic={stats["hyperbolic"]} nonhyp_or_fail={stats["nonhyperbolic_or_volume_fail"]} links_skipped={stats["links_skipped"]} not_all_strands={stats["not_all_strands"]} wall_s={time.perf_counter()-T_all:.2f}')
print('  mean ms per call:', {k: round(1000*T[k]/OK[k],3) for k in T if OK[k]})
print('  errors:', dict(ERR))
