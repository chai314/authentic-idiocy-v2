"""Generate a deduplicated table of hyperbolic knots (random braid closures) with invariants.

Usage: python knot_table.py TARGET OUT_CSV [--procs 4] [--seed 1] [--strands 3 5] [--len 12 24]

Columns (one row per distinct isometry signature of the knot exterior):
  name(braid word), diagram_crossings (=braid word length; NOT minimal crossing number),
  signature (Seifert matrix, sign convention: see notes), volume, chern_simons,
  meridian_translation, longitude_translation (complex, cusp torus, first cusp),
  cusp_area, isosig, mirror_isosig, amphichiral, jones (regina, variable x with t=x^2),
  determinant |det(V+V^T)| from the Seifert matrix (equals |Alexander(-1)|; checked vs KnotInfo).
Injectivity radius is not provided by SnapPy 3.3.2 (no method); not computed.
"""
import sys, csv, time, random, warnings, argparse, signal
warnings.filterwarnings('ignore')
import numpy as np

def perm_is_knot(word, n):
    perm = list(range(n))
    for a in word:
        i = abs(a) - 1; perm[i], perm[i + 1] = perm[i + 1], perm[i]
    seen = {0}; j = 0
    while True:
        j = perm[j]
        if j in seen: break
        seen.add(j)
    return len(seen) == n

def work(args):
    seed, count, smin, smax, lmin, lmax = args
    import snappy, spherogram, regina
    rng = random.Random(seed); rows = []; tried = 0
    class TO(Exception): pass
    def _h(*a): raise TO()
    signal.signal(signal.SIGALRM, _h)
    for _ in range(count):
        tried += 1
        n = rng.randint(smin, smax); length = rng.randint(lmin, lmax)
        word = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(length)]
        if not perm_is_knot(word, n): continue
        signal.alarm(20)
        try:
            L = spherogram.Link(braid_closure=word)
            E = L.exterior(); vol = E.volume()
            if vol < 1e-6 or E.solution_type() == 'fail': continue
            S = np.array(L.seifert_matrix(), float)
            sig = int(round(np.sum(np.sign(np.linalg.eigvalsh(S + S.T)))))
            R = regina.Link.fromPD([tuple(y + 1 for y in c) for c in L.PD_code()])
            jones = str(R.jones())
            mer, lon = E.cusp_translations()[0]
            area = E.cusp_areas()[0]
            cs = E.chern_simons()
            iso = E.isometry_signature()
            mir = spherogram.Link(braid_closure=[-a for a in word]).exterior()
            miso = mir.isometry_signature()
            rows.append(dict(braid=' '.join(map(str, word)), diagram_crossings=len(word), signature=sig,
                             volume=round(vol, 10), chern_simons=round(float(complex(cs).real), 10),
                             meridian_translation=complex(mer), longitude_translation=complex(lon),
                             cusp_area=round(float(area), 10), isosig=iso, mirror_isosig=miso,
                             amphichiral=(iso == miso), jones=jones,
                             determinant=abs(round(float(np.linalg.det(S + S.T))))))
        except TO:
            pass
        except Exception:
            pass
        finally:
            signal.alarm(0)
    return rows, tried

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('target', type=int); ap.add_argument('out')
    ap.add_argument('--procs', type=int, default=4); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--strands', type=int, nargs=2, default=[3, 5]); ap.add_argument('--len', type=int, nargs=2, default=[12, 24])
    a = ap.parse_args()
    from multiprocessing import Pool
    t0 = time.time(); seen = {}; tried_total = 0; batch = 200; seed = a.seed
    cols = ['braid', 'diagram_crossings', 'signature', 'volume', 'chern_simons', 'meridian_translation',
            'longitude_translation', 'cusp_area', 'isosig', 'mirror_isosig', 'amphichiral', 'jones', 'determinant']
    with Pool(a.procs) as pool:
        while len(seen) < a.target:
            jobs = [(seed + i, batch, a.strands[0], a.strands[1], a.len[0], a.len[1]) for i in range(a.procs)]
            seed += a.procs
            for rows, tried in pool.imap_unordered(work, jobs):
                tried_total += tried
                for r in rows:
                    if r['isosig'] not in seen and len(seen) < a.target:
                        seen[r['isosig']] = r
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in seen.values(): w.writerow({c: r[c] for c in cols})
    el = time.time() - t0
    print(f'wrote {len(seen)} distinct hyperbolic knots to {a.out}; braid candidates tried={tried_total}; wall={el:.1f}s; knots/s={len(seen)/el:.1f}; procs={a.procs}')
