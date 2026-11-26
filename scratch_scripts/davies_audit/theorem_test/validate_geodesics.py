"""Cross-validate the kernel length spectrum (words -> linking numbers) against an independent enumeration.

Usage: python -I -u validate_geodesics.py KNOTS.jsonl OUT.json --n 80 --ndup 25 [--vmax 14]

For sampled knots (rebuilt from the braid word):
  A. kernel:  M.length_spectrum(cutoff, full_rigor=True, grouped=False, include_words=True)   (words in the unsimplified group)
  B. check G.complex_length(word) == reported length for every kernel word (words are really in M.fundamental_group(False))
  C. alt:     M.length_spectrum_alt(max_len=cutoff)  (independent python tiling algorithm; primitive, unoriented, words in the
              same unsimplified group). Compare the sets of complex lengths (|diff| < 1e-5) and |linking number| of matched geodesics.
  D. abelianisation checks: meridian -> +-1, longitude -> 0, every relator -> 0.
"""
import sys, os, json, random, time, signal, warnings, argparse
import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snappy, spherogram
from snappy.SnapPy import word_as_list
from tk_common import abelianisation_vector, linking_number, wrap_im

ap = argparse.ArgumentParser()
ap.add_argument("knots")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=80)
ap.add_argument("--ndup", type=int, default=25)
ap.add_argument("--vmax", type=float, default=14.0)
ap.add_argument("--cutoff", type=float, default=1.5)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--oddshort", action="store_true", help="only knots with an odd-linking geodesic of Re length < 0.5")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.knots)]
rows = [r for r in rows if r.get("geo_status") == "ok" and r["volume"] <= a.vmax]
if a.oddshort:
    rows = [r for r in rows if any(g[0] < 0.5 and g[2] % 2 != 0 for g in r["geo"])]


def has_dup(r):
    g = r["geo"]
    return any(abs(g[i][0] - g[j][0]) < 1e-6 and abs(g[i][1] - g[j][1]) < 1e-6 for i in range(len(g)) for j in range(i + 1, len(g)))


dups = [r for r in rows if has_dup(r)]
rng = random.Random(a.seed)
rng.shuffle(dups)
rest = [r for r in rows if not has_dup(r)]
rng.shuffle(rest)
sample = [("dup", r) for r in dups[: a.ndup]] + [("plain", r) for r in rest[: a.n]]


class TO(Exception):
    pass


def _h(*x):
    raise TO()


signal.signal(signal.SIGALRM, _h)
res = []
tot = dict(knots=0, kernel_n=0, alt_n=0, matched=0, kernel_unmatched=0, alt_unmatched=0, lk_abs_equal=0, lk_abs_diff=0,
           wordcheck_bad=0, wordcheck_n=0, meridian_bad=0, longitude_bad=0, relator_bad=0, timeouts=0,
           count_equal_knots=0, dup_knots=0, dup_count_equal=0)
for tag, r in sample:
    word = [int(x) for x in r["braid"].split()]
    M = spherogram.Link(braid_closure=word).exterior()
    signal.alarm(90)
    try:
        ks = None
        for attempt in range(7):
            N_ = M.copy()
            if attempt >= 1:
                N_.randomize()
            try:
                ks = N_.dirichlet_domain(maximize_injectivity_radius=(attempt % 2 == 0), include_words=True
                                         ).length_spectrum_dicts(cutoff_length=a.cutoff, full_rigor=True, grouped=False)
                M = N_
                break
            except Exception:
                ks = None
        if ks is None:
            tot["timeouts"] += 0
            tot["dirichlet_fail"] = tot.get("dirichlet_fail", 0) + 1
            continue
        G = M.fundamental_group(simplify_presentation=False)
        ng = len(G.generators())
        rels = G.relators(as_int_list=True)
        av = abelianisation_vector(ng, rels)
        mw, lw = G.peripheral_curves(as_int_list=True)[0]
        tot["meridian_bad"] += abs(linking_number(av, mw)) != 1
        tot["longitude_bad"] += linking_number(av, lw) != 0
        tot["relator_bad"] += sum(linking_number(av, rr) != 0 for rr in rels)
        kern = []
        for g in ks:
            wl = word_as_list(g.word, ng)
            cl = complex(g.length)
            kern.append((cl.real, wrap_im(cl.imag), linking_number(av, wl)))
            cg = complex(G.complex_length(g.word))
            ok = abs(cg.real - cl.real) < 1e-6 and (abs(wrap_im(cg.imag - cl.imag)) < 1e-6 or abs(wrap_im(cg.imag + cl.imag)) < 1e-6)
            tot["wordcheck_n"] += 1
            tot["wordcheck_bad"] += (not ok)
        alt = []
        try:
            alt_spec = M.length_spectrum_alt(max_len=a.cutoff)
        except Exception:
            try:
                alt_spec = M.length_spectrum_alt(max_len=a.cutoff, bits_prec=212)
            except Exception:
                tot["alt_fail"] = tot.get("alt_fail", 0) + 1
                continue
        for g in alt_spec:
            if complex(g.length).real >= a.cutoff:
                continue
            wl = word_as_list(g.word, ng)
            cl = complex(g.length)
            alt.append((cl.real, wrap_im(cl.imag), linking_number(av, wl)))
    except TO:
        tot["timeouts"] += 1
        continue
    finally:
        signal.alarm(0)
    used = [False] * len(alt)
    matched = 0
    lk_eq = 0
    lk_df = 0
    for k in kern:
        for j, al in enumerate(alt):
            if not used[j] and abs(k[0] - al[0]) < 1e-5 and abs(k[1] - al[1]) < 1e-5:
                used[j] = True
                matched += 1
                if abs(k[2]) == abs(al[2]):
                    lk_eq += 1
                else:
                    lk_df += 1
                break
    tot["knots"] += 1
    tot["kernel_n"] += len(kern)
    tot["alt_n"] += len(alt)
    tot["matched"] += matched
    tot["kernel_unmatched"] += len(kern) - matched
    tot["alt_unmatched"] += len(alt) - sum(used) + 0
    tot["alt_unmatched"] += 0
    tot["lk_abs_equal"] += lk_eq
    tot["lk_abs_diff"] += lk_df
    tot["count_equal_knots"] += (len(kern) == len(alt))
    if tag == "dup":
        tot["dup_knots"] += 1
        tot["dup_count_equal"] += (len(kern) == len(alt))
    res.append(dict(tag=tag, braid=r["braid"], vol=r["volume"], kernel=kern, alt=alt))
    if len(res) % 10 == 0:
        print(len(res), tot, flush=True)
        json.dump(dict(tot=tot, res=res), open(a.out, "w"))
tot["alt_unmatched"] = sum(len(x["alt"]) for x in res) - tot["matched"]
print("FINAL", json.dumps(tot))
json.dump(dict(tot=tot, res=res), open(a.out, "w"))
