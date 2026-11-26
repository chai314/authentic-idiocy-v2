"""Generate a deduplicated dataset of hyperbolic knots (random braid closures) with, per knot:
signature (Seifert matrix), volume, cusp translations (lambda, mu), slope, and ALL closed geodesics of real
length < CUTOFF with their complex length and LINKING NUMBER with the knot.

Usage: python -I -u gen_knots.py OUTPREFIX --target N [--procs 4] [--seed S] [--modes uniform:0.5,twist2:0.2,...]
                                 [--lmin 16 --lmax 40 --nmin 4 --nmax 6] [--maxtime SEC] [--cutoff 1.5]
                                 [--known A.jsonl,B.jsonl]
Each worker appends rows to OUTPREFIX.w<seed>.jsonl (+ OUTPREFIX.w<seed>.stats.json); there is no shared queue or lock.
(The first batches of the study used an earlier queue-based version of this script that wrote one OUT.jsonl; the
per-row format is identical.) Rows are deduplicated downstream (analyze.py) by isometry signature.

Geodesics: dirichlet_domain(include_words=True).length_spectrum_dicts(cutoff, full_rigor=True, grouped=False), the call behind
M.length_spectrum(cutoff, full_rigor=True, grouped=False, include_words=True). With include_words the SnapPy kernel returns,
for each geodesic, a word in the generators of the UNSIMPLIFIED fundamental group (M.fundamental_group(simplify_presentation=False));
validate_geodesics.py checks numerically that G.complex_length(word) equals the reported length. Linking number = image of the word
under the abelianisation map G -> Z (primitive integer solution of 'zero exponent sum on every relator'); validated on the meridian
(+-1), the longitude (0), and independently by drilling (validate_known.py).

Hard per-candidate timeouts: each worker publishes the start time of the candidate it is processing; the parent kills
any worker stuck for > HANG seconds and respawns it with a fresh seed.
"""
import sys, os, time, json, random, signal, warnings, argparse
import multiprocessing as mp

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HANG = 60.0
_SEEN = None   # per-worker set of isosigs already seen (known files + own history); lets workers skip duplicates early
ALARM = 25
HP_VOL_MAX = 14.0
VOL_CAP = 20.0   # SnapPy's double-precision Dirichlet construction mostly fails above this volume (see notes)


# ------------------------------------------------------------------ braid word generators
def perm_is_knot(word, n):
    perm = list(range(n))
    for a in word:
        i = abs(a) - 1
        perm[i], perm[i + 1] = perm[i + 1], perm[i]
    seen = {0}
    j = 0
    while True:
        j = perm[j]
        if j in seen:
            break
        seen.add(j)
    return len(seen) == n


NRANGE = (3, 6)


def gen_word(rng, mode, lmin, lmax):
    """Return (word, nstrands). mode controls how much repeated twisting there is."""
    n = rng.randint(*NRANGE)
    L = rng.randint(lmin, lmax)
    w = []
    if mode == "uniform":
        w = [rng.choice([1, -1]) * rng.randint(1, n - 1) for _ in range(L)]
        return w, n
    if mode == "reduced":   # no immediate cancellations, random sign bias: fewer reducible words, more distinct knots
        pp = rng.choice([0.5, 0.65, 0.8])
        w = []
        while len(w) < L:
            x = (1 if rng.random() < pp else -1) * rng.randint(1, n - 1)
            if w and w[-1] == -x:
                continue
            w.append(x)
        return w, n
    if mode == "twist3r":   # 1-2 full-twist blocks on 3 adjacent strands (circle with linking number 3) inside random reduced filler
        nb = rng.choice([1, 1, 2])
        blocks = []
        for _ in range(nb):
            a_ = rng.randint(1, n - 2)
            k = rng.randint(1, 4)
            sg = rng.choice([1, -1])
            blocks.append([sg * a_, sg * (a_ + 1)] * (3 * k))
        fill = []
        pp = rng.choice([0.5, 0.65, 0.8])
        fl = max(L - sum(len(b) for b in blocks), 6)
        while len(fill) < fl:
            x = (1 if rng.random() < pp else -1) * rng.randint(1, n - 1)
            if fill and fill[-1] == -x:
                continue
            fill.append(x)
        cuts = sorted(rng.randint(0, len(fill)) for _ in range(nb))
        out, prev = [], 0
        for c_, b_ in zip(cuts, blocks):
            out += fill[prev:c_] + b_
            prev = c_
        out += fill[prev:]
        return out, n
    while len(w) < L:
        r = rng.random()
        s = rng.choice([1, -1])
        if mode == "twist2":
            p = (0.45, 1.0, 1.0, 1.0)
        elif mode == "twist3":
            p = (0.25, 0.8, 1.0, 1.0)
        elif mode == "twist5":
            p = (0.25, 0.5, 1.0, 1.0)
        else:  # mixed
            p = (0.3, 0.6, 0.85, 1.0)
        if r < p[0]:                      # single letters
            w.append(s * rng.randint(1, n - 1))
        elif r < p[1]:                    # powers of one generator (twist region on 2 strands)
            k = rng.randint(2, 9)
            g = rng.randint(1, n - 1)
            w += [s * g] * k
        elif r < p[2] and n >= 4 or (r < p[2] and n == 3):  # full twists on 3 adjacent strands
            a = rng.randint(1, n - 2)
            k = rng.randint(1, 4)
            w += [s * a, s * (a + 1)] * (3 * k)
        else:                             # full twist on 4 or 5 strands
            r_ = 5 if (n >= 5 and mode in ("twist5", "mixed") and rng.random() < 0.7) else min(4, n)
            a = rng.randint(1, n - r_ + 1)
            k = 1 if r_ == 5 else rng.randint(1, 2)
            blk = [s * (a + i) for i in range(r_ - 1)] * (r_ * k)
            w += blk
    w = w[: max(L, 12)] if len(w) > lmax else w
    return w, n


# ------------------------------------------------------------------ per-knot analysis
def analyse(word, cutoff):
    import numpy as np
    import snappy, spherogram
    from snappy.SnapPy import word_as_list
    from tk_common import abelianisation_vector, linking_number, wrap_im, word_is_power
    L = spherogram.Link(braid_closure=word)
    M = L.exterior()
    if M.num_cusps() != 1:
        return "drop", "cusps!=1"
    vol = float(M.volume())
    st = M.solution_type()
    tries = 0
    while st != "all tetrahedra positively oriented" and tries < 6:
        N = M.copy()
        N.randomize()
        if N.solution_type() == "all tetrahedra positively oriented":
            M = N
            st = N.solution_type()
            vol = float(N.volume())
            break
        tries += 1
    if st != "all tetrahedra positively oriented":
        return "drop", "not_geometric(" + st + ")"
    if vol < 0.5:
        return "drop", "volume<0.5"
    if vol > VOL_CAP:
        return "drop", "volume>cap"
    try:
        iso = M.isometry_signature()
    except Exception:
        iso = None
        for _ in range(4):
            N = M.copy()
            N.randomize()
            try:
                iso = N.isometry_signature()
                break
            except Exception:
                pass
        if iso is None:
            return "drop", "isosig_fail"
    try:
        Mm = M.copy()
        Mm.reverse_orientation()
        miso = Mm.isometry_signature()
    except Exception:
        miso = None

    if _SEEN is not None:
        if iso in _SEEN:
            return "dup", "early_duplicate"
        _SEEN.add(iso)

    # signature from the Seifert matrix (raw sign; global sign is calibrated afterwards)
    S = np.array(L.seifert_matrix(), float)
    ev = np.linalg.eigvalsh(S + S.T)
    if np.min(np.abs(ev)) < 1e-8:
        return "drop", "signature_degenerate"
    sig_raw = int(np.sum(ev > 0) - np.sum(ev < 0))

    # cusp translations
    mer = None
    for kw in ({}, {"bits_prec": 100}, {"bits_prec": 212}):
        try:
            mer, lon = M.cusp_translations(**kw)[0]
            row_prec = kw.get("bits_prec", 53)
            break
        except Exception:
            mer = None
    if mer is None:
        return "drop", "cusp_translations_fail"
    mer, lon = complex(mer), complex(lon)

    row = dict(braid=" ".join(map(str, word)), ncross=len(word), nstrands=max(abs(x) for x in word) + 1,
               volume=vol, ntet=M.num_tetrahedra(), isosig=iso, mirror_isosig=miso,
               sig_raw=sig_raw, lam_re=lon.real, lam_im=lon.imag, mu_re=mer.real, mu_im=mer.imag, ct_bits=row_prec)

    # geodesics; fall back to randomised triangulations if the Dirichlet construction fails
    spec = None
    G = None
    for attempt in range(7):
        N = M.copy()
        if attempt >= 1:
            N.randomize()
        try:
            spec = N.dirichlet_domain(maximize_injectivity_radius=(attempt % 2 == 0), include_words=True
                                      ).length_spectrum_dicts(cutoff_length=cutoff, full_rigor=True, grouped=False)
            G = N.fundamental_group(simplify_presentation=False)
            row["dirichlet_attempts"] = attempt + 1
            break
        except Exception:
            spec = None
    if spec is None and vol <= HP_VOL_MAX:
        try:
            H = M.high_precision()
            spec = H.dirichlet_domain(include_words=True).length_spectrum_dicts(
                cutoff_length=cutoff, full_rigor=True, grouped=False)
            G = H.fundamental_group(simplify_presentation=False)
            row["dirichlet_attempts"] = 100
        except Exception:
            spec = None
    if spec is None:
        row["geo"] = None
        row["geo_status"] = "dirichlet_fail"
        return "ok", row
    ng = len(G.generators())
    rels = G.relators(as_int_list=True)
    a = abelianisation_vector(ng, rels)
    mer_w, lon_w = G.peripheral_curves(as_int_list=True)[0]
    lk_m, lk_l = linking_number(a, mer_w), linking_number(a, lon_w)
    row["lk_meridian"] = lk_m
    row["lk_longitude"] = lk_l
    geo = []
    for g in spec:
        wl = word_as_list(g.word, ng)
        cl = complex(g.length)
        geo.append([cl.real, wrap_im(cl.imag), linking_number(a, wl), int(g.multiplicity),
                    int(str(g.parity).startswith("orientation-pres")), int(str(g.topology) == "circle"),
                    int(word_is_power(wl)), len(wl)])
    geo.sort(key=lambda x: x[0])
    row["geo"] = geo
    row["geo_status"] = "ok"
    return "ok", row


def worker(wid, seed, modes, weights, lmin, lmax, cutoff, hb, prefix, known):
    """Each worker appends its rows to its own file (no shared queue/lock: killing a hung worker cannot deadlock the others)."""
    global _SEEN
    _SEEN = set(known)
    import snappy  # noqa: F401  (import once per process)
    rng = random.Random(seed)

    class TO(Exception):
        pass

    def _h(*a):
        raise TO()

    signal.signal(signal.SIGALRM, _h)
    out = open(f"{prefix}.w{seed}.jsonl", "a")
    stats = {}
    n_cand = 0

    def bump(k):
        stats[k] = stats.get(k, 0) + 1

    def dump():
        json.dump(stats, open(f"{prefix}.w{seed}.stats.json", "w"))

    while True:
        mode = rng.choices(modes, weights)[0]
        word, n = gen_word(rng, mode, lmin, lmax)
        if not (lmin <= len(word) <= lmax + 12) or not perm_is_knot(word, n):
            bump("drop:not_a_knot_or_length")
            continue
        n_cand += 1
        hb[wid] = time.time()
        signal.alarm(ALARM)
        try:
            kind, payload = analyse(word, cutoff)
            if kind == "ok":
                payload["mode"] = mode
                out.write(json.dumps(payload) + "\n")
                out.flush()
                bump("rows"); bump("new_" + mode)
                if payload.get("geo_status") != "ok":
                    bump("dirichlet_fail_kept")
            elif kind == "dup":
                bump("duplicate_early")
            else:
                bump("drop:" + payload)
        except TO:
            bump("drop:alarm_timeout")
        except Exception as e:
            bump("drop:exception:" + type(e).__name__)
        finally:
            signal.alarm(0)
            hb[wid] = 0.0
        if n_cand % 20 == 0:
            dump()


def main():
    import glob
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output prefix; worker files are OUT.w<seed>.jsonl")
    ap.add_argument("--target", type=int, default=20000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--modes", default="uniform:0.40,twist2:0.12,twist3:0.33,mixed:0.15")
    ap.add_argument("--lmin", type=int, default=12)
    ap.add_argument("--lmax", type=int, default=45)
    ap.add_argument("--nmin", type=int, default=3)
    ap.add_argument("--nmax", type=int, default=6)
    ap.add_argument("--maxtime", type=float, default=1e9)
    ap.add_argument("--cutoff", type=float, default=1.5)
    ap.add_argument("--known", default=None, help="comma-separated jsonl files whose isosigs are treated as already seen")
    a = ap.parse_args()
    global NRANGE
    NRANGE = (a.nmin, a.nmax)
    modes = [m.split(":")[0] for m in a.modes.split(",")]
    weights = [float(m.split(":")[1]) for m in a.modes.split(",")]
    hb = mp.Array("d", a.procs, lock=False)
    known = set()
    for fn in (a.known.split(",") if a.known else []):
        with open(fn) as f:
            for line in f:
                try:
                    known.add(json.loads(line)["isosig"])
                except Exception:
                    pass
    print(f"known isosigs: {len(known)}", flush=True)
    seed_ctr = a.seed * 1000
    procs = {}
    n_kills = 0

    def spawn(wid):
        nonlocal seed_ctr
        seed_ctr += 1
        p = mp.Process(target=worker, args=(wid, seed_ctr, modes, weights, a.lmin, a.lmax, a.cutoff, hb, a.out, known), daemon=True)
        p.start()
        hb[wid] = 0.0
        procs[wid] = p

    def totals():
        tot = {}
        for fn in glob.glob(a.out + ".w*.stats.json"):
            try:
                for k, v in json.load(open(fn)).items():
                    tot[k] = tot.get(k, 0) + v
            except Exception:
                pass
        return tot

    for wid in range(a.procs):
        spawn(wid)
    t0 = time.time()
    last = t0
    while time.time() - t0 < a.maxtime:
        time.sleep(2.0)
        now = time.time()
        for wid, p in list(procs.items()):
            t = hb[wid]
            if (t > 0 and now - t > HANG) or not p.is_alive():
                if p.is_alive():
                    p.kill()
                p.join()
                n_kills += 1
                spawn(wid)
        if now - last > 30:
            tot = totals()
            tot["hard_timeout_or_crash"] = n_kills
            print(f"[{now - t0:7.0f}s] new={tot.get('rows', 0)} " + " ".join(f"{k}={v}" for k, v in sorted(tot.items())), flush=True)
            last = now
            if tot.get("rows", 0) >= a.target:
                break
    for p in procs.values():
        p.kill()
    time.sleep(1)
    tot = totals()
    tot["hard_timeout_or_crash"] = n_kills
    print("DONE", tot.get("rows", 0), json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
