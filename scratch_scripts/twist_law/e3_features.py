"""E3 feature extraction: short geodesics of census knot complements with their linking numbers with the knot.

Worker:  python -I -u e3_features.py worker <sample.json> <worker_id> <n_workers> <out.jsonl> <start_pos> [cutoff]
Runner:  python -I -u e3_features.py run    <sample.json> <out_prefix> <n_workers> [cutoff]     (restarts hung workers, skipping the stuck knot)
Sample file: JSON list of rows {knot_id, n, alt, det, volume, lam, mu_re, mu_im}.
Output rows: the sample row plus geo = [[re_len, wrapped_im, lk, multiplicity, orientation_preserving, circle, is_power, wordlen], ...] sorted by length.
"""
import sys, os, json, time, subprocess, math
HERE = __file__.rsplit('/', 1)[0]
sys.path.insert(0, HERE)
sys.path.insert(0, HERE + '/../davies_audit/theorem_test')


def geo_for(row, cutoff):
    import regina, snappy
    tri = regina.Triangulation3.fromIsoSig(row['knot_id'][2:])
    return geo_from_manifold(snappy.Manifold(tri.snapPea()), cutoff)


def geo_from_manifold(M, cutoff):
    import snappy
    from snappy.SnapPy import word_as_list
    from tk_common import abelianisation_vector, linking_number, wrap_im, word_is_power
    for _ in range(30):
        if M.solution_type().startswith('all tetrahedra positively'): break
        M.randomize()
    if not M.solution_type().startswith('all tetrahedra positively'): return None, "not_geometric"
    spec = None; G = None
    for attempt in range(7):
        N = M.copy()
        if attempt >= 1: N.randomize()
        try:
            spec = N.dirichlet_domain(maximize_injectivity_radius=(attempt % 2 == 0), include_words=True
                                      ).length_spectrum_dicts(cutoff_length=cutoff, full_rigor=True, grouped=False)
            G = N.fundamental_group(simplify_presentation=False)
            break
        except Exception:
            spec = None
    if spec is None: return None, "dirichlet_fail"
    ng = len(G.generators()); rels = G.relators(as_int_list=True)
    a = abelianisation_vector(ng, rels)
    geo = []
    for g in spec:
        wl = word_as_list(g.word, ng); cl = complex(g.length)
        geo.append([cl.real, wrap_im(cl.imag), linking_number(a, wl), int(g.multiplicity),
                    int(str(g.parity).startswith("orientation-pres")), int(str(g.topology) == "circle"),
                    int(word_is_power(wl)), len(wl)])
    geo.sort(key=lambda x: x[0])
    return geo, "ok"


def worker(sample_path, wid, nw, outp, start, cutoff):
    rows = json.load(open(sample_path))
    idx = [i for i in range(len(rows)) if i % nw == wid and i >= start]
    with open(outp, 'a') as f:
        for i in idx:
            r = dict(rows[i]); r['i'] = i
            try:
                geo, st = geo_for(r, cutoff)
            except Exception as ex:
                geo, st = None, "err:" + repr(ex)[:60]
            r['geo'] = geo; r['status'] = st
            f.write(json.dumps(r) + "\n"); f.flush()


def run(sample_path, prefix, nw, cutoff, hang=240):
    procs = {}
    def last_i(path):
        if not os.path.exists(path): return -1
        last = -1
        with open(path) as f:
            for line in f:
                try: last = json.loads(line)['i']
                except Exception: pass
        return last
    total = len(json.load(open(sample_path)))
    state = {}
    for w in range(nw):
        out = f"{prefix}_w{w}.jsonl"
        start = last_i(out) + 1 if os.path.exists(out) else 0
        # start at the next index belonging to this worker
        state[w] = {"out": out, "last_size": -1, "last_change": time.time()}
        procs[w] = subprocess.Popen([sys.executable, '-I', '-u', __file__, 'worker', sample_path, str(w), str(nw), out, str(start), str(cutoff)])
    while True:
        time.sleep(15)
        alive = 0
        for w, p in list(procs.items()):
            st = state[w]; sz = os.path.getsize(st['out']) if os.path.exists(st['out']) else 0
            if p.poll() is None:
                alive += 1
                if sz != st['last_size']: st['last_size'] = sz; st['last_change'] = time.time()
                elif time.time() - st['last_change'] > hang:
                    p.kill(); p.wait()
                    li = last_i(st['out'])
                    # skip the stuck knot (the next index of this worker): record a failure row
                    stuck = li + nw if li >= 0 else w
                    if stuck < total:
                        with open(st['out'], 'a') as f: f.write(json.dumps({"i": stuck, "status": "hang_skipped", "geo": None}) + "\n")
                    print(f"[runner] worker {w} hung at index {stuck}; restarting", flush=True)
                    procs[w] = subprocess.Popen([sys.executable, '-I', '-u', __file__, 'worker', sample_path, str(w), str(nw), st['out'], str(stuck + 1), str(cutoff)])
                    st['last_change'] = time.time(); alive += 1
        done = sum(last_i(state[w]['out']) >= 0 and 1 for w in state)
        n_done = 0
        for w in state:
            if os.path.exists(state[w]['out']):
                with open(state[w]['out']) as f: n_done += sum(1 for _ in f)
        print(f"[runner] {n_done}/{total} rows written, {alive} workers alive", flush=True)
        if alive == 0: break


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), float(sys.argv[7]) if len(sys.argv) > 7 else 1.2)
    else:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 1.2)
