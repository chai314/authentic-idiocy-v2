"""Cloud experiments for the hidden-reducibility classifier (one experiment per invocation; CPU only).

Usage: python -I -u classifier_cloud.py <exp> <data_dir> <out.json> [key=value ...]
  exp in: lc | depth | probe | hiding | gate | r3tta | seeds
  data_dir holds surv_le12.txt.gz, surv_13.txt.gz, surv_14.txt.gz, surv_r15.txt.gz (branch `data-census`).
Environment: QUICK=1 shrinks everything for a smoke test; THREADS sets the torch/process count (default 2).
All networks are the PD-graph network of pdnet.py trained on levels <= 12 unless stated; tests are knot-unseen diagrams of level 13, level 14 and the
independent random 15-crossing set (R15). Labels are exact (census). See research_notes/Workshop paper topic landscape/exploration-2026-11-27.md.

  lc     learning curve: training-set size vs AUC/AP (plain network and classical+faces HGB), plus a 'levels <= 13' pool (half of the level-13 knots added)
  depth  message-passing depth / width ablation (layers=..., hidden=...)
  probe  linear probes of the pooled embedding for Turaev genus, state-circle counts, adequacy, Jones-span deviation, writhe (trained vs random-init net)
  hiding relation between network confidence and the exact Reidemeister depth at which a smaller diagram is found (train <= 11, test level 12)
  gate   reducibility score as a gate for certified search: certificates per search expansion, network vs classical vs random ordering
  r3tta  test-time averaging over mirror/reverse/rotate and over random Reidemeister-3 walks of the test diagram
  seeds  headline numbers, plain / augmented / orbit-averaged, for the given seeds
  scale2 learning curves on a FIXED test set (20% of all knots held out of every training configuration); supersedes lc and scale
  scale  (confounded: knot-unseen test sets change with the training pool; kept for the record) train on the full levels <= 13 pool (+ optional level-14 sample): AUC at knot-unseen level 14 and R15, plain and orbit-averaged
"""
import sys, os, json, gzip, time, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from scipy.stats import spearmanr
import regina
from pdnet import ValueNet, pd_arrays, NTYPE
from features import features
from classical_features import state_features, jones_span_dev
from symmetry_eval_lib import variants, r3_walk
from pilot_heuristics import children, search as search_move_graph

QUICK = os.environ.get("QUICK") == "1"
THREADS = int(os.environ.get("THREADS", "2"))
torch.set_num_threads(THREADS)
EPOCHS = 1 if QUICK else 8
rng_py = random.Random(0)


def opn(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def load(path, keep=None):
    pds, lab, n, kid = [], [], [], []
    for j, line in enumerate(opn(path)):
        if keep is not None and j not in keep:
            continue
        t = line.split(); nn = int(t[2]); v = list(map(int, t[4:4 + 4 * nn]))
        pds.append([tuple(v[4 * i:4 * i + 4]) for i in range(nn)]); lab.append(int(t[0])); n.append(nn); kid.append(t[3])
    return pds, np.array(lab), np.array(n), np.array(kid)


def sample_file(path, n, seed):
    total = sum(1 for _ in opn(path))
    keep = set(np.random.default_rng(seed).choice(total, size=min(n, total), replace=False).tolist())
    return load(path, keep)


def subset(D, idx):
    return ([D[0][i] for i in idx], D[1][idx], D[2][idx], D[3][idx])


class Data:
    def __init__(self, d):
        self.A = load(f"{d}/surv_le12.txt.gz")
        knots = np.unique(self.A[3]); r0 = np.random.default_rng(0); r0.shuffle(knots)
        val = set(knots[:len(knots) // 7].tolist())
        self.tr = np.where(~np.array([k in val for k in self.A[3]]))[0]
        n13, n14 = (1500, 1500) if QUICK else (40000, 80000)
        self.tests = {"L13": sample_file(f"{d}/surv_13.txt.gz", n13, 1), "L14": sample_file(f"{d}/surv_14.txt.gz", n14, 2), "R15": load(f"{d}/surv_r15.txt.gz")}
        self.d = d

    def train_set(self, idx=None):
        idx = self.tr if idx is None else idx
        return subset(self.A, idx)

    def unseen(self, name, train_knots):
        T = self.tests[name]
        idx = np.array([i for i in range(len(T[0])) if T[3][i] not in train_knots])
        return subset(T, idx)


def tens(pds):
    arr = [pd_arrays(p) for p in pds]
    return torch.from_numpy(np.stack([a[0] for a in arr])), torch.from_numpy(np.stack([a[1] for a in arr]))


def glob(ns):
    return torch.tensor([[0.0, n / 10] for n in ns], dtype=torch.float32)


def train(pds, ys, ns, seed, layers=5, hidden=64, epochs=None, bs=256):
    epochs = epochs or EPOCHS
    S, Am = tens(pds); G = glob(ns); y = torch.tensor(ys, dtype=torch.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    net = ValueNet(hidden, layers); opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (len(pds) // bs + 1))
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(pds))
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(S[b], Am[b].float(), G[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


def predict(net, pds, ns, bs=2048):
    net.eval(); ps = []
    for i in range(0, len(pds), bs):
        S, Am = tens(pds[i:i + bs])
        with torch.no_grad():
            ps.append(torch.sigmoid(net(S, Am.float(), glob(ns[i:i + bs]))))
    return torch.cat(ps).numpy()


def orbit_predict(net, pds, ns):
    ps = [predict(net, pds, ns)]
    for k in ("mirror", "reverse", "rotate"):
        ps.append(predict(net, [variants(p, rng_py, [k])[k] for p in pds], ns))
    return np.mean(ps, 0)


def augment(pds, ys, ns):
    ap, ay, an = list(pds), list(ys), list(ns)
    for p, y, n in zip(pds, ys, ns):
        for k, q in variants(p, rng_py, ["mirror", "r3", "mirror+r3"]).items():
            ap.append(q); ay.append(y); an.append(n)
    return ap, np.array(ay), np.array(an)


def metrics(y, p):
    if len(set(y)) < 2:
        return dict(n=int(len(y)), auc=None, ap=None)
    return dict(n=int(len(y)), reducible_share=float(np.mean(y)), auc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)))


def hand(pds):
    rows = []
    for p in pds:
        f = state_features(p)
        rows.append(list(features(p, len(p))[1:]) + [f["sA"], f["sB"], min(f["sA"], f["sB"]), max(f["sA"], f["sB"]), f["adA"] + f["adB"], f["adA"] * f["adB"], f["turaev"], jones_span_dev(p)])
    return np.nan_to_num(np.array(rows, float), nan=-9.0)


def evaluate(data, net, train_knots, orbit=False, names=("L13", "L14", "R15"), hgb=None):
    out = {}
    for name in names:
        pds, y, ns, _ = data.unseen(name, train_knots)
        if len(pds) == 0:
            continue
        p = orbit_predict(net, pds, ns) if orbit else predict(net, pds, ns)
        out[name] = metrics(y, p)
        if hgb is not None:
            out[name + "_hgb"] = metrics(y, hgb.predict_proba(hand(pds))[:, 1])
    return out


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ experiments
def exp_lc(data, out, args):
    seeds = [int(s) for s in args.get("seeds", "0").split(",")]
    sizes = [200, 400] if QUICK else [500, 1000, 2000, 5000, 10000, len(data.tr)]
    res = {}
    for seed in seeds:
        for size in sizes:
            sub = np.random.default_rng(seed).choice(data.tr, size=min(size, len(data.tr)), replace=False)
            P, Y, N, K = data.train_set(sub); knots = set(K.tolist())
            net = train(P, Y, N, seed)
            hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(hand(P), Y)
            res[f"levels<=12 size={len(P)} seed={seed}"] = evaluate(data, net, knots, hgb=hgb)
            log("lc", seed, len(P), {k: round(v["auc"], 3) for k, v in res[f"levels<=12 size={len(P)} seed={seed}"].items() if v["auc"]})
            json.dump(res, open(out, "w"), indent=1)
        # pool of levels <= 13: add all diagrams of a random half of the level-13 knots
        d13 = load(f"{data.d}/surv_13.txt.gz" if not QUICK else f"{data.d}/surv_13.txt.gz")
        k13 = np.unique(d13[3]); np.random.default_rng(seed + 50).shuffle(k13); half = set(k13[:len(k13) // 2].tolist())
        sel = np.array([i for i in range(len(d13[0])) if d13[3][i] in half])
        if QUICK: sel = sel[:2000]
        P, Y, N, K = data.train_set(); P2 = P + [d13[0][i] for i in sel]; Y2 = np.concatenate([Y, d13[1][sel]]); N2 = np.concatenate([N, d13[2][sel]])
        knots = set(K.tolist()) | set(d13[3][sel].tolist())
        net = train(P2, Y2, N2, seed)
        res[f"levels<=13 size={len(P2)} seed={seed}"] = evaluate(data, net, knots, names=("L14", "R15"))
        log("lc 13 pool", seed, len(P2), {k: round(v["auc"], 3) for k, v in res[f"levels<=13 size={len(P2)} seed={seed}"].items() if v["auc"]})
        json.dump(res, open(out, "w"), indent=1)


def exp_depth(data, out, args):
    seeds = [int(s) for s in args.get("seeds", "0").split(",")]
    layers = [int(x) for x in args.get("layers", "1,2,3,5,8").split(",")]; hidden = [int(x) for x in args.get("hidden", "64").split(",")]
    P, Y, N, K = data.train_set(); knots = set(K.tolist()); res = {}
    for seed in seeds:
        for L in layers:
            for H in hidden:
                net = train(P, Y, N, seed, layers=L, hidden=H)
                npar = sum(p.numel() for p in net.parameters())
                res[f"layers={L} hidden={H} seed={seed}"] = dict(params=int(npar), **evaluate(data, net, knots))
                log("depth", L, H, seed, npar, {k: round(v["auc"], 3) for k, v in res[f"layers={L} hidden={H} seed={seed}"].items() if isinstance(v, dict) and v.get("auc")})
                json.dump(res, open(out, "w"), indent=1)


def embed(net, sign, Am, g):
    mask = (sign > 0).float().unsqueeze(-1); h = net.emb(sign) * mask; B, Nn, H = h.shape
    for sl, el, nm in zip(net.self_lin, net.edge_lin, net.norm):
        m = el(h).view(B, Nn, NTYPE, H); msg = torch.einsum("btij,bjth->bih", Am, m); h = nm(torch.relu(sl(h) + msg) + h) * mask
    return torch.cat([h.sum(1) / mask.sum(1).clamp(min=1), (h - 1e4 * (1 - mask)).max(1).values], 1)


def embeddings(net, pds, ns, bs=2048):
    net.eval(); out = []
    for i in range(0, len(pds), bs):
        S, Am = tens(pds[i:i + bs])
        with torch.no_grad(): out.append(embed(net, S, Am.float(), glob(ns[i:i + bs])))
    return torch.cat(out).numpy()


def exp_probe(data, out, args):
    P, Y, N, K = data.train_set(); knots = set(K.tolist())
    trained = train(P, Y, N, 0); torch.manual_seed(123); random_net = ValueNet(64, 5)
    pds, y, ns, _ = data.unseen("L13", knots); m = 1500 if QUICK else 20000
    sel = np.random.default_rng(0).choice(len(pds), size=min(m, len(pds)), replace=False)
    pds = [pds[i] for i in sel]; y = y[sel]; ns = ns[sel]
    T = {k: [] for k in ("turaev_genus", "s_A", "s_B", "adequate_A", "adequate_B", "jones_span_deviation", "writhe", "crossings", "reducible (label)")}
    for p, yy in zip(pds, y):
        f = state_features(p); n = len(p)
        T["turaev_genus"].append(f["turaev"]); T["s_A"].append(f["sA"]); T["s_B"].append(f["sB"]); T["adequate_A"].append(f["adA"]); T["adequate_B"].append(f["adB"])
        T["jones_span_deviation"].append(jones_span_dev(p)); T["writhe"].append(sum(1 if (l - j) % (2 * n) == 1 else -1 for (i, j, k, l) in p)); T["crossings"].append(n); T["reducible (label)"].append(yy)
    ntr = int(0.7 * len(pds)); res = {}
    for nm, net in (("trained", trained), ("random init", random_net)):
        E = embeddings(net, pds, ns); mu, sd = E[:ntr].mean(0), E[:ntr].std(0) + 1e-6; E = (E - mu) / sd
        for tgt, vals in T.items():
            v = np.nan_to_num(np.array(vals, float), nan=0.0)
            if tgt in ("adequate_A", "adequate_B", "reducible (label)"):
                if len(set(v[:ntr])) < 2 or len(set(v[ntr:])) < 2: continue
                clf = LogisticRegression(max_iter=300, C=0.1).fit(E[:ntr], v[:ntr]); score = roc_auc_score(v[ntr:], clf.predict_proba(E[ntr:])[:, 1]); kind = "AUC"
            else:
                rg = Ridge(alpha=10.0).fit(E[:ntr], v[:ntr]); pr = rg.predict(E[ntr:]); den = ((v[ntr:] - v[ntr:].mean()) ** 2).sum()
                score = 1 - ((v[ntr:] - pr) ** 2).sum() / den if den > 0 else float("nan"); kind = "R2"
            res.setdefault(tgt, {})[nm] = dict(metric=kind, value=float(score))
        log("probe", nm, {t: round(r[nm]["value"], 3) for t, r in res.items() if nm in r})
    json.dump(res, open(out, "w"), indent=1)


def bfs_depth(pd, budget):
    L0 = regina.Link.fromPD([tuple(t) for t in pd]); n0 = L0.size(); seen = {L0.knotSig()}; q = collections.deque([(L0, 0)]); exp = 0; r = random.Random(0)
    while q and exp < budget:
        L, d = q.popleft(); exp += 1
        for M in children(L, n0, r):
            if M.size() < n0:
                return d + 1, exp
            s = M.knotSig()
            if s not in seen: seen.add(s); q.append((M, d + 1))
    return None, exp


def exp_hiding(data, out, args):
    # train on levels <= 11 only (knot-disjoint from level 12), test on level-12 diagrams of unseen knots
    mask = np.array([n <= 11 for n in data.A[2]]); idx = np.array([i for i in data.tr if mask[i]])
    P, Y, N, K = data.train_set(idx); knots = set(K.tolist()); net = train(P, Y, N, 0)
    A12 = subset(data.A, np.array([i for i in range(len(data.A[0])) if data.A[2][i] == 12 and data.A[3][i] not in knots]))
    red = np.where(A12[1] == 1)[0]; m = 40 if QUICK else 2500
    red = np.random.default_rng(0).choice(red, size=min(m, len(red)), replace=False)
    pds = [A12[0][i] for i in red]; p = orbit_predict(net, pds, A12[2][red]); budget = 200 if QUICK else 4000
    t0 = time.time(); depth, expn = [], []
    for pd in pds:
        d, e = bfs_depth(pd, budget); depth.append(d); expn.append(e)
    solved = np.array([d is not None for d in depth]); dep = np.array([d if d is not None else -1 for d in depth])
    mino = np.where(A12[1] == 0)[0]; pm = orbit_predict(net, [A12[0][i] for i in mino[:2500 if not QUICK else 100]], A12[2][mino[:2500 if not QUICK else 100]])
    res = dict(n_reducible=int(len(pds)), solved_fraction=float(solved.mean()), budget=budget, seconds=time.time() - t0,
               mean_p_unsolved=float(p[~solved].mean()) if (~solved).any() else None, mean_p_minimal=float(pm.mean()),
               by_depth={int(d): dict(n=int((dep == d).sum()), mean_p=float(p[dep == d].mean()), median_p=float(np.median(p[dep == d]))) for d in sorted(set(dep[solved].tolist()))})
    if solved.sum() > 5: res["spearman_p_vs_depth_solved"] = float(spearmanr(p[solved], dep[solved])[0])
    ys = np.concatenate([np.ones(len(p)), np.zeros(len(pm))]); ps = np.concatenate([p, pm]); res["auc_reducible_vs_minimal"] = float(roc_auc_score(ys, ps))
    if solved.any() and (~solved).any():
        res["auc_solved_vs_unsolved_reducible"] = float(roc_auc_score(solved.astype(int), p))
    log("hiding", json.dumps(res)[:600]); json.dump(res, open(out, "w"), indent=1)


def _gate_search(args):
    pd, budget, seed = args
    ok, e = search_move_graph(pd, "random", budget, seed)
    return bool(ok), int(e)


def exp_gate(data, out, args):
    import multiprocessing as mp
    P, Y, N, K = data.train_set(); knots = set(K.tolist()); PA, YA, NA = augment(P, Y, N)
    net = train(PA, YA, NA, 0); hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(hand(P), Y)
    pds, y, ns, _ = data.unseen("L13", knots); m = 60 if QUICK else 6000
    sel = np.random.default_rng(0).choice(len(pds), size=min(m, len(pds)), replace=False); pds = [pds[i] for i in sel]; y = y[sel]; ns = ns[sel]
    budget = 40 if QUICK else 300
    with mp.get_context("fork").Pool(THREADS) as pool:
        r = pool.map(_gate_search, [(pd, budget, i) for i, pd in enumerate(pds)], chunksize=8)
    ok = np.array([a for a, _ in r]); cost = np.array([b if a else budget for a, b in r], float)
    scores = {"network (augmented + orbit)": orbit_predict(net, pds, ns), "classical + faces HGB": hgb.predict_proba(hand(pds))[:, 1]}
    res = dict(n=int(len(pds)), reducible_share=float(y.mean()), certified_by_random_search=int(ok.sum()), budget=budget, curves={})
    total_certs = ok.sum()
    def curve(order):
        c = np.cumsum(cost[order]); k = np.cumsum(ok[order]); return c, k
    orders = dict(scores)
    for name, s in scores.items():
        c, k = curve(np.argsort(-s)); res["curves"][name] = {}
        for frac in (0.5, 0.8, 0.95):
            need = int(np.ceil(frac * total_certs)); j = int(np.searchsorted(k, need)); res["curves"][name][f"cost_to_{int(frac*100)}%_of_certificates"] = float(c[min(j, len(c) - 1)])
        res["curves"][name]["top_fraction_diagrams_for_95%"] = float((np.searchsorted(k, int(np.ceil(0.95 * total_certs))) + 1) / len(pds))
    rnd = []
    for s in range(20 if not QUICK else 3):
        o = np.random.default_rng(s).permutation(len(pds)); c, k = curve(o)
        rnd.append([c[min(int(np.searchsorted(k, int(np.ceil(f * total_certs)))), len(c) - 1)] for f in (0.5, 0.8, 0.95)])
    res["curves"]["random order"] = {f"cost_to_{p}%_of_certificates": float(v) for p, v in zip((50, 80, 95), np.mean(rnd, 0))}
    res["total_cost_search_everything"] = float(cost.sum())
    log("gate", json.dumps(res)[:800]); json.dump(res, open(out, "w"), indent=1)


def exp_r3tta(data, out, args):
    P, Y, N, K = data.train_set(); knots = set(K.tolist()); PA, YA, NA = augment(P, Y, N); net = train(PA, YA, NA, 0)
    pds, y, ns, _ = data.unseen("L14", knots); m = 80 if QUICK else 20000
    sel = np.random.default_rng(0).choice(len(pds), size=min(m, len(pds)), replace=False); pds = [pds[i] for i in sel]; y = y[sel]; ns = ns[sel]
    base = predict(net, pds, ns); res = {"identity": metrics(y, base), "orbit (mirror, reverse, rotate)": metrics(y, orbit_predict(net, pds, ns))}
    Ks = [1, 2] if QUICK else [1, 2, 4, 8, 16]; walks = []
    for k in range(max(Ks)):
        walks.append(predict(net, [regina_walk(p, k) for p in pds], ns))
    for K_ in Ks:
        res[f"identity + {K_} R3 walks"] = metrics(y, np.mean([base] + walks[:K_], 0))
    orb = orbit_predict(net, pds, ns)
    res["orbit + all R3 walks"] = metrics(y, np.mean([orb] + walks, 0))
    log("r3tta", {k: (round(v["auc"], 3) if v["auc"] else None) for k, v in res.items()}); json.dump(res, open(out, "w"), indent=1)


def regina_walk(pd, k):
    L = regina.Link.fromPD([tuple(t) for t in pd]); r = random.Random(1000 + k + len(pd))
    M = r3_walk(L, r.randint(1, 4), r)
    return [tuple(t) for t in M.pdData()]


def exp_seeds(data, out, args):
    seeds = [int(s) for s in args.get("seeds", "0").split(",")]
    P, Y, N, K = data.train_set(); knots = set(K.tolist()); res = {}
    PA, YA, NA = augment(P, Y, N)
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06).fit(hand(P), Y)
    for seed in seeds:
        plain = train(P, Y, N, seed); aug = train(PA, YA, NA, seed)
        res[f"seed {seed}"] = {"plain": evaluate(data, plain, knots, hgb=hgb), "plain + orbit": evaluate(data, plain, knots, orbit=True),
                               "augmented": evaluate(data, aug, knots), "augmented + orbit": evaluate(data, aug, knots, orbit=True)}
        log("seeds", seed, {k: {n: round(v["auc"], 3) for n, v in r.items() if v.get("auc")} for k, r in res[f"seed {seed}"].items()})
        json.dump(res, open(out, "w"), indent=1)


def exp_scale(data, out, args):
    """Train on the full levels <= 13 pool (optionally plus a sample of level 14 from a random half of its knots); test on knot-unseen level 14 and R15."""
    seeds = [int(x) for x in args.get("seeds", "0").split(",")]; hidden = int(args.get("hidden", "64")); layers = int(args.get("layers", "5"))
    extra14 = int(args.get("extra14", "0")); sizes = args.get("sizes", "full").split(",")
    P, Y, N, K = data.train_set(); d13 = load(f"{data.d}/surv_13.txt.gz")
    allP, allY, allN, allK = P + d13[0], np.concatenate([Y, d13[1]]), np.concatenate([N, d13[2]]), np.concatenate([K, d13[3]])
    if extra14:
        path = f"{data.d}/surv_14.txt.gz"; ids14 = np.array([line.split()[3] for line in opn(path)]); uk = np.unique(ids14)
        np.random.default_rng(7).shuffle(uk); half = set(uk[:len(uk) // 2].tolist()); cand = np.array([j for j, k in enumerate(ids14) if k in half])
        pick = np.random.default_rng(8).choice(cand, size=min(extra14 if not QUICK else 500, len(cand)), replace=False)
        d14 = load(path, keep=set(pick.tolist()))
        allP, allY, allN, allK = allP + d14[0], np.concatenate([allY, d14[1]]), np.concatenate([allN, d14[2]]), np.concatenate([allK, d14[3]])
    log(f"pool: {len(allP)} diagrams ({len(set(allK.tolist()))} knots), reducible share {allY.mean():.3f}"); res = {}
    for seed in seeds:
        for sz in sizes:
            size = len(allP) if sz == "full" else int(sz)
            if QUICK: size = min(size, 3000)
            sub = np.random.default_rng(seed).choice(len(allP), size=min(size, len(allP)), replace=False)
            net = train([allP[i] for i in sub], allY[sub], allN[sub], seed, layers=layers, hidden=hidden)
            knots = set(allK[sub].tolist()); key = f"pool13+14sample={extra14} size={len(sub)} layers={layers} hidden={hidden} seed={seed}"
            res[key] = {"plain": evaluate(data, net, knots, names=("L14", "R15")), "orbit": evaluate(data, net, knots, orbit=True, names=("L14", "R15"))}
            log("scale", key, {c: {t: round(v["auc"], 3) for t, v in r.items() if v.get("auc")} for c, r in res[key].items()}); json.dump(res, open(out, "w"), indent=1)


def exp_scale2(data, out, args):
    """Learning curves with a FIXED test set. 20% of all knots (levels 10-14, one random draw) are held out of every training configuration;
    tests are the diagrams of held-out knots at level 13, level 14 and (R15) the random 15-crossing diagrams whose knot is held out or beyond the census.
    Training pools: levels <= 12, <= 13, <= 14 (level 14 subsampled) restricted to non-held-out knots. Identical test sets for every configuration."""
    seeds = [int(x) for x in args.get("seeds", "0").split(",")]; hidden = int(args.get("hidden", "64")); layers = int(args.get("layers", "5"))
    plan = [p.split(":") for p in args.get("plan", "12:full").split(",")]; extra14 = int(args.get("extra14", "150000")); ntest = int(args.get("ntest", "40000"))
    if QUICK: extra14, ntest = 500, 1500
    A, d13 = data.A, load(f"{data.d}/surv_13.txt.gz"); p14 = f"{data.d}/surv_14.txt.gz"; ids14 = np.array([line.split()[3] for line in opn(p14)])
    allk = np.unique(np.concatenate([A[3], d13[3], ids14])); H = set(allk[np.random.default_rng(123).permutation(len(allk))[:len(allk) // 5]].tolist())
    inH = lambda arr: np.array([k in H for k in arr]); iA, i13, i14 = inH(A[3]), inH(d13[3]), inH(ids14)
    rng = np.random.default_rng(5)
    t13 = rng.choice(np.where(i13)[0], size=min(ntest, int(i13.sum())), replace=False); T13 = subset(d13, t13)
    t14 = rng.choice(np.where(i14)[0], size=min(ntest, int(i14.sum())), replace=False); T14 = load(p14, keep=set(t14.tolist()))
    tr14 = rng.choice(np.where(~i14)[0], size=min(extra14, int((~i14).sum())), replace=False); D14 = load(p14, keep=set(tr14.tolist()))
    R = data.tests["R15"]; allset = set(allk.tolist()); keepR = np.array([i for i in range(len(R[0])) if R[3][i] in H or R[3][i] not in allset]); TR = subset(R, keepR)
    tests = {"L13": T13, "L14": T14, "R15": TR}
    info = {k: dict(n=int(len(v[0])), reducible_share=float(v[1].mean())) for k, v in tests.items()}; log("fixed tests", info)
    P12 = subset(A, np.where(~iA)[0]); P13 = (P12[0] + [d13[0][i] for i in np.where(~i13)[0]], np.concatenate([P12[1], d13[1][~i13]]), np.concatenate([P12[2], d13[2][~i13]]), np.concatenate([P12[3], d13[3][~i13]]))
    P14 = (P13[0] + D14[0], np.concatenate([P13[1], D14[1]]), np.concatenate([P13[2], D14[2]]), np.concatenate([P13[3], D14[3]]))
    pools = {"12": P12, "13": P13, "14": P14}; res = dict(fixed_tests=info)
    for seed in seeds:
        for lv, sz in plan:
            P = pools[lv]; size = len(P[0]) if sz == "full" else int(sz)
            if QUICK: size = min(size, 3000)
            sub = np.random.default_rng(seed).choice(len(P[0]), size=min(size, len(P[0])), replace=False)
            net = train([P[0][i] for i in sub], P[1][sub], P[2][sub], seed, layers=layers, hidden=hidden)
            key = f"levels<={lv} size={len(sub)} hidden={hidden} seed={seed}"; res[key] = {}
            for cond, orbit in (("plain", False), ("orbit", True)):
                res[key][cond] = {}
                for name, (pds, y, ns, _) in tests.items():
                    p = orbit_predict(net, pds, ns) if orbit else predict(net, pds, ns); res[key][cond][name] = metrics(y, p)
            log("scale2", key, {c: {t: round(v["auc"], 3) for t, v in r.items() if v.get("auc")} for c, r in res[key].items()}); json.dump(res, open(out, "w"), indent=1)


EXPS = dict(scale2=exp_scale2, scale=exp_scale, lc=exp_lc, depth=exp_depth, probe=exp_probe, hiding=exp_hiding, gate=exp_gate, r3tta=exp_r3tta, seeds=exp_seeds)

if __name__ == "__main__":
    exp, d, out = sys.argv[1:4]
    args = dict(a.split("=", 1) for a in sys.argv[4:])
    t0 = time.time(); data = Data(d)
    log(f"loaded: train {len(data.tr)}; tests {{ {', '.join(f'{k}: {len(v[0])}' for k, v in data.tests.items())} }} in {time.time()-t0:.0f}s")
    EXPS[exp](data, out, args)
    log(f"done in {time.time()-t0:.0f}s")
