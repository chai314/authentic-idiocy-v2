"""Brute-force symbolic search for concise formulas relating cusp geometry to the determinant and to alternation (census levels 11-14).

Usage:
  python -I -u formula_search.py search <table.csv.gz> <out.json> <shard> <nshards> [max_t2=0]
  python -I -u formula_search.py report <table.csv.gz> <out.json> <shard_json> [<shard_json> ...]

Leaves (all positive reals computed from the knot's own meridian/longitude translations):
  v = volume, l = lambda (longitude translation), a = |Re mu|, b = Im mu, s = |slope| = |Re(lambda/mu)|, c = l*b (cusp volume), m = |mu|.
Expressions: T1 = u(leaf) with u in {id, log, sqrt, sq, inv}; T2 = u(t1 op t1') and T2raw = t1 op t1' for op in {+, -, *, /};
T3 = t2raw op t1.  A candidate g is scored
  regression target: log det on NON-alternating knots (levels 11-13 for the score, level 14 held out): squared Pearson correlation of g with log det;
  classification target: alternating vs non-alternating on all knots: sign-free AUC of g on a 12,000-knot subsample.
Search is sharded over the T2raw list (and over T1/T2 for shard 0..n-1 by index); each shard keeps its top 40 per target.
report: merges shards, re-evaluates the best 25 per target on all data: R^2 of an OLS fit alpha*g + beta (fit on levels 11-13, tested on level 14)
and AUC by level.
"""
import sys, json, itertools, gzip
import numpy as np, pandas as pd

OPS = ["+", "-", "*", "/"]
UNS = ["id", "log", "sqrt", "sq", "inv"]


def load(path):
    D = pd.read_csv(path)
    D = D[(D.mu_im > 0) & (D.lam > 0) & (D.det > 0)].copy()
    D["a"] = D.mu_re.abs() + 1e-12; D["b"] = D.mu_im; D["l"] = D.lam; D["v"] = D.volume
    D["s"] = D.slope.abs() + 1e-12; D["c"] = D.l * D.b; D["m"] = np.sqrt(D.a ** 2 + D.b ** 2); D["y"] = np.log(D.det)
    return D.reset_index(drop=True)


LEAVES = ["v", "l", "a", "b", "s", "c", "m"]


def un(name, x):
    with np.errstate(all="ignore"):
        if name == "id": return x
        if name == "log": return np.log(x)
        if name == "sqrt": return np.sqrt(x)
        if name == "sq": return x * x
        if name == "inv": return 1.0 / x


def bi(op, x, y):
    with np.errstate(all="ignore"):
        if op == "+": return x + y
        if op == "-": return x - y
        if op == "*": return x * y
        if op == "/": return x / y


def t1_table(D):
    names, arrs = [], []
    for lf in LEAVES:
        for u in UNS:
            names.append(f"{u}({lf})" if u != "id" else lf); arrs.append(un(u, D[lf].to_numpy(float)))
    return names, np.array(arrs)


def reg_scores(X, yc, ynorm):
    ok = np.isfinite(X).all(1)
    Xs = np.where(ok[:, None], X, 0.0); Xc = Xs - Xs.mean(1, keepdims=True)
    num = Xc @ yc; den = np.sqrt((Xc * Xc).sum(1)) * ynorm
    with np.errstate(all="ignore"):
        r2 = (num / den) ** 2
    r2[~ok | ~np.isfinite(r2)] = -1.0
    return r2


def auc_scores(X, lab):
    ok = np.isfinite(X).all(1)
    Xs = np.where(ok[:, None], X, 0.0)
    ranks = np.argsort(np.argsort(Xs, axis=1), axis=1).astype(float) + 1
    n1 = lab.sum(); n0 = len(lab) - n1
    a = (ranks[:, lab == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = np.maximum(a, 1 - a)
    a[~ok] = 0.5
    return a


def search(table, out, shard, nshards, max_t2=0):
    D = load(table)
    reg = D[(D.alt == 0) & (D.n <= 13)]                          # score regression on non-alternating knots of levels 11-13
    clf = D.sample(n=min(12000, len(D)), random_state=0)         # classification screening subsample
    t1n, T1r = t1_table(reg); _, T1c = t1_table(clf)
    yr = reg.y.to_numpy(float); yc = yr - yr.mean(); yn = np.sqrt((yc ** 2).sum()); labc = clf.alt.to_numpy(int)
    best_reg, best_clf = [], []

    def keep(lst, score, name, k=40):
        lst.append((float(score), name)); lst.sort(key=lambda t: -t[0]); del lst[k:]

    def consider(name_fn, Xr, Xc_):
        s = reg_scores(Xr, yc, yn); a = auc_scores(Xc_, labc)
        for i in np.argsort(-s)[:5]: keep(best_reg, s[i], name_fn(i))
        for i in np.argsort(-a)[:5]: keep(best_clf, a[i], name_fn(i))

    # level 1 and 2 (u(t1 op t1')) : shard 0 only handles T1; T2 items are dealt round-robin by flat index
    if shard == 0:
        consider(lambda i: t1n[i], T1r, T1c)
    flat = 0; cnt = 0
    nT = len(t1n)
    for (ia, ib), op in itertools.product(itertools.product(range(nT), repeat=2), OPS):
        if flat % nshards == shard:
            raw_r = bi(op, T1r[ia], T1r[ib]); raw_c = bi(op, T1c[ia], T1c[ib])
            # wrapped T2 candidates
            for u in UNS:
                consider(lambda i, u=u, ia=ia, ib=ib, op=op: f"{u}(({t1n[ia]}) {op} ({t1n[ib]}))", un(u, raw_r)[None, :], un(u, raw_c)[None, :])
            # T3 = raw op t1
            for op2 in OPS:
                Xr = bi(op2, raw_r[None, :], T1r); Xc_ = bi(op2, raw_c[None, :], T1c)
                consider(lambda i, op2=op2, ia=ia, ib=ib, op=op: f"(({t1n[ia]}) {op} ({t1n[ib]})) {op2} ({t1n[i]})", Xr, Xc_)
            cnt += 1
            if max_t2 and cnt >= max_t2: break
        flat += 1
    json.dump(dict(shard=shard, nshards=nshards, regression=best_reg, classification=best_clf, t2_visited=cnt), open(out, "w"))
    print(f"shard {shard}/{nshards}: visited {cnt} T2 items; best regression r^2 {best_reg[0][0]:.4f} {best_reg[0][1]}; best AUC {best_clf[0][0]:.4f} {best_clf[0][1]}", flush=True)


def evaluate_expr(D, expr):
    env = {lf: D[lf].to_numpy(float) for lf in LEAVES}
    env.update(log=lambda x: np.log(x), sqrt=lambda x: np.sqrt(x), sq=lambda x: x * x, inv=lambda x: 1.0 / x, id=lambda x: x)
    with np.errstate(all="ignore"):
        return eval(expr, {"__builtins__": {}}, env)


def report(table, out, shards):
    D = load(table)
    reg_c, clf_c = {}, {}
    for f in shards:
        j = json.load(open(f))
        for s, e in j["regression"]: reg_c[e] = s
        for s, e in j["classification"]: clf_c[e] = s
    res = dict(regression=[], classification=[])
    na = D[D.alt == 0]; tr, te = na[na.n <= 13], na[na.n == 14]
    for e, s in sorted(reg_c.items(), key=lambda kv: -kv[1])[:25]:
        gtr, gte = evaluate_expr(tr, e), evaluate_expr(te, e)
        if not (np.isfinite(gtr).all() and np.isfinite(gte).all()): continue
        A = np.vstack([gtr, np.ones_like(gtr)]).T; (al, be), *_ = np.linalg.lstsq(A, tr.y.to_numpy(float), rcond=None)
        pred = al * gte + be; yt = te.y.to_numpy(float)
        r2_test = 1 - ((yt - pred) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
        res["regression"].append(dict(expr=e, score_r2_train=s, r2_test_level14=float(r2_test), alpha=float(al), beta=float(be)))
    from sklearn.metrics import roc_auc_score
    for e, s in sorted(clf_c.items(), key=lambda kv: -kv[1])[:25]:
        g = evaluate_expr(D, e)
        if not np.isfinite(g).all(): continue
        per = {int(n): float(max(roc_auc_score(d.alt, g[d.index]), 1 - roc_auc_score(d.alt, g[d.index]))) for n, d in D.groupby("n")}
        res["classification"].append(dict(expr=e, screening_auc=s, auc_all=float(max(roc_auc_score(D.alt, g), 1 - roc_auc_score(D.alt, g))), auc_by_level=per))
    json.dump(res, open(out, "w"), indent=1)
    print("== regression: best formulas for log det on non-alternating knots (R^2 train 11-13 | R^2 test level 14)")
    for r in sorted(res["regression"], key=lambda r: -r["r2_test_level14"])[:12]: print(f"  {r['score_r2_train']:.3f} | {r['r2_test_level14']:.3f}  {r['expr']}")
    print("== classification: best single formulas for alternation (AUC all knots, by level)")
    for r in sorted(res["classification"], key=lambda r: -r["auc_all"])[:12]: print(f"  {r['auc_all']:.3f} {r['auc_by_level']}  {r['expr']}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "search":
        search(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else 0)
    else:
        report(sys.argv[2], sys.argv[3], sys.argv[4:])
