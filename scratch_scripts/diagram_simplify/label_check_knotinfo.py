"""Independent check of the census labels: census level of each knot's canonical id vs KnotInfo's crossing number, for all hyperbolic knots <= 13 crossings."""
import warnings; warnings.filterwarnings("ignore")
import gzip, json, ast, sys, collections
import pandas as pd, snappy, spherogram
from multiprocessing import Pool
from database_knotinfo import link_list
known = json.load(gzip.open("/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/surv/known.json.gz"))["ids"]
def canon(sig):
    cur = sig
    try:
        for _ in range(3):
            nxt = snappy.Manifold(cur).isometry_signature()
            if nxt == cur: break
            cur = nxt
    except Exception: pass
    return cur
def one(a):
    name, pdtxt = a
    try:
        M = spherogram.Link(ast.literal_eval(pdtxt)).exterior()
        if M.solution_type() != "all tetrahedra positively oriented":
            for _ in range(25):
                M.randomize()
                if M.solution_type() == "all tetrahedra positively oriented": break
            else: return name, None
        sig = M.isometry_signature(); 
        return name, "H:" + canon(sig), "H:" + sig
    except Exception: return name, None
if __name__ == "__main__":
    rows = link_list(); df = pd.DataFrame(rows[1:], columns=rows[0]); df = df[df['name'].str.match(r'^\d+[an]?_\d+$') & (df['name'] != '0_1')]
    df["n"] = df["name"].str.extract(r"^(\d+)")[0].astype(int); jobs = list(zip(df["name"], df["pd_notation"]))
    with Pool(4) as p: res = p.map(one, jobs, chunksize=50)
    R = pd.DataFrame([r for r in res if r and len(r) == 3], columns=["name", "cid", "raw"]).merge(df[["name", "n"]], on="name")
    R["level"] = [known.get(c, known.get(r)) for c, r in zip(R.cid, R.raw)]
    print("KnotInfo hyperbolic knots <= 13 crossings:", len(df), "| identified in the census file:", int(R.level.notna().sum()), "| not found:", int(R.level.isna().sum()))
    ok = R.dropna(subset=["level"]); agree = (ok.level == ok.n)
    print("census level == KnotInfo crossing number:", int(agree.sum()), "of", len(ok), f"({100*agree.mean():.3f}%)")
    print("mismatches by (KnotInfo n, census level):", dict(collections.Counter(zip(ok.n[~agree], ok.level[~agree]))))
    print("not found by crossing number:", dict(collections.Counter(R.n[R.level.isna()])))
    print("duplicates (two KnotInfo knots with the same census id, up to mirror):", int(R.cid.duplicated().sum()))
