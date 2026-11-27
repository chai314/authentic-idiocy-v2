import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import r2_score, roc_auc_score
G = pd.read_csv("ki_geom.csv"); rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])
K = K[["name","determinant","positive","strongly_quasipositive","adequate"]]
d = G.merge(K, on="name"); d["det"]=pd.to_numeric(d.determinant, errors="coerce"); d["logdet"]=np.log(d.det)
d["n"]=d["name"].str.extract(r"^(\d+)")[0].astype(int)
for c in ("alternating","positive","strongly_quasipositive","adequate"): d[c]=d[c].astype(str).str.strip().map({"Y":1,"N":0})
d["abs_mu_re"]=d.mu_re.abs(); d["abs_slope"]=d.slope.abs(); d["abs_cs"]=d.cs.abs(); d["abs_g1_im"]=d.g1_im.abs(); d["abs_g2_im"]=d.g2_im.abs()
def cv(cols,y,task,reps=2):
    X=d.loc[y.index,cols]; s=[]
    for r in range(reps):
        oof=np.zeros(len(y)); sp=StratifiedKFold(5,shuffle=True,random_state=r).split(X,y) if task=="bin" else KFold(5,shuffle=True,random_state=r).split(X)
        for tr,te in sp:
            if task=="bin": oof[te]=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.06).fit(X.iloc[tr],y.iloc[tr]).predict_proba(X.iloc[te])[:,1]
            else: oof[te]=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.06).fit(X.iloc[tr],y.iloc[tr]).predict(X.iloc[te])
        s.append(roc_auc_score(y,oof) if task=="bin" else r2_score(y,oof))
    return np.mean(s)
GEO_SIGNED=["volume","lam","mu_re","mu_im","slope","cs","g1_re","g1_im","g2_re","g2_im","sym_order"]
GEO_INV=["volume","lam","abs_mu_re","mu_im","abs_slope","abs_cs","g1_re","abs_g1_im","g2_re","abs_g2_im","sym_order"]
y=d.logdet.dropna(); y=y[np.isfinite(y)]
print("== determinant (target log det), %d knots" % len(y))
print("  volume only                  R2 %.3f" % cv(["volume"],y,"num"))
print("  volume + crossing number     R2 %.3f" % cv(["volume","n"],y,"num"))
print("  cusp only (lam, |mu|, mu_im) R2 %.3f" % cv(["lam","abs_mu_re","mu_im"],y,"num"))
print("  all geometry, chirality-free R2 %.3f" % cv(GEO_INV,y,"num"))
print("  all geometry + n             R2 %.3f" % cv(GEO_INV+["n"],y,"num"))
for t in ("alternating","adequate"):
    y=d[t].dropna().astype(int)
    print(f"== {t} (n={len(y)}, share {y.mean():.2f}): AUC volume only %.3f | volume+n %.3f | cusp only %.3f | all geometry chirality-free %.3f | + n %.3f" % (
        cv(["volume"],y,"bin"),cv(["volume","n"],y,"bin"),cv(["lam","abs_mu_re","mu_im"],y,"bin"),cv(GEO_INV,y,"bin"),cv(GEO_INV+["n"],y,"bin")))
for t in ("positive","strongly_quasipositive"):
    y=d[t].dropna().astype(int)
    print(f"== {t} (n={len(y)}, share {y.mean():.2f}): AUC signed geometry %.3f | chirality-free geometry %.3f | chirality-free + n %.3f" % (
        cv(GEO_SIGNED,y,"bin"),cv(GEO_INV,y,"bin"),cv(GEO_INV+["n"],y,"bin")))
