import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import r2_score, roc_auc_score
G = pd.read_csv("ki_geom.csv"); rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])[["name","determinant","adequate"]]
d = G.merge(K, on="name"); d["det"]=pd.to_numeric(d.determinant, errors="coerce"); d["logdet"]=np.log(d.det)
d["n"]=d["name"].str.extract(r"^(\d+)")[0].astype(int)
for c in ("alternating","adequate"): d[c]=d[c].astype(str).str.strip().map({"Y":1,"N":0})
d["cuspvol"]=(d.lam*d.mu_im).abs()                 # cusp volume proportional to lambda * Im(mu)  (exact in the Davies data)
d["density"]=d.cuspvol/d.volume
d["logvol"]=np.log(d.volume); d["logcusp"]=np.log(d.cuspvol); d["logdens"]=np.log(d.density)
d["abs_mu_re"]=d.mu_re.abs(); d["abs_cs"]=d.cs.abs(); d["abs_slope"]=d.slope.abs(); d["abs_g1_im"]=d.g1_im.abs(); d["abs_g2_im"]=d.g2_im.abs()
d=d[np.isfinite(d.logdet)]
def r2(cols, model="lin"):
    X=d[cols]; y=d.logdet
    m = LinearRegression() if model=="lin" else HistGradientBoostingRegressor(max_iter=200,learning_rate=0.06)
    return r2_score(y, cross_val_predict(m,X,y,cv=KFold(5,shuffle=True,random_state=0)))
def auc(cols, y, model="lin"):
    X=d.loc[y.index,cols]
    m = LogisticRegression(max_iter=2000) if model=="lin" else HistGradientBoostingClassifier(max_iter=200,learning_rate=0.06)
    return roc_auc_score(y, cross_val_predict(m,X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method="predict_proba")[:,1])
print("== log determinant, simple LINEAR models in classical geometric quantities")
print("  log vol                         R2 %.3f" % r2(["logvol"]))
print("  log vol + log cusp volume       R2 %.3f" % r2(["logvol","logcusp"]))
print("  log vol + log cusp density      R2 %.3f  (same span)" % r2(["logvol","logdens"]))
print("  boosting on (vol, cusp volume)  R2 %.3f" % r2(["volume","cuspvol"],"gb"))
print("  boosting on volume + cusp(lam,|mu|)  R2 %.3f" % r2(["volume","lam","abs_mu_re","mu_im"],"gb"))
print("  boosting on all geometry, chirality-free R2 %.3f" % r2(["volume","lam","abs_mu_re","mu_im","abs_slope","abs_cs","g1_re","abs_g1_im","g2_re","abs_g2_im","sym_order"],"gb"))
ya=d.alternating.dropna().astype(int)
print("== alternating: AUC from single classical quantities")
for c in ("volume","cuspvol","density","logdens"): print(f"  {c:10s} alone, logistic {auc([c],ya):.3f} | boosting {auc([c],ya,'gb'):.3f}")
print("  density + volume, boosting   %.3f" % auc(["density","volume"],ya,"gb"))
print("  all chirality-free geometry  %.3f   (the earlier headline: 0.943)" % auc(["volume","lam","abs_mu_re","mu_im","abs_slope","abs_cs","g1_re","abs_g1_im","g2_re","abs_g2_im","sym_order"],ya,"gb"))
# group ablations on alternation
INV=["volume","lam","abs_mu_re","mu_im","abs_slope","abs_cs","g1_re","abs_g1_im","g2_re","abs_g2_im","sym_order"]
groups={"cusp (lam,|mu|)":["lam","abs_mu_re","mu_im","abs_slope"],"Chern-Simons":["abs_cs"],"geodesics":["g1_re","abs_g1_im","g2_re","abs_g2_im"],"symmetry":["sym_order"],"cusp volume+density":["cuspvol","density"]}
d["cuspvol"]=d.cuspvol
print("== alternating, add-one-group to volume (AUC) and drop-one-group from all (AUC)")
base=["volume"]; print("  volume alone %.3f" % auc(base,ya,"gb"))
for g,c in groups.items(): print(f"    + {g:22s} {auc(base+c,ya,'gb'):.3f}")
allc=INV+["cuspvol","density"]
print("  all (incl. cusp volume, density) %.3f" % auc(allc,ya,"gb"))
for g,c in groups.items(): print(f"    - {g:22s} {auc([x for x in allc if x not in c],ya,'gb'):.3f}")
