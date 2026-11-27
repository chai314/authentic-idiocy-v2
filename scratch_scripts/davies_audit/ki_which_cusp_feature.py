import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import r2_score, roc_auc_score
G = pd.read_csv("ki_geom.csv"); rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])[["name","determinant"]]
d = G.merge(K, on="name"); d["det"]=pd.to_numeric(d.determinant, errors="coerce"); d["logdet"]=np.log(d.det)
d["alt"]=d.alternating.astype(str).str.strip().map({"Y":1,"N":0}); d["n"]=d["name"].str.extract(r"^(\d+)")[0].astype(int)
d=d[np.isfinite(d.logdet)].copy()
d["abs_mu_re"]=d.mu_re.abs(); d["abs_slope"]=d.slope.abs()
# candidate derived quantities
d["slope_over_vol"]=d.abs_slope/d.volume; d["lam_over_vol"]=d.lam/d.volume; d["mure_over_vol"]=d.abs_mu_re/d.volume; d["muim_over_vol"]=d.mu_im/d.volume
d["lam_over_muim"]=d.lam/d.mu_im; d["abs_mure_over_muim"]=d.abs_mu_re/d.mu_im   # (cusp shape pieces)
d["lam_over_mu2"]=d.lam/(d.abs_mu_re**2+d.mu_im**2)
def auc(cols):
    X=d[cols]; y=d.alt
    return roc_auc_score(y, cross_val_predict(HistGradientBoostingClassifier(max_iter=150,learning_rate=0.07),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method="predict_proba")[:,1])
def r2(cols):
    X=d[cols]; y=d.logdet
    return r2_score(y, cross_val_predict(HistGradientBoostingRegressor(max_iter=150,learning_rate=0.07),X,y,cv=KFold(5,shuffle=True,random_state=0)))
print("single added feature to volume | alternating AUC | log det R2   (volume alone: AUC %.3f, R2 %.3f)" % (auc(["volume"]), r2(["volume"])))
for c in ["lam","abs_mu_re","mu_im","abs_slope","slope_over_vol","lam_over_vol","mure_over_vol","muim_over_vol","lam_over_muim","abs_mure_over_muim","lam_over_mu2"]:
    print(f"  + {c:20s} {auc(['volume',c]):.3f}   {r2(['volume',c]):.3f}")
print("single feature ALONE (no volume): alternating AUC")
for c in ["abs_slope","slope_over_vol","lam_over_vol","abs_mure_over_muim"]:
    print(f"  {c:20s} {auc([c]):.3f}")
