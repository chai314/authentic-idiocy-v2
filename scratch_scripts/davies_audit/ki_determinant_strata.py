import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
G = pd.read_csv("ki_geom.csv"); rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])[["name","determinant"]]
A = G.merge(K, on="name"); A["det"]=pd.to_numeric(A.determinant, errors="coerce"); A=A[A.det>0].copy(); A["logdet"]=np.log(A.det)
A["alt"]=A.alternating.astype(str).str.strip().eq("Y"); A["abs_mu_re"]=A.mu_re.abs(); A["n"]=A["name"].str.extract(r"^(\d+)")[0].astype(int)
mk=lambda: HistGradientBoostingRegressor(max_iter=200,learning_rate=0.06)
SETS={"volume only":["volume"],"volume + cusp":["volume","lam","abs_mu_re","mu_im"],"volume + cusp + n":["volume","lam","abs_mu_re","mu_im","n"]}
print("log det CV R2 within strata of KnotInfo (<= 13 crossings)")
for lab,sub in (("all",A),("alternating",A[A.alt]),("non-alternating",A[~A.alt]),("13 crossings only",A[A.n==13]),("13-crossing non-alternating",A[(A.n==13)&~A.alt])):
    r=[f"{nm}: {r2_score(sub.logdet,cross_val_predict(mk(),sub[c],sub.logdet,cv=KFold(5,shuffle=True,random_state=0))):.3f}" for nm,c in SETS.items()]
    print(f"  {lab:28s} n={len(sub):5d} | " + " | ".join(r))
print("\ncorrelation(log vol, log det): alternating %.3f | non-alternating %.3f" % (np.corrcoef(np.log(A[A.alt].volume),A[A.alt].logdet)[0,1], np.corrcoef(np.log(A[~A.alt].volume),A[~A.alt].logdet)[0,1]))
