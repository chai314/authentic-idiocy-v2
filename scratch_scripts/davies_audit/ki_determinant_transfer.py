import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from database_knotinfo import link_list
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
G = pd.read_csv("ki_geom.csv"); rows = link_list(); K = pd.DataFrame(rows[1:], columns=rows[0])[["name","determinant"]]
A = G.merge(K, on="name"); A["det"]=pd.to_numeric(A.determinant, errors="coerce"); A=A[A.det>0].copy()
A["logdet"]=np.log(A.det); A["abs_mu_re"]=A.mu_re.abs(); A["abs_slope"]=A.slope.abs()
B = pd.read_csv("fresh_with_det.csv"); B=B[B.det>0].copy()
B=B.rename(columns={"lambda_":"lam"}); B["logdet"]=np.log(B.det); B["abs_mu_re"]=B.mu_re.abs(); B["abs_slope"]=B.slope.abs()
print(f"KnotInfo knots {len(A)} (<= 13 crossings, vol {A.volume.min():.1f}-{A.volume.max():.1f}, median det {A.det.median():.0f}) | fresh braid closures {len(B)} (12-48 crossings, vol {B.volume.min():.1f}-{B.volume.max():.1f}, median det {B.det.median():.0f})")
SETS={"volume only":["volume"],"volume + cusp (lam,|mu_x|,mu_y)":["volume","lam","abs_mu_re","mu_im"],"cusp only (lam,|mu_x|,mu_y)":["lam","abs_mu_re","mu_im"],"volume + cusp + |slope|":["volume","lam","abs_mu_re","mu_im","abs_slope"]}
mk=lambda: HistGradientBoostingRegressor(max_iter=250,learning_rate=0.06)
print("\n%-36s | KnotInfo CV R2 | KnotInfo -> fresh R2 (Spearman) | fresh CV R2 | fresh -> KnotInfo R2" % "features")
for name,cols in SETS.items():
    cv_a = r2_score(A.logdet, cross_val_predict(mk(),A[cols],A.logdet,cv=KFold(5,shuffle=True,random_state=0)))
    m=mk().fit(A[cols],A.logdet); p=m.predict(B[cols]); tr_ab=r2_score(B.logdet,p); sp=spearmanr(B.logdet,p)[0]
    cv_b = r2_score(B.logdet, cross_val_predict(mk(),B[cols],B.logdet,cv=KFold(5,shuffle=True,random_state=0)))
    m2=mk().fit(B[cols],B.logdet); tr_ba=r2_score(A.logdet,m2.predict(A[cols]))
    print(f"{name:36s} | {cv_a:14.3f} | {tr_ab:9.3f} ({sp:.3f}) | {cv_b:11.3f} | {tr_ba:9.3f}")
# does the volume-det relation itself transfer? (linear fit on log vol)
from sklearn.linear_model import LinearRegression
lr=LinearRegression().fit(np.log(A[["volume"]]),A.logdet); print("\nlinear log det ~ log vol: KnotInfo R2 %.3f | applied to fresh R2 %.3f" % (lr.score(np.log(A[["volume"]]),A.logdet), r2_score(B.logdet, lr.predict(np.log(B[["volume"]])))))
