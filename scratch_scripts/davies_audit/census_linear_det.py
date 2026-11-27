import warnings; warnings.filterwarnings("ignore")
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/authentic-idiocy-v2/scratch_scripts/diagram_simplify")
from classical_features import jones_span_dev
from sklearn.linear_model import LinearRegression
frames=[]
for n in (11,12,13,14):
    G=pd.read_csv(f"census_nonalt_{n}.csv"); first={}
    for line in open(f"/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/surv/surv_{n}.txt"):
        t=line.split()
        if t[0]=="0" and t[3] not in first:
            nn=int(t[2]); v=list(map(int,t[4:4+4*nn])); first[t[3]]=[tuple(v[4*i:4*i+4]) for i in range(nn)]
    G["alt"]=[int(abs(jones_span_dev(first[k]))<1e-9) for k in G.knot_id]; frames.append(G)
D=pd.concat(frames,ignore_index=True); D=D[D.det>0].copy()
D["y"]=np.log(D.det); D["lv"]=np.log(D.volume); D["ll"]=np.log(D.lam); D["lmx"]=np.log(D.mu_re.abs()+1e-9); D["lmy"]=np.log(D.mu_im.abs()); D["labs"]=np.log(D.slope.abs()+1e-9)
D["lmu2"]=np.log(D.mu_re**2+D.mu_im**2)/2
tr,te=D[D.n<=13],D[D.n==14]
D["v"]=D.volume; D["lam_"]=D.lam; D["mu2"]=np.sqrt(D.mu_re**2+D.mu_im**2); D["mux"]=D.mu_re.abs(); D["muy"]=D.mu_im.abs(); D["cuspvol"]=D.lam*D.mu_im.abs()
tr,te=D[D.n<=13],D[D.n==14]
FORMS={"vol (linear)":["v"],"vol + lam":["v","lam_"],"vol + lam + |mu|":["v","lam_","mu2"],"vol + lam + mu_x + mu_y":["v","lam_","mux","muy"],"vol + cusp volume":["v","cuspvol"],"log vol":["lv"],"log vol + log lam":["lv","ll"],"log vol + log lam + log|mu|":["lv","ll","lmu2"],"log vol + log lam + log mu_x + log mu_y":["lv","ll","lmx","lmy"]}
for lab,m in (("non-alternating",0),("alternating",1)):
    print(f"== {lab}: OLS on logs, fit on levels 11-13, R^2 on level 14 (and coefficients); target log det")
    a,b=tr[tr.alt==m],te[te.alt==m]
    for nm,c in FORMS.items():
        lr=LinearRegression().fit(a[c],a.y); r2=lr.score(b[c],b.y)
        print(f"  {nm:42s} R2(14) {r2:.3f} | coef " + ", ".join(f"{x}={w:+.2f}" for x,w in zip(c,lr.coef_)) + f", const {lr.intercept_:+.2f}")
