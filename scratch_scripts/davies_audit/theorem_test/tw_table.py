import numpy as np, pandas as pd
df=pd.read_csv("/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/theorem_test/knots_table_theorem_test.csv.gz")
sig=df.signature.to_numpy(float); r=sig-df.slope.to_numpy()/2
g=lambda c: np.stack([df[f"g{k}_{c}"] for k in range(1,6)],1)
L,LK,KA,P,Q=g("re"),g("linking"),g("kappa"),g("tw_p"),g("tw_q")
ok=df.n_geodesics_lt_1p5.to_numpy()<=5; valid=~np.isnan(L)
t=0.5
short=valid&(L<t); idx=np.where(ok&(short.sum(1)==1))[0]; k=short[idx].argmax(1)
T=pd.DataFrame(dict(r=r[idx],kappa=KA[idx,k],lk=np.abs(LK[idx,k]).astype(int),p=P[idx,k].astype(int),q=Q[idx,k].astype(int)))
print("single geodesic shorter than 0.5; r = sigma - slope/2.  Theorem (odd lk): r = -kappa(tw).  Rows: mean r by (|lk|, p, q), most common first\n")
for lk in (2,3,4,0,1,5):
    s=T[T.lk==lk]
    if len(s)<30: continue
    tab=s.groupby(["p","q"]).agg(n=("r","size"),mean_r=("r","mean"),sd=("r","std"),kappa=("kappa","first")).reset_index()
    tab["-kappa"]=-tab.kappa; tab["gap=r-(-kappa)"]=tab.mean_r+tab.kappa
    tab=tab[tab.n>=15].sort_values("n",ascending=False).head(10)
    print(f"|lk| = {lk}  (n={len(s)})"); print(tab[["p","q","n","mean_r","sd","-kappa","gap=r-(-kappa)"]].round(2).to_string(index=False)); print()
