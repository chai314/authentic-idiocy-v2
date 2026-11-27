import numpy as np, pandas as pd
df=pd.read_csv("/tmp/claude-0/-home-user-authentic-idiocy-v2/86c4227d-386e-5f4d-86e3-b97a09d2fd36/scratchpad/theorem_test/knots_table_theorem_test.csv.gz")
sig=df.signature.to_numpy(float); r=sig-df.slope.to_numpy()/2
L=np.stack([df[f"g{k}_re"] for k in range(1,6)],1); LK=np.stack([df[f"g{k}_linking"] for k in range(1,6)],1); KA=np.stack([df[f"g{k}_kappa"] for k in range(1,6)],1)
ok=df.n_geodesics_lt_1p5.to_numpy()<=5; valid=~np.isnan(L)
def single(t):
    short=valid&(L<t); idx=np.where(ok&(short.sum(1)==1))[0]; k=short[idx].argmax(1)
    return pd.DataFrame(dict(r=r[idx],kappa=KA[idx,k],lk=np.abs(LK[idx,k]).astype(int),len=L[idx,k],mode=df["mode"].to_numpy()[idx]))
for t in (0.5,1.0):
    S1=single(t); S1["par"]=np.where(S1.lk%2==1,"odd","even")
    print(f"\n=== knots with exactly one geodesic shorter than {t}: n={len(S1)} ===")
    print("Regress r on -kappa within each |lk| (theorem for odd lk predicts slope 1, intercept 0):")
    rows=[]
    for lk,g in S1.groupby("lk"):
        if len(g)<40 or g.kappa.nunique()<2: continue
        x=-g.kappa.to_numpy(float); y=g.r.to_numpy(float); A=np.vstack([x,np.ones_like(x)]).T
        (b,a),res,_,_=np.linalg.lstsq(A,y,rcond=None)
        # bootstrap slope CI
        rng=np.random.default_rng(0); bs=[]
        for _ in range(300):
            i=rng.integers(0,len(x),len(x)); AA=A[i]; bs.append(np.linalg.lstsq(AA,y[i],rcond=None)[0][0])
        rows.append((lk,"odd" if lk%2 else "even",len(g),b,np.percentile(bs,2.5),np.percentile(bs,97.5),a, np.corrcoef(x,y)[0,1]))
    print(pd.DataFrame(rows,columns=["|lk|","parity","n","slope(-kappa)","ci_lo","ci_hi","intercept","corr"]).round(3).to_string(index=False))
