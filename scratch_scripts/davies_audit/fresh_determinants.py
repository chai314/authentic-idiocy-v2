import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, spherogram
from multiprocessing import Pool
def det_of(word):
    try:
        L = spherogram.Link(braid_closure=[int(x) for x in word.split()])
        S = np.array(L.seifert_matrix(), float)
        return abs(round(float(np.linalg.det(S + S.T))))
    except Exception:
        return -1
if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1])
    with Pool(4) as p: dets = p.map(det_of, df.braid.tolist(), chunksize=50)
    df["det"] = dets; df[["isosig", "braid", "ncross", "volume", "signature", "lambda_", "mu_re", "mu_im", "slope", "mode", "det"]].to_csv(sys.argv[2], index=False)
    print("done", len(df), "failed", int((df.det < 0).sum()), "median det", int(df.det[df.det > 0].median()))
