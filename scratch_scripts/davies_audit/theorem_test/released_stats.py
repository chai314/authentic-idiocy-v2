import pandas as pd, numpy as np, sys
df = pd.read_csv(sys.argv[1], index_col=0)
print(df.shape); print(list(df.columns))
lam=df.longitudinal_translation; mre=df.meridinal_translation_real; mim=df.meridinal_translation_imag
slope=lam*mre/(mre**2+mim**2)
print('corr slope,sig', np.corrcoef(slope, df.signature)[0,1])
print(df[['volume','short_geodesic_real_part','short_geodesic_imag_part','signature']].describe(percentiles=[.05,.25,.5,.75,.95]).T.to_string())
print('frac short geo Re<0.3', (df.short_geodesic_real_part<0.3).mean(), '<0.5', (df.short_geodesic_real_part<0.5).mean(), '<1', (df.short_geodesic_real_part<1).mean(), '<1.5', (df.short_geodesic_real_part<1.5).mean())
print('mean |sig - slope/2|', np.abs(df.signature-slope/2).mean(), 'exact rounding to even', np.mean(2*np.round(slope/4)==df.signature))
