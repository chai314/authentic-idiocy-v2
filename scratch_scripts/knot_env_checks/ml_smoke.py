import time, numpy as np, torch, sklearn, xgboost, lightgbm
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'threads', torch.get_num_threads(),
      '| sklearn', sklearn.__version__, '| xgboost', xgboost.__version__, '| lightgbm', lightgbm.__version__)
rng = np.random.default_rng(0); N = 20000; D = 20
X = rng.normal(size=(N, D)).astype(np.float32)
y = (np.sin(X[:, 0]) + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=N)).astype(np.float32)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
# torch MLP, 20 epochs, batch 256
t = time.perf_counter()
net = torch.nn.Sequential(torch.nn.Linear(D, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
opt = torch.optim.Adam(net.parameters(), 1e-3); Xt = torch.tensor(Xtr); yt = torch.tensor(ytr)[:, None]
for ep in range(20):
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 256):
        idx = perm[i:i+256]; opt.zero_grad()
        loss = torch.nn.functional.mse_loss(net(Xt[idx]), yt[idx]); loss.backward(); opt.step()
with torch.no_grad(): rmse = float(torch.sqrt(torch.mean((net(torch.tensor(Xte))[:, 0] - torch.tensor(yte))**2)))
print(f'torch MLP 20 epochs on {len(Xtr)} rows: {time.perf_counter()-t:.2f}s, test RMSE {rmse:.4f}')
t = time.perf_counter(); m = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=20, random_state=0).fit(Xtr, ytr)
print(f'sklearn MLPRegressor 20 iters: {time.perf_counter()-t:.2f}s, test R2 {m.score(Xte, yte):.4f}')
t = time.perf_counter(); xg = xgboost.XGBRegressor(n_estimators=300, max_depth=6, n_jobs=4).fit(Xtr, ytr)
print(f'xgboost 300 trees: {time.perf_counter()-t:.2f}s, R2 {xg.score(Xte, yte):.4f}')
t = time.perf_counter(); lg = lightgbm.LGBMRegressor(n_estimators=300, n_jobs=4, verbose=-1).fit(Xtr, ytr)
print(f'lightgbm 300 trees: {time.perf_counter()-t:.2f}s, R2 {lg.score(Xte, yte):.4f}')
