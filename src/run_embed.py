import time, numpy as np, pandas as pd
from embed import Embedder, mem_mb
from data import ROOT
df = pd.read_pickle(ROOT / "data" / "all.pkl")
print("до загрузки модели: RSS %.0f / peak %.0f МБ" % mem_mb())
E = Embedder("fp32")
print("после загрузки fp32: RSS %.0f / peak %.0f МБ" % mem_mb())
nt = np.array(E.n_tokens(df.text))
print("токены (с усечением 256): median", np.median(nt), "p95", np.percentile(nt, 95), "доля усечённых (=256):", round((nt >= 256).mean(), 4))
t = time.time(); X = E.encode(df.text); dt = time.time() - t
print("эмбеддинги %s за %.1f с (%.1f текстов/с)" % (X.shape, dt, len(df) / dt))
np.save(ROOT / "data" / "emb_fp32.npy", X)
print("peak RSS %.0f МБ" % mem_mb()[1])
