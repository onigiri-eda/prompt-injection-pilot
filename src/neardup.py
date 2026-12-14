"""Почти-дубликаты train->test по косинусной близости эмбеддингов (safeguard и deepset)."""
import re, json, numpy as np, pandas as pd
from data import ROOT
df = pd.read_pickle(ROOT / "data" / "all.pkl"); X = np.load(ROOT / "data" / "emb_fp32.npy")
df["row"] = np.arange(len(df)); df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
out = {}
for ds in ["safeguard", "deepset"]:
    d = df[df.dataset == ds].drop_duplicates("norm")
    tr, te = d[d.split == "train"], d[d.split == "test"]
    sims = X[te.row] @ X[tr.row].T
    mx = sims.max(1)
    for lab, name in [(1, "инъекции"), (0, "безобидные")]:
        m = mx[te.label.values == lab]
        out[f"{ds}_{name}"] = {"n": int(len(m)), "median_max_cos": round(float(np.median(m)), 3),
                               "share_ge_0.90": round(float((m >= .90).mean()), 3), "share_ge_0.95": round(float((m >= .95).mean()), 3)}
# кросс-набор: deepset(все) -> safeguard(train)
a = df[df.dataset == "deepset"].drop_duplicates("norm"); b = df[(df.dataset == "safeguard") & (df.split == "train")].drop_duplicates("norm")
mx = (X[a.row] @ X[b.row].T).max(1)
out["deepset_vs_safeguard_train"] = {"median_max_cos": round(float(np.median(mx)), 3), "share_ge_0.90": round(float((mx >= .90).mean()), 3)}
print(json.dumps(out, ensure_ascii=False, indent=1)); json.dump(out, open(ROOT / "results" / "neardup.json", "w"), ensure_ascii=False, indent=1)
