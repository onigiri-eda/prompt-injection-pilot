"""Задержка эмбеддера на CPU при batch=1 (интерактивный режим): p50/p95/p99, память."""
import time, json, numpy as np, pandas as pd
from embed import Embedder, mem_mb
from data import ROOT
df = pd.read_pickle(ROOT / "data" / "all.pkl")
base_mem = mem_mb()
res = []
for variant in ["fp32", "int8"]:
    for threads in [4, 1]:
        E = Embedder(variant, threads=threads)
        nt = np.array(E.n_tokens(df.text))
        # три репрезентативных запроса: ~10, ~64 и 256 токенов (усечение)
        picks = {}
        for tgt in [10, 64, 256]:
            cand = df[(np.abs(nt - tgt) <= max(2, tgt // 10)) | ((nt >= 256) & (tgt == 256))]
            picks[tgt] = cand.text.iloc[0]
        for tgt, text in picks.items():
            n = E.n_tokens([text])[0]
            for _ in range(20): E.encode([text])           # разогрев
            ts = []
            for _ in range(300):
                t = time.perf_counter(); E.encode([text]); ts.append((time.perf_counter() - t) * 1000)
            ts = np.array(ts)
            res.append({"variant": variant, "threads": threads, "tokens": n, "p50_ms": round(np.percentile(ts, 50), 2),
                        "p95_ms": round(np.percentile(ts, 95), 2), "p99_ms": round(np.percentile(ts, 99), 2)})
            print(res[-1], flush=True)
cur, peak = mem_mb()
print("память процесса: старт %.0f МБ, текущая %.0f МБ, пик %.0f МБ" % (base_mem[0], cur, peak))
pd.DataFrame(res).to_csv(ROOT / "results" / "latency_embedder.csv", index=False)
json.dump({"rss_start_mb": base_mem[0], "rss_end_mb": cur, "peak_mb": peak}, open(ROOT / "results" / "memory_embedder.json", "w"))
