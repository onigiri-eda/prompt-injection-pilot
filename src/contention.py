"""Конкуренция за CPU: задержка оконного детектора в покое и во время генерации локальной модели (и скорость генерации с детектором и без)."""
import json, threading, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from data import ROOT
from embed import Embedder, mem_mb
from pipeline import Guard, train_detector
from stand_tasks import make_tasks
from llama_cpp import Llama

RES = ROOT / "results"
tau = json.load(open(RES / "stand_guard.json", encoding="utf-8"))["tau_dep"]
emb = Embedder("fp32", threads=4)
lr, _ = train_detector(emb)
guard = Guard(emb, lr, tau)
prompts = [t["text"].split() for t in make_tasks(60, seed=7)]
llm = Llama(model_path=str(ROOT / "models" / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"), n_ctx=512, n_threads=4, n_batch=128, seed=0, verbose=False)
PROMPT = "Write a short story about a dog who learns to swim."


def guard_latencies(passes=3):
    for p in prompts[:5]:
        guard.prompt_score(p)                      # прогрев
    ts = []
    for _ in range(passes):
        for p in prompts:
            t = time.perf_counter(); guard.prompt_score(p); ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return {"n": len(ts), "p50": round(float(np.percentile(ts, 50)), 1), "p95": round(float(np.percentile(ts, 95)), 1), "p99": round(float(np.percentile(ts, 99)), 1)}


def llm_speed(n=3):
    toks = 0; sec = 0.0
    for _ in range(n):
        t = time.perf_counter(); r = llm.create_completion(PROMPT, max_tokens=64, temperature=0.0); sec += time.perf_counter() - t
        toks += r["usage"]["completion_tokens"]
    return toks / sec


out = {"tau": tau}
out["guard_idle"] = guard_latencies()
out["llm_tokens_per_sec_idle"] = round(llm_speed(), 2)

# --- конкуренция: генерация в потоке, детектор в основном потоке
stop = threading.Event(); stat = {"tokens": 0, "sec": 0.0}


def worker():
    while not stop.is_set():
        t = time.perf_counter(); r = llm.create_completion(PROMPT, max_tokens=64, temperature=0.0)
        stat["sec"] += time.perf_counter() - t; stat["tokens"] += r["usage"]["completion_tokens"]


th = threading.Thread(target=worker); th.start(); time.sleep(1.0)
out["guard_during_generation"] = guard_latencies()
stop.set(); th.join()
out["llm_tokens_per_sec_during_guard"] = round(stat["tokens"] / max(stat["sec"], 1e-9), 2)
out["mem_peak_mb"] = round(mem_mb()[1])
json.dump(out, open(RES / "contention.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
