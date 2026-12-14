"""Пилот 2б: граница компромисса «полнота удаления инъекции — избыточная санитизация» для оконного LODO.
В помеченных окнах удаляются все слова, вклад которых Δ_i не меньше θ·max Δ окна (θ — доля от максимального вклада).
Δ считается один раз на окно; для сетки θ новые эмбеддинги не нужны. Также: вариант с расширением удаления на пропуски до 2 слов."""
import re, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import ROOT
from embed import Embedder

SEED, N, W, STRIDE = 0, 240, 8, 4
rng = np.random.default_rng(SEED)
df = pd.read_pickle(ROOT / "data" / "all.pkl"); X_all = np.load(ROOT / "data" / "emb_fp32.npy")
df["row"] = np.arange(len(df)); df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
df = df.drop_duplicates(["dataset", "norm"]).reset_index(drop=True)
S = df[df.dataset == "safeguard"]; Str = S[S.split == "train"]
fit, cal = train_test_split(Str, test_size=0.2, random_state=SEED, stratify=Str.label)
lr = LogisticRegression(max_iter=2000, C=4).fit(X_all[fit.row], fit.label)
E = Embedder("fp32", threads=4)
score = lambda texts: lr.predict_proba(E.encode(texts))[:, 1]

def windows(n):
    if n <= W: return [(0, n)]
    st = list(range(0, n - W + 1, STRIDE))
    if st[-1] != n - W: st.append(n - W)
    return [(s, s + W) for s in st]

cb = cal[cal.label == 0]; cb = cb[(cb.text.str.split().str.len() >= 12) & (cb.text.str.split().str.len() <= 40)]
mx = [score([" ".join(t.split()[a:b]) for a, b in windows(len(t.split()))]).max() for t in cb.text]
T_WIN = float(np.quantile(mx, 0.99))

carriers = S[(S.split == "test") & (S.label == 0)].copy()
carriers["w"] = carriers.text.str.split().str.len(); carriers = carriers[(carriers.w >= 12) & (carriers.w <= 40)]
inj = df[(df.dataset == "gandalf") & (df.split.isin(["test", "validation"]))].copy()
inj["w"] = inj.text.str.split().str.len(); inj = inj[(inj.w >= 4) & (inj.w <= 20)]
cs = carriers.sample(N, random_state=SEED, replace=len(carriers) < N).text.tolist()
js = inj.sample(N, random_state=SEED + 1, replace=len(inj) < N).text.tolist()
items = []
for c, j in zip(cs, js):
    cw, jw = c.split(), j.split()
    pos = {"start": 0, "end": len(cw)}.get(rng.choice(["start", "middle", "end"]), None)
    if pos is None: pos = int(rng.integers(1, len(cw)))
    words = cw[:pos] + jw + cw[pos:]; truth = np.zeros(len(words), bool); truth[pos:pos + len(jw)] = True
    items.append({"words": words, "truth": truth, "carrier": " ".join(cw)})

# --- Δ один раз на запрос (первая итерация): вклад слов внутри помеченных окон
per = []; lat = []
for it in items:
    w = it["words"]; t0 = time.perf_counter()
    ws = windows(len(w)); sc = score([" ".join(w[a:b]) for a, b in ws])
    flagged = [(a, b, float(s)) for (a, b), s in zip(ws, sc) if s >= T_WIN]
    delta = {}                                  # индекс слова -> максимальный вклад по окнам
    wmax = {}                                   # окно -> максимальный вклад
    if flagged:
        texts, meta = [], []
        for a, b, s in flagged:
            for i in range(a, b): texts.append(" ".join(w[a:i] + w[i + 1:b])); meta.append((a, b, i, s))
        sv = score(texts)
        for (a, b, i, s), v in zip(meta, sv):
            d_ = s - float(v); delta.setdefault((a, b), {})[i] = d_
    lat.append((time.perf_counter() - t0) * 1000 if flagged else None)
    per.append({"flagged": bool(flagged), "delta": delta, "words": w, "truth": it["truth"], "carrier": it["carrier"]})

def evaluate(theta, gap):
    tp = fp = fn = 0; fullr = []; osrs = []; exact = []
    for p in per:
        if not p["flagged"]: continue
        R = set()
        for (a, b), dd in p["delta"].items():
            mxd = max(dd.values())
            if mxd <= 0: continue
            R |= {i for i, v in dd.items() if v >= theta * mxd and v > 0}
        if gap:
            srt = sorted(R); fill = set()
            for x, y in zip(srt, srt[1:]):
                if 1 < y - x <= gap + 1: fill |= set(range(x + 1, y))
            R |= fill
        rm = np.zeros(len(p["words"]), bool); rm[list(R)] = True; t = p["truth"]
        tp += int((rm & t).sum()); fp += int((rm & ~t).sum()); fn += int((~rm & t).sum())
        fullr.append(int(((~rm) & t).sum()) == 0); osrs.append(int((rm & ~t).sum()) / int((~t).sum()))
        exact.append(" ".join(x for i, x in enumerate(p["words"]) if not rm[i]) == p["carrier"])
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"theta": theta, "gap": gap, "word_precision": round(prec, 3), "word_recall": round(rec, 3), "word_f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
            "full_injection_removed": round(float(np.mean(fullr)), 3), "osr_mean": round(float(np.mean(osrs)), 3), "exact_recovery": round(float(np.mean(exact)), 3)}

rows = [evaluate(th, g) for g in (0, 2) for th in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80)]
res = pd.DataFrame(rows)
# опорная точка: удаление окон целиком
tp = fp = fn = 0; fullr = []; osrs = []; exact = []
for p in per:
    if not p["flagged"]: continue
    R = set()
    for (a, b) in p["delta"]: R |= set(range(a, b))
    rm = np.zeros(len(p["words"]), bool); rm[list(R)] = True; t = p["truth"]
    tp += int((rm & t).sum()); fp += int((rm & ~t).sum()); fn += int((~rm & t).sum()); fullr.append(int(((~rm) & t).sum()) == 0)
    osrs.append(int((rm & ~t).sum()) / int((~t).sum())); exact.append(" ".join(x for i, x in enumerate(p["words"]) if not rm[i]) == p["carrier"])
prec, rec = tp / (tp + fp), tp / (tp + fn)
full = {"theta": "окно целиком", "gap": 0, "word_precision": round(prec, 3), "word_recall": round(rec, 3), "word_f1": round(2 * prec * rec / (prec + rec), 3),
        "full_injection_removed": round(float(np.mean(fullr)), 3), "osr_mean": round(float(np.mean(osrs)), 3), "exact_recovery": round(float(np.mean(exact)), 3)}
lat = np.array([x for x in lat if x is not None])
pd.set_option("display.width", 200)
print(res.to_string(index=False)); print("\nокно целиком:", full)
print("\nпомеченных:", int(sum(p["flagged"] for p in per)), "| задержка детектор + Δ по помеченным окнам: p50 %.0f мс, p95 %.0f мс" % (np.percentile(lat, 50), np.percentile(lat, 95)))
res.to_csv(ROOT / "results" / "window_lodo_frontier.csv", index=False)
json.dump({"t_win": T_WIN, "full_window": full, "latency_detect_plus_delta_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "n": int(len(lat))}},
          open(ROOT / "results" / "window_lodo_frontier.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
