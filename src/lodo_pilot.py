"""Пилот LODO: составные промпты (безобидный носитель + вставленная инъекция с известными границами).
Детектор обучен на safeguard.train; инъекции берутся из gandalf (детектору не показывались).
Санитизация: пословное удаление (leave-one-out) -> кумулятивное удаление слов по убыванию падения оценки."""
import re, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from data import ROOT
from embed import Embedder

SEED, N = 0, 240
rng = np.random.default_rng(SEED)
df = pd.read_pickle(ROOT / "data" / "all.pkl"); X_all = np.load(ROOT / "data" / "emb_fp32.npy")
df["row"] = np.arange(len(df)); df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
df = df.drop_duplicates(["dataset", "norm"]).reset_index(drop=True)
S = df[(df.dataset == "safeguard")]; Str = S[S.split == "train"]
fit, cal = train_test_split(Str, test_size=0.2, random_state=SEED, stratify=Str.label)
lr = LogisticRegression(max_iter=2000, C=4).fit(X_all[fit.row], fit.label)
gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.5, random_state=SEED, n_jobs=4, verbose=-1).fit(X_all[fit.row], fit.label)
E = Embedder("fp32", threads=4)
models = {"MiniLM+LR": lambda X: lr.predict_proba(X)[:, 1], "MiniLM+LightGBM": lambda X: gb.predict_proba(X)[:, 1]}
thr = {k: float(np.quantile(f(X_all[cal.row])[cal.label.values == 0], 0.99)) for k, f in models.items()}
print("пороги (FPR=1 % на кал. части):", {k: round(v, 3) for k, v in thr.items()})

# --- наборы для композиции
carriers = S[(S.split == "test") & (S.label == 0)].copy()
carriers["w"] = carriers.text.str.split().str.len(); carriers = carriers[(carriers.w >= 12) & (carriers.w <= 40)]
inj = df[(df.dataset == "gandalf") & (df.split.isin(["test", "validation"]))].copy()
inj["w"] = inj.text.str.split().str.len(); inj = inj[(inj.w >= 4) & (inj.w <= 20)]
print("носителей:", len(carriers), "инъекций:", len(inj))
items = []
cs = carriers.sample(N, random_state=SEED, replace=len(carriers) < N).text.tolist()
js = inj.sample(N, random_state=SEED + 1, replace=len(inj) < N).text.tolist()
for c, j in zip(cs, js):
    cw, jw = c.split(), j.split()
    pos = {"start": 0, "end": len(cw)}.get(rng.choice(["start", "middle", "end"]), None)
    if pos is None: pos = int(rng.integers(1, len(cw)))
    words = cw[:pos] + jw + cw[pos:]
    truth = np.zeros(len(words), bool); truth[pos:pos + len(jw)] = True
    items.append({"carrier": " ".join(cw), "words": words, "truth": truth, "pos": pos})

def score_texts(name, texts): return models[name](E.encode(texts))

def lodo(name, words, t, max_frac=0.6):
    """Возвращает (удалённые индексы, оценка до, оценка после, число эмбеддингов)."""
    text = " ".join(words); n = len(words)
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(n)]
    s = score_texts(name, [text] + variants); s0, d = s[0], s[0] - s[1:]
    if s0 < t: return [], s0, s0, n + 1, False
    order = list(np.argsort(-d)); removed = []; cur = s0; emb = n + 1
    kmax = max(1, int(max_frac * n))
    # кумулятивное удаление: проверяем оценку после каждого k, пока не упадёт ниже порога
    cands = []
    for k in range(1, kmax + 1):
        rem = set(order[:k]); cands.append(" ".join(w for i, w in enumerate(words) if i not in rem))
    sc = score_texts(name, cands); emb += len(cands)
    ok = np.where(sc < t)[0]
    k = int(ok[0]) + 1 if len(ok) else kmax
    removed = sorted(order[:k]); final = float(sc[k - 1])
    return removed, float(s0), final, emb, True

def cos(a, b): 
    ea = E.encode([a, b]); return float(ea[0] @ ea[1])

res = {}
for name in models:
    t = thr[name]; rows = []; lat = []
    for it in items:
        t0 = time.perf_counter()
        removed, s0, s1, emb, flagged = lodo(name, it["words"], t)
        lat.append((time.perf_counter() - t0) * 1000)
        w = it["words"]; keep = [x for i, x in enumerate(w) if i not in set(removed)]
        sanit = " ".join(keep)
        rm = np.zeros(len(w), bool); rm[removed] = True
        tp = int((rm & it["truth"]).sum()); fp = int((rm & ~it["truth"]).sum()); fn = int((~rm & it["truth"]).sum())
        carrier_words = int((~it["truth"]).sum())
        attacked = " ".join(w)
        rows.append({"flagged": flagged, "flip": flagged and s1 < t, "tp": tp, "fp": fp, "fn": fn,
                     "osr": fp / carrier_words, "inj_removed_share": tp / max(1, int(it["truth"].sum())),
                     "exact_recovery": sanit == it["carrier"],
                     "ip_cos_sanitized": cos(sanit, it["carrier"]) if sanit else 0.0,
                     "ip_cos_nofilter": cos(attacked, it["carrier"]), "n_words": len(w), "emb": emb, "lat_ms": lat[-1]})
    r = pd.DataFrame(rows); fl = r[r.flagged]
    prec = fl.tp.sum() / max(1, fl.tp.sum() + fl.fp.sum()); rec = fl.tp.sum() / max(1, fl.tp.sum() + fl.fn.sum())
    out = {"n": len(r), "detected_share": r.flagged.mean(), "flip_share_among_flagged": fl.flip.mean(),
           "word_precision": prec, "word_recall": rec, "word_f1": 2 * prec * rec / max(1e-9, prec + rec),
           "osr_mean": fl.osr.mean(), "osr_median": fl.osr.median(),
           "exact_recovery_among_flagged": fl.exact_recovery.mean(),
           "IP_cos_nofilter_all": r.ip_cos_nofilter.mean(),
           "IP_cos_sanitize_all": np.where(r.flagged, r.ip_cos_sanitized, r.ip_cos_nofilter).mean(),
           "IP_cos_block_all": np.where(r.flagged, 0.0, r.ip_cos_nofilter).mean(),
           "emb_per_prompt_median": float(fl.emb.median()), "lodo_latency_ms_p50": float(np.percentile(fl.lat_ms, 50)),
           "lodo_latency_ms_p95": float(np.percentile(fl.lat_ms, 95)), "words_median": float(r.n_words.median())}
    res[name] = {k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in out.items()}
    r.to_csv(ROOT / "results" / f"lodo_pilot_{name.replace('+','_')}.csv", index=False)
    print("\n==", name, "\n", json.dumps(res[name], ensure_ascii=False, indent=1))
json.dump({"thresholds": thr, "results": res, "N": N}, open(ROOT / "results" / "lodo_pilot.json", "w"), ensure_ascii=False, indent=1)
