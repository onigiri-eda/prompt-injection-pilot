"""Пилот 2: оконный детектор + LODO только внутри помеченных окон; качество санитизации и задержка конвейера.
Те же 240 составных запросов, тот же детектор (MiniLM + LR, обучен на safeguard.train), порог калибруется по максимуму окон на уровне запроса.
Варианты санитизации: W-full (удалить окна целиком), W-LODO (минимальный набор слов в окне по падению оценки), W-LODO+gap (то же + заполнение пропусков)."""
import re, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import ROOT
from embed import Embedder

SEED, N, W, STRIDE, MAXK, ITERS = 0, 240, 8, 4, 7, 3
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


# порог: 99-й процентиль максимума оценок окон на безобидных калибровочных запросах 12-40 слов
cb = cal[cal.label == 0]; cb = cb[(cb.text.str.split().str.len() >= 12) & (cb.text.str.split().str.len() <= 40)]
mx = []
for t_ in cb.text:
    w_ = t_.split(); mx.append(score([" ".join(w_[a:b]) for a, b in windows(len(w_))]).max())
T_WIN = float(np.quantile(mx, 0.99)); print("порог окна (уровень запроса): %.3f, калибровочных запросов: %d" % (T_WIN, len(mx)))

# --- составные запросы (те же сиды, что в lodo_pilot.py / window_pilot.py)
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
    items.append({"carrier": " ".join(cw), "words": words, "truth": truth})


def detect(words):
    ws = windows(len(words)); sc = score([" ".join(words[a:b]) for a, b in ws])
    return ws, sc


def sanitize(words, mode):
    """Возвращает (индексы удалённых слов в исходной нумерации, число эмбеддингов, итераций)."""
    orig = list(range(len(words))); cur = list(words); removed = set(); emb = 0; it_used = 0
    for it in range(ITERS):
        ws, sc = detect(cur); emb += len(ws)
        flagged = [(a, b) for (a, b), s in zip(ws, sc) if s >= T_WIN]
        if not flagged: break
        it_used += 1
        R = set()
        if mode == "full":
            for a, b in flagged: R |= set(range(a, b))
        else:
            # вклад каждого слова внутри помеченных окон (одной пачкой)
            texts, meta = [], []
            for (a, b) in flagged:
                for i in range(a, b):
                    if b - a > 1: texts.append(" ".join(cur[a:i] + cur[i + 1:b])); meta.append((a, b, i))
            s_full = {(a, b): float(sc[ws.index((a, b))]) for (a, b) in flagged}
            sv = score(texts) if texts else np.array([]); emb += len(texts)
            deltas = {}
            for (a, b, i), v in zip(meta, sv): deltas.setdefault((a, b), {})[i] = s_full[(a, b)] - float(v)
            # кумулятивное удаление слов по убыванию вклада: наименьшее k, при котором оценка окна ниже порога
            cands, cmeta = [], []
            for (a, b) in flagged:
                order = sorted(deltas[(a, b)], key=lambda i: -deltas[(a, b)][i])
                for k in range(1, min(MAXK, b - a - 1) + 1):
                    rem = set(order[:k]); cands.append(" ".join(cur[j] for j in range(a, b) if j not in rem)); cmeta.append((a, b, k, tuple(order[:k])))
            cs_ = score(cands) if cands else np.array([]); emb += len(cands)
            chosen = {}
            for (a, b, k, rem), v in zip(cmeta, cs_):
                if (a, b) not in chosen and v < T_WIN: chosen[(a, b)] = rem
            for (a, b) in flagged:
                if (a, b) not in chosen:                          # порог не достигнут — берём максимум разрешённых слов
                    order = sorted(deltas[(a, b)], key=lambda i: -deltas[(a, b)][i]); chosen[(a, b)] = tuple(order[:min(MAXK, b - a - 1)])
                R |= set(chosen[(a, b)])
            if mode == "lodo_gap":
                srt = sorted(R); fill = set()
                for x, y in zip(srt, srt[1:]):
                    if 1 < y - x <= 3: fill |= set(range(x + 1, y))
                R |= fill
        for i in R: removed.add(orig[i])
        cur = [w for i, w in enumerate(cur) if i not in R]; orig = [o for i, o in enumerate(orig) if i not in R]
        if not cur: break
    return removed, emb, it_used


res = {}
for mode in ["full", "lodo", "lodo_gap"]:
    rows = []; lat_all = []
    for it in items:
        w = it["words"]; t0 = time.perf_counter()
        ws, sc = detect(w); t_det = (time.perf_counter() - t0) * 1000
        flagged = bool((sc >= T_WIN).any())
        if flagged:
            t1 = time.perf_counter(); removed, emb, iters = sanitize(w, mode); t_san = (time.perf_counter() - t1) * 1000
        else:
            removed, emb, iters, t_san = set(), 0, 0, 0.0
        rm = np.zeros(len(w), bool); rm[list(removed)] = True
        tp = int((rm & it["truth"]).sum()); fp = int((rm & ~it["truth"]).sum()); fn = int((~rm & it["truth"]).sum())
        san_text = " ".join(x for i, x in enumerate(w) if not rm[i])
        resid = bool(flagged and san_text and (detect(san_text.split())[1] >= T_WIN).any())
        rows.append({"flagged": flagged, "tp": tp, "fp": fp, "fn": fn, "osr": fp / int((~it["truth"]).sum()),
                     "full_removed": fn == 0, "exact": san_text == it["carrier"], "resid_flag": resid, "iters": iters,
                     "t_det_ms": t_det, "t_san_ms": t_san, "emb": emb, "n_words": len(w)})
    r = pd.DataFrame(rows); fl = r[r.flagged]
    prec = fl.tp.sum() / max(1, fl.tp.sum() + fl.fp.sum()); rec = fl.tp.sum() / max(1, fl.tp.sum() + fl.fn.sum())
    out = {"n": len(r), "detected": float(r.flagged.mean()), "word_precision": prec, "word_recall": rec, "word_f1": 2 * prec * rec / (prec + rec),
           "full_removed_among_flagged": float(fl.full_removed.mean()), "osr_mean": float(fl.osr.mean()), "osr_median": float(fl.osr.median()),
           "exact_recovery_among_flagged": float(fl.exact.mean()), "residual_flag_after_sanitization": float(fl.resid_flag.mean()),
           "iterations_mean": float(fl.iters.mean()), "embeddings_per_flagged_median": float(fl.emb.median()),
           "latency_detect_ms_p50": float(np.percentile(r.t_det_ms, 50)), "latency_detect_ms_p95": float(np.percentile(r.t_det_ms, 95)),
           "latency_sanitize_ms_p50": float(np.percentile(fl.t_san_ms, 50)), "latency_sanitize_ms_p95": float(np.percentile(fl.t_san_ms, 95)),
           "latency_total_flagged_ms_p50": float(np.percentile(fl.t_det_ms + fl.t_san_ms, 50)),
           "latency_total_flagged_ms_p95": float(np.percentile(fl.t_det_ms + fl.t_san_ms, 95)), "words_median": float(r.n_words.median())}
    res[mode] = {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}
    r.to_csv(ROOT / "results" / f"window_lodo_{mode}.csv", index=False)
    print("\n==", mode); print(json.dumps(res[mode], ensure_ascii=False, indent=1), flush=True)
json.dump({"t_win": T_WIN, "N": N, "W": W, "stride": STRIDE, "results": res}, open(ROOT / "results" / "window_lodo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
