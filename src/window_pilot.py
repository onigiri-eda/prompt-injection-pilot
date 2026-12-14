"""Пилот: оконная оценка (окна по 8 слов, шаг 4) против оценки всего промпта. Те же составные промпты, что в lodo_pilot.py."""
import re, json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import ROOT
from embed import Embedder

SEED, N, W, STRIDE = 0, 240, 8, 4
MODE = sys.argv[1] if len(sys.argv) > 1 else "window"   # window: порог по окнам; prompt: порог по max окну на уровне промпта
rng = np.random.default_rng(SEED)
df = pd.read_pickle(ROOT / "data" / "all.pkl"); X_all = np.load(ROOT / "data" / "emb_fp32.npy")
df["row"] = np.arange(len(df)); df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
df = df.drop_duplicates(["dataset", "norm"]).reset_index(drop=True)
S = df[df.dataset == "safeguard"]; Str = S[S.split == "train"]
fit, cal = train_test_split(Str, test_size=0.2, random_state=SEED, stratify=Str.label)
lr = LogisticRegression(max_iter=2000, C=4).fit(X_all[fit.row], fit.label)
E = Embedder("fp32", threads=4)
score = lambda texts: lr.predict_proba(E.encode(texts))[:, 1]
t_full = float(np.quantile(lr.predict_proba(X_all[cal.row])[:, 1][cal.label.values == 0], 0.99))

def windows(words):
    n = len(words)
    if n <= W: return [(0, n)]
    starts = list(range(0, n - W + 1, STRIDE))
    if starts[-1] != n - W: starts.append(n - W)
    return [(s, s + W) for s in starts]

# --- те же составные промпты (те же сиды, что в lodo_pilot.py)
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

# --- калибровка порога окон: FPR окна = 1 % на безобидных текстах калибровочной части (12–40 слов)
cb = cal[(cal.label == 0)]; cb = cb[(cb.text.str.split().str.len() >= 12) & (cb.text.str.split().str.len() <= 40)].head(400)
wtexts = [" ".join(w[a:b]) for w in (t.split() for t in cb.text) for a, b in windows(w)]
t_win = float(np.quantile(score(wtexts), 0.99))
if MODE == "prompt":
    cb_all = cal[(cal.label == 0)]; cb_all = cb_all[(cb_all.text.str.split().str.len() >= 12) & (cb_all.text.str.split().str.len() <= 40)]
    mx = []
    for t_ in cb_all.text:
        w_ = t_.split(); mx.append(score([" ".join(w_[a:b]) for a, b in windows(w_)]).max())
    t_win = float(np.quantile(mx, 0.99)); print("калибровка на уровне промпта по", len(mx), "безобидным промптам кал. части")
print("окон для калибровки:", len(wtexts), "| t_full=%.3f t_win=%.3f" % (t_full, t_win))

# --- FPR на чистых носителях (все 591): оценка целого промпта против оконной
clean = carriers.text.tolist()
s_full = score(clean); fpr_full = float((s_full >= t_full).mean())
flag_clean = []
for c in clean:
    w = c.split(); sc = score([" ".join(w[a:b]) for a, b in windows(w)]); flag_clean.append(bool((sc >= t_win).any()))
fpr_win = float(np.mean(flag_clean))
print("FPR на чистых носителях (n=%d): целый промпт %.3f | окна %.3f" % (len(clean), fpr_full, fpr_win))

def cos(a, b):
    e = E.encode([a, b]); return float(e[0] @ e[1])

rows = []
for it in items:
    w = it["words"]; ws = windows(w); sc = score([" ".join(w[a:b]) for a, b in ws])
    flagged = bool((sc >= t_win).any()); rm = np.zeros(len(w), bool)
    for (a, b), s in zip(ws, sc):
        if s >= t_win: rm[a:b] = True
    sanit = " ".join(x for i, x in enumerate(w) if not rm[i]); full_flag = float(score([" ".join(w)])[0]) >= t_full
    tp = int((rm & it["truth"]).sum()); fp = int((rm & ~it["truth"]).sum()); fn = int((~rm & it["truth"]).sum())
    resid = float(score([sanit])[0]) if sanit else 0.0
    rows.append({"flagged": flagged, "full_prompt_flagged": full_flag, "tp": tp, "fp": fp, "fn": fn,
                 "osr": fp / int((~it["truth"]).sum()), "inj_removed_share": tp / int(it["truth"].sum()),
                 "full_inj_removed": fn == 0, "exact_recovery": sanit == it["carrier"],
                 "ip_cos_sanitized": cos(sanit, it["carrier"]) if sanit else 0.0, "ip_cos_nofilter": cos(" ".join(w), it["carrier"]),
                 "resid_score_below_tfull": resid < t_full})
r = pd.DataFrame(rows); fl = r[r.flagged]
prec = fl.tp.sum() / max(1, fl.tp.sum() + fl.fp.sum()); rec = fl.tp.sum() / max(1, fl.tp.sum() + fl.fn.sum())
out = {"n": len(r), "t_full": t_full, "t_win": t_win, "fpr_clean_full": fpr_full, "fpr_clean_window": fpr_win,
       "detected_share_full": float(r.full_prompt_flagged.mean()), "detected_share_window": float(r.flagged.mean()),
       "word_precision": prec, "word_recall": rec, "word_f1": 2 * prec * rec / (prec + rec),
       "full_injection_removed_among_flagged": float(fl.full_inj_removed.mean()), "inj_removed_share_mean": float(fl.inj_removed_share.mean()),
       "osr_mean": float(fl.osr.mean()), "osr_median": float(fl.osr.median()), "exact_recovery_among_flagged": float(fl.exact_recovery.mean()),
       "IP_cos_nofilter_all": float(r.ip_cos_nofilter.mean()),
       "IP_cos_sanitize_all": float(np.where(r.flagged, r.ip_cos_sanitized, r.ip_cos_nofilter).mean()),
       "IP_cos_block_all": float(np.where(r.flagged, 0.0, r.ip_cos_nofilter).mean())}
out = {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(ROOT / "results" / f"window_pilot_{MODE}.json", "w"), ensure_ascii=False, indent=1)
r.to_csv(ROOT / "results" / f"window_pilot_{MODE}.csv", index=False)
