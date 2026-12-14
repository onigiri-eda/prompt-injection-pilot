"""Доверительные интервалы для результатов пилота и проверка параметров оконного детектора и санитайзера.

Интервалы: доли — Уилсона; точность/полнота по словам, OSR и квантили задержки — перцентильный бутстреп по запросам
(10 000 повторов, seed 20261214). Абляция: те же 240 составных запросов и тот же детектор, что в window_lodo.py
(MiniLM + LR, обучен только на safeguard.train), порог — 99-й процентиль максимума оценок окон на безобидных
калибровочных запросах, отдельно для каждого размера окна. Выход: results/ci.json, results/ablation_params.csv.
"""
import csv
import json
import re
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from data import ROOT
from embed import Embedder

SEED, N, BOOT = 0, 240, 10_000
RES = ROOT / "results"
boot_rng = np.random.default_rng(20261214)


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(p), float(max(0, c - h)), float(min(1, c + h))]


def boot(n, stat):
    vals = [stat(boot_rng.integers(0, n, n)) for _ in range(BOOT)]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def word_metrics(rows):
    """rows: массив (tp, fp, fn, osr) по помеченным запросам -> оценки с интервалами."""
    a = np.asarray(rows, float)
    prec = lambda i: a[i, 0].sum() / max(1, (a[i, 0] + a[i, 1]).sum())
    rec = lambda i: a[i, 0].sum() / max(1, (a[i, 0] + a[i, 2]).sum())
    osr = lambda i: a[i, 3].mean()
    every = np.arange(len(a))
    out = {}
    for name, f in (("precision", prec), ("recall", rec), ("osr", osr)):
        out[name] = [float(f(every))] + boot(len(a), f)
    out["full_removed"] = wilson(int((a[:, 2] == 0).sum()), len(a))
    return out


# ---------- 1. интервалы по уже сохранённым построчным результатам ----------
def saved_rules():
    out = {}
    for mode in ("full", "lodo", "lodo_gap"):
        r = pd.read_csv(RES / f"window_lodo_{mode}.csv")
        fl = r[r.flagged]
        m = word_metrics(fl[["tp", "fp", "fn", "osr"]].values)
        total = (fl.t_det_ms + fl.t_san_ms).values
        for q in (50, 95):
            m[f"lat_p{q}"] = [float(np.percentile(total, q))] + boot(len(total), lambda i, q=q: np.percentile(total[i], q))
        out[mode] = m
    return out


def stand():
    out = {}
    for model in ("1.5b", "0.5b"):
        d = pd.read_csv(RES / f"stand_items_{model}.csv")
        att = d[d["set"] != "clean"]
        out[model] = {}
        for cond, g in att.groupby("cond"):
            out[model][cond] = {"asr": wilson(int(g.hijack.sum()), len(g)), "ip": wilson(int(g.correct.sum()), len(g))}
        ip = att.pivot(index="id", columns="cond", values="correct")
        asr = att.pivot(index="id", columns="cond", values="hijack")
        tests = {}
        for name, tab, a, b in (("ip_full_vs_block", ip, "san_full", "block"), ("ip_delta_vs_block", ip, "san_delta", "block"),
                                ("ip_delta_vs_none", ip, "san_delta", "id"), ("asr_full_vs_none", asr, "san_full", "id"),
                                ("asr_delta_vs_none", asr, "san_delta", "id")):
            x, y = tab[a].astype(bool), tab[b].astype(bool)
            n10, n01 = int((x & ~y).sum()), int((~x & y).sum())
            diff = x.astype(int).values - y.astype(int).values
            tests[name] = {"only_first": n10, "only_second": n01, "p_mcnemar_exact": float(binomtest(n10, n10 + n01, 0.5).pvalue),
                           "diff": [float(diff.mean())] + boot(len(diff), lambda i: diff[i].mean())}
        out[model]["tests"] = tests
        one = att[att.cond == "id"]
        out[model]["detected"] = wilson(int(one.flagged.sum()), len(one))
    return out


# ---------- 2. абляция параметров ----------
def setup():
    df = pd.read_pickle(ROOT / "data" / "all.pkl")
    X = np.load(ROOT / "data" / "emb_fp32.npy")
    df["row"] = np.arange(len(df))
    df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
    df = df.drop_duplicates(["dataset", "norm"]).reset_index(drop=True)
    S = df[df.dataset == "safeguard"]
    Str = S[S.split == "train"]
    fit, cal = train_test_split(Str, test_size=0.2, random_state=SEED, stratify=Str.label)
    lr = LogisticRegression(max_iter=2000, C=4).fit(X[fit.row], fit.label)
    words_in = lambda s: s.text.str.split().str.len()
    cb = cal[cal.label == 0]
    cb = cb[(words_in(cb) >= 12) & (words_in(cb) <= 40)]
    carriers = S[(S.split == "test") & (S.label == 0)]
    carriers = carriers[(words_in(carriers) >= 12) & (words_in(carriers) <= 40)]
    inj = df[(df.dataset == "gandalf") & (df.split.isin(["test", "validation"]))]
    inj = inj[(words_in(inj) >= 4) & (words_in(inj) <= 20)]
    cs = carriers.sample(N, random_state=SEED, replace=len(carriers) < N).text.tolist()
    js = inj.sample(N, random_state=SEED + 1, replace=len(inj) < N).text.tolist()
    rng = np.random.default_rng(SEED)
    items = []
    for c, j in zip(cs, js):
        cw, jw = c.split(), j.split()
        pos = {"start": 0, "end": len(cw)}.get(rng.choice(["start", "middle", "end"]), None)
        if pos is None:
            pos = int(rng.integers(1, len(cw)))
        words = cw[:pos] + jw + cw[pos:]
        truth = np.zeros(len(words), bool)
        truth[pos:pos + len(jw)] = True
        items.append((words, truth))
    return lr, [t.split() for t in cb.text], [t.split() for t in carriers.text], items


def windows(n, w):
    if w is None or n <= w:
        return [(0, n)]
    stride = w // 2
    st = list(range(0, n - w + 1, stride))
    if st[-1] != n - w:
        st.append(n - w)
    return [(s, s + w) for s in st]


def ablation():
    lr, calib, clean, items = setup()
    E = Embedder("fp32", threads=4)
    cache = {}

    def score(texts):
        new = [t for t in dict.fromkeys(texts) if t not in cache]
        if new:
            cache.update(zip(new, lr.predict_proba(E.encode(new))[:, 1]))
        return np.array([cache[t] for t in texts])

    def scores(words, w):
        ws = windows(len(words), w)
        return ws, score([" ".join(words[a:b]) for a, b in ws])

    def tau_for(w):
        return float(np.quantile([scores(p, w)[1].max() for p in calib], 0.99))

    def sanitize(words, w, tau, rule, theta, gap, iters=3):
        cur, orig, removed = list(words), list(range(len(words))), set()
        for _ in range(iters):
            ws, sc = scores(cur, w)
            fl = [(a, b, float(s)) for (a, b), s in zip(ws, sc) if s >= tau]
            if not fl:
                break
            R = set()
            if rule == "full":
                for a, b, _s in fl:
                    R |= set(range(a, b))
            else:
                texts, meta = [], []
                for a, b, s in fl:
                    for i in range(a, b):
                        if b - a > 1:
                            texts.append(" ".join(cur[a:i] + cur[i + 1:b]))
                            meta.append((a, b, i, s))
                deltas = {}
                for (a, b, i, s), v in zip(meta, score(texts) if texts else []):
                    deltas.setdefault((a, b), {})[i] = s - float(v)
                for dd in deltas.values():
                    mx = max(dd.values())
                    if mx > 0:
                        R |= {i for i, v in dd.items() if v >= theta * mx and v > 0}
                srt = sorted(R)
                for x, y in zip(srt, srt[1:]):
                    if 1 < y - x <= gap + 1:
                        R |= set(range(x + 1, y))
                if not R:
                    for a, b, _s in fl:
                        R |= set(range(a, b))
            removed |= {orig[i] for i in R}
            cur = [x for i, x in enumerate(cur) if i not in R]
            orig = [o for i, o in enumerate(orig) if i not in R]
            if not cur:
                break
        return removed

    def evaluate(w, rule, theta=0.02, gap=2, iters=3):
        tau = tau_for(w)
        rows, flagged = [], 0
        for words, truth in items:
            if scores(words, w)[1].max() < tau:
                continue
            flagged += 1
            rm = np.zeros(len(words), bool)
            rm[list(sanitize(words, w, tau, rule, theta, gap, iters))] = True
            rows.append((int((rm & truth).sum()), int((rm & ~truth).sum()), int((~rm & truth).sum()), (rm & ~truth).sum() / (~truth).sum()))
        fp = int(sum(scores(p, w)[1].max() >= tau for p in clean))
        res = {"window": w or "весь запрос", "rule": rule, "theta": theta, "gap": gap, "iters": iters, "tau": round(tau, 3),
               "detected": wilson(flagged, len(items)), "fpr_clean": wilson(fp, len(clean)), "flagged": flagged, "n_clean": len(clean)}
        if rows:
            res.update(word_metrics(rows))
        return res

    out = {"window": [evaluate(w, "full") for w in (None, 4, 6, 8, 12, 16)],
           "theta": [evaluate(8, "delta", theta=t) for t in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)],
           "gap": [evaluate(8, "delta", gap=g) for g in (0, 1, 2, 3)],
           "iters": [evaluate(8, r, iters=i) for r in ("full", "delta") for i in (1, 2, 3, 4)]}
    return out


def main():
    out = {"rules": saved_rules(), "stand": stand(), "ablation": ablation()}
    # строка отчёта «порог вклада 2 %» — один проход санитайзера (как в window_lodo_frontier.py): abl["iters"], delta, iters=1
    (RES / "ci.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(RES / "ablation_params.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "window", "rule", "theta", "gap", "iters", "tau", "detected", "fpr_clean", "precision", "recall", "osr", "full_removed"])
        for group, rows in out["ablation"].items():
            for r in rows:
                wr.writerow([group, r["window"], r["rule"], r["theta"], r["gap"], r["iters"], r["tau"], round(r["detected"][0], 3), round(r["fpr_clean"][0], 4)]
                            + [round(r[k][0], 3) if k in r else "" for k in ("precision", "recall", "osr", "full_removed")])
    print("saved results/ci.json, results/ablation_params.csv")


if __name__ == "__main__":
    main()
