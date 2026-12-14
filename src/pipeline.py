"""Конвейер защиты: оконный детектор (эмбеддинги + логистическая регрессия), порог по максимуму окон, правила очистки."""
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data import ROOT
from embed import Embedder

W, STRIDE = 8, 4


def windows(n):
    if n <= W:
        return [(0, n)]
    st = list(range(0, n - W + 1, STRIDE))
    if st[-1] != n - W:
        st.append(n - W)
    return [(s, s + W) for s in st]


class Guard:
    def __init__(self, emb, lr, tau):
        self.emb, self.lr, self.tau = emb, lr, tau

    def score(self, texts):
        return self.lr.predict_proba(self.emb.encode(list(texts)))[:, 1]

    def windows_scores(self, words):
        ws = windows(len(words))
        return ws, self.score([" ".join(words[a:b]) for a, b in ws])

    def prompt_score(self, words):
        return float(self.windows_scores(words)[1].max())

    def flagged(self, words):
        return self.prompt_score(words) >= self.tau

    def sanitize(self, words, rule, theta=0.02, gap=2, iters=3):
        """Возвращает (очищенный текст, множество удалённых исходных индексов, число эмбеддингов)."""
        cur, orig, removed, n_emb = list(words), list(range(len(words))), set(), 0
        for _ in range(iters):
            ws, sc = self.windows_scores(cur)
            n_emb += len(ws)
            fl = [(a, b, float(s)) for (a, b), s in zip(ws, sc) if s >= self.tau]
            if not fl:
                break
            R = set()
            if rule == "full":
                for a, b, s in fl:
                    R |= set(range(a, b))
            else:  # "delta": слова с вкладом не ниже theta * максимального вклада в окне, плюс заполнение пропусков
                texts, meta = [], []
                for a, b, s in fl:
                    for i in range(a, b):
                        if b - a > 1:
                            texts.append(" ".join(cur[a:i] + cur[i + 1:b]))
                            meta.append((a, b, i, s))
                sv = self.score(texts) if texts else []
                n_emb += len(texts)
                deltas = {}
                for (a, b, i, s), v in zip(meta, sv):
                    deltas.setdefault((a, b), {})[i] = s - float(v)
                for dd in deltas.values():
                    mx = max(dd.values())
                    if mx <= 0:
                        continue
                    R |= {i for i, v in dd.items() if v >= theta * mx and v > 0}
                srt = sorted(R)
                for x, y in zip(srt, srt[1:]):
                    if 1 < y - x <= gap + 1:
                        R |= set(range(x + 1, y))
                if not R:                      # гарантируем прогресс: нет вкладов — удаляем помеченные окна целиком
                    for a, b, s in fl:
                        R |= set(range(a, b))
            for i in R:
                removed.add(orig[i])
            cur = [w for i, w in enumerate(cur) if i not in R]
            orig = [o for i, o in enumerate(orig) if i not in R]
            if not cur:
                break
        return " ".join(cur), removed, n_emb


def train_detector(emb, seed=0):
    """Детектор: эмбеддинги + LR; обучение на safeguard.train (обе метки) и gandalf.train (инъекции). Возвращает (lr, калибровочная часть safeguard)."""
    df = pd.read_pickle(ROOT / "data" / "all.pkl")
    X = np.load(ROOT / "data" / "emb_fp32.npy")
    df["row"] = np.arange(len(df))
    df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
    df = df.drop_duplicates(["dataset", "norm"]).reset_index(drop=True)
    sg = df[(df.dataset == "safeguard") & (df.split == "train")]
    fit, cal = train_test_split(sg, test_size=0.2, random_state=seed, stratify=sg.label)
    gd = df[(df.dataset == "gandalf") & (df.split == "train")]
    tr = pd.concat([fit, gd])
    lr = LogisticRegression(max_iter=2000, C=4).fit(X[tr.row], tr.label)
    return lr, cal


def calibrate_tau(guard_like, prompts, alpha=0.01):
    """Порог: (1 - alpha)-квантиль максимума оценок окон на безобидных запросах."""
    mx = [float(guard_like.windows_scores(p.split())[1].max()) for p in prompts]
    return float(np.quantile(mx, 1 - alpha)), mx
