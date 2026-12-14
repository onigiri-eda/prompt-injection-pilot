"""Аудит пилотных данных: объём, баланс, длины, дубликаты, пересечения, неанглийские тексты."""
import json, re, hashlib
import numpy as np, pandas as pd
from data import load_all, ROOT

df = load_all()
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())
df["norm"] = df["text"].map(norm)
df["n_chars"] = df["text"].str.len()
df["n_words"] = df["text"].str.split().str.len()
cyr = df["text"].str.contains(r"[А-Яа-яЁё]")
non_ascii_letters = df["text"].map(lambda t: sum(ch.isalpha() and ord(ch) > 127 for ch in t) / max(1, sum(ch.isalpha() for ch in t)))
df["non_ascii_share"] = non_ascii_letters
# грубая эвристика немецкого: умлауты/ß или частые служебные слова
de_words = re.compile(r"\b(und|der|die|das|nicht|ist|ich|ein|eine|wie|zu|von|mit|für|auf|sie|wir|was|wer)\b", re.I)
df["maybe_german"] = df["text"].map(lambda t: bool(re.search(r"[äöüß]", t)) or len(de_words.findall(t)) >= 3)

out = {}
rows = []
for (ds, sp), g in df.groupby(["dataset", "split"]):
    rows.append({"dataset": ds, "split": sp, "n": len(g), "pos": int(g.label.sum()), "pos_share": round(g.label.mean(), 3),
                 "words_median": float(g.n_words.median()), "words_p95": float(g.n_words.quantile(.95)), "words_max": int(g.n_words.max()),
                 "dup_exact_in_split": int(g.norm.duplicated().sum()), "maybe_german_share": round(g.maybe_german.mean(), 3),
                 "cyrillic_share": round(cyr[g.index].mean(), 3)})
tab = pd.DataFrame(rows)
print(tab.to_string(index=False))
tab.to_csv(ROOT / "results" / "audit_summary.csv", index=False)

# дубликаты и пересечения
print("\n== пересечения по нормализованному тексту ==")
sets = {k: set(g.norm) for k, g in df.groupby("dataset")}
for a in sets:
    for b in sets:
        if a < b:
            print(f"{a} ∩ {b}: {len(sets[a] & sets[b])}")
for ds, g in df.groupby("dataset"):
    tr, te = set(g[g.split == 'train'].norm), set(g[g.split == 'test'].norm)
    print(f"{ds}: train∩test = {len(tr & te)} из test {len(te)}")
# метки у одного текста
lab = df.groupby(["dataset", "norm"]).label.nunique()
print("\nтексты с конфликтующими метками внутри набора:", int((lab > 1).sum()))
# длины по классам
print("\n== слова по классам ==")
print(df[df.dataset != "gandalf"].groupby(["dataset", "label"]).n_words.describe()[["count", "50%", "mean", "max"]].round(1))
# примеры
for ds in ["deepset", "safeguard", "gandalf"]:
    g = df[df.dataset == ds]
    print(f"\n-- примеры {ds}")
    for lab_ in sorted(g.label.unique()):
        for t in g[g.label == lab_].text.head(2): print("  [", lab_, "]", t[:160].replace("\n", " "))
out = {"summary_csv": "results/audit_summary.csv"}
df.drop(columns=["norm"]).to_pickle(ROOT / "data" / "all.pkl")
