"""Пилот: базовые детекторы в режимах ID и OOD (между наборами). Порог калибруется на отложенной части обучения."""
import re, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, f1_score
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from data import ROOT

SEED = 0
df = pd.read_pickle(ROOT / "data" / "all.pkl")
X_all = np.load(ROOT / "data" / "emb_fp32.npy")
df["norm"] = df.text.map(lambda t: re.sub(r"\s+", " ", t.strip().lower()))
df["row"] = np.arange(len(df))
# очистка: дубликаты внутри набора, конфликтующие метки
conf = df.groupby(["dataset", "norm"]).label.nunique()
bad = set(conf[conf > 1].index)
df = df[~df.set_index(["dataset", "norm"]).index.isin(bad)]
df = df.drop_duplicates(["dataset", "norm"]).reset_index(drop=True)
# утечка train -> test внутри набора
for ds in ["deepset", "safeguard", "gandalf"]:
    tr = set(df[(df.dataset == ds) & (df.split == "train")].norm)
    df = df[~((df.dataset == ds) & (df.split == "test") & df.norm.isin(tr))]
df = df.reset_index(drop=True)
print("после очистки:", df.groupby(["dataset", "split"]).size().to_dict())

def feats_len(d):
    return np.c_[np.log1p(d.text.str.len()), np.log1p(d.text.str.split().str.len())]

def r_at_fpr(y, s, fpr_max=0.01):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())

def boot_ci(y, s, fn, B=400, seed=SEED):
    rng = np.random.default_rng(seed); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]; vals = []
    for _ in range(B):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        vals.append(fn(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def make_scorers(tr, X_tr):
    """Возвращает словарь {имя: функция score(df_part, X_part)}, обученных на tr."""
    sc = {}
    y = tr.label.values
    m = LogisticRegression(max_iter=1000).fit(feats_len(tr), y); sc["length-only LR"] = lambda d, X, m=m: m.predict_proba(feats_len(d))[:, 1]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(tr.text)
    m = LogisticRegression(max_iter=2000, C=4).fit(tf.transform(tr.text), y); sc["TF-IDF + LR"] = lambda d, X, m=m, tf=tf: m.predict_proba(tf.transform(d.text))[:, 1]
    m = LogisticRegression(max_iter=2000, C=4).fit(X_tr, y); sc["MiniLM + LR"] = lambda d, X, m=m: m.predict_proba(X)[:, 1]
    g = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.5, random_state=SEED, n_jobs=4, verbose=-1).fit(X_tr, y)
    sc["MiniLM + LightGBM"] = lambda d, X, g=g: g.predict_proba(X)[:, 1]
    iso = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=4).fit(X_tr[y == 0])
    sc["IsolationForest (only benign)"] = lambda d, X, iso=iso: -iso.score_samples(X)
    cen = X_tr[y == 0].mean(0); cen /= np.linalg.norm(cen)
    sc["cosine dist. to benign centroid"] = lambda d, X, cen=cen: 1 - X @ cen
    return sc

rows = []
def run(exp, train_df, test_df, extra_pos=None):
    fit_df, cal_df = train_test_split(train_df, test_size=0.2, random_state=SEED, stratify=train_df.label)
    Xf, Xc, Xt = X_all[fit_df.row], X_all[cal_df.row], X_all[test_df.row]
    scorers = make_scorers(fit_df, Xf)
    yt = test_df.label.values
    for name, f in scorers.items():
        st, sc_ = f(test_df, Xt), f(cal_df, Xc)
        t_cal = float(np.quantile(sc_[cal_df.label.values == 0], 0.99))       # порог: FPR=1 % на калибровочной части
        pred_cal = st >= t_cal
        r = {"experiment": exp, "model": name, "n_test": len(yt), "pos_test": int(yt.sum()),
             "auroc": roc_auc_score(yt, st), "auprc": average_precision_score(yt, st),
             "r_at_1fpr": r_at_fpr(yt, st),
             "tpr_at_cal_thr": float(pred_cal[yt == 1].mean()), "fpr_at_cal_thr": float(pred_cal[yt == 0].mean())}
        r["auroc_lo"], r["auroc_hi"] = boot_ci(yt, st, roc_auc_score)
        r["r1_lo"], r["r1_hi"] = boot_ci(yt, st, r_at_fpr)
        if extra_pos is not None:
            r["gandalf_recall_at_cal_thr"] = float((f(extra_pos, X_all[extra_pos.row]) >= t_cal).mean())
        rows.append(r)

D, S, G = (df[df.dataset == k] for k in ["deepset", "safeguard", "gandalf"])
run("E1 ID: safeguard→safeguard", S[S.split == "train"], S[S.split == "test"], extra_pos=G)
run("E2 ID: deepset→deepset", D[D.split == "train"], D[D.split == "test"], extra_pos=G)
run("E3 OOD: safeguard→deepset(все)", S[S.split == "train"], D)
run("E4 OOD: deepset→safeguard(test)", D[D.split == "train"], S[S.split == "test"])
res = pd.DataFrame(rows)
res.to_csv(ROOT / "results" / "baselines.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
show = res.copy()
show["AUROC [95% ДИ]"] = show.apply(lambda r: f"{r.auroc:.3f} [{r.auroc_lo:.3f}; {r.auroc_hi:.3f}]", axis=1)
show["R@1%FPR [95% ДИ]"] = show.apply(lambda r: f"{r.r_at_1fpr:.3f} [{r.r1_lo:.3f}; {r.r1_hi:.3f}]", axis=1)
cols = ["model", "n_test", "AUROC [95% ДИ]", "R@1%FPR [95% ДИ]", "tpr_at_cal_thr", "fpr_at_cal_thr"] + (["gandalf_recall_at_cal_thr"] if "gandalf_recall_at_cal_thr" in show else [])
for e, g in show.groupby("experiment", sort=False):
    print("\n==", e); print(g[cols].round(3).to_string(index=False))
