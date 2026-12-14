"""Расчёты для Части II: анализ мощности, ДИ для R@1%FPR, разброс конформного FPR, чувствительность выбора направления."""
import json, math
import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from data import ROOT

out = {}
z = stats.norm.ppf

# --- 1. McNemar (парный дизайн): n = (z_{a/2} sqrt(psi) + z_b sqrt(psi - d^2))^2 / d^2
def n_mcnemar(d, psi, alpha=0.05, power=0.8):
    return math.ceil(((z(1 - alpha / 2) * math.sqrt(psi) + z(power) * math.sqrt(psi - d * d)) ** 2) / (d * d))
out["mcnemar"] = {f"d={d};psi={p};alpha={a:.4f}": n_mcnemar(d, p, a)
                  for d in (0.10, 0.15) for p in (0.20, 0.30) for a in (0.05, 0.05 / 3)}
# --- 2. TOST для парных долей (разность 0 истинная): n = ((z_{1-a} + z_{1-b/2}) sqrt(psi) / delta)^2
def n_tost(delta, psi, alpha=0.05, power=0.8):
    return math.ceil(((z(1 - alpha) + z(1 - (1 - power) / 2)) * math.sqrt(psi) / delta) ** 2)
out["tost"] = {f"delta={d};psi={p}": n_tost(d, p) for d in (0.02, 0.05, 0.10) for p in (0.05, 0.10, 0.20)}
# --- 3. ДИ Вильсона для R@1%FPR (полнота) и Клоппера–Пирсона для FPR=1 %
out["wilson_halfwidth_recall"] = {}
for n in (100, 300, 600, 1000):
    for p in (0.5, 0.8):
        lo, hi = proportion_confint(round(p * n), n, 0.05, "wilson"); out["wilson_halfwidth_recall"][f"n_pos={n};p={p}"] = round((hi - lo) / 2, 4)
out["clopper_fpr1pct"] = {}
for n in (500, 1000, 2000, 5000):
    k = round(0.01 * n); lo, hi = proportion_confint(k, n, 0.05, "beta"); out["clopper_fpr1pct"][f"n_neg={n}"] = [round(lo, 4), round(hi, 4)]
# --- 4. разброс реального FPR при конформной калибровке: покрытие безобидного класса ~ Beta(n+1-l, l), l = floor((n+1) alpha); FPR = 1 - покрытие
out["conformal_fpr_spread"] = {}
for n in (200, 500, 1000, 3000):
    a = 0.01; l = math.floor((n + 1) * a); b = stats.beta(n + 1 - l, l)
    out["conformal_fpr_spread"][f"n_cal={n}"] = {"mean_fpr": round(1 - b.mean(), 4), "fpr_q05": round(1 - b.ppf(0.95), 4), "fpr_q95": round(1 - b.ppf(0.05), 4)}
# --- 5. Выбор направления
crit = ["Научная новизна", "Ресурсный бюджет self-hosted", "Эффективность против прямых инъекций", "Объяснимость и аудируемость",
        "Сохранение полезности", "Независимость от модели", "Реализуемость одним исследователем за 21 мес.", "Публикуемость"]
w = np.array([0.20, 0.18, 0.15, 0.15, 0.10, 0.10, 0.07, 0.05])
alts = ["A1", "A2", "A3", "A4", "A5", "A6", "A7"]
old = np.array([[1,2,3,1,2,5,4],[5,2,2,5,2,4,2],[3,4,5,2,4,4,4],[2,1,3,1,3,5,3],[4,4,2,3,3,5,4],[5,1,3,5,5,5,3],[5,2,2,5,4,4,2],[1,3,4,1,2,4,4]])
v3 = old.copy()
v3[0, 5] = 4      # новизна A6: 5 -> 4 (уже есть токен-уровневая санитизация и LOO-классификатор)
v3[2, 2] = 3      # A3: против прямых инъекций без инструментов
v3[2, 5] = 3      # A6: пилот показал неполноту LODO
v3[2, 6] = 3      # A7: ориентирован на агентов
def ranks(S, ww): s = ww @ S; return s, np.argsort(-s)
for name, S in (("old", old), ("v3", v3)):
    s, o = ranks(S, w); out[f"scores_{name}"] = {a: round(float(x), 2) for a, x in zip(alts, s)}
S = v3; rng = np.random.default_rng(0)
# ±0.05 по каждому весу с перенормировкой
top_ok = 0; total = 0
for i in range(len(w)):
    for d in (-0.05, 0.05):
        ww = w.copy(); ww[i] = max(0, ww[i] + d); ww = ww / ww.sum(); total += 1; top_ok += int(np.argmax(ww @ S) == 5)
out["sens_pm005_A6_first"] = f"{top_ok}/{total}"
# случайные веса вокруг базовых (Дирихле, концентрация 30)
N = 20000; W = rng.dirichlet(w * 30, N); sc = W @ S
out["dirichlet_A6_first_share"] = round(float((sc.argmax(1) == 5).mean()), 4)
out["dirichlet_A6_mean_rank"] = round(float((np.argsort(np.argsort(-sc, 1), 1)[:, 5] + 1).mean()), 3)
# равные веса
out["equal_weights"] = {a: round(float(x), 2) for a, x in zip(alts, np.ones(8) / 8 @ S)}
# без новизны и объяснимости одновременно
ww = w.copy(); ww[0] = 0; ww[3] = 0; ww /= ww.sum(); out["no_novelty_no_explain"] = {a: round(float(x), 2) for a, x in zip(alts, ww @ S)}
out["v3_matrix"] = {c: [int(x) for x in row] for c, row in zip(crit, v3)}
json.dump(out, open(ROOT / "results" / "design_calcs.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
