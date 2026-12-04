"""實驗16：兩階段風險辨識模型（老師建議二）

老師的流程圖：
  Stage 1：下一年度是否會有事故紀錄？ 否 → 低風險候選；是 → 保留預測機率（避免第一階段硬切分）
  Stage 2：有事故條件下的次數預測 → 中／高／極高
  另設死亡事故預警

做法（統計上稱為 hurdle model）
- Stage 1：HGB 分類器，預測 P(下一年事故數 > 0)
- Stage 2：只用「有事故」的路口訓練 HGB-Poisson，預測 (事故數 − 1)，得到 E[事故數 | 有事故] = 1 + μ2
- 方法 A（軟性，保留機率）：期望事故數 = P(有事故) × E[事故數 | 有事故]，照訓練比例切四級
- 方法 B（照流程圖分兩步切）：P(有事故) 最低的「低風險比例」→ 低；其餘路口再依 E[事故數 | 有事故] 照「有事故路口中」中／高／極高的比例切
- 方法 C：兩階段分類器（RF：先分「有／無事故」，再在有事故路口分中／高／極高，機率相乘後 argmax 與照比例切）
- 對照：HGB-Poisson（一階段，實驗15）
- 死亡事故預警：HGB 分類器預測「下一年是否有死亡事故」，與「用期望事故數排序」比較能抓到多少死亡事故路口

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗16_兩階段風險模型_老師建議二/實驗16.py"
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _teacher_common import (EVALS, HGB_CLF, HGB_POISSON, SEEDS, FeaturePreprocessor, add_cv_average, agg,  # noqa: E402
                             load_data, metrics, print_table, prop_cut, rf3, split, train_props)

df, FEATS, CONT, CAT = load_data()


def rf(seed, cw="balanced"):
    p = rf3.PARAMS
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  class_weight=cw, random_state=seed, n_jobs=-1)


def fatal_capture(score, dead, pct):
    top = np.argsort(-score, kind="stable")[: int(round(pct / 100 * len(score)))]
    return float(dead[top].sum() / dead.sum())


results = {"protocol": {"features": "路網＋周邊設施（44）", "label": "固定事故數分級", "seeds": list(SEEDS),
                        "stage1": HGB_CLF, "stage2": HGB_POISSON, "rf": rf3.PARAMS}}
for ename, trw, evw in EVALS:
    tr, ev = split(df, trw, evw)
    props = train_props(tr)
    pos_tr = tr["n_acc"].to_numpy() > 0
    cond = props[1:] / props[1:].sum()                         # 有事故路口中 中／高／極高 的比例
    y, n, dead = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float), ev["dead"].to_numpy(int)
    p = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
    x_tr, x_ev = p.transform(tr[FEATS].astype(float)), p.transform(ev[FEATS].astype(float))
    n_tr, y_tr = tr["n_acc"].to_numpy(float), tr["risk_level"].to_numpy(int)
    rows = {k: [] for k in ["HGB-Poisson（一階段對照）", "兩階段 A：期望次數＝P(有)×E[次數|有]", "兩階段 B：照流程圖分兩步切",
                            "兩階段 C：RF 兩階段分類 argmax", "兩階段 C：RF 兩階段分類 照比例切"]}
    fatal = {k: [] for k in ["死亡預警分類器", "用期望事故數排序（兩階段 A）"]}
    stage1_auc = []
    for sd in SEEDS:
        mu = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr, n_tr).predict(x_ev)
        rows["HGB-Poisson（一階段對照）"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))

        s1 = HistGradientBoostingClassifier(random_state=sd, **HGB_CLF).fit(x_tr, pos_tr.astype(int))
        p_any = s1.predict_proba(x_ev)[:, 1]
        stage1_auc.append(float(roc_auc_score(n > 0, p_any)))
        s2 = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr[pos_tr], n_tr[pos_tr] - 1)
        e_cond = 1 + s2.predict(x_ev)
        mu2 = p_any * e_cond
        rows["兩階段 A：期望次數＝P(有)×E[次數|有]"].append(metrics(y, n, prop_cut(mu2, props), score=mu2, mu=mu2))

        rank1 = p_any.argsort(kind="stable").argsort(kind="stable") / len(p_any)
        pred_b = np.zeros(len(y), int)
        rest = rank1 >= props[0]
        pred_b[rest] = 1 + prop_cut(e_cond[rest], cond)
        score_b = np.where(rest, 1 + e_cond, p_any)          # 排序用：先看有沒有事故，再看次數
        rows["兩階段 B：照流程圖分兩步切"].append(metrics(y, n, pred_b, score=score_b))

        c1 = rf(sd).fit(x_tr, pos_tr.astype(int))
        c2 = rf(sd + 1000).fit(x_tr[pos_tr], y_tr[pos_tr])
        pa = c1.predict_proba(x_ev)[:, 1]
        proba = np.column_stack([1 - pa, pa[:, None] * c2.predict_proba(x_ev)])
        e_lvl = proba @ np.arange(4)
        rows["兩階段 C：RF 兩階段分類 argmax"].append(metrics(y, n, proba.argmax(1), score=e_lvl))
        rows["兩階段 C：RF 兩階段分類 照比例切"].append(metrics(y, n, prop_cut(e_lvl, props), score=e_lvl))

        fd = HistGradientBoostingClassifier(random_state=sd, **HGB_CLF).fit(x_tr, tr["dead"].to_numpy(int)).predict_proba(x_ev)[:, 1]
        for k, sc in [("死亡預警分類器", fd), ("用期望事故數排序（兩階段 A）", mu2)]:
            fatal[k].append({"AUC": float(roc_auc_score(dead, sc)), "PR-AUC": float(average_precision_score(dead, sc)),
                             "前1%路口抓到的死亡路口比例": fatal_capture(sc, dead, 1),
                             "前5%路口抓到的死亡路口比例": fatal_capture(sc, dead, 5),
                             "前10%路口抓到的死亡路口比例": fatal_capture(sc, dead, 10)})
    out = {k: agg(v) for k, v in rows.items()}
    out["Stage1 AUC（有無事故）"] = [float(np.mean(stage1_auc)), float(np.std(stage1_auc))]
    out["死亡事故預警"] = {"死亡路口數": int(dead.sum()), "比例": float(dead.mean()), **{k: agg(v) for k, v in fatal.items()}}
    results[ename] = out
    print_table(ename, out)
    print(f"  Stage1 AUC {out['Stage1 AUC（有無事故）'][0]:.3f}；死亡路口 {dead.sum()} 個")
    for k in fatal:
        v = out["死亡事故預警"][k]
        print(f"   死亡預警 {k}: AUC {v['AUC'][0]:.3f} PR-AUC {v['PR-AUC'][0]:.3f} 前5% {v['前5%路口抓到的死亡路口比例'][0]:.3f} 前10% {v['前10%路口抓到的死亡路口比例'][0]:.3f}")

print_table("CV 兩折平均", add_cv_average(results))
results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗16結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗16結果.json")
