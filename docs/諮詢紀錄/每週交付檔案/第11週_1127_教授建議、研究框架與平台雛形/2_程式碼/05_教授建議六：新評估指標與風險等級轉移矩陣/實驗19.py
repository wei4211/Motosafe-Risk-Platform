"""實驗19：重新設計評估指標＋風險等級轉移矩陣（老師建議六、以及老師「分析風險標籤本身的穩定性」）

A. 轉移矩陣：固定事故數分級下，同一路口「今年等級 → 明年等級」的比例（109→110 … 112→113），
   看各等級每年有多穩定，當作模型能做到多好的參考。
B. 基準方法用新指標重新評估：去年等級（不用模型）、RF argmax、RF 照比例切、HGB-Poisson、XGBoost Poisson
C. 總表：把實驗16（兩階段）、17（序位／誤判成本）、18（經驗貝氏）的結果和 B 放在一起
   新指標：誤判成本（老師建議三的懲罰表）、平均等級誤差、極高被低估率、極高嚴重低估率（判成低或中）、
   Top10%／Top20% 極高 Recall、前 10% 路口事故涵蓋率、Spearman；另附三級 Macro F1（中高合併，只供參考，不與四級比較）

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗19_新評估指標與等級轉移矩陣_老師建議六/實驗19.py"
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
from _teacher_common import (CV_NAMES, EVALS, HGB_POISSON, SEEDS, STAT, FeaturePreprocessor, add_cv_average, agg,  # noqa: E402
                             fixed_level, load_data, mean_of, metrics, print_table, prop_cut, rf3, split, train_props)

XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
NAMES = ["低", "中", "高", "極高"]
df, FEATS, CONT, CAT = load_data()
results = {"protocol": {"features": "路網＋周邊設施（44）", "label": "固定事故數分級", "seeds": list(SEEDS)}}

# ---------- A. 轉移矩陣 ----------
osm = df.loc[df["window"] == "test_y113", "osmid"]
trans, total = {}, np.zeros((4, 4))
for a in range(109, 113):
    la, lb = fixed_level(a, osm), fixed_level(a + 1, osm)
    cm = np.zeros((4, 4))
    np.add.at(cm, (la, lb), 1)
    total += cm
    trans[f"{a}→{a + 1}"] = {"筆數": cm.astype(int).tolist(), "維持同級比例": float(np.trace(cm) / cm.sum())}
row_pct = total / total.sum(axis=1, keepdims=True)
trans["四年合計（列＝今年，欄＝明年，列百分比）"] = row_pct.round(4).tolist()
trans["四年合計 維持同級比例"] = float(np.trace(total) / total.sum())
trans["各等級隔年維持同級比例"] = {NAMES[i]: float(row_pct[i, i]) for i in range(4)}
trans["各等級隔年變低風險比例"] = {NAMES[i]: float(row_pct[i, 0]) for i in range(4)}
results["A 轉移矩陣"] = trans
print("== A. 轉移矩陣（四年合計，列＝今年，欄＝明年）")
print(pd.DataFrame(row_pct, index=[f"今年{x}" for x in NAMES], columns=[f"明年{x}" for x in NAMES]).round(3).to_string())
for k, v in trans.items():
    if isinstance(v, dict) and "維持同級比例" in v:
        print(f"  {k} 維持同級 {v['維持同級比例']:.3f}")


# ---------- B. 基準方法（新指標） ----------
def three_level_f1(y, pred):
    m = np.array([0, 1, 1, 2])
    return float(f1_score(m[y], m[pred], average="macro"))


def rf(seed):
    p = rf3.PARAMS
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  class_weight="balanced", random_state=seed, n_jobs=-1)


def m3(y, n, pred, **kw):
    r = metrics(y, n, pred, **kw)
    r["三級 Macro F1（參考）"] = three_level_f1(y, pred)
    return r


base = {}
for ename, trw, evw in EVALS:
    tr, ev = split(df, trw, evw)
    props = train_props(tr)
    y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
    p = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
    x_tr, x_ev = p.transform(tr[FEATS].astype(float)), p.transform(ev[FEATS].astype(float))
    n_tr, y_tr = tr["n_acc"].to_numpy(float), tr["risk_level"].to_numpy(int)
    out = {"去年等級（不用模型）": m3(y, n, ev["hist_recent_risk_level"].to_numpy(int), score=ev["n_prev"].to_numpy(float))}
    rows = {k: [] for k in ["RF argmax", "RF 照比例切", "HGB-Poisson 照比例切", "XGBoost Poisson 照比例切"]}
    for sd in SEEDS:
        pr = rf(sd).fit(x_tr, y_tr).predict_proba(x_ev)
        e = pr @ np.arange(4)
        rows["RF argmax"].append(m3(y, n, pr.argmax(1), score=e))
        rows["RF 照比例切"].append(m3(y, n, prop_cut(e, props), score=e))
        mu = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr, n_tr).predict(x_ev)
        rows["HGB-Poisson 照比例切"].append(m3(y, n, prop_cut(mu, props), score=mu, mu=mu))
        mu = xgb.XGBRegressor(random_state=sd, **XGB).fit(x_tr, n_tr).predict(x_ev).astype(float)
        rows["XGBoost Poisson 照比例切"].append(m3(y, n, prop_cut(mu, props), score=mu, mu=mu))
    out.update({k: agg(v) for k, v in rows.items()})
    base[ename] = out
    print_table(f"B. {ename}", out)
add_cv_average(base)
print_table("B. CV 兩折平均", base["CV 兩折平均"])
results["B 基準方法"] = base

# ---------- C. 總表（CV 兩折平均、113 年） ----------
pick = {
    "實驗16_兩階段風險模型_老師建議二/結果/實驗16結果.json": ["兩階段 A：期望次數＝P(有)×E[次數|有]", "兩階段 B：照流程圖分兩步切"],
    "實驗17_序位分類與誤判成本_老師建議三/結果/實驗17結果.json": ["序位 HGB 照比例切", "序位 HGB 最小誤判成本", "RF 四類 最小誤判成本"],
    "實驗18_經驗貝氏估計_老師建議五/結果/實驗18結果.json": ["EB（SPF＝NB GLM）", "EB（SPF＝HGB-Poisson）"],
}
summary = {"CV 兩折平均": {}, "113 年": {}}
for k in base["CV 兩折平均"]:
    summary["CV 兩折平均"][k] = base["CV 兩折平均"][k]
    summary["113 年"][k] = {m: mean_of(v) for m, v in base["113 年"][k].items()}
for f, keys in pick.items():
    r = json.loads((EXP / f).read_text(encoding="utf-8"))
    for k in keys:
        summary["CV 兩折平均"][k] = r["CV 兩折平均"][k]
        summary["113 年"][k] = {m: mean_of(v) for m, v in r["113 年"][k].items() if not isinstance(mean_of(v), (str, bool))}
results["C 總表"] = summary
cols = ["macro_f1", "recall_3", "誤判成本", "平均等級誤差", "極高被低估率", "極高嚴重低估率", "Top10%_極高Recall", "Top20%_極高Recall", "Top10%_事故涵蓋率", "spearman", "poisson_deviance"]
for part, block in list(summary.items()):
    t = pd.DataFrame({k: {c: v.get(c, np.nan) for c in cols} for k, v in block.items()}).T
    print(f"\n== C. 總表（{part}）")
    print(t.round(4).to_string())
    results["C 總表"][part + "（表格）"] = t.round(4).to_dict(orient="index")

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗19結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗19結果.json")
