"""實驗21：VD 車流量快照特徵（臺北市免費即時 VD 檔，只有 2024-11-14 16:46 一個時間點）

特徵由 ml/build_vd_snapshot_features.py 產生（靜態，四個窗相同）：附近有無偵測器、距離、5 分鐘總量、機車量、大型車量、機車比例。
排除快速道路上的偵測器；路口 300 m 內沒有偵測器 → 空值（補中位數）。
比較：原本 44 特徵 vs ＋VD 快照（50 個）。其他設定同實驗20。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗21_VD車流量快照特徵/實驗21.py"
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _teacher_common import (EVALS, HGB_CLF, HGB_POISSON, ROOT, SEEDS, FeaturePreprocessor, add_cv_average, agg,  # noqa: E402
                             load_data, mean_of, metrics, print_table, prop_cut, rf3, split, train_props)

XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
XP = ["vd_has_nearby", "vd_dist_m", "vd_volume_5min", "vd_moto_volume_5min", "vd_large_volume_5min", "vd_moto_share"]

df, FEATS, CONT, CAT = load_data()
xp = pd.read_csv(ROOT / "ml/features/vd_snapshot_features.csv")[["osmid"] + XP]
n0 = len(df)
df = df.merge(xp, on="osmid", how="left", validate="many_to_one")
assert len(df) == n0 and df["vd_has_nearby"].notna().all()
CONDS = {"原本 44 特徵": (FEATS, CONT), "＋VD 快照（50）": (FEATS + XP, CONT + XP)}


def rf(seed):
    p = rf3.PARAMS
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  class_weight="balanced", random_state=seed, n_jobs=-1)


def frank_hall_hgb(x_tr, y_tr, x_ev, sd):
    gt = np.column_stack([HistGradientBoostingClassifier(random_state=sd + k, **HGB_CLF).fit(x_tr, (y_tr > k).astype(int)).predict_proba(x_ev)[:, 1] for k in range(3)])
    return np.minimum.accumulate(gt, axis=1).sum(axis=1)


results = {"protocol": {"新增欄位": XP, "seeds": list(SEEDS)}}
for cname, (feats, cont) in CONDS.items():
    res = {}
    for ename, trw, evw in EVALS:
        tr, ev = split(df, trw, evw)
        props = train_props(tr)
        y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
        p = FeaturePreprocessor(feats, cont, CAT).fit(tr[feats].astype(float))
        x_tr, x_ev = p.transform(tr[feats].astype(float)), p.transform(ev[feats].astype(float))
        n_tr, y_tr = tr["n_acc"].to_numpy(float), tr["risk_level"].to_numpy(int)
        rows = {k: [] for k in ["RF argmax", "RF 照比例切", "HGB-Poisson 照比例切", "XGBoost Poisson 照比例切", "序位 HGB 照比例切"]}
        for sd in SEEDS:
            pr = rf(sd).fit(x_tr, y_tr).predict_proba(x_ev)
            e = pr @ np.arange(4)
            rows["RF argmax"].append(metrics(y, n, pr.argmax(1), score=e))
            rows["RF 照比例切"].append(metrics(y, n, prop_cut(e, props), score=e))
            mu = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr, n_tr).predict(x_ev)
            rows["HGB-Poisson 照比例切"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
            mu = xgb.XGBRegressor(random_state=sd, **XGB).fit(x_tr, n_tr).predict(x_ev).astype(float)
            rows["XGBoost Poisson 照比例切"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
            s = frank_hall_hgb(x_tr, y_tr, x_ev, sd)
            rows["序位 HGB 照比例切"].append(metrics(y, n, prop_cut(s, props), score=s))
        res[ename] = {k: agg(v) for k, v in rows.items()}
        print_table(f"{cname}｜{ename}", res[ename])
    add_cv_average(res)
    print_table(f"{cname}｜CV 兩折平均", res["CV 兩折平均"])
    results[cname] = res

print("\n== 差異（＋VD 快照 − 原本）")
for part in ["CV 兩折平均", "113 年"]:
    for k in results["原本 44 特徵"][part]:
        a, b = results["原本 44 特徵"][part][k], results["＋VD 快照（50）"][part][k]
        d = {m: mean_of(b[m]) - mean_of(a[m]) for m in ["macro_f1", "recall_3", "誤判成本", "Top10%_極高Recall"]}
        print(f"  {part:8} {k:24} F1 {mean_of(a['macro_f1']):.4f}→{mean_of(b['macro_f1']):.4f} ({d['macro_f1']:+.4f}) 極高R {d['recall_3']:+.3f} 成本 {d['誤判成本']:+.3f} Top10極高 {d['Top10%_極高Recall']:+.3f}")

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗21結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗21結果.json")
