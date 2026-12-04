"""實驗23：合併新特徵（實驗20 全車種事故 ＋ 實驗22 事故紀錄細節）

條件：原本 44 ／ ＋全車種事故 XP（5，實驗20）／ ＋事故細節 ABC（15，實驗22）／ ＋XP＋C 空間密度（8）／ ＋XP＋ABC（20）
模型：RF 照比例切、HGB-Poisson 照比例切、XGBoost Poisson 照比例切（3 個種子）。CV 兩折為主、113 年附上。
正確性：原本 44 特徵的數字須與實驗15–21 完全一致。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗23_合併新特徵_全車種事故加事故細節/實驗23.py"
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _teacher_common import (EVALS, HGB_POISSON, ROOT, SEEDS, FeaturePreprocessor, add_cv_average, agg,  # noqa: E402
                             load_data, mean_of, metrics, print_table, prop_cut, rf3, split, train_props)

XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
A = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share"]
B = ["dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share"] + [f"dt_type{t}_share" for t in (17, 16, 12, 13, 15)]
C = ["sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]

df, FEATS, CONT, CAT = load_data()
x = pd.read_csv(ROOT / "ml/features/accident_detail_features.csv")
n0 = len(df)
df = df.merge(x[["osmid", "window"] + A + B + C], on=["osmid", "window"], how="left", validate="one_to_one")
df = df.merge(pd.read_csv(ROOT / "ml/features/exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"], how="left", validate="one_to_one")
assert len(df) == n0 and df[XP].notna().all().all()
CONDS = {"原本 44": [], "＋XP": XP, "＋ABC": A + B + C, "＋XP＋C": XP + C, "＋XP＋ABC": XP + A + B + C}


def rf(seed):
    p = rf3.PARAMS
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  class_weight="balanced", random_state=seed, n_jobs=-1)


results = {"protocol": {"XP": XP, "A": A, "B": B, "C": C, "seeds": list(SEEDS)}}
for cname, extra in CONDS.items():
    feats, cont = FEATS + extra, CONT + extra
    res = {}
    for ename, trw, evw in EVALS:
        tr, ev = split(df, trw, evw)
        props = train_props(tr)
        y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
        p = FeaturePreprocessor(feats, cont, CAT).fit(tr[feats].astype(float))
        x_tr, x_ev = p.transform(tr[feats].astype(float)), p.transform(ev[feats].astype(float))
        n_tr, y_tr = tr["n_acc"].to_numpy(float), tr["risk_level"].to_numpy(int)
        rows = {k: [] for k in ["RF 照比例切", "HGB-Poisson 照比例切", "XGBoost Poisson 照比例切"]}
        for sd in SEEDS:
            e = rf(sd).fit(x_tr, y_tr).predict_proba(x_ev) @ np.arange(4)
            rows["RF 照比例切"].append(metrics(y, n, prop_cut(e, props), score=e))
            mu = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr, n_tr).predict(x_ev)
            rows["HGB-Poisson 照比例切"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
            mu = xgb.XGBRegressor(random_state=sd, **XGB).fit(x_tr, n_tr).predict(x_ev).astype(float)
            rows["XGBoost Poisson 照比例切"].append(metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))
        res[ename] = {k: agg(v) for k, v in rows.items()}
    add_cv_average(res)
    print_table(f"{cname}｜CV 兩折平均", res["CV 兩折平均"])
    results[cname] = res

print("\n== 差異（相對原本 44）")
for cname in list(CONDS)[1:]:
    for part in ["CV 兩折平均", "113 年"]:
        for k in results["原本 44"][part]:
            a, b = results["原本 44"][part][k], results[cname][part][k]
            print(f"  {cname:14} {part:8} {k:24} F1 {mean_of(a['macro_f1']):.4f}→{mean_of(b['macro_f1']):.4f} ({mean_of(b['macro_f1']) - mean_of(a['macro_f1']):+.4f})"
                  f" 極高R {mean_of(b['recall_3']) - mean_of(a['recall_3']):+.3f} 成本 {mean_of(b['誤判成本']) - mean_of(a['誤判成本']):+.3f}"
                  + (f" dev {mean_of(b['poisson_deviance']) - mean_of(a['poisson_deviance']):+.3f}" if "poisson_deviance" in a else ""))

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗23結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗23結果.json")
