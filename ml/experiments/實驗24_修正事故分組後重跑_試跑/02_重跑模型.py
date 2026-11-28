"""實驗24 步驟2：官方資料 vs 修正分組資料，用同樣的模型各跑一次（試跑）

資料：官方（data/accidents_with_intersection.csv、ml/features/）vs 修正分組（data/修正分組/、ml/features/修正分組/）
      兩邊的標籤、歷史特徵、全車種事故（XP）、事故細節（ABC）都用各自的事故檔重算；路網、周邊設施相同。
模型：RF 照比例切（44 特徵，平台基準）、HGB-Poisson（44）、XGBoost Poisson（44）、XGBoost Poisson（64＝44＋XP＋ABC，目前最佳）
評估：CV 兩折＋113 年，3 個種子；每邊用自己的答案評分。
      另外把「修正資料訓練的模型」拿去考「官方的 113 年答案」，和官方模型考同一份考卷，才能公平比較訓練資料修正的效果。
正確性：官方那一邊的數字必須和實驗23 完全一致。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗24_修正事故分組後重跑_試跑/02_重跑模型.py"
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
import _teacher_common as T  # noqa: E402
from _teacher_common import (EVALS, HGB_POISSON, ROOT, SEEDS, CONTINUOUS_FEATURE_COLUMNS, CATEGORICAL_FEATURE_COLUMNS,  # noqa: E402
                             FEATURE_COLUMNS, FeaturePreprocessor, add_cv_average, agg, load_training_table, mean_of,
                             metrics, print_table, prop_cut, rf3, split, train_props)

XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
ABC = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share", "dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share",
       "dt_type17_share", "dt_type16_share", "dt_type12_share", "dt_type13_share", "dt_type15_share", "sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
SOURCES = {"官方": (ROOT / "data", ROOT / "ml/features"), "修正分組": (ROOT / "data/修正分組", ROOT / "ml/features/修正分組")}


def load(data_dir: Path, feat_dir: Path):
    """同 _teacher_common.load_data，但事故檔與特徵資料夾可換。"""
    acc = pd.read_csv(data_dir / "accidents_with_intersection.csv", low_memory=False,
                      usecols=["發生年度", "accident_id", "nearest_osmid", "matched", "是否死亡事故"])
    acc = acc[acc["matched"] == True]  # noqa: E712
    T.STAT = acc.groupby(["發生年度", "nearest_osmid"]).agg(n=("accident_id", "nunique"), dead=("是否死亡事故", "sum"))
    df = load_training_table(feat_dir / "intersection_features_ml_net_poi.csv").reset_index(drop=True)
    for _, g in df.groupby("window"):
        y = int(g["label_year"].iloc[0])
        st = T.year_stat(y, g["osmid"])
        df.loc[g.index, "risk_level"] = T.fixed_level(y, g["osmid"])
        df.loc[g.index, "hist_recent_risk_level"] = T.fixed_level(y - 1, g["osmid"])
        df.loc[g.index, "n_acc"] = st["n"].to_numpy()
        df.loc[g.index, "dead"] = (st["dead"].to_numpy() > 0).astype(int)
    df["risk_level"] = df["risk_level"].astype(int)
    assert ((df["n_acc"] == 0) == (df["risk_level"] == 0)).all()
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    assert len(feats) == 44
    n0 = len(df)
    df = (df.merge(pd.read_csv(feat_dir / "exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"], validate="one_to_one")
            .merge(pd.read_csv(feat_dir / "accident_detail_features.csv")[["osmid", "window"] + ABC], on=["osmid", "window"], validate="one_to_one"))
    assert len(df) == n0
    return df, feats, [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats], [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats]


def rf(seed):
    p = rf3.PARAMS
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  class_weight="balanced", random_state=seed, n_jobs=-1)


MODELS = ["RF 照比例切（44）", "HGB-Poisson 照比例切（44）", "XGBoost Poisson 照比例切（44）", "XGBoost Poisson 照比例切（64）"]
data = {k: load(*v) for k, v in SOURCES.items()}
off113 = data["官方"][0].query("window == 'test_y113'")[["osmid", "risk_level", "n_acc"]].set_index("osmid")
results = {"protocol": {"資料": {k: [str(a.relative_to(ROOT)), str(b.relative_to(ROOT))] for k, (a, b) in SOURCES.items()}, "seeds": list(SEEDS)}}
for src, (df, FEATS, CONT, CAT) in data.items():
    res = {}
    cross = {k: [] for k in MODELS}
    for ename, trw, evw in EVALS:
        tr, ev = split(df, trw, evw)
        props = train_props(tr)
        y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
        yo, no = off113.loc[ev["osmid"], "risk_level"].to_numpy(int), off113.loc[ev["osmid"], "n_acc"].to_numpy(float)
        rows = {k: [] for k in MODELS}
        for feats, cont, names in [(FEATS, CONT, MODELS[:3]), (FEATS + XP + ABC, CONT + XP + ABC, MODELS[3:])]:
            p = FeaturePreprocessor(feats, cont, CAT).fit(tr[feats].astype(float))
            x_tr, x_ev = p.transform(tr[feats].astype(float)), p.transform(ev[feats].astype(float))
            n_tr, y_tr = tr["n_acc"].to_numpy(float), tr["risk_level"].to_numpy(int)
            for sd in SEEDS:
                outs = []
                if len(names) == 3:
                    e = rf(sd).fit(x_tr, y_tr).predict_proba(x_ev) @ np.arange(4)
                    outs.append((names[0], e, None))
                    mu = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr, n_tr).predict(x_ev)
                    outs.append((names[1], mu, mu))
                mu = xgb.XGBRegressor(random_state=sd, **XGB).fit(x_tr, n_tr).predict(x_ev).astype(float)
                outs.append((names[-1], mu, mu))
                for k, sc, m in outs:
                    pr = prop_cut(sc, props)
                    rows[k].append(metrics(y, n, pr, score=sc, mu=m))
                    if evw == "test_y113":
                        cross[k].append(metrics(yo, no, pr, score=sc, mu=m))
        res[ename] = {k: agg(v) for k, v in rows.items()}
    res["113 年（考官方答案）"] = {k: agg(v) for k, v in cross.items()}
    add_cv_average(res)
    print_table(f"{src}｜CV 兩折平均", res["CV 兩折平均"])
    print_table(f"{src}｜113 年", res["113 年"])
    results[src] = res

# 正確性：官方那邊須與實驗23 一致
e23 = json.loads((HERE.parent / "實驗23_合併新特徵_全車種事故加事故細節" / "結果" / "實驗23結果.json").read_text(encoding="utf-8"))
for part in ["CV 兩折平均", "113 年"]:
    for mine, theirs, cond in [("RF 照比例切（44）", "RF 照比例切", "原本 44"), ("HGB-Poisson 照比例切（44）", "HGB-Poisson 照比例切", "原本 44"),
                               ("XGBoost Poisson 照比例切（44）", "XGBoost Poisson 照比例切", "原本 44"), ("XGBoost Poisson 照比例切（64）", "XGBoost Poisson 照比例切", "＋XP＋ABC")]:
        a, b = mean_of(results["官方"][part][mine]["macro_f1"]), mean_of(e23[cond][part][theirs]["macro_f1"])
        assert abs(a - b) < 1e-9, (part, mine, a, b)
print("檢查通過：官方資料的數字與實驗23 完全一致")

print("\n== 修正分組 − 官方")
for part, part_o in [("CV 兩折平均", "CV 兩折平均"), ("113 年", "113 年"), ("113 年（考官方答案）", "113 年")]:
    for k in MODELS:
        a, b = results["官方"][part_o][k], results["修正分組"][part][k]
        print(f"  {part:12} {k:28} F1 {mean_of(a['macro_f1']):.4f}→{mean_of(b['macro_f1']):.4f} ({mean_of(b['macro_f1']) - mean_of(a['macro_f1']):+.4f})"
              f"  極高R {mean_of(a['recall_3']):.3f}→{mean_of(b['recall_3']):.3f}  成本 {mean_of(a['誤判成本']):.3f}→{mean_of(b['誤判成本']):.3f}"
              f"  Top10%涵蓋 {mean_of(a['Top10%_事故涵蓋率']):.3f}→{mean_of(b['Top10%_事故涵蓋率']):.3f}")
results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果" / "實驗24結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗24結果.json")
