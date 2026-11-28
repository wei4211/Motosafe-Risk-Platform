"""實驗13：加入 108 年資料（多一個訓練窗、歷史往前延伸）

比較 4 種條件 × 4 個傳統模型：
  原特徵（無108）／原特徵＋108／路網＋周邊設施（無108）／路網＋周邊設施＋108
另外比較目前四級最佳流程（HGB-Poisson＋路網＋周邊設施＋照訓練比例切，實驗11）有無 108。

特徵表
- 無108：ml/features/intersection_features_ml.csv、intersection_features_ml_net_poi.csv（實驗10）
- 有108：ml/features/intersection_features_ml_with108.csv（ml/build_ml_features_with108.py），
        路網、周邊設施為靜態特徵，依 osmid 合併（與實驗10 相同的來源檔）
  有108 的 train_y112、test_y113 與無108 完全相同（已驗證），差別只在多了 train_y109，以及 train_y110/111 的歷史含 108 年。

判斷依據（公平比較）：滾動 CV 只取「驗證 111 年」與「驗證 112 年」兩折的平均 Macro F1
（有108 時 CV 會多一折驗證 110 年，不納入，讓兩邊用同樣的驗證年份）。113 年只報告。
參數沿用實驗3（=實驗0 CV 選出），不重調；原始 argmax；3 個隨機種子。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗13_加入108年資料/實驗13.py"
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from ml.risk_model import (CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS,  # noqa: E402
                           FeaturePreprocessor, check_label_overlap, get_xy, load_training_table, split_feature_table)
from ml.train_models import evaluate, fit_candidate, fold_metric_summary, predict_proba_candidate, run_temporal_oof  # noqa: E402

SEEDS = (42, 52, 62)
F = ROOT / "ml" / "features"
EXP3 = HERE.parent / "實驗3_兩年標籤_無洩漏評估_vs單年標籤"


def load_spec(name):
    s = importlib.util.spec_from_file_location(name, EXP3 / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m.SPEC, m.PARAMS, m.IMBALANCE_STRATEGY


def with108_table(add_net_poi: bool) -> pd.DataFrame:
    df = load_training_table(F / "intersection_features_ml_with108.csv").reset_index(drop=True)
    if add_net_poi:
        net = pd.read_csv(F / "network_features.csv")
        poi = pd.read_csv(F / "poi_features.csv")
        df = df.merge(net, on="osmid", how="left", validate="m:1").merge(poi, on="osmid", how="left", validate="m:1")
        assert not df[[c for c in net.columns if c != "osmid"] + [c for c in poi.columns if c != "osmid"]].isna().any().any()
    return df


TABLES = {
    "原特徵（無108）": lambda: load_training_table(F / "intersection_features_ml.csv").reset_index(drop=True),
    "原特徵＋108": lambda: with108_table(False),
    "路網＋周邊設施（無108）": lambda: load_training_table(F / "intersection_features_ml_net_poi.csv").reset_index(drop=True),
    "路網＋周邊設施＋108": lambda: with108_table(True),
}
VALIDATION_YEARS = {111, 112}


def cv_same_years(spec, params, strategy, train_df, feats, seed) -> float:
    oof = run_temporal_oof(spec, params, strategy, train_df, feats, random_state=seed, strict=True)
    keep_folds = [f["fold"] for f in oof["fold_definitions"] if f["validation_year"] in VALIDATION_YEARS]
    mask = np.isin(oof["fold_ids"], keep_folds)
    assert len(keep_folds) == 2
    return fold_metric_summary(oof["y_oof"][mask], oof["oof_proba"][mask].argmax(axis=1), oof["fold_ids"][mask])[0]


results: dict = {"protocol": {"seeds": list(SEEDS), "cv_validation_years": sorted(VALIDATION_YEARS)}, "classifiers": {}}
cache = {name: fn() for name, fn in TABLES.items()}
for name, df in cache.items():
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    print(f"{name}：{len(feats)} 個特徵，訓練窗 {sorted(df[df['split'] == 'train']['window'].unique())}")

for model_name in ["random_forest", "extra_trees", "xgboost_model", "logistic_regression"]:
    spec, params, strategy = load_spec(model_name)
    res = {}
    for name, df in cache.items():
        feats = [c for c in FEATURE_COLUMNS if c in df.columns]
        train_df, test_df = split_feature_table(df)
        check_label_overlap(train_df, test_df, context=name)
        cv = [cv_same_years(spec, params, strategy, train_df, feats, s) for s in SEEDS]
        x, y = get_xy(train_df, feats)
        xd, yd = get_xy(test_df, feats)
        rows = []
        for s in SEEDS:
            model, pre = fit_candidate(spec, params, strategy, x, y, feats, random_state=s)
            rows.append(evaluate(yd, predict_proba_candidate(model, pre, xd).argmax(axis=1)))
        res[name] = {"n_features": len(feats), "n_train": int(len(train_df)),
                     "cv_macro_f1": [float(np.mean(cv)), float(np.std(cv))],
                     "test113": {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}}
        print(f"[{spec.display_name}] {name}: CV {np.mean(cv):.4f} | 113 {res[name]['test113']['macro_f1'][0]:.4f}")
    results["classifiers"][spec.display_name] = res

# 目前四級最佳流程（實驗11）有無 108：HGB-Poisson＋路網＋周邊設施＋照訓練比例切（只報告 113 年）
acc = pd.read_csv(ROOT / "data/with108/accidents_with_intersection.csv", low_memory=False, usecols=["發生年度", "accident_id", "nearest_osmid", "matched"])
acc = acc[acc["matched"] == True]  # noqa: E712
counts = acc.groupby(["發生年度", "nearest_osmid"]).accident_id.nunique()
HGB = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
results["poisson_best"] = {}
for name in ["路網＋周邊設施（無108）", "路網＋周邊設施＋108"]:
    df = cache[name].copy()
    df["n_acc"] = [counts.get((int(yy), o), 0) for yy, o in zip(df["label_year"], df["osmid"])]
    assert ((df["n_acc"] == 0) == (df["risk_level"] == 0)).all()
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    props = np.bincount(tr["risk_level"], minlength=4) / len(tr)
    p = FeaturePreprocessor(feats, [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats], [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats]).fit(tr[feats].astype(float))
    rows = []
    for s in SEEDS:
        mu = HistGradientBoostingRegressor(random_state=s, **HGB).fit(p.transform(tr[feats].astype(float)), tr["n_acc"].to_numpy(float)).predict(p.transform(te[feats].astype(float)))
        rank = mu.argsort(kind="stable").argsort(kind="stable") / len(mu)
        c = np.cumsum(props)
        pred = np.select([rank < c[0], rank < c[1], rank < c[2]], [0, 1, 2], 3)
        y = te["risk_level"].to_numpy(int)
        rows.append({"macro_f1": float(f1_score(y, pred, average="macro")), **{f"recall_{k}": float(v) for k, v in enumerate(recall_score(y, pred, average=None))}})
    results["poisson_best"][name] = {"train_props": [float(v) for v in props],
                                     "test113": {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}}
    print(f"[HGB-Poisson 比例切] {name}: 113 {results['poisson_best'][name]['test113']['macro_f1'][0]:.4f}")

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗13結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", (HERE / "結果" / "實驗13結果.json").relative_to(ROOT))
