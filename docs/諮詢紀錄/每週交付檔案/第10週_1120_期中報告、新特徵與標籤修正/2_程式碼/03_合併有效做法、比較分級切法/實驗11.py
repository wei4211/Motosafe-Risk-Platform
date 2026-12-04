"""實驗11：事故率模型（Poisson）＋路網位置＋周邊設施，並用交叉驗證決定「事故率 → 四級」的切點

承接：實驗9（先預測事故率再分級，四級 0.5321）與實驗10（路網＋周邊設施，四個模型一致小幅進步），兩者尚未合併。
實驗9 的切點是「照訓練資料各等級比例」，沒有最佳化；本實驗改用交叉驗證選切點（完全不碰 113 年）。

切點的定義（比例空間）：把預測事故率由低到高排序，最低 p0 比例判為低、接著 p1 為中、p2 為高、其餘為極高。
用比例而不是絕對數值，是因為不同年份的整體事故量會漂移；比例在年份間較穩定。

協定
- 特徵表：intersection_features_ml.csv（29 個特徵）與 intersection_features_ml_net_poi.csv（＋路網 6＋設施 9 = 44 個）
- 訓練窗 train_y110/111/112；測試 test_y113（只報告）
- 交叉驗證（選切點用）：折1 以 train_y110 訓練 → 預測 train_y111；折2 以 train_y110+111 訓練 → 預測 train_y112
- 切點選擇準則：兩折 Macro F1 的平均最大；p0、p1、p2 以 0.01 為步長搜尋
- 模型參數事先固定（同實驗9），3 個隨機種子平均
- RF 分類器沿用實驗0 參數與 balanced，同樣比較「argmax」與「期望等級＋CV 切點」兩種分級方式

用法（專案根目錄）：
    .venv/bin/python "ml/experiments/實驗11_事故率模型加新特徵_交叉驗證決定分級切點/實驗11.py"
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
from sklearn.metrics import f1_score, mean_poisson_deviance, recall_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from ml.risk_model import (CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS,  # noqa: E402
                           FeaturePreprocessor, check_label_overlap, load_training_table)
from ml.train_models import fit_candidate, predict_proba_candidate  # noqa: E402

_spec = importlib.util.spec_from_file_location("rf3", HERE.parent / "實驗3_兩年標籤_無洩漏評估_vs單年標籤" / "random_forest.py")
rf3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf3)
RF_SPEC, RF_PARAMS, RF_STRATEGY = rf3.SPEC, rf3.PARAMS, rf3.IMBALANCE_STRATEGY

SEEDS = (42, 52, 62)
HGB_PARAMS = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
FOLDS = [(["train_y110"], "train_y111"), (["train_y110", "train_y111"], "train_y112")]
TRAIN = ["train_y110", "train_y111", "train_y112"]
TABLES = {"原特徵（29）": "intersection_features_ml.csv", "＋路網＋周邊設施（44）": "intersection_features_ml_net_poi.csv"}

acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False,
                  usecols=["發生年度", "accident_id", "nearest_osmid", "matched"])
acc = acc[acc["matched"] == True]  # noqa: E712
COUNTS = acc.groupby(["發生年度", "nearest_osmid"]).accident_id.nunique()


def load(table: str):
    df = load_training_table(ROOT / "ml/features" / table).reset_index(drop=True)
    df["n_acc"] = [COUNTS.get((int(y), o), 0) for y, o in zip(df["label_year"], df["osmid"])]
    assert ((df["n_acc"] == 0) == (df["risk_level"] == 0)).all(), "事故件數與 risk_level=0 不一致"
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    return df, feats


def cut_by_props(score: np.ndarray, p0: float, p1: float, p2: float) -> np.ndarray:
    """依比例切：最低 p0 → 0，接著 p1 → 1，再 p2 → 2，其餘 → 3（以排名決定，處理同分）。"""
    rank = score.argsort(kind="stable").argsort(kind="stable") / len(score)
    return np.select([rank < p0, rank < p0 + p1, rank < p0 + p1 + p2], [0, 1, 2], 3)


def fast_macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """與 sklearn f1_score(average="macro", 四類) 相同的計算，用混淆矩陣加速（搜尋切點時用）。"""
    cm = np.bincount(4 * y + pred, minlength=16).reshape(4, 4).astype(float)
    tp = np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(cm.sum(0) > 0, tp / cm.sum(0), 0.0)
        rec = np.where(cm.sum(1) > 0, tp / cm.sum(1), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return float(f1.mean())


def search_props(fold_scores: list[np.ndarray], fold_labels: list[np.ndarray]) -> tuple[tuple, float]:
    """在交叉驗證的兩折上找使平均 Macro F1 最大的 (p0, p1, p2)。"""
    ranks = [s.argsort(kind="stable").argsort(kind="stable") / len(s) for s in fold_scores]
    best, best_f1 = None, -1.0
    grid = np.round(np.arange(0.05, 0.71, 0.01), 2)
    for p0 in np.round(np.arange(0.30, 0.66, 0.01), 2):
        for p1 in grid:
            for p2 in grid:
                if p0 + p1 + p2 > 0.95:
                    break
                f = np.mean([fast_macro_f1(y, np.select([r < p0, r < p0 + p1, r < p0 + p1 + p2], [0, 1, 2], 3))
                             for r, y in zip(ranks, fold_labels)])
                if f > best_f1:
                    best, best_f1 = (float(p0), float(p1), float(p2)), float(f)
    return best, best_f1


def prep(df, feats, tr_mask):
    cont = [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats]
    cat = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats]
    p = FeaturePreprocessor(feats, cont, cat).fit(df.loc[tr_mask, feats].astype(float))
    return p


def poisson_scores(df, feats, train_windows, eval_window, seed):
    tr, ev = df[df["window"].isin(train_windows)], df[df["window"] == eval_window]
    check_label_overlap(tr, ev, context=f"{train_windows}->{eval_window}")
    p = prep(df, feats, df["window"].isin(train_windows))
    m = HistGradientBoostingRegressor(random_state=seed, **HGB_PARAMS).fit(p.transform(tr[feats].astype(float)), tr["n_acc"].to_numpy(float))
    return np.clip(m.predict(p.transform(ev[feats].astype(float))), 1e-3, None), ev


def rf_scores(df, feats, train_windows, eval_window, seed):
    tr, ev = df[df["window"].isin(train_windows)], df[df["window"] == eval_window]
    check_label_overlap(tr, ev, context=f"{train_windows}->{eval_window}")
    model, pre = fit_candidate(RF_SPEC, RF_PARAMS, RF_STRATEGY, tr[feats].astype(float), tr["risk_level"].to_numpy(int), feats, random_state=seed)
    proba = predict_proba_candidate(model, pre, ev[feats].astype(float))
    return proba, ev


def metrics(y, pred):
    r = {"macro_f1": float(f1_score(y, pred, average="macro"))}
    r.update({f"recall_{k}": float(v) for k, v in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2, 3]))})
    return r


def agg(rows):
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}


results = {"protocol": {"folds": FOLDS, "train": TRAIN, "test": "test_y113", "seeds": list(SEEDS), "hgb_params": HGB_PARAMS,
                        "rf_params": RF_PARAMS, "rf_strategy": RF_STRATEGY, "cut_search": "p0∈[0.30,0.65], p1,p2∈[0.05,0.70], 步長 0.01"}}

for tname, table in TABLES.items():
    df, feats = load(table)
    y_tr_props = np.bincount(df[df["window"].isin(TRAIN)]["risk_level"], minlength=4) / df["window"].isin(TRAIN).sum()
    res = {"n_features": len(feats)}
    for mname in ("HGB-Poisson", "RF 分類器"):
        rows_train_prop, rows_cv_cut, rows_argmax, chosen, cv_best, dev = [], [], [], [], [], []
        for seed in SEEDS:
            # ① 交叉驗證：取得兩折的預測分數
            fs, fl = [], []
            for tw, ew in FOLDS:
                if mname == "HGB-Poisson":
                    s, ev = poisson_scores(df, feats, tw, ew, seed)
                else:
                    pr, ev = rf_scores(df, feats, tw, ew, seed)
                    s = pr @ np.arange(4)          # 期望等級，當作風險分數
                fs.append(s)
                fl.append(ev["risk_level"].to_numpy(int))
            props, f_cv = search_props(fs, fl)
            chosen.append(props)
            cv_best.append(f_cv)
            # ② 用全部訓練窗訓練，在 113 年評估
            if mname == "HGB-Poisson":
                s, te = poisson_scores(df, feats, TRAIN, "test_y113", seed)
                dev.append(float(mean_poisson_deviance(te["n_acc"].to_numpy(float), s)))
            else:
                pr, te = rf_scores(df, feats, TRAIN, "test_y113", seed)
                s = pr @ np.arange(4)
                rows_argmax.append(metrics(te["risk_level"].to_numpy(int), pr.argmax(axis=1)))
            y = te["risk_level"].to_numpy(int)
            rows_train_prop.append(metrics(y, cut_by_props(s, *y_tr_props[:3])))
            rows_cv_cut.append(metrics(y, cut_by_props(s, *props)))
        out = {"切點：訓練資料比例": agg(rows_train_prop), "切點：交叉驗證選擇": agg(rows_cv_cut),
               "交叉驗證選到的比例 (p0,p1,p2)": chosen, "交叉驗證最佳 Macro F1": cv_best,
               "訓練資料比例 (p0,p1,p2)": [float(x) for x in y_tr_props[:3]]}
        if rows_argmax:
            out["argmax（原本做法）"] = agg(rows_argmax)
        if dev:
            out["poisson_deviance"] = [float(np.mean(dev)), float(np.std(dev))]
        res[mname] = out
        msg = " | ".join(f"{k} {v['macro_f1'][0]:.4f}" for k, v in out.items() if isinstance(v, dict))
        print(f"[{tname}] {mname}：{msg} | CV 選到 {chosen[0]}")
    results[tname] = res

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗11結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", (HERE / "結果" / "實驗11結果.json").relative_to(ROOT))
