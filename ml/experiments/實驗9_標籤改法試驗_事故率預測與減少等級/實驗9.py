"""實驗9：標籤改法試驗——(A) 改預測事故率（Poisson） (B) 減少等級數（三級、二分類）

動機（見 README）：基準線「直接用去年的等級」在 113 年 Macro F1 = 0.4847，最好的模型約 0.52；
同一路口相鄰年份等級只有 55% 相同；中風險 = 恰好 1 件事故。瓶頸可能在標籤的隨機性，而不是模型。

協定（與實驗3 相同的乾淨協定）
- 特徵：單年標籤特徵表的 29 個特徵；訓練窗 train_y110/111/112，測試 test_y113（只報告、不調參）
- 事故件數標籤：由 data/accidents_with_intersection.csv（matched=True）依「標籤年 × 路口」計數；
  已檢查「件數 = 0」與原本 risk_level = 0 完全一致（4 個窗皆 100%）
- 參數事先固定、不在 113 年調整；3 個隨機種子平均
- RF 分類器沿用實驗0 的參數與 balanced；Poisson 模型參數為事先選定的常用值（未調參）

用法（專案根目錄）：
    .venv/bin/python "ml/experiments/實驗9_標籤改法試驗_事故率預測與減少等級/實驗9.py"
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import f1_score, mean_poisson_deviance, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
from ml.risk_model import (CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS,  # noqa: E402
                           FeaturePreprocessor, check_label_overlap, load_training_table)
from ml.train_models import fit_candidate, predict_proba_candidate  # noqa: E402

# 沿用實驗3 的 Random Forest 設定（= 實驗0 CV 選出的參數）
_spec = importlib.util.spec_from_file_location("rf3", HERE.parent / "實驗3_兩年標籤_無洩漏評估_vs單年標籤" / "random_forest.py")
rf3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf3)
RF_SPEC, RF_PARAMS, RF_STRATEGY = rf3.SPEC, rf3.PARAMS, rf3.IMBALANCE_STRATEGY

SEEDS = (42, 52, 62)
TRAIN_WINDOWS = ["train_y110", "train_y111", "train_y112"]
HGB_PARAMS = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
RFP_PARAMS = dict(criterion="poisson", n_estimators=500, max_depth=12, min_samples_leaf=5, max_features="sqrt", n_jobs=-1)


# ---------------------------------------------------------------- 資料
df = load_training_table(ROOT / "ml/features/intersection_features_ml.csv").reset_index(drop=True)
feats = [c for c in FEATURE_COLUMNS if c in df.columns]
acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False,
                  usecols=["發生年度", "accident_id", "nearest_osmid", "matched"])
acc = acc[acc["matched"] == True]  # noqa: E712
counts = acc.groupby(["發生年度", "nearest_osmid"]).accident_id.nunique()
df["n_acc"] = [counts.get((int(y), o), 0) for y, o in zip(df["label_year"], df["osmid"])]
assert ((df["n_acc"] == 0) == (df["risk_level"] == 0)).all(), "事故件數與 risk_level=0 不一致"

tr, te = df[df["window"].isin(TRAIN_WINDOWS)], df[df["window"] == "test_y113"]
check_label_overlap(tr, te, context="實驗9")
x_tr, x_te = tr[feats].astype(float), te[feats].astype(float)
y4_tr, y4_te = tr["risk_level"].to_numpy(int), te["risk_level"].to_numpy(int)
n_tr, n_te = tr["n_acc"].to_numpy(float), te["n_acc"].to_numpy(float)
last = te["hist_recent_risk_level"].fillna(0).round().clip(0, 3).astype(int).to_numpy()   # 基準線：去年的等級

MAP3 = np.array([0, 1, 1, 2])      # 三級：低 / 中（原中+高）/ 高（原極高）
MAP2 = np.array([0, 0, 0, 1])      # 二分類：是否極高風險
TOP = 0.10                          # 排名指標：模型挑出的前 10%


def ranking_metrics(score: np.ndarray) -> dict:
    k = int(round(len(score) * TOP))
    top = np.argsort(-score, kind="stable")[:k]
    return {
        "spearman_vs_count": float(spearmanr(score, n_te).correlation),
        "top10_share_extreme": float((y4_te[top] == 3).mean()),          # 前 10% 中，隔年真的是極高風險的比例
        "top10_mean_accidents": float(n_te[top].mean()),                 # 前 10% 路口隔年平均事故數
        "top10_capture_of_all_accidents": float(n_te[top].sum() / n_te.sum()),  # 前 10% 路口占全部事故的比例
    }


def classes_from_rate(mu_te: np.ndarray) -> np.ndarray:
    """事故率 → 四級：依『訓練資料』各等級比例在測試預測值上切分（不使用測試標籤）。"""
    props = np.bincount(y4_tr, minlength=4) / len(y4_tr)
    cuts = np.quantile(mu_te, np.cumsum(props)[:-1])
    return np.searchsorted(cuts, mu_te, side="right")


def prep():
    cont = [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats]
    cat = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats]
    p = FeaturePreprocessor(feats, cont, cat).fit(x_tr)
    return p.transform(x_tr), p.transform(x_te)


def mean_std(rows: list[dict]) -> dict:
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}


results: dict = {"protocol": {"train_windows": TRAIN_WINDOWS, "test": "test_y113", "seeds": list(SEEDS),
                              "rf_params": RF_PARAMS, "rf_strategy": RF_STRATEGY,
                              "hgb_poisson_params": HGB_PARAMS, "rf_poisson_params": RFP_PARAMS,
                              "n_train": int(len(tr)), "n_test": int(len(te))}}

# ---------------------------------------------------------------- 基準線
base = {
    "四級 Macro F1": float(f1_score(y4_te, last, average="macro")),
    "三級 Macro F1": float(f1_score(MAP3[y4_te], MAP3[last], average="macro")),
    "二分類 極高風險 F1": float(f1_score(MAP2[y4_te], MAP2[last])),
    "二分類 極高風險 Recall": float(recall_score(MAP2[y4_te], MAP2[last])),
}
results["基準線：去年的等級"] = base
results["基準線排名：去年事故數"] = ranking_metrics(te["hist_recent_acc_count"].fillna(0).to_numpy(float) + 1e-6 * te["hist_acc_rate_per_year"].fillna(0).to_numpy())
results["基準線排名：歷史年均事故率"] = ranking_metrics(te["hist_acc_rate_per_year"].fillna(0).to_numpy(float))
results["基準線 Poisson deviance：歷史年均事故率"] = float(mean_poisson_deviance(n_te, np.clip(te["hist_acc_rate_per_year"].fillna(0).to_numpy(float), 1e-3, None)))
print("基準線：", json.dumps(base, ensure_ascii=False))

# ---------------------------------------------------------------- B. 分類：四級 / 三級 / 二分類（RF，實驗0 參數）
for name, mp in (("四級", None), ("三級", MAP3), ("二分類", MAP2)):
    rows = []
    for s in SEEDS:
        ytr = y4_tr if mp is None else mp[y4_tr]
        model, pre = fit_candidate(RF_SPEC, RF_PARAMS, RF_STRATEGY, x_tr, ytr, feats, random_state=s)
        proba = predict_proba_candidate(model, pre, x_te)
        pred = proba.argmax(axis=1)
        yt = y4_te if mp is None else mp[y4_te]
        r = {"macro_f1": float(f1_score(yt, pred, average="macro"))}
        r.update({f"recall_{k}": float(v) for k, v in enumerate(recall_score(yt, pred, average=None))})
        if name == "二分類":
            r["f1_extreme"] = float(f1_score(yt, pred))
            r["auc_extreme"] = float(roc_auc_score(yt, proba[:, 1]))
        if name == "四級":
            r.update({f"rank_{k}": v for k, v in ranking_metrics(proba @ np.arange(4)).items()})
        rows.append(r)
    results[f"RF 分類（{name}）"] = mean_std(rows)
    print(f"RF 分類（{name}）Macro F1 {results[f'RF 分類（{name}）']['macro_f1'][0]:.4f}")

# ---------------------------------------------------------------- A. 事故率（Poisson）
Xtr, Xte = prep()
for name, make in (("HGB-Poisson", lambda s: HistGradientBoostingRegressor(random_state=s, **HGB_PARAMS)),
                   ("RF-Poisson", lambda s: RandomForestRegressor(random_state=s, **RFP_PARAMS))):
    rows = []
    for s in SEEDS:
        mu = np.clip(make(s).fit(Xtr, n_tr).predict(Xte), 1e-3, None)
        c4 = classes_from_rate(mu)
        r = {"poisson_deviance": float(mean_poisson_deviance(n_te, mu)),
             "四級 Macro F1（事故率切分）": float(f1_score(y4_te, c4, average="macro")),
             "三級 Macro F1（事故率切分）": float(f1_score(MAP3[y4_te], MAP3[c4], average="macro")),
             "二分類 極高風險 AUC": float(roc_auc_score(MAP2[y4_te], mu))}
        r.update({f"rank_{k}": v for k, v in ranking_metrics(mu).items()})
        rows.append(r)
    results[name] = mean_std(rows)
    print(f"{name}：deviance {results[name]['poisson_deviance'][0]:.4f}｜Spearman {results[name]['rank_spearman_vs_count'][0]:.4f}")

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
out = HERE / "結果"
out.mkdir(exist_ok=True)
(out / "實驗9結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", (out / "實驗9結果.json").relative_to(ROOT))
