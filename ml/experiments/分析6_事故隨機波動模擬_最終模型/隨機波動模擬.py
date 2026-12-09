"""分析6：事故年度隨機波動對四級分類可達效能的模擬（最終模型版）

問題：在「模型預測的期望事故數就是每個路口真實風險」的模擬條件下，
     單純因為事故每年隨機發生，四級 Macro F1 能達到多少？

與分析3的差別：分析3 用 HGB-Poisson（44 特徵、原始資料）；本分析改用最終模型
XGBoost Poisson（64 特徵、修正分組資料、種子 42/52/62 平均），並加做參數敏感度分析。

模擬步驟
1. 以 110–112 年訓練窗訓練最終模型，預測 113 年每個路口的期望事故數 μ_i（3 個種子平均）。
2. 依 μ 排序、照訓練資料各級比例切成四級，作為預測 ŷ（與正式評估方式相同）。
3. 假設 μ_i 為路口 i 的真實期望事故數，隨機產生事故數 y_i：
     Poisson：y_i ~ Poisson(μ_i)
     負二項：λ_i ~ Gamma(形狀 1/α, 尺度 α·μ_i)，y_i ~ Poisson(λ_i)（平均 μ_i、變異數 μ_i + α·μ_i²）
4. 依固定事故數分級得到模擬答案（0 件低、1 件中、2–3 件高、≥4 件極高；模擬不含死亡事故）。
5. 計算 ŷ 與模擬答案的 Macro F1 及各級 F1，重複 R 次，取平均、標準差與 2.5／97.5 百分位。

過度離散參數 α：以交叉驗證折（110+111 訓練 → 預測 112、110 訓練 → 預測 111）的樣本外預測，
用動差法估計 α = Σ[(y−μ)² − y] / Σμ²，不使用 113 年資料。另以 α = 0、0.1、0.2、0.3、0.5 做敏感度分析。

用法（專案根目錄）：.venv/bin/python "ml/experiments/分析6_事故隨機波動模擬_最終模型/隨機波動模擬.py"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ml/experiments"))
sys.path.insert(0, str(ROOT / "ml/experiments/實驗24_修正事故分組後重跑_試跑"))
sys.path.insert(0, str(ROOT))
from _teacher_common import SEEDS, FeaturePreprocessor, prop_cut, split, train_props  # noqa: E402
from 修正資料 import load_fixed  # noqa: E402

R = 1000
XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
ABC = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share", "dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share",
       "dt_type17_share", "dt_type16_share", "dt_type12_share", "dt_type13_share", "dt_type15_share", "sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
NAMES = ["低", "中", "高", "極高"]

df, FEATS, CONT, CAT = load_fixed()
df = (df.merge(pd.read_csv(ROOT / "ml/features/修正分組/exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"])
        .merge(pd.read_csv(ROOT / "ml/features/修正分組/accident_detail_features.csv")[["osmid", "window"] + ABC], on=["osmid", "window"]))
F64 = FEATS + XP + ABC


def fit_predict(trw, evw):
    tr, ev = split(df, trw, evw)
    p = FeaturePreprocessor(F64, CONT + XP + ABC, CAT).fit(tr[F64].astype(float))
    Xtr, Xev = p.transform(tr[F64].astype(float)), p.transform(ev[F64].astype(float))
    mu = np.mean([xgb.XGBRegressor(random_state=s, **XGB).fit(Xtr, tr["n_acc"]).predict(Xev) for s in SEEDS], axis=0)
    return tr, ev, mu


# α：交叉驗證折的樣本外預測（不碰 113 年）
alpha_cv = {}
for name, trw, evw in [("110→111", ["train_y110"], "train_y111"), ("110+111→112", ["train_y110", "train_y111"], "train_y112")]:
    _, ev, mu = fit_predict(trw, evw)
    y = ev["n_acc"].to_numpy(float)
    alpha_cv[name] = float(((y - mu) ** 2 - y).sum() / (mu ** 2).sum())
alpha_hat = float(np.mean(list(alpha_cv.values())))

# 最終模型與 113 年實際成績
tr, ev, mu = fit_predict(["train_y110", "train_y111", "train_y112"], "test_y113")
props = train_props(tr)
pred = prop_cut(mu, props)
y113 = ev["risk_level"].to_numpy()
actual = {"Macro F1": float(f1_score(y113, pred, average="macro")),
          "各級 F1": dict(zip(NAMES, map(float, f1_score(y113, pred, average=None))))}
level = lambda n: np.select([n == 0, n >= 4, n == 1], [0, 3, 1], 2)  # noqa: E731
y113_nodeath = level(ev["n_acc"].to_numpy())
actual["Macro F1（答案不含死亡條件）"] = float(f1_score(y113_nodeath, pred, average="macro"))


def simulate(alpha, seed=0):
    m = mu
    rng = np.random.default_rng(seed)
    macro, per = [], []
    for _ in range(R):
        lam = m if alpha == 0 else rng.gamma(1 / alpha, m * alpha)
        yl = level(rng.poisson(lam))
        macro.append(f1_score(yl, pred, average="macro"))
        per.append(f1_score(yl, pred, average=None))
    macro, per = np.array(macro), np.array(per)
    return {"α": alpha, "Macro F1 平均": float(macro.mean()), "標準差": float(macro.std()),
            "2.5%": float(np.percentile(macro, 2.5)), "97.5%": float(np.percentile(macro, 97.5)),
            "各級 F1 平均": dict(zip(NAMES, map(float, per.mean(0))))}


grid = sorted({0.0, 0.1, 0.2, 0.3, 0.5, round(alpha_hat, 3)})
sims = [simulate(a) for a in grid]


res = {"設定": {"模型": "XGBoost Poisson，64 特徵，修正分組資料，種子 42/52/62 平均",
               "訓練": "110–112 年訓練窗（train_y110–112）", "模擬對象": "113 年 10,393 個路口",
               "分級": "依 μ 排序、照訓練資料比例切四級", "訓練資料各級比例": dict(zip(NAMES, map(float, props))),
               "重複次數": R, "亂數種子": 0, "模擬答案": "0 件低、1 件中、2–3 件高、≥4 件極高（不含死亡條件）"},
       "μ 摘要": {"平均": float(mu.mean()), "中位數": float(np.median(mu)), "最小": float(mu.min()), "最大": float(mu.max())},
       "α 估計（交叉驗證樣本外，動差法）": {**alpha_cv, "平均": alpha_hat},
       "113 年實際": actual, "模擬": sims}
print(json.dumps(res, ensure_ascii=False, indent=2))
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "隨機波動模擬.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
