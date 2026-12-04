"""分析3：四級 Macro F1 的上限模擬（事故的隨機性讓分數最多能到多少）

問題：如果模型「完全知道」每個路口的真實期望事故數，四級 Macro F1 最多能到多少？
做法
1. 以 HGB-Poisson（44 特徵、固定事故數分級，110–112 年訓練）預測 113 年每個路口的期望事故數 μ，當作「真實風險」
2. 依 μ 照訓練資料比例切成四級 → 這就是「完全知道 μ 的模型」會給的預測
3. 讓事故依 μ 隨機發生 200 次（Poisson，或負二項 α=0.23：實驗15／18 估計的過度離散），每次依固定條件得到四級答案
   （模擬中不考慮死亡事故：0 件低、1 件中、2–3 件高、≥4 件極高）
4. 計算預測與模擬答案的 Macro F1 → 只因「事故剛好發生幾件」的運氣，分數就只能到這裡
限制：把模型的 μ 當成真實值，是粗略估計；真實的 μ 分布可能更分散（上限會更高）或更集中。

用法（專案根目錄）：.venv/bin/python "ml/experiments/分析3_四級分類上限模擬/上限模擬.py"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _teacher_common import HGB_POISSON, FeaturePreprocessor, load_data, prop_cut, split, train_props  # noqa: E402

df, F, C, K = load_data()
tr, ev = split(df, ["train_y110", "train_y111", "train_y112"], "test_y113")
p = FeaturePreprocessor(F, C, K).fit(tr[F].astype(float))
mu = HistGradientBoostingRegressor(random_state=42, **HGB_POISSON).fit(p.transform(tr[F].astype(float)), tr["n_acc"]).predict(p.transform(ev[F].astype(float)))
pred = prop_cut(mu, train_props(tr))
rng = np.random.default_rng(0)
level = lambda n: np.select([n == 0, n >= 4, n == 1], [0, 3, 1], 2)  # noqa: E731
res = {"113 年實際 Macro F1（同一模型）": float(f1_score(ev["risk_level"], pred, average="macro"))}
for name, alpha in [("Poisson", 0.0), ("負二項 α=0.23", 0.23)]:
    fs = []
    for _ in range(200):
        lam = mu if alpha == 0 else rng.gamma(1 / alpha, mu * alpha)
        fs.append(f1_score(level(rng.poisson(lam)), pred, average="macro"))
    res[f"上限估計（{name}）"] = [float(np.mean(fs)), float(np.std(fs))]
print(json.dumps(res, ensure_ascii=False, indent=2))
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "上限模擬.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
