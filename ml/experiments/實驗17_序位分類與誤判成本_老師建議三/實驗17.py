"""實驗17：序位分類（Ordinal Classification）＋誤判成本（老師建議三）

老師的建議三：風險等級有順序（低<中<高<極高），把極高判成低（懲罰 10）比判成高（懲罰 3）嚴重得多；
低估比高估嚴重（極高→低 10，低→極高 3）。懲罰表見 _teacher_common.COST（列＝真實，欄＝預測）。

方法
- 一般分類（對照）：RF 四類 argmax／期望等級＋照比例切
- 序位分類（Frank & Hall 累積法）：訓練 3 個二元分類器 P(等級>0)、P(等級>1)、P(等級>2)，
  再組回四級機率（RF 與 HGB 兩種），argmax 與 期望等級＋照比例切
- 迴歸當序位：HGB 直接迴歸等級 0–3（平方誤差），照比例切
- 最小誤判成本決策：用四級機率乘上老師的懲罰表，選期望成本最小的等級（RF 四類、序位 RF、序位 HGB）
- 對照：HGB-Poisson 照比例切（實驗15）

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗17_序位分類與誤判成本_老師建議三/實驗17.py"
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from _teacher_common import (COST, EVALS, HGB_CLF, HGB_POISSON, SEEDS, FeaturePreprocessor, add_cv_average, agg,  # noqa: E402
                             load_data, metrics, min_cost_pred, print_table, prop_cut, rf3, split, train_props)

df, FEATS, CONT, CAT = load_data()


def rf(seed, cw="balanced"):
    p = rf3.PARAMS
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                  min_samples_split=p["min_samples_split"], max_features=p["max_features"],
                                  class_weight=cw, random_state=seed, n_jobs=-1)


def frank_hall(make, x_tr, y_tr, x_ev):
    """累積二元分類：P(y>k)，k=0,1,2；強制單調遞減後組回四級機率。"""
    gt = np.column_stack([make(k).fit(x_tr, (y_tr > k).astype(int)).predict_proba(x_ev)[:, 1] for k in range(3)])
    gt = np.minimum.accumulate(gt, axis=1)
    proba = np.column_stack([1 - gt[:, 0], gt[:, 0] - gt[:, 1], gt[:, 1] - gt[:, 2], gt[:, 2]])
    return proba, gt.sum(axis=1)                      # 第二項＝期望等級


results = {"protocol": {"features": "路網＋周邊設施（44）", "label": "固定事故數分級", "seeds": list(SEEDS),
                        "cost_matrix（列真實、欄預測）": COST.tolist(), "rf": rf3.PARAMS, "hgb_clf": HGB_CLF}}
for ename, trw, evw in EVALS:
    tr, ev = split(df, trw, evw)
    props = train_props(tr)
    y, n = ev["risk_level"].to_numpy(int), ev["n_acc"].to_numpy(float)
    p = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
    x_tr, x_ev = p.transform(tr[FEATS].astype(float)), p.transform(ev[FEATS].astype(float))
    n_tr, y_tr = tr["n_acc"].to_numpy(float), tr["risk_level"].to_numpy(int)
    rows: dict[str, list] = {}

    def add(k, r):
        rows.setdefault(k, []).append(r)

    for sd in SEEDS:
        mu = HistGradientBoostingRegressor(random_state=sd, **HGB_POISSON).fit(x_tr, n_tr).predict(x_ev)
        add("HGB-Poisson 照比例切（對照）", metrics(y, n, prop_cut(mu, props), score=mu, mu=mu))

        pr = rf(sd).fit(x_tr, y_tr).predict_proba(x_ev)
        e = pr @ np.arange(4)
        add("RF 四類 argmax（對照）", metrics(y, n, pr.argmax(1), score=e))
        add("RF 四類 照比例切（對照）", metrics(y, n, prop_cut(e, props), score=e))
        add("RF 四類 最小誤判成本", metrics(y, n, min_cost_pred(pr), score=e))

        for name, make in [("序位 RF", lambda k, s=sd: rf(s + k)),
                           ("序位 HGB", lambda k, s=sd: HistGradientBoostingClassifier(random_state=s + k, **HGB_CLF))]:
            pr, e = frank_hall(make, x_tr, y_tr, x_ev)
            add(f"{name} argmax", metrics(y, n, pr.argmax(1), score=e))
            add(f"{name} 照比例切", metrics(y, n, prop_cut(e, props), score=e))
            add(f"{name} 最小誤判成本", metrics(y, n, min_cost_pred(pr), score=e))

        r = HistGradientBoostingRegressor(random_state=sd, **{k: v for k, v in HGB_POISSON.items() if k != "loss"}).fit(x_tr, y_tr).predict(x_ev)
        add("HGB 等級迴歸 照比例切", metrics(y, n, prop_cut(r, props), score=r))
    out = {k: agg(v) for k, v in rows.items()}
    results[ename] = out
    print_table(ename, out)

print_table("CV 兩折平均", add_cv_average(results))
results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗17結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", HERE / "結果" / "實驗17結果.json")
