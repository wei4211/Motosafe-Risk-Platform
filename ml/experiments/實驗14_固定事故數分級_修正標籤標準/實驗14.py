"""實驗14：把標籤改成「固定事故數分級」，修正每年標準不一致的問題

背景（實驗13 附帶發現）：原標籤把有事故的路口依危險分數「平分三等份」。110、112、113 年的切點剛好落在
「1 件」與「2 件」之間，等於「0 件＝低、1 件＝中、2–3 件＝高、4 件以上或有死亡＝極高」；
但 109、111 年切點落在「2 件」那群裡，部分 2 件的路口被標成中風險，標準跑掉。
（0.7/0.3 權重在 0.1–0.9 之間完全不影響標籤，已驗證。）

固定條件：0 件→低；有死亡事故或 ≥4 件→極高；1 件→中；2–3 件→高。

本實驗只改「標準跑掉」的部分：
- train_y111 的標籤（111 年）改用固定條件
- 「前一年度風險等級」特徵（hist_recent_risk_level）也改用固定條件：影響 train_y110（用 109 年）與 train_y112（用 111 年）
- train_y110、train_y112、test_y113 的標籤不變；test_y113 的所有欄位完全不變 → 113 年成績可直接比較

模型：RF 分類器（實驗0 參數，argmax 與「照訓練比例切」）、HGB-Poisson＋照訓練比例切（實驗11 最佳流程；
事故件數本身不變，只有切的比例與特徵改變）。特徵：原特徵（29）與 ＋路網＋周邊設施（44）。3 個隨機種子。
只看 113 年（CV 的驗證年份 111 的答案本身被修正，兩邊 CV 不可比）。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗14_固定事故數分級_修正標籤標準/實驗14.py"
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
from ml.risk_model import (CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FEATURE_COLUMNS,  # noqa: E402
                           FeaturePreprocessor, check_label_overlap, load_training_table)
from ml.train_models import fit_candidate, predict_proba_candidate  # noqa: E402

_s = importlib.util.spec_from_file_location("rf3", HERE.parent / "實驗3_兩年標籤_無洩漏評估_vs單年標籤" / "random_forest.py")
rf3 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(rf3)
SEEDS = (42, 52, 62)
HGB = dict(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
F = ROOT / "ml" / "features"

acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False,
                  usecols=["發生年度", "accident_id", "nearest_osmid", "matched", "是否死亡事故"])
acc = acc[acc["matched"] == True]  # noqa: E712
STAT = acc.groupby(["發生年度", "nearest_osmid"]).agg(n=("accident_id", "nunique"), dead=("是否死亡事故", "sum"))


def fixed_level(year: int, osmids: pd.Series) -> np.ndarray:
    s = STAT.loc[year].reindex(osmids.to_numpy()).fillna(0)
    n, dead = s["n"].to_numpy(), s["dead"].to_numpy()
    return np.select([n == 0, (dead > 0) | (n >= 4), n == 1], [0, 3, 1], 2)


def count(year: int, osmids: pd.Series) -> np.ndarray:
    return STAT.loc[year]["n"].reindex(osmids.to_numpy()).fillna(0).to_numpy(float)


def make_fixed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for w, g in df.groupby("window"):
        y = int(g["label_year"].iloc[0])
        out.loc[g.index, "risk_level"] = fixed_level(y, g["osmid"])
        out.loc[g.index, "hist_recent_risk_level"] = fixed_level(y - 1, g["osmid"])
    return out


def checks(orig: pd.DataFrame, fixed: pd.DataFrame) -> dict:
    info = {}
    for w in sorted(orig["window"].unique()):
        a, b = orig[orig["window"] == w], fixed[fixed["window"] == w]
        info[w] = {"標籤改變": int((a["risk_level"] != b["risk_level"]).sum()),
                   "前一年等級改變": int((a["hist_recent_risk_level"] != b["hist_recent_risk_level"]).sum())}
    t_o, t_f = orig[orig["window"] == "test_y113"], fixed[fixed["window"] == "test_y113"]
    assert t_o.equals(t_f), "test_y113 不應有任何改變"
    assert info["train_y110"]["標籤改變"] == 0 and info["train_y112"]["標籤改變"] == 0
    return info


def prop_cut(score, props):
    rank = score.argsort(kind="stable").argsort(kind="stable") / len(score)
    c = np.cumsum(props)
    return np.select([rank < c[0], rank < c[1], rank < c[2]], [0, 1, 2], 3)


def metrics(y, pred):
    return {"macro_f1": float(f1_score(y, pred, average="macro")),
            **{f"recall_{k}": float(v) for k, v in enumerate(recall_score(y, pred, average=None, labels=[0, 1, 2, 3]))}}


def agg(rows):
    return {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}


def run(df: pd.DataFrame) -> dict:
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    tr, te = df[df["split"] == "train"], df[df["split"] == "test"]
    check_label_overlap(tr, te)
    props = np.bincount(tr["risk_level"].astype(int), minlength=4) / len(tr)
    y = te["risk_level"].to_numpy(int)
    x_tr, x_te = tr[feats].astype(float), te[feats].astype(float)
    p = FeaturePreprocessor(feats, [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats], [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats]).fit(x_tr)
    n_tr = np.concatenate([count(int(yy), g["osmid"]) for yy, g in [(g["label_year"].iloc[0], g) for _, g in tr.groupby("window", sort=False)]])
    tr_sorted = pd.concat([g for _, g in tr.groupby("window", sort=False)])
    rf_arg, rf_cut, pois = [], [], []
    for s in SEEDS:
        model, pre = fit_candidate(rf3.SPEC, rf3.PARAMS, rf3.IMBALANCE_STRATEGY, x_tr, tr["risk_level"].to_numpy(int), feats, random_state=s)
        proba = predict_proba_candidate(model, pre, x_te)
        rf_arg.append(metrics(y, proba.argmax(axis=1)))
        rf_cut.append(metrics(y, prop_cut(proba @ np.arange(4), props)))
        mu = HistGradientBoostingRegressor(random_state=s, **HGB).fit(p.transform(tr_sorted[feats].astype(float)), n_tr).predict(p.transform(x_te))
        pois.append(metrics(y, prop_cut(mu, props)))
    return {"n_features": len(feats), "train_props": [float(v) for v in props],
            "RF argmax": agg(rf_arg), "RF 照比例切": agg(rf_cut), "HGB-Poisson 照比例切": agg(pois)}


results = {"protocol": {"seeds": list(SEEDS), "rule": "0件→低；死亡或≥4件→極高；1件→中；2–3件→高"}}
for name, table in [("原特徵（29）", "intersection_features_ml.csv"), ("＋路網＋周邊設施（44）", "intersection_features_ml_net_poi.csv")]:
    orig = load_training_table(F / table).reset_index(drop=True)
    for w, g in orig.groupby("window"):          # 確認原標籤在 110、112、113 年就等於固定條件
        same = (fixed_level(int(g["label_year"].iloc[0]), g["osmid"]) == g["risk_level"].to_numpy()).mean()
        print(f"  {w}: 原標籤與固定條件一致 {same:.1%}")
    fixed = make_fixed(orig)
    info = checks(orig, fixed)
    print(f"[{name}] 改動：{info}")
    results[name] = {"改動": info, "原標籤": run(orig), "固定條件": run(fixed)}
    for k in ["RF argmax", "RF 照比例切", "HGB-Poisson 照比例切"]:
        a, b = results[name]["原標籤"][k], results[name]["固定條件"][k]
        print(f"   {k:18} 原 {a['macro_f1'][0]:.4f} → 固定 {b['macro_f1'][0]:.4f} ({b['macro_f1'][0] - a['macro_f1'][0]:+.4f}) | 極高 Recall {a['recall_3'][0]:.3f} → {b['recall_3'][0]:.3f}")

results["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "實驗14結果.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("結果已存到", (HERE / "結果" / "實驗14結果.json").relative_to(ROOT))
