"""研究框架第 7 步：可解釋的網頁平台（雛形）— 匯出網頁要用的資料

內容
- 路網（與 route_core 相同：排除快速道路與公車專用道、最大強連通部分）：節點座標、有向邊（時間、風險）
- 路口：期望事故數（XGB64）、平台顯示的三級提醒（由 RF 基準版本的四級合併：低｜中＋高→注意｜極高→危險）
- 路口解釋：XGBoost 內建 TreeSHAP（pred_contribs），列出「讓風險變高」最多的 3 個因素與「讓風險變低」最多的 1 個因素
  （模型：XGB64，110–112 年資料訓練、預測 113 年；種子 42）

輸出：ml/route/輸出/platform_data.json
用法（專案根目錄）：.venv/bin/python ml/route/04_平台雛形資料.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "ml/experiments"))
sys.path.insert(0, str(ROOT))
from route_core import RoadNetwork  # noqa: E402
from _teacher_common import FeaturePreprocessor, load_data, split  # noqa: E402
from ml.risk_model import FEATURE_LABELS  # noqa: E402

OUT = HERE / "輸出"
XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
ABC = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share", "dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share",
       "dt_type17_share", "dt_type16_share", "dt_type12_share", "dt_type13_share", "dt_type15_share", "sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
LABELS = {**FEATURE_LABELS,
          "xp_all_rate": "全部車種年均事故數", "xp_car_rate": "汽車相關年均事故數", "xp_large_rate": "大型車相關年均事故數",
          "xp_ped_rate": "行人相關年均事故數", "xp_bike_rate": "自行車相關年均事故數",
          "rc_last6m_count": "去年下半年事故數", "rc_last3m_count": "去年最後一季事故數", "rc_last6m_share": "去年下半年事故比例",
          "dt_inside_share": "發生在路口內的比例", "dt_core20_rate": "20公尺內年均事故數", "dt_mean_dist": "事故離路口平均距離",
          "dt_multi_moto_share": "多部機車事故比例", "dt_type17_share": "碰撞型態17比例", "dt_type16_share": "碰撞型態16比例",
          "dt_type12_share": "碰撞型態12比例", "dt_type13_share": "碰撞型態13比例", "dt_type15_share": "碰撞型態15比例",
          "sp_r150_rate": "周圍150公尺年均事故數", "sp_r300_rate": "周圍300公尺年均事故數", "sp_r300_minus_own": "周圍300公尺（不含本路口）年均事故數"}

# ---- 路口模型與 SHAP ----
df, FEATS, CONT, CAT = load_data()
df = (df.merge(pd.read_csv(ROOT / "ml/features/exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"])
        .merge(pd.read_csv(ROOT / "ml/features/accident_detail_features.csv")[["osmid", "window"] + ABC], on=["osmid", "window"]))
F64 = FEATS + XP + ABC
missing = [f for f in F64 if f not in LABELS]
assert not missing, missing
tr, te = split(df, ["train_y110", "train_y111", "train_y112"], "test_y113")
p = FeaturePreprocessor(F64, CONT + XP + ABC, CAT).fit(tr[F64].astype(float))
m = xgb.XGBRegressor(random_state=42, **XGB).fit(p.transform(tr[F64].astype(float)), tr["n_acc"])
X_te = p.transform(te[F64].astype(float))
contrib = m.get_booster().predict(xgb.DMatrix(X_te), pred_contribs=True)[:, :-1]
raw = te[F64].to_numpy(float)


def fmt(v):
    if np.isnan(v):
        return "無資料"
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.2f}"


explain = {}
for i, o in enumerate(te["osmid"].to_numpy()):
    c = contrib[i]
    up = [j for j in np.argsort(-c)[:3] if c[j] > 0]
    down = [j for j in np.argsort(c)[:1] if c[j] < 0]
    explain[int(o)] = [[LABELS[F64[j]], fmt(raw[i, j]), 1] for j in up] + [[LABELS[F64[j]], fmt(raw[i, j]), -1] for j in down]

# ---- 風險、等級 ----
node = pd.read_csv(OUT / "路口風險_113.csv").set_index("osmid")
seg = pd.read_csv(OUT / "路段風險_113.csv").set_index("seg_id")
level3 = node["RF44_level"].map({0: 0, 1: 1, 2: 1, 3: 2})
net = RoadNetwork(node["XGB64"], seg["XGB"])
keep = np.zeros(net.n, bool)
keep[net.keep_nodes] = True
new_id = -np.ones(net.n, int)
new_id[net.keep_nodes] = np.arange(len(net.keep_nodes))
nodes = net.nodes.iloc[net.keep_nodes]
osm = nodes["osmid"].to_numpy()
real = net.is_real[net.keep_nodes]
mu = pd.Series(osm).map(node["XGB64"]).to_numpy()
lv = pd.Series(osm).map(level3).to_numpy()
data = {
    "note": "XGB64（路口）＋XGBoost Poisson（路段）以 110–112 年資料預測 113 年；三級提醒由 RF 基準版本四級合併",
    "nodes": {"lat": np.round(nodes["y"].to_numpy(), 5).tolist(), "lon": np.round(nodes["x"].to_numpy(), 5).tolist(),
              "osmid": [int(x) for x in osm], "real": real.astype(int).tolist(),
              "mu": [None if np.isnan(x) else round(float(x), 2) for x in mu],
              "lv": [None if pd.isna(x) else int(x) for x in lv]},
    "edges": {"u": new_id[net.ui].tolist(), "v": new_id[net.vi].tolist(),
              "t": np.round(net.time, 1).tolist(), "r": np.round(net.risk, 3).tolist(), "len": np.round(net.length, 0).astype(int).tolist()},
    "explain": {str(k): v for k, v in explain.items()},
}
(OUT / "platform_data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("節點", len(osm), "真正路口", int(real.sum()), "有向邊", len(net.ui), "大小 KB", round((OUT / "platform_data.json").stat().st_size / 1024))
print("三級比例", pd.Series(lv).value_counts(normalize=True).round(3).to_dict())
print("範例解釋", list(explain.items())[:2])
