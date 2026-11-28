"""分析5：用現行模型重做 SHAP 特徵重要性

模型：XGBoost Poisson（64 特徵，參數同 ml/route/04_平台雛形資料.py），修正分組資料，
110–112 年訓練、在 113 年測試窗（10,393 路口）計算 TreeSHAP（pred_contribs，對數尺度），種子 42／52／62 平均。
重要性＝平均 |SHAP|。只讀資料，不改任何既有檔案。
用法（專案根目錄）：.venv/bin/python "ml/experiments/分析5_SHAP特徵重要性_現行模型/SHAP重要性.py"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "結果"
for p in [ROOT, ROOT / "ml/experiments", ROOT / "ml/experiments/實驗24_修正事故分組後重跑_試跑"]:
    sys.path.insert(0, str(p))
from _teacher_common import FeaturePreprocessor, split  # noqa: E402
from 修正資料 import load_fixed  # noqa: E402
from ml.risk_model import FEATURE_LABELS  # noqa: E402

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
GROUPS = ["歷史機車事故", "全車種事故（交通暴露代理）", "事故細節與空間密度", "道路、路網與周邊設施"]


def group(f):
    if f.startswith("hist_") or f == "feature_year_count":
        return GROUPS[0]
    if f.startswith("xp_"):
        return GROUPS[1]
    if f.startswith(("rc_", "dt_", "sp_")):
        return GROUPS[2]
    if f.startswith(("net_", "poi_")) or f in {"road_class_rank", "lanes_max", "edge_len_mean", "street_count", "is_signalized"}:
        return GROUPS[3]
    raise KeyError(f)


df, FEATS, CONT, CAT = load_fixed()
FD = ROOT / "ml/features/修正分組"
df = (df.merge(pd.read_csv(FD / "exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"])
        .merge(pd.read_csv(FD / "accident_detail_features.csv")[["osmid", "window"] + ABC], on=["osmid", "window"]))
F64 = FEATS + XP + ABC
assert len(F64) == 64 and all(f in LABELS for f in F64)
tr, te = split(df, ["train_y110", "train_y111", "train_y112"], "test_y113")
p = FeaturePreprocessor(F64, CONT + XP + ABC, CAT).fit(tr[F64].astype(float))
Xtr, Xte = p.transform(tr[F64].astype(float)), p.transform(te[F64].astype(float))

imp, dev = [], []
for seed in [42, 52, 62]:
    m = xgb.XGBRegressor(random_state=seed, **XGB).fit(Xtr, tr["n_acc"])
    c = m.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)
    # 檢查：SHAP 加總＝模型的對數預測
    assert np.allclose(c.sum(1), np.log(m.predict(Xte)), atol=1e-3)
    imp.append(np.abs(c[:, :-1]).mean(0))
    mu, y = m.predict(Xte), te["n_acc"].to_numpy()
    dev.append(float(2 * np.mean(np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu))))
imp = np.mean(imp, 0)
res = (pd.DataFrame({"feature": F64, "label": [LABELS[f] for f in F64], "group": [group(f) for f in F64], "mean_abs_shap": imp})
         .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
res["share"] = res["mean_abs_shap"] / res["mean_abs_shap"].sum()
res.insert(0, "rank", np.arange(1, len(res) + 1))
res.to_csv(OUT / "SHAP重要性_64特徵.csv", index=False, encoding="utf-8-sig")
grp = res.groupby("group")["share"].sum().reindex(GROUPS)
json.dump({"模型": "XGBoost Poisson 64 特徵，修正分組資料，110–112 訓練、113 測試窗",
           "種子": [42, 52, 62], "113_deviance_各種子": [round(d, 4) for d in dev],
           "各類別佔比": grp.round(4).to_dict(),
           "前10名": res.head(10)[["rank", "label", "group", "mean_abs_shap", "share"]].round(4).to_dict("records")},
          open(OUT / "摘要.json", "w"), ensure_ascii=False, indent=1)

# ---- 圖 ----
font_manager.fontManager.addfont("/System/Library/Fonts/STHeiti Medium.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname="/System/Library/Fonts/STHeiti Medium.ttc").get_name()
COL = dict(zip(GROUPS, ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
top = res.head(15).iloc[::-1]
fig = plt.figure(figsize=(10, 8.2), dpi=200, facecolor="white")
ax = fig.add_axes([0.36, 0.30, 0.58, 0.60])
ax.barh(top["label"], top["mean_abs_shap"], color=[COL[g] for g in top["group"]], height=0.62, edgecolor="white", linewidth=1.5)
for y, (v, s) in enumerate(zip(top["mean_abs_shap"], top["share"])):
    ax.text(v + top["mean_abs_shap"].max() * 0.01, y, f"{v:.3f}（{s:.0%}）", va="center", fontsize=9, color=INK2)
ax.set_xlim(0, top["mean_abs_shap"].max() * 1.22)
ax.set_xlabel("平均 |SHAP|（對數尺度：對期望事故數的影響）", color=INK2, fontsize=9.5)
ax.tick_params(colors=INK2, labelsize=10, length=0)
ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
fig.text(0.02, 0.965, "哪些特徵最影響路口的預測事故數（前 15 名）", fontsize=15, color=INK, weight="bold")
fig.text(0.02, 0.935, "XGBoost Poisson（64 特徵），修正資料，110–112 年訓練、113 年 10,393 個路口，3 個種子平均", fontsize=9.5, color=INK2)
# 下方：各類別佔比（單一堆疊條）
ax2 = fig.add_axes([0.36, 0.08, 0.58, 0.07])
left = 0
for g in GROUPS:
    ax2.barh(0, grp[g], left=left, color=COL[g], edgecolor="white", linewidth=2, height=0.8)
    if grp[g] > 0.06:
        ax2.text(left + grp[g] / 2, 0, f"{grp[g]:.0%}", ha="center", va="center", color="white", fontsize=10, weight="bold")
    left += grp[g]
ax2.set_xlim(0, 1); ax2.axis("off")
fig.text(0.02, 0.115, "64 個特徵依類別加總", fontsize=10.5, color=INK, weight="bold")
handles = [plt.Rectangle((0, 0), 1, 1, color=COL[g]) for g in GROUPS]
fig.legend(handles, [f"{g} {grp[g]:.0%}" for g in GROUPS], loc="lower left", bbox_to_anchor=(0.34, 0.165), ncol=2, frameon=False, fontsize=9.5, labelcolor=INK2, handlelength=1.1)
fig.savefig(OUT / "SHAP重要性.png", facecolor="white")
print(res.head(15)[["rank", "label", "group", "mean_abs_shap", "share"]].to_string())
print(grp.round(3)); print("deviance", dev)
