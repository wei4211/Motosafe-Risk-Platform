"""實驗26：正式版——用 110–113 年的答案訓練，預測 114 年（明年）的路口與路段風險（修正分組資料）

和之前的回測不同：之前都用 110–112 年答案訓練、預測已經發生的 113 年，用來評估；
正式版把 113 年的答案也拿來訓練，預測還沒有答案的 114 年，平台上顯示的就是「明年」的風險。
114 年的事故檔只記錄第 1 個當事人，不完整，所以 114 年只當「要預測的年份」，不拿來當特徵或答案。

時間窗（每個窗都只用答案年之前最多 3 年的資料當特徵）
  訓練：train_y110（特徵 109）、train_y111（109–110）、train_y112（109–111）、test_y113（110–112）
  預測：pred_y114（特徵 111–113）
模型與參數完全沿用：
  路口：XGBoost Poisson＋64 特徵（路線規劃用）、HGB-Poisson＋44、RF＋44（平台三級提醒用，同 ml/route/01）
  路段：XGBoost Poisson（歷史年均、周圍 300 m 事故密度、長度、道路等級、車道、單行道）
正確性檢查
  1. 新特徵表中原本 4 個窗的數值，必須與 ml/features/修正分組/ 完全相同（只多一個 pred_y114 窗）
  2. 用同一份程式「110–112 訓練、預測 113」，結果必須與 ml/route/輸出_修正分組/ 的路口、路段預測完全相同
輸出：ml/features/修正分組_114/（特徵表）、ml/route/輸出_正式版114/（路口風險_114.csv、路段風險_114.csv、摘要.json）

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗26_正式版_預測114年/01_正式版預測.py"
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.neighbors import KDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
import _teacher_common as T  # noqa: E402
from _teacher_common import HGB_POISSON, SEEDS, FeaturePreprocessor, rf3, split  # noqa: E402

DD = ROOT / "data/修正分組"
F_OLD = ROOT / "ml/features/修正分組"
FD = ROOT / "ml/features/修正分組_114"
OUT = ROOT / "ml/route/輸出_正式版114"
OLD_OUT = ROOT / "ml/route/輸出_修正分組"
FD.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
TRAIN = ["train_y110", "train_y111", "train_y112", "test_y113"]
PRED = "pred_y114"
NEW_GROUP = "r.groupby(['發生月', '發生日', '發生時-Hours', '發生分', '肇事地點'], sort=False).ngroup() + 1"
XGB = dict(objective="count:poisson", n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=5,
           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist", n_jobs=-1)
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
ABC = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share", "dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share",
       "dt_type17_share", "dt_type16_share", "dt_type12_share", "dt_type13_share", "dt_type15_share", "sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]


def run_patched(script: str, repl):
    src = (ROOT / script).read_text(encoding="utf-8")
    for a, b in repl:
        assert src.count(a) == 1, (script, a)
        src = src.replace(a, b)
    exec(compile(src, script, "exec"), {"__name__": "__main__", "__file__": str(ROOT / script)})


# ================= 1. 特徵表（多一個 pred_y114 窗） =================
sys.argv = ["build_ml_features.py", "--data-dir", str(DD), "--output", str(FD / "intersection_features_ml.csv")]
run_patched("ml/build_ml_features.py", [
    ('*FEATURE_COLUMNS, "risk_level"', '*[c for c in FEATURE_COLUMNS if c in df.columns], "risk_level"'),
    ('            ("test_y113", [110, 111, 112], [113], "test"),\n        ]',
     '            ("test_y113", [110, 111, 112], [113], "test"),\n            ("pred_y114", [111, 112, 113], [114], "predict"),\n        ]')])
base = pd.read_csv(FD / "intersection_features_ml.csv", encoding="utf-8-sig")
full = (base.merge(pd.read_csv(ROOT / "ml/features/network_features.csv"), on="osmid", how="left", validate="m:1")
            .merge(pd.read_csv(ROOT / "ml/features/poi_features.csv"), on="osmid", how="left", validate="m:1"))
full.to_csv(FD / "intersection_features_ml_net_poi.csv", index=False, encoding="utf-8-sig")
WIN = '    WINDOWS = {"train_y110": 110, "train_y111": 111, "train_y112": 112, "test_y113": 113}'
WIN2 = 'WINDOWS = {"train_y110": 110, "train_y111": 111, "train_y112": 112, "test_y113": 113}'
run_patched("ml/build_exposure_proxy_features.py", [
    ('r["grp"] = (r["當事人序號"] == 1).cumsum()', 'r["grp"] = ' + NEW_GROUP),
    (WIN2, WIN2[:-1] + ', "pred_y114": 114}'),
    ("FEATURE_YEARS = range(109, 113)", "FEATURE_YEARS = range(109, 114)"),
    ('ROOT / "ml/features/exposure_proxy_features.csv"', 'ROOT / "ml/features/修正分組_114/exposure_proxy_features.csv"')])
run_patched("ml/build_accident_detail_features.py", [
    (WIN2, WIN2[:-1] + ', "pred_y114": 114}'),
    ('ROOT / "data/accidents_with_intersection.csv"', 'ROOT / "data/修正分組/accidents_with_intersection.csv"'),
    ('out.to_csv(ROOT / "ml/features/accident_detail_features.csv"', 'out.to_csv(ROOT / "ml/features/修正分組_114/accident_detail_features.csv"')])

# 檢查 1：原本 4 個窗不變
for f in ["intersection_features_ml_net_poi.csv", "exposure_proxy_features.csv", "accident_detail_features.csv"]:
    a = pd.read_csv(FD / f, encoding="utf-8-sig")
    b = pd.read_csv(F_OLD / f, encoding="utf-8-sig")
    a4 = a[a["window"] != PRED].reset_index(drop=True)
    pd.testing.assert_frame_equal(a4[b.columns], b, rtol=1e-9, atol=1e-9, check_dtype=False)
    assert (a["window"] == PRED).sum() == 10393, f
print("檢查 1 通過：原本 4 個窗的特徵完全不變，只多 pred_y114（10,393 個路口）")

# ================= 2. 路口模型 =================
acc = pd.read_csv(DD / "accidents_with_intersection.csv", low_memory=False)
m_acc = acc[acc["matched"] == True]  # noqa: E712
T.STAT = m_acc.groupby(["發生年度", "nearest_osmid"]).agg(n=("accident_id", "nunique"), dead=("是否死亡事故", "sum"))
df = T.load_training_table(FD / "intersection_features_ml_net_poi.csv").reset_index(drop=True)
for w, g in df.groupby("window"):
    y = int(g["label_year"].iloc[0])
    df.loc[g.index, "hist_recent_risk_level"] = T.fixed_level(y - 1, g["osmid"])
    if w == PRED:
        df.loc[g.index, ["risk_level", "n_acc"]] = 0  # 114 年還沒有答案
    else:
        df.loc[g.index, "risk_level"] = T.fixed_level(y, g["osmid"])
        df.loc[g.index, "n_acc"] = T.year_stat(y, g["osmid"])["n"].to_numpy()
df["risk_level"] = df["risk_level"].astype(int)
FEATS = [c for c in T.FEATURE_COLUMNS if c in df.columns]
assert len(FEATS) == 44
CONT = [c for c in T.CONTINUOUS_FEATURE_COLUMNS if c in FEATS]
CAT = [c for c in T.CATEGORICAL_FEATURE_COLUMNS if c in FEATS]
df = (df.merge(pd.read_csv(FD / "exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"], validate="one_to_one")
        .merge(pd.read_csv(FD / "accident_detail_features.csv")[["osmid", "window"] + ABC], on=["osmid", "window"], validate="one_to_one"))
F64 = FEATS + XP + ABC
df.to_pickle(OUT / "_路口資料.pkl")  # 給 02_平台資料.py 用


def node_models(trw, evw):
    tr, te = split(df, trw, evw)
    out = pd.DataFrame({"osmid": te["osmid"].to_numpy(), "歷史年均": te["hist_acc_rate_per_year"].to_numpy()})
    p64 = FeaturePreprocessor(F64, CONT + XP + ABC, CAT).fit(tr[F64].astype(float))
    out["XGB64"] = np.mean([xgb.XGBRegressor(random_state=s, **XGB).fit(p64.transform(tr[F64].astype(float)), tr["n_acc"]).predict(p64.transform(te[F64].astype(float))) for s in SEEDS], axis=0)
    p44 = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
    out["HGB44"] = np.mean([HistGradientBoostingRegressor(random_state=s, **HGB_POISSON).fit(p44.transform(tr[FEATS].astype(float)), tr["n_acc"]).predict(p44.transform(te[FEATS].astype(float))) for s in SEEDS], axis=0)
    cls_mean = tr.groupby("risk_level")["n_acc"].mean().reindex(range(4)).to_numpy()
    P = rf3.PARAMS
    pr = np.mean([RandomForestClassifier(n_estimators=P["n_estimators"], max_depth=P["max_depth"], min_samples_leaf=P["min_samples_leaf"],
                                         min_samples_split=P["min_samples_split"], max_features=P["max_features"], class_weight="balanced",
                                         random_state=s, n_jobs=-1).fit(p44.transform(tr[FEATS].astype(float)), tr["risk_level"]).predict_proba(p44.transform(te[FEATS].astype(float))) for s in SEEDS], axis=0)
    out["RF44"] = pr @ cls_mean
    out["RF44_level"] = pr.argmax(1)
    return out, tr, te


# 檢查 2a：回測 113 與 ml/route/輸出_修正分組 相同
chk, _, _ = node_models(TRAIN[:3], "test_y113")
old = pd.read_csv(OLD_OUT / "路口風險_113.csv")
for c in ["XGB64", "HGB44", "RF44", "RF44_level", "歷史年均"]:
    assert np.allclose(chk[c].to_numpy(float), old[c].to_numpy(float), rtol=1e-6, atol=1e-6), c
print("檢查 2a 通過：回測 113 年的路口預測與 ml/route/輸出_修正分組 完全相同")

node, tr_n, te_n = node_models(TRAIN, PRED)
node.to_csv(OUT / "路口風險_114.csv", index=False)

# ================= 3. 路段模型（同 ml/route/01 的路段特徵） =================
LAT0, LON0 = 25.05, 121.55
KX, KY = 111320 * np.cos(np.radians(LAT0)), 110540
xy = lambda lon, lat: np.column_stack([(np.asarray(lon) - LON0) * KX, (np.asarray(lat) - LAT0) * KY])  # noqa: E731
seg = pd.read_csv(OLD_OUT / "路段.csv")
EY = pd.read_csv(OLD_OUT / "路段事故_逐年.csv").set_index(["year", "seg_id"])["n"]
a2 = acc.drop_duplicates("accident_id").dropna(subset=["座標-X", "座標-Y"]).copy()
a2["year"] = a2["發生年度"].astype(int)
all_xy = xy(a2["座標-X"], a2["座標-Y"])
mid = seg["geometry"].astype(str).map(lambda g: np.array([[float(a), float(b)] for a, b in re.findall(r"([\d.]+) ([\d.]+)", g)]).mean(0))
mid_xy = xy(np.stack(mid)[:, 0], np.stack(mid)[:, 1])
ids = seg["seg_id"].to_numpy()
rows = []
for w, L in {"train_y110": 110, "train_y111": 111, "train_y112": 112, "test_y113": 113, PRED: 114}.items():
    yrs = [y for y in range(L - 3, L) if y >= 109]
    K = sum(EY.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), y), ids])).fillna(0).to_numpy() for y in yrs)
    dens = KDTree(all_xy[a2["year"].isin(yrs).to_numpy()]).query_radius(mid_xy, r=300, count_only=True) / len(yrs)
    rows.append(pd.DataFrame({"seg_id": ids, "window": w, "hist_rate": K / len(yrs), "dens300": dens,
                              "log_len": np.log(seg["length"].clip(lower=5)), "class_rank": seg["class_rank"],
                              "lanes_n": seg["lanes_n"], "oneway_b": seg["oneway_b"],
                              "n": EY.reindex(pd.MultiIndex.from_arrays([np.full(len(ids), L), ids])).fillna(0).to_numpy()}))
E = pd.concat(rows, ignore_index=True)
EF = ["hist_rate", "dens300", "log_len", "class_rank", "lanes_n", "oneway_b"]


def edge_xgb(trw, evw):
    tr, ev = E[E["window"].isin(trw)], E[E["window"] == evw]
    p = FeaturePreprocessor(EF, EF, []).fit(tr[EF].astype(float))
    mu = np.mean([xgb.XGBRegressor(random_state=s, **XGB).fit(p.transform(tr[EF].astype(float)), tr["n"].to_numpy(float)).predict(p.transform(ev[EF].astype(float))) for s in SEEDS], axis=0)
    return pd.DataFrame({"seg_id": ev["seg_id"].to_numpy(), "歷史年均": ev["hist_rate"].to_numpy(), "XGB": mu.astype(float)})


chk = edge_xgb(TRAIN[:3], "test_y113")
old = pd.read_csv(OLD_OUT / "路段風險_113.csv")
assert np.allclose(chk["XGB"], old["XGB"], rtol=1e-6, atol=1e-6) and np.allclose(chk["歷史年均"], old["歷史年均"])
print("檢查 2b 通過：回測 113 年的路段預測與 ml/route/輸出_修正分組 完全相同")
edge = edge_xgb(TRAIN, PRED)
edge.to_csv(OUT / "路段風險_114.csv", index=False)

# ================= 4. 摘要 =================
lv3 = node["RF44_level"].map({0: 0, 1: 1, 2: 1, 3: 2})
n113 = df[df["window"] == "test_y113"].set_index("osmid")["n_acc"]
summary = {
    "訓練": TRAIN, "預測": PRED, "路口數": int(len(node)), "路段數": int(len(edge)),
    "路口：預測 114 年總事故數（XGB64）": round(float(node["XGB64"].sum()), 1),
    "路口：113 年實際總事故數（100 m 內）": int(n113.sum()),
    "路段：預測 114 年總事故數（XGB）": round(float(edge["XGB"].sum()), 1),
    "路段：113 年實際總事故數": int(EY.loc[113].sum()),
    "平台三級提醒比例（低／注意／危險）": {k: round(float(v), 3) for k, v in lv3.value_counts(normalize=True).sort_index().items()},
    "XGB64 與 113 年實際的 Spearman": round(float(pd.Series(node.set_index("osmid")["XGB64"]).corr(n113, method="spearman")), 3),
    "預測最高的 10 個路口（osmid、XGB64）": node.nlargest(10, "XGB64")[["osmid", "XGB64"]].round(2).values.tolist(),
}
print(json.dumps(summary, ensure_ascii=False, indent=1))
(OUT / "摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(HERE / "結果" / "摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
