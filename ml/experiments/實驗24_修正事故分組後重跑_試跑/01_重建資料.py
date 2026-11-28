"""實驗24 步驟1：用修正後的事故分組（分析4）重建整條資料流程（試跑，不覆蓋官方檔）

和原流程唯一的差別：把「當事人序號==1 就是新事故」改成「發生月、日、時、分、肇事地點相同就是同一件事故」。
其他步驟都直接使用原本的程式：
  data/build_clean.py 的欄位與代碼對照 → data/aggregate_accidents.py 的歸戶方式（同樣邏輯在此重寫，只改輸出位置）
  ml/build_ml_features.py（--data-dir、--output 指到新資料夾）
  路網位置（network_features）與周邊設施（poi_features）只看道路與地點，不受事故影響，直接沿用
  ml/build_exposure_proxy_features.py、ml/build_accident_detail_features.py：讀入原始碼，只替換分組方式與輸入輸出路徑後執行

輸出
  data/修正分組/clean_moto_accidents.csv、accidents_with_intersection.csv（另有 osm 檔的連結）
  ml/features/修正分組/intersection_features_ml.csv、intersection_features_ml_net_poi.csv、
                       exposure_proxy_features.csv、accident_detail_features.csv
用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗24_修正事故分組後重跑_試跑/01_重建資料.py"
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))
import build_clean as bc  # noqa: E402

DD = ROOT / "data/修正分組"
FD = ROOT / "ml/features/修正分組"
DD.mkdir(exist_ok=True)
FD.mkdir(parents=True, exist_ok=True)
KEY = ["發生月", "發生日", "發生時-Hours", "發生分", "肇事地點"]
NEW_GROUP = "r.groupby(['發生月', '發生日', '發生時-Hours', '發生分', '肇事地點'], sort=False).ngroup() + 1"

# ---- ① 清洗（同 build_clean.main，只改分組） ----
rows = []
for y in bc.YEARS:
    r = pd.read_csv(ROOT / f"data/raw/raw_{y}.csv", encoding="utf-8-sig", low_memory=False)
    if "光線" not in r.columns:
        r["光線"] = np.nan
    for c in bc.KEEP:
        if c not in r.columns:
            r[c] = np.nan
    r["grp"] = eval(NEW_GROUP)
    moto_grps = set(r.loc[bc.is_moto(r["車種"]), "grp"])
    sub = r[r["grp"].isin(moto_grps)].copy()
    sub["accident_id"] = str(y) + "-" + sub["grp"].astype(str).str.zfill(6)
    sub["當事人為機車"] = bc.is_moto(sub["車種"]).astype(int)
    sub = sub[sub["當事人為機車"] == 1]
    rows.append(sub[bc.KEEP + ["accident_id", "當事人為機車"]])
    print(f"raw_{y}: 機車事故 {len(moto_grps)}")
df = pd.concat(rows, ignore_index=True)
df["西元年"] = df["發生年度"].astype(int) + 1911
df["死亡總數"] = pd.to_numeric(df["死亡人數"], errors="coerce").fillna(0) + pd.to_numeric(df["2-30日死亡人數"], errors="coerce").fillna(0)
df["是否死亡事故"] = (df["死亡總數"] > 0).astype(int)
for code, txt in bc.PAIRS.items():
    df[txt] = df[code].astype(str).map(bc.CODE_MAPS[code])
df.to_csv(DD / "clean_moto_accidents.csv", index=False, encoding="utf-8-sig")

# ---- ④ 歸戶（同 aggregate_accidents.py） ----
real = pd.read_csv(ROOT / "data/osm_intersections_real.csv")
acc = df.sort_values("當事人序號").drop_duplicates("accident_id", keep="first").copy()
agg = df.groupby("accident_id").agg(機車當事人數=("當事人為機車", "sum"), 受傷人數=("受傷人數", "max")).reset_index()
acc = acc.drop(columns=["受傷人數"]).merge(agg, on="accident_id", how="left")
acc = acc.dropna(subset=["座標-X", "座標-Y"])
acc = acc[acc["座標-Y"].between(20, 27) & acc["座標-X"].between(118, 123)]
tree = BallTree(np.radians(real[["y", "x"]].values), metric="haversine")
dist, idx = tree.query(np.radians(acc[["座標-Y", "座標-X"]].values), k=1)
acc["nearest_osmid"] = real.iloc[idx.flatten()]["osmid"].values
acc["dist_m"] = dist.flatten() * 6_371_000
acc["matched"] = acc["dist_m"] <= 100
acc.to_csv(DD / "accidents_with_intersection.csv", index=False, encoding="utf-8-sig")
print("事故數", len(acc), "100 m 內", int(acc["matched"].sum()))
print(acc.groupby("發生年度")["matched"].agg(["size", "sum"]))
for f in ["osm_intersections_real.csv", "osm_roads.csv"]:
    if not (DD / f).exists():
        os.symlink(Path("..") / f, DD / f)  # 相對路徑，換電腦也能用

def run_patched(script: str, repl: list[tuple[str, str]]):
    src = (ROOT / script).read_text(encoding="utf-8")
    for a, b in repl:
        assert a in src, (script, a)
        src = src.replace(a, b)
    g = {"__name__": "__main__", "__file__": str(ROOT / script)}
    exec(compile(src, script, "exec"), g)


# build_ml_features.py 第 280 行會取 risk_model 的全部特徵名（後來的實驗又加了很多），這裡只取此表實際有的欄位。
# 正確性：用同一份修補後的程式跑官方資料，結果必須和 ml/features/intersection_features_ml.csv 完全相同（只容許 1e-9 的浮點誤差）。
PATCH = [("*FEATURE_COLUMNS, \"risk_level\"", "*[c for c in FEATURE_COLUMNS if c in df.columns], \"risk_level\"")]


def build_ml(data_dir, out):
    sys.argv = ["build_ml_features.py", "--data-dir", str(data_dir), "--output", str(out)]
    run_patched("ml/build_ml_features.py", PATCH)


import tempfile
with tempfile.TemporaryDirectory() as t:
    build_ml(ROOT / "data", Path(t) / "check.csv")
    a = pd.read_csv(Path(t) / "check.csv", encoding="utf-8-sig")
    b = pd.read_csv(ROOT / "ml/features/intersection_features_ml.csv", encoding="utf-8-sig")
    pd.testing.assert_frame_equal(a, b, rtol=1e-9, atol=1e-9)  # 只容許浮點誤差
    print("檢查通過：修補後的程式可完全重現官方特徵表")
# ---- ⑥ 特徵表 ----
build_ml(DD, FD / "intersection_features_ml.csv")
base = pd.read_csv(FD / "intersection_features_ml.csv", encoding="utf-8-sig")
net = pd.read_csv(ROOT / "ml/features/network_features.csv")
poi = pd.read_csv(ROOT / "ml/features/poi_features.csv")
full = base.merge(net, on="osmid", how="left", validate="m:1").merge(poi, on="osmid", how="left", validate="m:1")
assert len(full) == len(base) and not full[[c for c in full.columns if c not in base.columns]].isna().any().any()
full.to_csv(FD / "intersection_features_ml_net_poi.csv", index=False, encoding="utf-8-sig")
print("intersection_features_ml_net_poi.csv", full.shape)


# ---- 全車種事故（實驗20）、事故細節（實驗22）特徵：替換分組與路徑後執行原程式 ----
run_patched("ml/build_exposure_proxy_features.py",
            [('r["grp"] = (r["當事人序號"] == 1).cumsum()', 'r["grp"] = ' + NEW_GROUP),
             ('ROOT / "ml/features/exposure_proxy_features.csv"', 'ROOT / "ml/features/修正分組/exposure_proxy_features.csv"')])
run_patched("ml/build_accident_detail_features.py",
            [('ROOT / "data/accidents_with_intersection.csv"', 'ROOT / "data/修正分組/accidents_with_intersection.csv"'),
             ('ROOT / "ml/features/accident_detail_features.csv"', 'ROOT / "ml/features/修正分組/accident_detail_features.csv"')])
print("完成")
