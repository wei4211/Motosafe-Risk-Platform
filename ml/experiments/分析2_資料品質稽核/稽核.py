"""分析2：歷史事故資料品質稽核（老師研究框架第 1 步「歷史事故與資料品質稽核」）

逐年量化目前發現的資料問題，輸出 結果/稽核結果.json，報告見 README.md。
只讀取資料、不修改任何檔案。

檢查項目
1. 原始檔概況：每年列數、事故數、欄位差異、座標缺漏或超出臺灣範圍
2. 事故分群異常：只有 1 個當事人、但碰撞型態是「車與車」的事故（112 年異常）
3. 官方事故檔能否重現：官方 data/accidents_with_intersection.csv vs 用目前程式重跑（data/with108/accidents_with_intersection_全部重跑.csv）
4. 路口歸戶：100 m 內配對成功率、距離分布
5. 標籤標準：原標籤（平分三等份）vs 固定事故數分級，每年中風險比例與不一致路口數
6. 重複紀錄：同時、同地點的事故

用法（專案根目錄）：.venv/bin/python "ml/experiments/分析2_資料品質稽核/稽核.py"
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from _teacher_common import fixed_level  # noqa: E402
from ml.risk_model import load_training_table  # noqa: E402

YEARS = [108, 109, 110, 111, 112, 113]
res: dict = {}

# 1、2、6 原始檔
raw_info, single, dup = {}, {}, {}
base_cols = None
for y in YEARS:
    r = pd.read_csv(ROOT / f"data/raw/raw_{y}.csv", encoding="utf-8-sig", low_memory=False)
    cols = set(r.columns)
    base_cols = base_cols or set(pd.read_csv(ROOT / "data/raw/raw_112.csv", nrows=1, encoding="utf-8-sig").columns)
    r["grp"] = (r["當事人序號"] == 1).cumsum()
    first = r[r["當事人序號"] == 1]
    x, yy = pd.to_numeric(first["座標-X"], errors="coerce"), pd.to_numeric(first["座標-Y"], errors="coerce")
    bad = x.isna() | yy.isna() | ~x.between(118, 123) | ~yy.between(20, 27)
    moto = r["車種"].astype(str).str.match(r"C0[1-5]")
    g = r.assign(moto=moto).groupby("grp").agg(moto=("moto", "any"), n=("moto", "size"))
    t = pd.to_numeric(first.set_index("grp")["事故類型及型態"], errors="coerce") if "事故類型及型態" in first else pd.Series(np.nan, index=first["grp"])
    s1 = g[(g["n"] == 1)].index
    raw_info[y] = {"列數": int(len(r)), "事故數": int(r["grp"].nunique()), "機車事故數（任一當事人為機車）": int(g["moto"].sum()),
                   "座標缺漏或超出範圍": int(bad.sum()),
                   "缺少的欄位（相對112年）": sorted(base_cols - cols), "多出的欄位": sorted(cols - base_cols)}
    single[y] = {"只有1個當事人的事故": int(len(s1)),
                 "其中非機車": int((~g.loc[s1, "moto"]).sum()),
                 "其中碰撞型態為車與車（代碼10–19）": int(t.reindex(s1).between(10, 19).sum())}
    key = ["發生月", "發生日", "發生時-Hours", "發生分", "肇事地點"]
    dup[y] = int(first.duplicated([k for k in key if k in first], keep=False).sum())
res["1 原始檔概況"] = raw_info
res["2 只有1個當事人的事故"] = single
res["6 同時同地重複的事故（序號1列）"] = dup

# 3 官方檔能否重現
off = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False)
rerun_path = ROOT / "data/with108/accidents_with_intersection_全部重跑.csv"
if rerun_path.exists():
    re_ = pd.read_csv(rerun_path, low_memory=False)
    comp = {}
    cols = ["發生月", "發生日", "發生時-Hours", "發生分", "座標-X", "座標-Y", "nearest_osmid", "matched"]
    for y in range(109, 114):
        a = off[off["發生年度"] == y].set_index("accident_id")
        b = re_[re_["發生年度"] == y].set_index("accident_id")
        common = a.index.intersection(b.index)
        diff = pd.Series(False, index=common)
        for c in cols:
            va, vb = a.loc[common, c], b.loc[common, c]
            if c.startswith("座標"):
                diff |= ~np.isclose(pd.to_numeric(va, errors="coerce"), pd.to_numeric(vb, errors="coerce"), equal_nan=True)
            else:
                diff |= va.astype(str).values != vb.astype(str).values
        comp[y] = {"官方事故數": int(len(a)), "重跑事故數": int(len(b)), "只在官方": int(len(a.index.difference(b.index))),
                   "只在重跑": int(len(b.index.difference(a.index))), "編號相同但內容不同": int(diff.sum()),
                   "官方歸戶成功": int(a["matched"].astype(str).eq("True").sum()), "重跑歸戶成功": int(b["matched"].astype(str).eq("True").sum())}
    res["3 官方檔 vs 重跑"] = comp

# 4 路口歸戶
off["dist_m"] = pd.to_numeric(off["dist_m"], errors="coerce")
res["4 路口歸戶"] = {int(y): {"事故數": int(len(g)), "100m內成功率": float(g["matched"].astype(str).eq("True").mean()),
                          "距離中位數m": float(g["dist_m"].median()), "距離90分位m": float(g["dist_m"].quantile(.9)),
                          "超過100m（未使用）": int((g["dist_m"] > 100).sum())}
                     for y, g in off.groupby("發生年度")}

# 5 標籤標準
df = load_training_table(ROOT / "ml/features/intersection_features_ml.csv")
lab = {}
for w, g in df.groupby("window"):
    yv = int(g["label_year"].iloc[0])
    fx = fixed_level(yv, g["osmid"])
    lab[f"{yv} 年（{w}）"] = {"原標籤 中風險比例": float((g["risk_level"] == 1).mean()), "固定分級 中風險比例": float((fx == 1).mean()),
                           "原標籤與固定分級不同的路口": int((fx != g["risk_level"].to_numpy()).sum())}
res["5 標籤標準"] = lab

res["ran_at"] = datetime.now().isoformat(timespec="seconds")
(HERE / "結果").mkdir(exist_ok=True)
(HERE / "結果" / "稽核結果.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
for k, v in res.items():
    print(f"\n== {k}")
    if isinstance(v, dict):
        for kk, vv in v.items():
            print(" ", kk, vv)
