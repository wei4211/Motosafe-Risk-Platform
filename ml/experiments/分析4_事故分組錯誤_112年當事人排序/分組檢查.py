"""分析4：事故分組錯誤（112 年當事人排序）

發現：資料組 build_clean.py 用「當事人序號==1 就是新事故的開始」把原始檔一列一列分成事故，
這要求同一件事故的當事人照 1、2、3… 順序排在一起。112 年原始檔有約 1 萬件事故的當事人順序是 2、1（序號 2 排在 1 前面），
於是被拆錯：序號 2 被併到上一件事故、本件只剩 1 個當事人。其他年份也有少量同樣情形。
改法：用「發生月、日、時、分、肇事地點」分組（同時同地重複每年只有 2–22 筆）。
檢查：新分組後，>99.9% 的事故當事人序號剛好是 1..n。

本程式只讀取資料；修正後的事故檔另存新檔，不覆蓋官方檔：
  data/修正分組/accidents_with_intersection_修正分組.csv
後續流程（機車事故定義、取序號最小的機車列座標、100 m 歸戶）與 data/build_clean.py、aggregate_accidents.py 相同。

用法（專案根目錄）：.venv/bin/python "ml/experiments/分析4_事故分組錯誤_112年當事人排序/分組檢查.py"
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
YEARS = [109, 110, 111, 112, 113]
KEY = ["發生月", "發生日", "發生時-Hours", "發生分", "肇事地點"]
is_moto = lambda s: s.astype(str).str.match(r"C0[1-5]")  # noqa: E731

real = pd.read_csv(ROOT / "data/osm_intersections_real.csv")
tree = BallTree(np.radians(real[["y", "x"]].values), metric="haversine")
res, rows = {"分組檢查": {}, "機車事故數": {}, "路口標籤": {}}, []

for y in YEARS:
    r = pd.read_csv(ROOT / f"data/raw/raw_{y}.csv", encoding="utf-8-sig", low_memory=False)
    s = r["當事人序號"]
    old = (s == 1).cumsum()
    new = r.groupby(KEY, sort=False).ngroup()
    x, yy = pd.to_numeric(r["座標-X"], errors="coerce"), pd.to_numeric(r["座標-Y"], errors="coerce")
    sp = pd.DataFrame({"g": old, "x": x, "y": yy}).groupby("g").agg(lambda v: v.max() - v.min())
    far = int((np.hypot(sp.x * 101000, sp.y * 111000) > 200).sum())
    ok = lambda g: int(r.groupby(g)["當事人序號"].apply(lambda v: sorted(v) == list(range(1, len(v) + 1))).sum())  # noqa: E731
    res["分組檢查"][y] = {
        "序號1的列數（應等於事故數）": int((s == 1).sum()),
        "序號排在上一列序號+1之後以外的列（順序錯亂）": int(((s >= 2) & (s.shift() != s - 1)).sum()),
        "舊分組：事故數": int(old.nunique()), "舊分組：只有1個當事人": int((r.groupby(old).size() == 1).sum()),
        "舊分組：同一事故內座標相差>200m": far, "舊分組：序號剛好1..n": ok(old),
        "新分組：事故數": int(new.nunique()), "新分組：只有1個當事人": int((r.groupby(new).size() == 1).sum()),
        "新分組：序號剛好1..n": ok(new)}
    # 新分組後照原流程：任一當事人為機車 → 取序號最小的機車列
    r["grp"] = new
    moto = is_moto(r["車種"])
    sub = r[moto].sort_values("當事人序號").drop_duplicates("grp").copy()
    dead = (pd.to_numeric(r["死亡人數"], errors="coerce").fillna(0) + pd.to_numeric(r["2-30日死亡人數"], errors="coerce").fillna(0))
    sub["是否死亡事故"] = (sub["grp"].map(dead.groupby(r["grp"]).max()) > 0).astype(int)
    sub["座標-X"], sub["座標-Y"] = pd.to_numeric(sub["座標-X"], errors="coerce"), pd.to_numeric(sub["座標-Y"], errors="coerce")
    sub = sub.dropna(subset=["座標-X", "座標-Y"])
    sub = sub[sub["座標-Y"].between(20, 27) & sub["座標-X"].between(118, 123)]
    d, i = tree.query(np.radians(sub[["座標-Y", "座標-X"]].values), k=1)
    sub["nearest_osmid"], sub["dist_m"] = real["osmid"].values[i.ravel()], d.ravel() * 6_371_000
    sub["matched"] = sub["dist_m"] <= 100
    sub["accident_id"] = f"{y}-" + sub["grp"].astype(str).str.zfill(6)
    sub["發生年度"] = y
    rows.append(sub[["發生年度", "accident_id"] + KEY + ["當事人序號", "車種", "座標-X", "座標-Y", "是否死亡事故", "nearest_osmid", "dist_m", "matched"]])

new_acc = pd.concat(rows, ignore_index=True)
out = ROOT / "data/修正分組"
out.mkdir(exist_ok=True)
new_acc.to_csv(out / "accidents_with_intersection_修正分組.csv", index=False, encoding="utf-8-sig")

off = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False,
                  usecols=["發生年度", "accident_id", "nearest_osmid", "matched", "是否死亡事故"])
level = lambda n, dd: np.select([n == 0, (dd > 0) | (n >= 4), n == 1], [0, 3, 1], 2)  # noqa: E731
names = ["低", "中", "高", "極高"]
for y in YEARS:
    a, b = off[off["發生年度"] == y], new_acc[new_acc["發生年度"] == y]
    res["機車事故數"][y] = {"官方": int(len(a)), "修正分組": int(len(b)),
                       "官方_100m內": int(a["matched"].sum()), "修正_100m內": int(b["matched"].sum()),
                       "官方_死亡事故": int(a["是否死亡事故"].sum()), "修正_死亡事故": int(b["是否死亡事故"].sum())}
    st = lambda t: t[t["matched"] == True].groupby("nearest_osmid").agg(n=("accident_id", "nunique"), dd=("是否死亡事故", "sum")).reindex(real["osmid"]).fillna(0)  # noqa: E712,E731
    sa, sb = st(a), st(b)
    la, lb = level(sa.n.values, sa.dd.values), level(sb.n.values, sb.dd.values)
    res["路口標籤"][y] = {"等級改變的路口": int((la != lb).sum()), "改變比例": round(float((la != lb).mean()), 4),
                      "官方各級": {names[k]: int((la == k).sum()) for k in range(4)},
                      "修正各級": {names[k]: int((lb == k).sum()) for k in range(4)},
                      "事故數改變的路口": int((sa.n.values != sb.n.values).sum())}

print(json.dumps(res, ensure_ascii=False, indent=1))
(HERE / "結果" / "分組檢查.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
