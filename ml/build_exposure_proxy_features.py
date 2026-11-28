"""交通暴露量代理特徵：用「所有車種」的事故（不只機車事故）

背景：原始資料 data/raw/raw_*.csv 含所有事故（汽車、大型車、行人、自行車…），但清洗流程只保留「有機車當事人」的事故。
一個路口的汽車、行人事故多，代表車流與人流多 → 可當「交通暴露量」的替代指標（老師建議四；拿不到流量資料時的常用做法）。

做法（與 data/build_clean.py、data/aggregate_accidents.py 相同的規則）
- 事故分群：當事人序號 == 1 為一件事故的起點
- 事故座標：當事人序號 1 那列的座標；歸戶到最近的「真正路口」（osm_intersections_real.csv），100 m 內才算
- 每件事故標記：有無機車（C01–C05）、汽車（A、B）、大型車（A）、行人（H01）、自行車類（F）

特徵（每個時間窗只用該窗的「特徵年份」：label 年的前 1–3 年、且 ≥109，與既有歷史特徵相同 → 不含答案年份）
  xp_all_rate        全部事故（任何車種）年均件數
  xp_nonmoto_rate    沒有機車的事故年均件數
  xp_car_rate        有汽車（A、B）的事故年均件數
  xp_large_rate      有大型車（A）的事故年均件數
  xp_ped_rate        有行人（H01）的事故年均件數
  xp_bike_rate       有自行車類（F）的事故年均件數
  xp_moto_share      機車事故 ÷ 全部事故（歷史沒有任何事故時為空值，由前處理補值）

輸出：ml/features/exposure_proxy_features.csv（osmid × window）
用法（專案根目錄）：.venv/bin/python ml/build_exposure_proxy_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
EARTH_R, RADIUS = 6_371_000, 100
WINDOWS = {"train_y110": 110, "train_y111": 111, "train_y112": 112, "test_y113": 113}
FEATURE_YEARS = range(109, 113)


def accidents_of_year(y: int) -> pd.DataFrame:
    r = pd.read_csv(ROOT / f"data/raw/raw_{y}.csv", encoding="utf-8-sig", low_memory=False)
    r["grp"] = (r["當事人序號"] == 1).cumsum()
    v = r["車種"].astype(str)
    r["moto"] = v.str.match(r"C0[1-5]")
    r["car"] = v.str.match(r"[AB]\d")
    r["large"] = v.str.match(r"A\d")
    r["ped"] = v.eq("H01")
    r["bike"] = v.str.match(r"F\d")
    flags = r.groupby("grp")[["moto", "car", "large", "ped", "bike"]].any()
    first = r.sort_values("當事人序號").drop_duplicates("grp").set_index("grp")[["座標-X", "座標-Y"]]
    a = flags.join(first)
    a = a.dropna(subset=["座標-X", "座標-Y"])
    a = a[a["座標-Y"].between(20, 27) & a["座標-X"].between(118, 123)]
    a["year"] = y
    return a.reset_index()


def main():
    real = pd.read_csv(ROOT / "data/osm_intersections_real.csv")
    tree = BallTree(np.radians(real[["y", "x"]].values), metric="haversine")
    acc = pd.concat([accidents_of_year(y) for y in FEATURE_YEARS], ignore_index=True)
    dist, idx = tree.query(np.radians(acc[["座標-Y", "座標-X"]].values), k=1)
    acc["osmid"] = real.iloc[idx.ravel()]["osmid"].values
    acc = acc[dist.ravel() * EARTH_R <= RADIUS]
    acc["all"] = True
    acc["nonmoto"] = ~acc["moto"]
    cols = ["all", "nonmoto", "moto", "car", "large", "ped", "bike"]
    per_year = acc.groupby(["year", "osmid"])[cols].sum()
    print("各年歸戶事故數：")
    print(per_year.groupby("year").sum())

    osmids = real["osmid"].to_numpy()
    rows = []
    for w, L in WINDOWS.items():
        yrs = [y for y in range(L - 3, L) if y >= 109]
        tot = sum(per_year.loc[y].reindex(osmids).fillna(0) for y in yrs)
        f = pd.DataFrame({"osmid": osmids, "window": w})
        for c in ["all", "nonmoto", "car", "large", "ped", "bike"]:
            f[f"xp_{c}_rate"] = tot[c].to_numpy() / len(yrs)
        f["xp_moto_share"] = np.where(tot["all"].to_numpy() > 0, tot["moto"].to_numpy() / np.maximum(tot["all"].to_numpy(), 1), np.nan)
        f["_moto_count_check"] = tot["moto"].to_numpy()
        rows.append(f)
    out = pd.concat(rows, ignore_index=True)
    path = ROOT / "ml/features/exposure_proxy_features.csv"
    out.to_csv(path, index=False)
    print("已存", path.relative_to(ROOT), out.shape)


if __name__ == "__main__":
    main()
