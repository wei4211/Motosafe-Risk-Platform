"""事故紀錄細節特徵（實驗22）：從既有事故檔中「還沒用到」的欄位做特徵

來源：data/accidents_with_intersection.csv（官方機車事故檔，與標籤同一份）
每個時間窗只用該窗的特徵年份：label 年的前 1–3 年、且 ≥109（與既有歷史特徵相同，不含答案年份）。

A 近期性（最近一個特徵年 = label 年 − 1）
  rc_last6m_count     最近一年 7–12 月的事故數
  rc_last3m_count     最近一年 10–12 月的事故數
  rc_last6m_share     最近一年中，下半年事故所占比例（最近一年無事故 → 空值）
B 位置與碰撞型態（只看歸戶到本路口的事故；歷史無事故 → 比例為空值）
  dt_inside_share     事故位置為「交岔路口內」的比例
  dt_core20_rate      距路口 20 m 內的事故年均數
  dt_mean_dist        事故與路口的平均距離
  dt_multi_moto_share 兩部以上機車的事故比例
  dt_type17/16/12/13/15_share  事故類型及型態代碼 17、16、12、13、15 的比例（合計約 87%；代碼意義依警政署事故調查表，這裡只用代碼）
C 空間密度（用事故座標，所有機車事故都算，包括配對到其他路口或 100 m 外沒配對到的）
  sp_r150_rate        路口 150 m 內機車事故年均數
  sp_r300_rate        路口 300 m 內機車事故年均數
  sp_r300_minus_own   300 m 內、但不屬於本路口的事故年均數

輸出：ml/features/accident_detail_features.csv（osmid × window）
用法（專案根目錄）：.venv/bin/python ml/build_accident_detail_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
EARTH_R = 6_371_000
WINDOWS = {"train_y110": 110, "train_y111": 111, "train_y112": 112, "test_y113": 113}
TYPES = [17, 16, 12, 13, 15]


def main():
    acc = pd.read_csv(ROOT / "data/accidents_with_intersection.csv", low_memory=False)
    acc = acc.drop_duplicates("accident_id")
    acc["year"] = acc["發生年度"].astype(int)
    acc["month"] = pd.to_numeric(acc["發生月"], errors="coerce")
    acc["type"] = pd.to_numeric(acc["事故類型及型態"], errors="coerce")
    acc["inside"] = acc["事故位置_文字"].eq("交岔路口內")
    acc["multi"] = pd.to_numeric(acc["機車當事人數"], errors="coerce").fillna(1) >= 2
    acc = acc.dropna(subset=["座標-X", "座標-Y"])
    m = acc[acc["matched"] == True].copy()  # noqa: E712

    real = pd.read_csv(ROOT / "data/osm_intersections_real.csv")
    osmids = real["osmid"].to_numpy()
    rows = []
    for w, L in WINDOWS.items():
        yrs = [y for y in range(L - 3, L) if y >= 109]
        T = len(yrs)
        f = pd.DataFrame({"osmid": osmids, "window": w})
        g = m[m["year"].isin(yrs)].groupby("nearest_osmid")
        n_own = g.size().reindex(osmids).fillna(0).to_numpy()

        # A 近期性
        last = m[m["year"] == L - 1].groupby("nearest_osmid")
        n_last = last.size().reindex(osmids).fillna(0).to_numpy()
        h6 = m[(m["year"] == L - 1) & (m["month"] >= 7)].groupby("nearest_osmid").size().reindex(osmids).fillna(0).to_numpy()
        h3 = m[(m["year"] == L - 1) & (m["month"] >= 10)].groupby("nearest_osmid").size().reindex(osmids).fillna(0).to_numpy()
        f["rc_last6m_count"], f["rc_last3m_count"] = h6, h3
        f["rc_last6m_share"] = np.where(n_last > 0, h6 / np.maximum(n_last, 1), np.nan)

        # B 位置與型態
        def share(col_mask):
            s = m[m["year"].isin(yrs) & col_mask].groupby("nearest_osmid").size().reindex(osmids).fillna(0).to_numpy()
            return np.where(n_own > 0, s / np.maximum(n_own, 1), np.nan)
        f["dt_inside_share"] = share(m["inside"])
        f["dt_multi_moto_share"] = share(m["multi"])
        for t in TYPES:
            f[f"dt_type{t}_share"] = share(m["type"] == t)
        core = m[m["year"].isin(yrs) & (m["dist_m"] <= 20)].groupby("nearest_osmid").size().reindex(osmids).fillna(0).to_numpy()
        f["dt_core20_rate"] = core / T
        f["dt_mean_dist"] = g["dist_m"].mean().reindex(osmids).to_numpy()

        # C 空間密度（所有機車事故，含未配對）
        a = acc[acc["year"].isin(yrs)]
        tree = BallTree(np.radians(a[["座標-Y", "座標-X"]].values), metric="haversine")
        q = np.radians(real[["y", "x"]].values)
        c150 = tree.query_radius(q, r=150 / EARTH_R, count_only=True)
        c300 = tree.query_radius(q, r=300 / EARTH_R, count_only=True)
        f["sp_r150_rate"] = c150 / T
        f["sp_r300_rate"] = c300 / T
        f["sp_r300_minus_own"] = np.maximum(c300 - n_own, 0) / T
        f["_n_own_check"] = n_own
        rows.append(f)
        print(f"{w}: 特徵年份 {yrs}，有歷史事故路口 {(n_own > 0).sum()}")
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(ROOT / "ml/features/accident_detail_features.csv", index=False)
    print("已存 ml/features/accident_detail_features.csv", out.shape)


if __name__ == "__main__":
    main()
