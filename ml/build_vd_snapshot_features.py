"""車流量特徵（臺北市 VD 一個時間點的快照）

資料（data/external/VD/）
- 臺北市VD即時資料_2024-11-14_1646.xml：臺北市資料大平臺「車輛偵測器(VD)資料」的免費即時檔
  （https://tcgbusfs.blob.core.windows.net/blobtisv/GetVDDATA.xml）。此檔自 2024-11-14 起停止更新，
  所以只有「2024-11-14（四）16:46 前 5 分鐘」一個時間點。每個偵測器、每個車道有 Volume（總量）、
  Svolume、Mvolume、Lvolume（小型車／機車／大型車，依臺北市 VD 欄位慣例）。
- 臺北市車輛偵測器歷史資料2024-03-13.CSV：TDX 下載的 VD 位置（VDID、經緯度、道路等級）。

做法
- 每個偵測器把所有車道加總（總量、機車量、大型車量），扣掉快速道路（RoadClass＝市區快速道路／國道）上的偵測器，
  因為高架道路的車流與地面路口無關。全為 0 的偵測器視為故障、排除。
- 每個路口找 300 m 內最近的偵測器，取它的流量；300 m 內沒有偵測器 → 空值（由前處理補中位數），另給一欄「附近有無偵測器」。
- 是靜態特徵（四個時間窗都相同）。2024 年的資料晚於部分訓練年份，與 OSM 設施（2026 年）相同，視為路口固有的車流特性；報告需註明。

輸出：ml/features/vd_snapshot_features.csv（osmid）
用法（專案根目錄）：.venv/bin/python ml/build_vd_snapshot_features.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
VD = ROOT / "data/external/VD"
EARTH_R, RADIUS = 6_371_000, 300


def parse_live(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8")
    rows = []
    for dev in re.findall(r"<VDDevice>(.*?)</VDDevice>", text):
        did = re.search(r"<DeviceID>(.*?)</DeviceID>", dev).group(1)
        tot = {k: 0.0 for k in ["Volume", "Svolume", "Mvolume", "Lvolume"]}
        for lane in re.findall(r"<LaneData>(.*?)</LaneData>", dev):
            for k in tot:
                m = re.search(fr"<{k}>(.*?)</{k}>", lane)
                v = float(m.group(1)) if m else 0.0
                tot[k] += max(v, 0.0)
        rows.append({"VDID": did, **tot})
    return pd.DataFrame(rows).groupby("VDID", as_index=False).sum()


def main():
    live = parse_live(VD / "臺北市VD即時資料_2024-11-14_1646.xml")
    loc = pd.read_csv(VD / "臺北市車輛偵測器歷史資料2024-03-13.CSV", encoding="utf-8-sig")
    loc = loc[loc["CountyName"] == "臺北市"].drop_duplicates("VDID")[["VDID", "PositionLat", "PositionLon", "RoadClass"]]
    d = live.merge(loc, on="VDID", how="inner")
    print(f"即時檔偵測器 {len(live)}，有位置 {len(d)}")
    d = d[~d["RoadClass"].isin(["市區快速道路", "國道"])]
    print(f"排除快速道路後 {len(d)}")
    d = d[d["Volume"] > 0]
    print(f"排除流量為 0（疑似故障）後 {len(d)}")

    real = pd.read_csv(ROOT / "data/osm_intersections_real.csv")
    tree = BallTree(np.radians(d[["PositionLat", "PositionLon"]].values), metric="haversine")
    dist, idx = tree.query(np.radians(real[["y", "x"]].values), k=1)
    dist = dist.ravel() * EARTH_R
    near = dist <= RADIUS
    pick = d.iloc[idx.ravel()].reset_index(drop=True)
    out = pd.DataFrame({
        "osmid": real["osmid"].to_numpy(),
        "vd_has_nearby": near.astype(int),
        "vd_dist_m": np.where(near, dist, np.nan),
        "vd_volume_5min": np.where(near, pick["Volume"], np.nan),
        "vd_moto_volume_5min": np.where(near, pick["Mvolume"], np.nan),
        "vd_large_volume_5min": np.where(near, pick["Lvolume"], np.nan),
        "vd_moto_share": np.where(near, pick["Mvolume"] / pick["Volume"], np.nan),
    })
    print(f"路口 {RADIUS} m 內有偵測器：{near.mean():.1%}（{near.sum()} / {len(near)}）")
    print(out.describe().round(2).to_string())
    out.to_csv(ROOT / "ml/features/vd_snapshot_features.csv", index=False)
    print("已存 ml/features/vd_snapshot_features.csv")


if __name__ == "__main__":
    main()
