"""從 OpenStreetMap 設施點算「路口周邊設施密度」特徵，輸出 ml/features/poi_features.csv（每個路口一列）。

資料：data/external/OSM設施/osm_poi_taipei.json（Overpass 查詢，範圍臺北市，OSM 資料時間 2026-11-25）。
設施只來自 OSM，沒有任何事故或標籤資訊，所以不會造成標籤洩漏。
特徵不隨年份改變（同一路口在所有時間窗的值相同）。限制：OSM 是現在的設施，不是 109–113 年當時的。

每個設施只歸入一個類別（依下列順序判斷），再數「路口方圓 R 公尺內」有幾個：
  poi_subway_300   捷運出入口＋捷運站（300 m）
  poi_bus_stop_200 公車站（200 m）
  poi_school_300   學校＋幼兒園＋大學＋學院（300 m）
  poi_market_300   市場（300 m）
  poi_medical_300  診所＋醫院（300 m）
  poi_shop_200     便利商店＋超市＋購物中心＋百貨公司（200 m）
  poi_food_200     餐廳＋速食＋咖啡店＋酒吧（200 m）
  poi_parking_200  停車場＋加油站（200 m）
  poi_total_200    以上全部設施（200 m）
距離用球面大圓距離（haversine，地球半徑 6,371,000 m）。

用法（專案根目錄）：  python ml/build_poi_features.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
POI_JSON = ROOT / "data" / "external" / "OSM設施" / "osm_poi_taipei.json"
OUT = ROOT / "ml" / "features" / "poi_features.csv"
EARTH_R = 6_371_000.0

CATEGORIES = [  # (欄位前綴, 半徑 m, 判斷函式)
    ("poi_subway", 300, lambda t: t.get("railway") == "subway_entrance" or t.get("station") == "subway"),
    ("poi_bus_stop", 200, lambda t: t.get("highway") == "bus_stop"),
    ("poi_school", 300, lambda t: t.get("amenity") in {"school", "kindergarten", "university", "college"}),
    ("poi_market", 300, lambda t: t.get("amenity") == "marketplace"),
    ("poi_medical", 300, lambda t: t.get("amenity") in {"clinic", "hospital"}),
    ("poi_shop", 200, lambda t: t.get("shop") in {"convenience", "supermarket", "mall", "department_store"}),
    ("poi_food", 200, lambda t: t.get("amenity") in {"restaurant", "fast_food", "cafe", "bar", "pub"}),
    ("poi_parking", 200, lambda t: t.get("amenity") in {"parking", "fuel"}),
]
TOTAL_RADIUS = 200


def load_pois() -> pd.DataFrame:
    rows = []
    for e in json.loads(POI_JSON.read_text(encoding="utf-8"))["elements"]:
        t = e.get("tags", {})
        lat, lon = (e["lat"], e["lon"]) if "lat" in e else (e.get("center", {}).get("lat"), e.get("center", {}).get("lon"))
        if lat is None:
            continue
        cat = next((name for name, _, rule in CATEGORIES if rule(t)), None)
        if cat is not None:
            rows.append((e["type"], e["id"], cat, lat, lon))
    return pd.DataFrame(rows, columns=["osm_type", "osm_id", "cat", "lat", "lon"]).drop_duplicates(["osm_type", "osm_id"])


def count_within(tree: BallTree, pts_rad: np.ndarray, radius_m: float) -> np.ndarray:
    return tree.query_radius(pts_rad, r=radius_m / EARTH_R, count_only=True).astype(int)


def main() -> pd.DataFrame:
    nodes = pd.read_csv(ROOT / "data" / "osm_intersections_real.csv", usecols=["osmid", "y", "x"])
    pts = np.radians(nodes[["y", "x"]].to_numpy(float))
    pois = load_pois()
    out = pd.DataFrame({"osmid": nodes["osmid"]})
    for name, radius, _ in CATEGORIES:
        sub = pois[pois["cat"] == name]
        tree = BallTree(np.radians(sub[["lat", "lon"]].to_numpy(float)), metric="haversine")
        out[f"{name}_{radius}"] = count_within(tree, pts, radius)
    tree_all = BallTree(np.radians(pois[["lat", "lon"]].to_numpy(float)), metric="haversine")
    out[f"poi_total_{TOTAL_RADIUS}"] = count_within(tree_all, pts, TOTAL_RADIUS)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"設施點 {len(pois):,} 個（各類：{pois['cat'].value_counts().to_dict()}）")
    print(f"輸出 {OUT.relative_to(ROOT)}：{len(out):,} 個路口 × {out.shape[1] - 1} 個特徵")
    return out


if __name__ == "__main__":
    main()
