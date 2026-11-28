"""路口所在「里」的人口特徵，輸出 ml/features/pop_features.csv（每個路口一列）。

資料
- 里界：data/external/村里界/villages-10t.json（npm 套件 taiwan-atlas@2021.9.20，衍生自內政部村里界圖，TopoJSON，經緯度）
- 人口：data/external/各里人口/各里人口按年齡_{110,111,112起}.csv（臺北市民政局，data.gov.tw #136896，Big5）
  取 110、111、112 年 12 月「性別=計」的各里人口，三年平均（109 年無資料；人口逐年變化小）。
人口資料不含事故或標籤資訊，不會造成標籤洩漏；特徵不隨年份改變。

輸出欄位
  pop_density_village   所在里的人口密度（人／平方公里）
  pop_share_0_14        所在里 0–14 歲人口比例
  pop_share_65plus      所在里 65 歲以上人口比例

路口 → 里：點在多邊形內（matplotlib.path，含內洞）；落在所有里界外的少數路口（河岸、邊界）改用最近的里中心。
面積：以里內平均緯度做等距圓柱投影後用鞋帶公式計算（臺北市範圍小，誤差可忽略）。

用法（專案根目錄）：  python ml/build_pop_features.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"
OUT = ROOT / "ml" / "features" / "pop_features.csv"
EARTH_R_KM = 6371.0088


def decode_topojson_villages(path: Path) -> list[dict]:
    topo = json.loads(path.read_text(encoding="utf-8"))
    sx, sy = topo["transform"]["scale"]
    tx, ty = topo["transform"]["translate"]
    arcs = []
    for arc in topo["arcs"]:                       # 量化座標以差分儲存 → 累加後還原經緯度
        a = np.cumsum(np.asarray(arc, dtype=float), axis=0)
        arcs.append(np.column_stack([a[:, 0] * sx + tx, a[:, 1] * sy + ty]))

    def ring(idx_list):
        pts = []
        for i in idx_list:
            a = arcs[i] if i >= 0 else arcs[~i][::-1]   # 負號代表反向
            pts.append(a if not pts else a[1:])         # 相鄰弧共用端點，去掉重複
        return np.vstack(pts)

    out = []
    for g in topo["objects"]["villages"]["geometries"]:
        p = g.get("properties", {})
        if not str(p.get("VILLCODE", "")).startswith("63000"):
            continue
        polys = [g["arcs"]] if g["type"] == "Polygon" else g["arcs"]   # MultiPolygon → 多個 Polygon
        out.append({"code": int(p["VILLCODE"]), "town": p["TOWNNAME"], "name": p["VILLNAME"],
                    "polys": [[ring(r) for r in poly] for poly in polys]})
    return out


def ring_area_km2(xy: np.ndarray) -> float:
    lat0 = np.radians(xy[:, 1].mean())
    x = np.radians(xy[:, 0]) * np.cos(lat0) * EARTH_R_KM
    y = np.radians(xy[:, 1]) * EARTH_R_KM
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def village_population() -> pd.DataFrame:
    frames = []
    for f in ["各里人口按年齡_110.csv", "各里人口按年齡_111.csv", "各里人口按年齡_112起.csv"]:
        d = pd.read_csv(EXT / "各里人口" / f, encoding="cp950")
        d = d[(d["性別"] == "計") & (d["月份"] == 12) & (d["年份"].isin([110, 111, 112])) & (d["區域代碼"].astype(str).str.len() == 11)]
        frames.append(d)
    d = pd.concat(frames)
    age = lambda lo, hi: [f"{a}歲數量" for a in range(lo, hi + 1)]
    d["p0_14"] = d[age(0, 14)].sum(axis=1)
    d["p65"] = d[age(65, 99)].sum(axis=1) + d["100歲以上"]
    assert (d[age(0, 99)].sum(axis=1) + d["100歲以上"] == d["總計"]).all(), "年齡加總不等於總計"
    g = d.groupby("區域代碼")[["總計", "p0_14", "p65"]].mean()
    assert d.groupby("區域代碼")["年份"].nunique().eq(3).all(), "有里缺少某年資料"
    return g


def main() -> pd.DataFrame:
    vills = decode_topojson_villages(EXT / "村里界" / "villages-10t.json")
    pop = village_population()
    vcodes = {v["code"] for v in vills}
    assert vcodes == set(pop.index), f"里代碼不一致：界 {len(vcodes)}、人口 {len(pop)}"

    for v in vills:   # 面積 = 外環 − 內洞
        v["area_km2"] = sum(ring_area_km2(rings[0]) - sum(ring_area_km2(h) for h in rings[1:]) for rings in v["polys"])
        v["centroid"] = np.vstack([r[0] for r in v["polys"]]).mean(axis=0)

    nodes = pd.read_csv(ROOT / "data" / "osm_intersections_real.csv", usecols=["osmid", "y", "x"])
    pts = nodes[["x", "y"]].to_numpy(float)
    assign = np.full(len(pts), -1, dtype=np.int64)
    for v in vills:
        inside = np.zeros(len(pts), dtype=bool)
        for rings in v["polys"]:
            m = MplPath(rings[0]).contains_points(pts)
            for h in rings[1:]:
                m &= ~MplPath(h).contains_points(pts)
            inside |= m
        assert not (inside & (assign >= 0)).any(), f"{v['name']} 與其他里重疊"
        assign[inside] = v["code"]
    outside = assign < 0
    cents = np.array([v["centroid"] for v in vills])
    codes = np.array([v["code"] for v in vills])
    for i in np.where(outside)[0]:
        d2 = ((cents[:, 0] - pts[i, 0]) * np.cos(np.radians(25.05))) ** 2 + (cents[:, 1] - pts[i, 1]) ** 2
        assign[i] = codes[np.argmin(d2)]

    area = pd.Series({v["code"]: v["area_km2"] for v in vills})
    out = pd.DataFrame({"osmid": nodes["osmid"], "village_code": assign})
    out["pop_density_village"] = (pop["總計"] / area).reindex(assign).to_numpy()
    out["pop_share_0_14"] = (pop["p0_14"] / pop["總計"]).reindex(assign).to_numpy()
    out["pop_share_65plus"] = (pop["p65"] / pop["總計"]).reindex(assign).to_numpy()
    out.drop(columns="village_code").to_csv(OUT, index=False)
    print(f"里 {len(vills)} 個，總面積 {area.sum():.1f} km²，平均人口 {pop['總計'].sum():,.0f}")
    print(f"路口 {len(out):,} 個；落在里界外改用最近里中心：{int(outside.sum())} 個")
    print(f"輸出 {OUT.relative_to(ROOT)}")
    out.to_csv(ROOT / "ml" / "features" / "pop_features_with_village.csv", index=False)   # 保留里代碼方便檢查
    return out


if __name__ == "__main__":
    main()
