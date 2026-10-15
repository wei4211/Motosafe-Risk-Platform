"""建立「真路口之間的路網圖」，輸出 ml/features/road_graph_edges.csv（供 GNN 使用）。

節點：data/osm_intersections_real.csv 的 10,393 個真路口（street_count >= 3）
邊  ：data/osm_roads.csv 裡兩端都是真路口的道路，視為無向邊；重複的平行道路只留最短的一條

圖只來自道路幾何，**完全沒有事故或標籤資訊**，因此不會引入標籤洩漏。
用法（專案根目錄）：  python ml/build_road_graph.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "features" / "road_graph_edges.csv"

nodes = pd.read_csv(ROOT / "data" / "osm_intersections_real.csv", usecols=["osmid"])
roads = pd.read_csv(ROOT / "data" / "osm_roads.csv", usecols=["u", "v", "length"])
ids = set(nodes["osmid"])

e = roads[roads["u"].isin(ids) & roads["v"].isin(ids) & (roads["u"] != roads["v"])].copy()
e["a"] = e[["u", "v"]].min(axis=1)
e["b"] = e[["u", "v"]].max(axis=1)
edges = (e.groupby(["a", "b"], as_index=False)["length"].min()
           .rename(columns={"a": "u", "b": "v", "length": "length_m"})
           .sort_values(["u", "v"]).reset_index(drop=True))
edges.to_csv(OUT, index=False)

idx = {o: i for i, o in enumerate(nodes["osmid"])}
r = edges["u"].map(idx).to_numpy(); c = edges["v"].map(idx).to_numpy()
A = sp.coo_matrix((np.ones(len(edges)), (r, c)), shape=(len(nodes),) * 2)
n_comp, lab = cg.connected_components(A + A.T)
deg = np.bincount(np.concatenate([r, c]), minlength=len(nodes))
print(f"節點 {len(nodes):,} | 無向邊 {len(edges):,} | 平均度數 {deg.mean():.2f} | 孤立路口 {(deg == 0).sum()} "
      f"| 連通分量 {n_comp}（最大佔 {np.bincount(lab).max() / len(nodes):.1%}）")
print("已輸出", OUT.relative_to(ROOT))
