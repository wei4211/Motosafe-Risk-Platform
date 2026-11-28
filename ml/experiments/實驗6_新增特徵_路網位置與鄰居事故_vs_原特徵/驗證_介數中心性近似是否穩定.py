"""驗證：介數中心性是用 1000 個隨機起點近似的，換一個隨機種子結果是否穩定？
做法：用 3 個不同種子（含正式使用的 42）各算一次，看彼此的相關係數（Spearman，只看排序）。
相關越接近 1，代表近似夠穩定，特徵不是隨機雜訊。
用法（專案根目錄）： python "ml/experiments/實驗6_.../驗證_介數中心性近似是否穩定.py"
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
nodes = pd.read_csv(ROOT / "data" / "osm_intersections_real.csv", usecols=["osmid"])["osmid"].to_numpy()
edges = pd.read_csv(ROOT / "ml" / "features" / "road_graph_edges.csv")
idx = pd.Series(np.arange(len(nodes)), index=nodes)
G = nx.Graph()
G.add_nodes_from(range(len(nodes)))
G.add_weighted_edges_from(zip(edges["u"].map(idx), edges["v"].map(idx), edges["length_m"]), weight="length")

res = {s: pd.Series(nx.betweenness_centrality(G, k=1000, weight="length", seed=s, normalized=True)) for s in (42, 7, 123)}
official = pd.read_csv(ROOT / "ml" / "features" / "network_features.csv")["net_betweenness"].reset_index(drop=True)
print("正式特徵檔（種子42）與本次種子42重算是否一致:", bool(np.allclose(official.to_numpy(), res[42].to_numpy())))
for a, b in ((42, 7), (42, 123), (7, 123)):
    print(f"種子{a} vs 種子{b}：Spearman 相關 {res[a].corr(res[b], method='spearman'):.4f}")
