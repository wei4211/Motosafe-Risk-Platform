"""從路網圖算「曝光量代理特徵」，輸出 ml/features/network_features.csv（每個路口一列）。

背景：資料裡沒有車流量。文獻中常用路網位置（中心性、周邊路口密度）當作「這裡車多不多」的替代指標。
圖來自 ml/features/road_graph_edges.csv（只含道路幾何，沒有事故或標籤資訊），因此這些特徵不會造成標籤洩漏。
特徵不隨年份改變（同一路口在所有時間窗的值相同）。

輸出欄位（皆為路網靜態特徵）：
  net_degree               與幾個「真路口」直接相連
  net_mean_neighbor_degree 相鄰路口的平均連接數
  net_n_within_2hops       2 步內可到達的路口數（不含自己）
  net_n_within_3hops       3 步內可到達的路口數（不含自己）
  net_pagerank             PageRank（連接程度；無向圖上近似「在路網中有多核心」）
  net_betweenness          以道路長度為權重的介數中心性（最短路徑經過此處的比例）；
                           為了速度用 1000 個隨機起點近似，種子固定為 42

用法（專案根目錄）：  python ml/build_network_features.py
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
EDGES = ROOT / "ml" / "features" / "road_graph_edges.csv"
OUT = ROOT / "ml" / "features" / "network_features.csv"
SEED = 42
BETWEENNESS_SAMPLES = 1000

nodes = pd.read_csv(ROOT / "data" / "osm_intersections_real.csv", usecols=["osmid"])["osmid"].to_numpy()
edges = pd.read_csv(EDGES)
n = len(nodes)
idx = pd.Series(np.arange(n), index=nodes)
r, c = edges["u"].map(idx).to_numpy(int), edges["v"].map(idx).to_numpy(int)

A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
A = ((A + A.T) > 0).astype(np.float64).tocsr()
deg = np.asarray(A.sum(axis=1)).ravel()

mean_nb_deg = np.asarray(A @ deg).ravel() / np.maximum(deg, 1)

reach = sp.identity(n, format="csr") + A
r2 = ((reach @ reach) > 0).astype(np.float64)
r3 = ((r2 @ reach) > 0).astype(np.float64)
n2 = np.asarray(r2.sum(axis=1)).ravel() - 1
n3 = np.asarray(r3.sum(axis=1)).ravel() - 1

G = nx.Graph()
G.add_nodes_from(range(n))
G.add_weighted_edges_from(zip(r, c, edges["length_m"]), weight="length")
pr = nx.pagerank(G)
bt = nx.betweenness_centrality(G, k=BETWEENNESS_SAMPLES, weight="length", seed=SEED, normalized=True)

out = pd.DataFrame({
    "osmid": nodes,
    "net_degree": deg,
    "net_mean_neighbor_degree": mean_nb_deg,
    "net_n_within_2hops": n2,
    "net_n_within_3hops": n3,
    "net_pagerank": [pr[i] for i in range(n)],
    "net_betweenness": [bt[i] for i in range(n)],
})
assert out["osmid"].is_unique and len(out) == 10393 and not out.isna().any().any()
out.to_csv(OUT, index=False)
print(f"已輸出 {OUT.relative_to(ROOT)}（{len(out):,} 列）")
print(out.drop(columns="osmid").describe().T[["min", "mean", "50%", "max"]].round(5).to_string())
