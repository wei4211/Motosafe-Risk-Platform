"""從路網圖算「鄰居事故特徵」：相鄰路口在『同一個時間窗的特徵年份』裡的事故情況。

做法：對每個時間窗，取該窗內每個路口已有的歷史事故特徵（只來自該窗的『特徵年份』，不含該窗的答案年份），
再對路網上相鄰的路口取平均／最大值。因此不會洩漏答案：
  - 單年 test_y113 的鄰居特徵只看 110–112 年的事故
  - 同一個窗內，鄰居特徵與本身特徵來自相同的年份範圍
圖來自 ml/features/road_graph_edges.csv（只含道路幾何）。

輸出欄位：
  nbr_mean_acc_count       鄰居的歷史事故數平均
  nbr_max_acc_count        鄰居的歷史事故數最大值
  nbr_mean_acc_rate        鄰居的歷史年均事故率平均
  nbr_mean_recent_risk     鄰居的「前一年度風險等級」平均
  nbr_mean_weighted_recent 鄰居的近期加權事故數平均

輸出兩個檔（各窗各路口一列，鍵為 osmid + window）：
  ml/features/neighbor_accident_features.csv       （單年標籤的特徵表）
  ml/features/neighbor_accident_features_2yr.csv   （兩年標籤的特徵表）

用法（專案根目錄）：  python ml/build_neighbor_accident_features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
EDGES = ROOT / "ml" / "features" / "road_graph_edges.csv"
SOURCES = {
    "neighbor_accident_features.csv": "intersection_features_ml.csv",
    "neighbor_accident_features_2yr.csv": "intersection_features_ml_2yr.csv",
}
SRC_COLS = {
    "hist_acc_count": ("nbr_mean_acc_count", "mean"),
    "hist_acc_rate_per_year": ("nbr_mean_acc_rate", "mean"),
    "hist_recent_risk_level": ("nbr_mean_recent_risk", "mean"),
    "hist_weighted_recent_acc_count": ("nbr_mean_weighted_recent", "mean"),
}


def build(table: pd.DataFrame) -> pd.DataFrame:
    nodes = np.sort(table["osmid"].unique())
    n = len(nodes)
    idx = pd.Series(np.arange(n), index=nodes)
    e = pd.read_csv(EDGES)
    r, c = e["u"].map(idx).to_numpy(int), e["v"].map(idx).to_numpy(int)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    assert (deg > 0).all(), "有孤立路口"
    parts = []
    for window, g in table.groupby("window"):
        g = g.set_index("osmid").loc[nodes]
        out = pd.DataFrame({"osmid": nodes, "window": window})
        for src, (name, _) in SRC_COLS.items():
            out[name] = (A @ g[src].to_numpy(float)) / deg
        # 最大值：逐列取鄰居中的最大
        v = g["hist_acc_count"].to_numpy(float)
        indptr, indices = A.indptr, A.indices
        out["nbr_max_acc_count"] = [v[indices[indptr[i]:indptr[i + 1]]].max() for i in range(n)]
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    for out_name, src_name in SOURCES.items():
        table = pd.read_csv(ROOT / "ml" / "features" / src_name, encoding="utf-8-sig")
        res = build(table)
        assert not res.isna().any().any()
        res.to_csv(ROOT / "ml" / "features" / out_name, index=False)
        print(f"已輸出 ml/features/{out_name}（{len(res):,} 列，窗：{sorted(res['window'].unique())}）")
        print(res.drop(columns=["osmid", "window"]).describe().T[["min", "mean", "max"]].round(3).to_string(), "\n")
