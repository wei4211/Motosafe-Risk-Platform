"""路線規劃核心（研究框架第 5 步：Risk-aware Route Optimization）

路網：data/osm_roads.csv（OSM 有向邊；雙向道路已有兩個方向的邊，單行道只有一個方向）
- 機車不能走的道路排除：motorway、motorway_link、trunk、trunk_link（快速道路／高架）、busway（公車專用道）
- 只保留最大的「強連通」部分（任兩點都能互相到達）

旅行時間（假設，報告需註明）
- 依道路等級的機車平均速度（km/h）：primary 30、secondary 28、tertiary 25、unclassified 22、residential／living_street 18、*_link 25
- 經過「真正路口」的延遲：有號誌 15 秒、無號誌 3 秒

風險（每次經過時累加）
- 經過真正路口：該路口的期望事故數（每年）
- 經過路段：該路段的期望事故數（每年；只含距路口 100 m 外的事故，不與路口重複）
→ 路線風險 = 沿途路口與路段的期望事故數總和（相對指標：沒有流量資料，無法換算成「每次通過的機率」）

綜合成本 = 旅行時間（秒）＋ λ × 路線風險；λ＝「願意多花幾秒來避開 1 件期望事故」。λ = 0 即最快路線。

多出入口：起點／終點各取 200 m 內最近的 3 個節點當候選（步行到節點的時間以 5 km/h 計入），選總成本最小的組合。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "輸出"
EXCLUDE = {"motorway", "motorway_link", "trunk", "trunk_link", "busway"}
SPEED = {"primary": 30, "secondary": 28, "tertiary": 25, "unclassified": 22, "residential": 18, "living_street": 18}
DELAY_SIGNAL, DELAY_OTHER = 15.0, 3.0
EARTH_R, ACCESS_R, ACCESS_SPEED = 6_371_000, 200, 5 / 3.6


def _first(h):
    import re
    m = re.findall(r"[a-z_]+", str(h))
    return m[0] if m else "unclassified"


class RoadNetwork:
    def __init__(self, node_risk: pd.Series, seg_risk: pd.Series, node_true: pd.Series | None = None, seg_true: pd.Series | None = None):
        roads = pd.read_csv(ROOT / "data/osm_roads.csv", usecols=["u", "v", "key", "highway", "length"], low_memory=False)
        roads["hw"] = roads["highway"].map(_first)
        roads = roads[~roads["hw"].isin(EXCLUDE)].copy()
        mapping = pd.read_csv(OUT / "有向邊_對應路段.csv")
        roads = roads.merge(mapping, on=["u", "v", "key"], how="left")
        nodes = pd.read_csv(ROOT / "data/osm_intersections.csv", usecols=["osmid", "y", "x"])
        real = set(pd.read_csv(ROOT / "data/osm_intersections_real.csv", usecols=["osmid"])["osmid"])
        sig = pd.read_csv(ROOT / "ml/features/intersection_features_ml.csv", usecols=["osmid", "window", "is_signalized"])
        sig = sig[sig["window"] == "test_y113"].set_index("osmid")["is_signalized"]

        idx = {o: i for i, o in enumerate(nodes["osmid"])}
        ui, vi = roads["u"].map(idx).to_numpy(), roads["v"].map(idx).to_numpy()
        n = len(nodes)
        A = sp.coo_matrix((np.ones(len(roads)), (ui, vi)), shape=(n, n)).tocsr()
        _, lab = connected_components(A, directed=True, connection="strong")
        big = np.bincount(lab).argmax()
        keep_nodes = np.where(lab == big)[0]
        keep = (lab[ui] == big) & (lab[vi] == big)
        roads, ui, vi = roads[keep].reset_index(drop=True), ui[keep], vi[keep]

        speed = roads["hw"].map(lambda h: 25 if h.endswith("_link") else SPEED.get(h, 22)).to_numpy() / 3.6
        is_real = nodes["osmid"].isin(real).to_numpy()
        delay = np.where(is_real, np.where(nodes["osmid"].map(sig).fillna(0).to_numpy() > 0, DELAY_SIGNAL, DELAY_OTHER), 0.0)
        self.nodes, self.n, self.is_real = nodes, n, is_real
        self.ui, self.vi, self.seg = ui, vi, roads["seg_id"].to_numpy()
        self.time = roads["length"].to_numpy() / speed + delay[vi]
        self.length = roads["length"].to_numpy()
        self.keep_nodes = keep_nodes
        self.set_risk(node_risk, seg_risk)
        nr = node_true if node_true is not None else node_risk * 0
        sr = seg_true if seg_true is not None else seg_risk * 0
        self.true_risk = nodes["osmid"].map(nr).fillna(0).to_numpy()[vi] + pd.Series(self.seg).map(sr).fillna(0).to_numpy()
        self.tree = BallTree(np.radians(nodes.loc[keep_nodes, ["y", "x"]].values), metric="haversine")
        self.n_edges = len(roads)

    def set_risk(self, node_risk: pd.Series, seg_risk: pd.Series):
        """每條有向邊的風險 = 進入的路口風險 ＋ 路段風險（同一路段雙向都算）。"""
        nr = self.nodes["osmid"].map(node_risk).fillna(0).to_numpy()
        self.risk = nr[self.vi] + pd.Series(self.seg).map(seg_risk).fillna(0).to_numpy()

    def _graph(self, lam: float):
        w = self.time + lam * self.risk
        g = sp.coo_matrix((w, (self.ui, self.vi)), shape=(self.n, self.n)).tocsr()  # 平行邊：coo→csr 會相加，下面改取最小
        df = pd.DataFrame({"u": self.ui, "v": self.vi, "w": w, "e": np.arange(len(w))}).sort_values("w").drop_duplicates(["u", "v"])
        g = sp.csr_matrix((df["w"].to_numpy(), (df["u"].to_numpy(), df["v"].to_numpy())), shape=(self.n, self.n))
        emap = {(u, v): e for u, v, e in zip(df["u"], df["v"], df["e"])}
        return g, emap

    def candidates(self, lat, lon, k=3):
        d, i = self.tree.query(np.radians([[lat, lon]]), k=k)
        d = d.ravel() * EARTH_R
        i = self.keep_nodes[i.ravel()]
        ok = d <= ACCESS_R
        if not ok.any():
            ok[0] = True
        return i[ok], d[ok] / ACCESS_SPEED

    def route(self, o, d, lam: float, cache: dict | None = None, k: int = 3):
        """o、d = (lat, lon)。回傳 dict：時間（秒，不含步行）、預測風險、實際風險、長度、節點序列。"""
        key = ("g", lam)
        if cache is not None and key in cache:
            g, emap = cache[key]
        else:
            g, emap = self._graph(lam)
            if cache is not None:
                cache[key] = (g, emap)
        oc, oa = self.candidates(*o, k=k)
        dc, da = self.candidates(*d, k=k)
        dist, pred = dijkstra(g, directed=True, indices=oc, return_predecessors=True)
        tot = oa[:, None] + dist[:, dc] + da[None, :]
        a, b = np.unravel_index(np.argmin(tot), tot.shape)
        if not np.isfinite(tot[a, b]):
            return None
        path, cur = [dc[b]], dc[b]
        while cur != oc[a]:
            cur = pred[a, cur]
            path.append(cur)
        path = path[::-1]
        es = [emap[(u, v)] for u, v in zip(path[:-1], path[1:])]
        return {"time_s": float(self.time[es].sum()), "risk": float(self.risk[es].sum()), "true_risk": float(self.true_risk[es].sum()),
                "length_m": float(self.length[es].sum()), "nodes": [int(x) for x in path], "start": int(oc[a]), "end": int(dc[b]),
                "access_s": float(oa[a] + da[b])}
