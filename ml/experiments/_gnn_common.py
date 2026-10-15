"""GNN 實驗共用工具（不是實驗，不用單獨執行）。純 PyTorch 實作，不需要 torch_geometric。

設計原則（與實驗3 相同的乾淨協定）
- 圖 = 路網（ml/features/road_graph_edges.csv，只來自道路幾何，沒有事故/標籤資訊）
- 每個「窗」是同一張圖上的一份節點特徵快照（路網不變，特徵與標籤隨窗變）
- 訓練只用指定的訓練窗；程式自動檢查 check_label_overlap（訓練標籤不得晚於測試特徵）
- 不使用節點 ID 嵌入（否則模型可以直接背節點），預處理只用訓練列估計
- 超參數事先固定，不在 holdout 上調整；只報告原始 argmax；3 個隨機種子

三種模型共用同一套網路與訓練流程，只差「怎麼看鄰居」，這樣才能把「圖有沒有用」單獨拆出來：
  mlp   ：不看鄰居（控制組）
  sage  ：GraphSAGE，自己的特徵與鄰居平均特徵各乘一組權重後相加
  gcn   ：GCN，對「自己＋鄰居」做對稱正規化平均後乘一組權重
另有「隨機圖」控制：把鄰居關係隨機打散（保留圖的形狀、破壞地理對應）。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import FEATURE_COLUMNS, ROOT, check_label_overlap, evaluate, load_training_table  # noqa: E402
from ml.risk_model import CATEGORICAL_FEATURE_COLUMNS, CONTINUOUS_FEATURE_COLUMNS, FeaturePreprocessor  # noqa: E402

N_CLASSES = 4
HYPERPARAMS = dict(hidden=64, layers=2, dropout=0.3, lr=0.01, weight_decay=5e-4, epochs=100)
EDGES_FILE = "ml/features/road_graph_edges.csv"


def load_edges(node_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """讀路網邊並轉成對稱的 (rows, cols) 節點索引（索引順序 = node_ids 的順序）。"""
    e = pd.read_csv(ROOT / EDGES_FILE)
    idx = pd.Series(np.arange(len(node_ids)), index=node_ids)
    r, c = e["u"].map(idx), e["v"].map(idx)
    assert not (r.isna().any() or c.isna().any()), "路網邊含有不在特徵表中的路口"
    r, c = r.to_numpy(int), c.to_numpy(int)
    return np.concatenate([r, c]), np.concatenate([c, r])


def make_adj(kind: str, n: int, rows: np.ndarray, cols: np.ndarray, perm: np.ndarray | None = None):
    """回傳稀疏鄰接矩陣：sage=鄰居平均（無自環）、gcn=對稱正規化（含自環）、mlp=None。"""
    if kind == "mlp":
        return None
    if perm is not None:                              # 隨機圖控制：節點對應被打散，圖的形狀不變
        rows, cols = perm[rows], perm[cols]
    if kind == "gcn":
        rows = np.concatenate([rows, np.arange(n)])
        cols = np.concatenate([cols, np.arange(n)])
    deg = np.bincount(rows, minlength=n).astype(np.float32)
    w = 1.0 / np.sqrt(deg[rows] * deg[cols]) if kind == "gcn" else 1.0 / np.maximum(deg[rows], 1.0)
    index = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(index, torch.tensor(w, dtype=torch.float32), (n, n)).coalesce()


class Net(nn.Module):
    def __init__(self, in_dim: int, kind: str, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        dims = [in_dim] + [hidden] * layers
        self.w_self = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
        self.w_neigh = (nn.ModuleList(nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(layers))
                        if kind == "sage" else None)
        self.out = nn.Linear(hidden, N_CLASSES)

    def forward(self, x: torch.Tensor, adj) -> torch.Tensor:
        h = x
        for i, lin in enumerate(self.w_self):
            if self.kind == "mlp":
                z = lin(h)
            elif self.kind == "gcn":
                z = lin(torch.sparse.mm(adj, h))
            else:
                z = lin(h) + self.w_neigh[i](torch.sparse.mm(adj, h))
            h = F.dropout(torch.relu(z), self.dropout, self.training)
        return self.out(h)


def train_net(kind, adj, train_windows, seed, hp) -> Net:
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = Net(train_windows[0][0].shape[1], kind, hp["hidden"], hp["layers"], hp["dropout"])
    y_all = torch.cat([y for _, y in train_windows]).numpy()
    counts = np.bincount(y_all, minlength=N_CLASSES)
    class_w = torch.tensor(len(y_all) / (N_CLASSES * np.maximum(counts, 1)), dtype=torch.float32)  # balanced
    opt = torch.optim.Adam(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    for _ in range(hp["epochs"]):
        net.train()
        opt.zero_grad()
        loss = sum(F.cross_entropy(net(x, adj), y, weight=class_w) for x, y in train_windows) / len(train_windows)
        loss.backward()
        opt.step()
    net.eval()
    return net


def train_predict(kind, adj, train_windows, x_test, seed, hp) -> np.ndarray:
    net = train_net(kind, adj, train_windows, seed, hp)
    with torch.no_grad():
        return net(x_test, adj).argmax(dim=1).numpy()


def prepare_setting(s: dict) -> dict:
    """讀特徵表、檢查標籤重疊、只用訓練列做預處理，回傳各窗的張量與圖的邊。"""
    df = load_training_table(ROOT / s["features"]).reset_index(drop=True)
    feats = [c for c in FEATURE_COLUMNS if c in df.columns]
    eval_window = s.get("eval_window", "test_y113")     # 預設評估窗 = 113 年 holdout；調參時改用較早的窗
    tr, te = df[df["window"].isin(s["train_windows"])], df[df["window"] == eval_window]
    check_label_overlap(tr, te, context=s["name"])
    node_ids = np.sort(df["osmid"].unique())
    n = len(node_ids)
    assert all(set(g["osmid"]) == set(node_ids) for _, g in df.groupby("window")), "各窗的路口集合不一致"

    pre = FeaturePreprocessor(
        feats,
        [c for c in CONTINUOUS_FEATURE_COLUMNS if c in feats],
        [c for c in CATEGORICAL_FEATURE_COLUMNS if c in feats],
    ).fit(tr[feats])                                   # 只用訓練列估計補值與標準化
    x_tr_all = pre.transform(tr[feats])
    mu, sd = x_tr_all.mean(axis=0), x_tr_all.std(axis=0)
    sd[sd == 0] = 1.0

    def prep(window: str):
        d = df[df["window"] == window].set_index("osmid").loc[node_ids]   # 對齊到圖的節點順序
        x = (pre.transform(d[feats]) - mu) / sd
        return torch.tensor(x, dtype=torch.float32), torch.tensor(d["risk_level"].to_numpy(int))

    train_windows = [prep(w) for w in s["train_windows"]]
    x_te, y_te = prep(eval_window)
    rows, cols = load_edges(node_ids)
    return dict(n=n, node_ids=node_ids, train_windows=train_windows, x_te=x_te, y_te=y_te,
                rows=rows, cols=cols, n_train_rows=int(len(tr)))


def run_gnn(*, exp_dir: Path, key: str, display: str, kind: str, settings: list[dict],
            random_graph: bool = False, seeds: tuple[int, ...] = (42, 52, 62), hp: dict | None = None) -> dict:
    hp = {**HYPERPARAMS, **(hp or {})}
    print(f"=== {display} | kind={kind} | 隨機圖控制={random_graph}")
    print(f"    超參數（事先固定，未在 holdout 上調整）：{hp}\n")
    out: dict = {"model": display, "kind": kind, "random_graph": random_graph, "hyperparameters": hp,
                 "seeds": list(seeds), "settings": {}}
    for s in settings:
        d = prepare_setting(s)
        n, train_windows, x_te, y_te, rows, cols = d["n"], d["train_windows"], d["x_te"], d["y_te"], d["rows"], d["cols"]
        results = []
        for seed in seeds:
            perm = np.random.RandomState(seed).permutation(n) if random_graph else None
            adj = make_adj(kind, n, rows, cols, perm)
            results.append(evaluate(y_te.numpy(), train_predict(kind, adj, train_windows, x_te, seed, hp)))
        agg = {k: (float(np.mean([r[k] for r in results])), float(np.std([r[k] for r in results])))
               for k in results[0]}
        out["settings"][s["name"]] = {"features": s["features"], "train_windows": s["train_windows"],
                                      "train_rows": d["n_train_rows"], "metrics_mean_std": agg}
        print(f"[{s['name']}] 訓練 {d['n_train_rows']:,} 列（窗：{', '.join(s['train_windows'])}），圖：{n:,} 節點、"
              f"{len(rows) // 2:,} 條無向邊")
        print(f"  Macro F1 {agg['macro_f1'][0]:.4f} ±{agg['macro_f1'][1]:.4f} | 中風險Recall {agg['recall_level_1'][0]:.4f} "
              f"| 高風險Recall {agg['recall_level_2'][0]:.4f} | 極高風險Recall {agg['recall_level_3'][0]:.4f}\n")
    out["ran_at"] = datetime.now().isoformat(timespec="seconds")
    d = exp_dir / "結果"
    d.mkdir(exist_ok=True)
    (d / f"{key}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"結果已存到 {(d / f'{key}.json').relative_to(ROOT)}")
    return out
