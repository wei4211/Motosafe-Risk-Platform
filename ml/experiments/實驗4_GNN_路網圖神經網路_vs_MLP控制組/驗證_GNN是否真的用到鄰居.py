"""驗證 GraphSAGE 是否「真的用到路網鄰居」。

做法：訓練好 GraphSAGE（單年標籤、與實驗4 相同設定與種子），考試時只換掉『鄰居』，其他完全不變：
  A 真實路網          （正常）
  B 隨機鄰居          （鄰居關係打散）
  C 沒有鄰居          （鄰居平均 = 0）
若 B、C 明顯比 A 差 → 模型確實依賴路網鄰居；若沒差 → 只是掛名 GNN。
"""
import sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _gnn_common as G
from _common import evaluate

s = dict(name="單年標籤", features="ml/features/intersection_features_ml.csv",
         train_windows=["train_y110", "train_y111", "train_y112"])
d = G.prepare_setting(s)
n, rows, cols = d["n"], d["rows"], d["cols"]
real = G.make_adj("sage", n, rows, cols)
empty = torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long), torch.zeros(0), (n, n))
out = {"A 真實路網": [], "B 隨機鄰居": [], "C 沒有鄰居": []}
for seed in (42, 52, 62):
    net = G.train_net("sage", real, d["train_windows"], seed, G.HYPERPARAMS)
    perm = np.random.RandomState(seed + 1).permutation(n)
    for k, adj in zip(out, (real, G.make_adj("sage", n, rows, cols, perm), empty)):
        with torch.no_grad():
            pred = net(d["x_te"], adj).argmax(1).numpy()
        out[k].append(evaluate(d["y_te"].numpy(), pred))
for k, rs in out.items():
    print(f"{k}: Macro F1 {np.mean([r['macro_f1'] for r in rs]):.4f} ±{np.std([r['macro_f1'] for r in rs]):.4f}"
          f" | 極高風險Recall {np.mean([r['recall_level_3'] for r in rs]):.4f}")
