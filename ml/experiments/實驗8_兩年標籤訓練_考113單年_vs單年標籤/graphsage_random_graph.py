"""實驗8 ／ GraphSAGE（隨機圖控制） ／ 路網 GNN vs 控制組（無洩漏協定）

跟 GraphSAGE 完全相同，但把鄰居關係隨機打散（保留圖的形狀、破壞地理對應）。如果它和真路網一樣好，代表進步不是來自路網拓撲，而只是多了參數或平滑效果。

與實驗3 完全相同的乾淨協定：
  ① 單年標籤：用全部訓練窗（標籤 110/111/112）訓練 → 113 年 holdout
  ② 兩年標籤：用 train_y111＋train_y112（標籤 110–112）訓練 → 同一份 113 年單年考卷
原始 argmax、3 個隨機種子；超參數事先固定、不在 holdout 上調整；程式自動檢查標籤時間重疊。
圖：ml/features/road_graph_edges.csv（路網，只來自道路幾何，沒有事故或標籤資訊）。

用法（專案根目錄、先 source .venv/bin/activate）：
    python "ml/experiments/實驗8_兩年標籤訓練_考113單年_vs單年標籤/graphsage_random_graph.py"
"""

# %% 1. 設定
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_common import run_gnn

KIND = "sage"              # mlp=不看鄰居 / sage=GraphSAGE / gcn=GCN
RANDOM_GRAPH = True      # True = 把鄰居關係隨機打散（控制組）
HYPERPARAMS = dict(          # 事先固定，不在 holdout 上調整（四個模型共用，才能只比較「怎麼看鄰居」）
    hidden=64,               # 隱藏層寬度
    layers=2,                # 訊息傳遞層數（GNN 即「看幾跳鄰居」）
    dropout=0.3,
    lr=0.01,
    weight_decay=5e-4,
    epochs=100,              # 固定訓練輪數（沒有乾淨的驗證集可做 early stopping）
)
SETTINGS = [
    dict(name="單年標籤", features="ml/features/intersection_features_ml.csv",
         train_windows=["train_y110", "train_y111", "train_y112"]),
    dict(name="兩年標籤訓練→考113單年", features="ml/features/intersection_features_ml_2yr_train_1yr_test.csv",
         train_windows=["train_y111", "train_y112"]),
]

# %% 2. 訓練與評估
if __name__ == "__main__" or "__file__" not in globals():
    run_gnn(exp_dir=HERE, key="graphsage_random_graph", display="GraphSAGE（隨機圖控制）", kind=KIND, settings=SETTINGS,
            random_graph=RANDOM_GRAPH, hp=HYPERPARAMS)
