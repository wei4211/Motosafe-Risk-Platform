"""實驗5 ／ 最終 holdout：GraphSAGE（隨機圖）（用調參後的參數）

參數 dropout=0.5, weight_decay=0, epochs=200 是由『調1–調5』在單年標籤乾淨滾動CV 選出，之後才在 113 年 holdout 跑這一次。
其餘（hidden=64, layers=2, lr=0.01）維持原值。只跑單年標籤。對照：實驗4 同模型的未調參結果。
用法（專案根目錄）：python "ml/experiments/實驗5_GNN調參_單年標籤乾淨CV選參數/最終_GraphSAGE_隨機圖控制.py"
"""
# %%
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_common import run_gnn

# %%
TUNED = dict(dropout=0.5, weight_decay=0.0, epochs=200)
SETTINGS = [dict(name="單年標籤", features="ml/features/intersection_features_ml.csv",
                 train_windows=["train_y110", "train_y111", "train_y112"])]
run_gnn(exp_dir=HERE, key="最終_GraphSAGE_隨機圖控制", display="GraphSAGE（隨機圖）（調參後）", kind="sage", settings=SETTINGS, random_graph=True, hp=TUNED)
