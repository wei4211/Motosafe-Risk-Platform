"""實驗5 ／ 調參3：學習率與訓練輪數

只改這一件事：lr 與 epochs
評估：單年標籤乾淨滾動CV（見 ml/experiments/_gnn_tune.py），不碰 113 年 holdout。
用法（專案根目錄、先 source .venv/bin/activate）：python "ml/experiments/實驗5_GNN調參_單年標籤乾淨CV選參數/調3_學習率與訓練輪數.py"
"""
# %%
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_tune import run_grid

# %%
BASE = {}
GRID = [dict(lr=lr, epochs=e) for lr in (0.003, 0.01, 0.03) for e in (50, 100, 200)]
run_grid(exp_dir=HERE, key="調3", title="調參3：學習率與訓練輪數", base=BASE, grid=GRID)
