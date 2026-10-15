"""實驗5 ／ 調參1：隱藏層寬度

只改這一件事：hidden（每層神經元數）
評估：單年標籤乾淨滾動CV（見 ml/experiments/_gnn_tune.py），不碰 113 年 holdout。
用法（專案根目錄、先 source .venv/bin/activate）：python "ml/experiments/實驗5_GNN調參_單年標籤乾淨CV選參數/調1_隱藏層寬度.py"
"""
# %%
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_tune import run_grid

# %%
BASE = {}
GRID = [dict(hidden=h) for h in (16, 32, 64, 128, 256)]
run_grid(exp_dir=HERE, key="調1", title="調參1：隱藏層寬度", base=BASE, grid=GRID)
