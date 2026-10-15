"""實驗5 ／ 調參2：訊息傳遞層數

只改這一件事：layers（看幾步遠的鄰居）
評估：單年標籤乾淨滾動CV（見 ml/experiments/_gnn_tune.py），不碰 113 年 holdout。
用法（專案根目錄、先 source .venv/bin/activate）：python "ml/experiments/實驗5_GNN調參_單年標籤乾淨CV選參數/調2_層數.py"
"""
# %%
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_tune import run_grid

# %%
BASE = {}
GRID = [dict(layers=l) for l in (1, 2, 3, 4)]
run_grid(exp_dir=HERE, key="調2", title="調參2：訊息傳遞層數", base=BASE, grid=GRID)
