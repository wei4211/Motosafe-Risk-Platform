"""實驗5 ／ 調參4：dropout 與 weight_decay

只改這一件事：dropout 與 weight_decay（防過擬合）
評估：單年標籤乾淨滾動CV（見 ml/experiments/_gnn_tune.py），不碰 113 年 holdout。
用法（專案根目錄、先 source .venv/bin/activate）：python "ml/experiments/實驗5_GNN調參_單年標籤乾淨CV選參數/調4_dropout與權重衰減.py"
"""
# %%
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_tune import run_grid

# %%
BASE = {}
GRID = [dict(dropout=d, weight_decay=w) for d in (0.0, 0.3, 0.5) for w in (0.0, 5e-4, 5e-3)]
run_grid(exp_dir=HERE, key="調4", title="調參4：dropout 與 weight_decay", base=BASE, grid=GRID)
