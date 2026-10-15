"""實驗5 ／ 調參5：把調參1–4 各自的最佳值組合起來，確認組合後沒有互相抵消

只改這一件事：把 dropout=0.5、weight_decay=0 當新底，再各別加上 epochs=200、層數、寬度的候選。
評估：單年標籤乾淨滾動CV，不碰 113 年 holdout。
"""
# %%
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from _gnn_tune import run_grid

# %%
BASE = dict(dropout=0.5, weight_decay=0.0)
GRID = [dict(), dict(epochs=200), dict(layers=3), dict(layers=4), dict(hidden=128), dict(hidden=128, epochs=200),
        dict(epochs=200, dropout=0.6), dict(epochs=200, dropout=0.7)]
run_grid(exp_dir=HERE, key="調5", title="調參5：組合驗證", base=BASE, grid=GRID)
