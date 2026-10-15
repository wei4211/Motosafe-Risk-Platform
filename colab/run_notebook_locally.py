"""在本機執行（或檢查）一個 notebook 的程式格，用來在上傳 Colab 前先確認它沒問題。

會略過 `%` / `!` 開頭的 IPython 魔術指令。
用法（專案根目錄、已啟用 .venv）：
    python colab/run_notebook_locally.py <notebook路徑>               # 逐格真的執行
    python colab/run_notebook_locally.py <notebook路徑> --check-only  # 只執行前兩格（環境設定與版本檢查），其餘只檢查語法
"""
import ast
import json
import sys
from pathlib import Path

nb_path = Path(sys.argv[1])
check_only = "--check-only" in sys.argv
cells = [c for c in json.loads(nb_path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "__main__"}
for i, c in enumerate(cells):
    src = "".join(line for line in c["source"] if not line.lstrip().startswith(("%", "!")))
    tree = ast.parse(src, f"<{nb_path.name} 第{i}個程式格>")      # 語法檢查
    if check_only and i >= 2:
        continue
    print(f"--- 執行第 {i} 個程式格 ---", flush=True)
    exec(compile(tree, f"<cell {i}>", "exec"), ns)
print(f"\n完成：{nb_path.name}（{len(cells)} 個程式格，{'僅檢查' if check_only else '全部執行'}）")
