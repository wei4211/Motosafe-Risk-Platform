"""實驗24 步驟4：用修正分組資料重新匯出平台雛形的資料（ml/route/04_平台雛形資料.py 只換資料來源與輸出資料夾）

需先執行 03_重跑路線.py（產生 ml/route/輸出_修正分組/路口風險_113.csv、路段風險_113.csv）。
輸出：ml/route/輸出_修正分組/platform_data.json；原本的 ml/route/輸出/platform_data.json 不動。
用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗24_修正事故分組後重跑_試跑/04_平台雛形資料.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RD = HERE.parents[2] / "ml/route"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RD))
script = RD / "04_平台雛形資料.py"
src = script.read_text(encoding="utf-8")
for a, b in [('OUT = HERE / "輸出"', 'OUT = HERE / "輸出_修正分組"'),
             ('df, FEATS, CONT, CAT = load_data()', 'from 修正資料 import load_fixed\ndf, FEATS, CONT, CAT = load_fixed()'),
             ('ROOT / "ml/features/exposure_proxy_features.csv"', 'ROOT / "ml/features/修正分組/exposure_proxy_features.csv"'),
             ('ROOT / "ml/features/accident_detail_features.csv"', 'ROOT / "ml/features/修正分組/accident_detail_features.csv"'),
             ('"note": "XGB64', '"note": "【修正分組資料】XGB64')]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
exec(compile(src, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
