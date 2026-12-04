"""實驗24 步驟3：用修正分組資料重跑路口／路段風險（框架第 4 步）與決策評估（框架第 6 步）

做法：讀入 ml/route/01_路口與路段風險.py、03_決策評估.py 的原始碼，只替換「資料來源」與「輸出資料夾」後執行；模型與參數完全不變。
輸出：ml/route/輸出_修正分組/
  - 路口風險_113.csv、路段風險_113.csv、評估.json（修正資料訓練、修正資料的 113 年答案）
  - 決策評估.json：用修正資料的 113 年實際事故評估
  - 決策評估_考官方答案.json：同樣的路線，改用官方的 113 年實際事故評估（和原本的結果考同一份考卷，公平比較）
官方結果在 ml/route/輸出/，不會被改動。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗24_修正事故分組後重跑_試跑/03_重跑路線.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RD = ROOT / "ml/route"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(RD))
(RD / "輸出_修正分組").mkdir(exist_ok=True)


def run_patched(script: Path, repl):
    src = script.read_text(encoding="utf-8")
    for a, b in repl:
        assert a in src, (script.name, a)
        src = src.replace(a, b)
    exec(compile(src, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})


OUT_REPL = ('OUT = HERE / "輸出"', 'OUT = HERE / "輸出_修正分組"')
run_patched(RD / "01_路口與路段風險.py", [
    OUT_REPL,
    ('ROOT / "data/accidents_with_intersection.csv"', 'ROOT / "data/修正分組/accidents_with_intersection.csv"'),
    ('df, FEATS, CONT, CAT = load_data()', 'from 修正資料 import load_fixed\ndf, FEATS, CONT, CAT = load_fixed()'),
    ('ROOT / "ml/features/exposure_proxy_features.csv"', 'ROOT / "ml/features/修正分組/exposure_proxy_features.csv"'),
    ('ROOT / "ml/features/accident_detail_features.csv"', 'ROOT / "ml/features/修正分組/accident_detail_features.csv"'),
])
# 有向邊與路段的對應只看路網，和事故無關；route_core 讀 ml/route/輸出/有向邊_對應路段.csv，兩邊必須相同
import pandas as pd  # noqa: E402
assert pd.read_csv(RD / "輸出/有向邊_對應路段.csv").equals(pd.read_csv(RD / "輸出_修正分組/有向邊_對應路段.csv"))

run_patched(RD / "03_決策評估.py", [OUT_REPL])
truth = 'off_node = pd.read_csv(HERE / "輸出/路口風險_113.csv").set_index("osmid")\noff_seg = pd.read_csv(HERE / "輸出/路段風險_113.csv").set_index("seg_id")\n'
run_patched(RD / "03_決策評估.py", [
    OUT_REPL,
    ('SOURCES = {', truth + 'SOURCES = {'),
    ('"113 實際（理想上限）": (node["n_113"], seg["n_113"])', '"113 實際（理想上限）": (off_node["n_113"].reindex(node.index), off_seg["n_113"].reindex(seg.index))'),
    ('net = RoadNetwork(*SOURCES["XGB64"], node["n_113"], seg["n_113"])',
     'net = RoadNetwork(*SOURCES["XGB64"], off_node["n_113"].reindex(node.index), off_seg["n_113"].reindex(seg.index))'),
    ('R.to_csv(OUT / "決策評估_逐路線.csv"', 'R.to_csv(OUT / "決策評估_逐路線_考官方答案.csv"'),
    ('(OUT / "決策評估.json").write_text', '(OUT / "決策評估_考官方答案.json").write_text'),
    ('print("已存", OUT / "決策評估.json")', 'print("已存", OUT / "決策評估_考官方答案.json")'),
])
