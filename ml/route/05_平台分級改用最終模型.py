"""把平台資料的路口等級 lv 改成最終模型（XGBoost Poisson，64 特徵）的四級。

原本 ml/route/輸出_修正分組/platform_data.json 的 lv 是 RF 基準版本四級合併；
路口期望事故數 mu、路段風險 r、主要原因 explain 本來就是最終模型，不需要改。
本程式只替換 lv，其他欄位原封不動，輸出到新資料夾，原檔不動。

lv 的來源：docs/海報/01_海報數據.py 產生的 docs/海報/路口預測_113.csv
（最終模型 3 個種子平均 μ，依訓練資料各級比例切四級）：0 低、1 中、2 高、3 極高。
網站與研究一致採四級，不合併成三級。

用法（專案根目錄）：python3 ml/route/05_平台分級改用最終模型.py
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "ml/route/輸出_修正分組/platform_data.json"
PRED = ROOT / "docs/海報/路口預測_113.csv"
OUT = ROOT / "ml/route/輸出_最終模型/platform_data.json"

d = json.loads(SRC.read_text(encoding="utf-8"))
pred = {r["osmid"]: r for r in csv.DictReader(PRED.open(encoding="utf-8"))}

new_lv, maxdiff = [], 0.0
for o, mu, lv in zip(d["nodes"]["osmid"], d["nodes"]["mu"], d["nodes"]["lv"]):
    if mu is None:
        new_lv.append(None)
        continue
    r = pred[str(o)]
    maxdiff = max(maxdiff, abs(float(r["mu"]) - mu))
    new_lv.append(int(r["pred"]))
assert maxdiff < 0.01, f"mu 對不上：{maxdiff}"  # 確認是同一個模型（platform_data 的 mu 四捨五入到 0.01）

old3 = {0: 0, 1: 1, 2: 1, 3: 2}  # 只用來和原本 RF 三級比較
agree = sum(old3[a] == b for a, b in zip(new_lv, d["nodes"]["lv"]) if a is not None) / sum(a is not None for a in new_lv)
d["nodes"]["lv"] = new_lv
d["note"] = d["note"].replace("三級提醒由 RF 基準版本四級合併", "路口等級 lv 為最終模型（XGB64）四級：0 低、1 中、2 高、3 極高")
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("輸出", OUT)
print("note", d["note"])
print("四級分布", Counter(x for x in new_lv if x is not None))
print(f"合併成三級後和原本 RF 版三級一致的比例 {agree:.1%}；mu 最大差 {maxdiff:.4f}")
