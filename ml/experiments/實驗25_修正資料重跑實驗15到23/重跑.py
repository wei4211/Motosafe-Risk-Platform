"""實驗25：用修正分組資料（分析4、實驗24）重跑實驗15–23；原本的資料與結果全部保留不動

做法：依序讀入實驗15–23 的原始程式碼，只替換「資料來源」後執行，模型、參數、種子完全不變。
  - 標籤與歷史特徵：data/修正分組/accidents_with_intersection.csv、ml/features/修正分組/intersection_features_ml_net_poi.csv
    （實驗16–23 透過 _teacher_common.load_data 載入，這裡換成 實驗24/修正資料.py 的 load_fixed；實驗15 自己載入，直接替換路徑）
  - 全車種事故（XP）、事故細節（ABC）：ml/features/修正分組/
  - VD 快照（實驗21）、路網、周邊設施只看位置，與事故無關，沿用原檔
每個實驗的結果寫到本資料夾下同名的子資料夾（例如 實驗15_事故次數預測模型比較_老師建議一/結果/）。
實驗19 的總表讀取的是本資料夾重跑後的實驗16–18 結果。
正確性：實驗23 重跑的「原本 44」「＋XP＋ABC」數字，必須與實驗24 修正分組那一邊完全一致。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗25_修正資料重跑實驗15到23/重跑.py"
可只跑部分：在後面加上實驗編號，例如 ... 重跑.py 19 23
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "實驗24_修正事故分組後重跑_試跑"))
import _teacher_common as T  # noqa: E402
from 修正資料 import load_fixed  # noqa: E402

load_fixed()  # 先把 T.STAT 換成修正資料（實驗19 直接 import STAT）
T.load_data = load_fixed

F = 'ROOT / "ml/features/'
FIX = 'ROOT / "ml/features/修正分組/'
COMMON = [(F + 'exposure_proxy_features.csv"', FIX + 'exposure_proxy_features.csv"'),
          (F + 'accident_detail_features.csv"', FIX + 'accident_detail_features.csv"')]
SPECIAL = {
    15: [('HERE.parents[2]', 'HERE.parents[3]'),
         ('HERE.parent / "實驗3_', 'HERE.parents[1] / "實驗3_'),
         ('ROOT / "data/accidents_with_intersection.csv"', 'ROOT / "data/修正分組/accidents_with_intersection.csv"'),
         (F + 'intersection_features_ml_net_poi.csv"', FIX + 'intersection_features_ml_net_poi.csv"'),
         ('assert df.loc[df["window"] == "test_y113", orig_test.columns].equals(orig_test), "113 年資料不應改變"', 'pass  # 修正資料的 113 年本來就不同')],
}

want = {int(a) for a in sys.argv[1:]} or set(range(15, 24))
for n in sorted(want):
    src_dir = next(EXP.glob(f"實驗{n}_*"))
    script = src_dir / f"實驗{n}.py"
    src = script.read_text(encoding="utf-8")
    for a, b in SPECIAL.get(n, []) + COMMON:
        if a in src:
            src = src.replace(a, b)
        else:
            assert n != 15 or a not in [x for x, _ in SPECIAL[15]], (n, a)
    assert 'ml/features/accident_detail_features.csv"' not in src.replace("修正分組/", "") or "修正分組" in src
    new = HERE / src_dir.name / script.name
    new.parent.mkdir(exist_ok=True)
    t0 = time.time()
    print(f"\n######## 實驗{n} ########", flush=True)
    exec(compile(src, str(script), "exec"), {"__name__": "__main__", "__file__": str(new)})
    print(f"######## 實驗{n} 完成（{time.time() - t0:.0f} 秒）", flush=True)

if 23 in want:
    a = json.loads((HERE / "實驗23_合併新特徵_全車種事故加事故細節/結果/實驗23結果.json").read_text(encoding="utf-8"))
    b = json.loads((EXP / "實驗24_修正事故分組後重跑_試跑/結果/實驗24結果.json").read_text(encoding="utf-8"))["修正分組"]
    pairs = [("原本 44", "RF 照比例切", "RF 照比例切（44）"), ("原本 44", "HGB-Poisson 照比例切", "HGB-Poisson 照比例切（44）"),
             ("原本 44", "XGBoost Poisson 照比例切", "XGBoost Poisson 照比例切（44）"), ("＋XP＋ABC", "XGBoost Poisson 照比例切", "XGBoost Poisson 照比例切（64）")]
    for part in ["CV 兩折平均", "113 年"]:
        for cond, k23, k24 in pairs:
            x, y = T.mean_of(a[cond][part][k23]["macro_f1"]), T.mean_of(b[part][k24]["macro_f1"])
            assert abs(x - y) < 1e-9, (part, cond, k23, x, y)
    print("檢查通過：實驗23 重跑的數字與實驗24 修正分組完全一致")
