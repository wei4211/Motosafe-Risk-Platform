"""實驗26 步驟2：匯出「預測 114 年」版平台雛形的資料（沿用 ml/route/04_平台雛形資料.py，只換資料、訓練窗與輸出）

需先執行 01_正式版預測.py。
SHAP 解釋：XGB64 用 110–113 年答案訓練（種子 42），解釋 114 年的預測。
輸出：ml/route/輸出_正式版114/platform_data.json
用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗26_正式版_預測114年/02_平台資料.py"
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RD = HERE.parents[2] / "ml/route"
sys.path.insert(0, str(RD))
script = RD / "04_平台雛形資料.py"
src = script.read_text(encoding="utf-8")
LOAD = ('import _teacher_common as _T\n'
        'df = pd.read_pickle(HERE / "輸出_正式版114" / "_路口資料.pkl").drop(columns=XP + ABC)\n'
        'FEATS = [c for c in _T.FEATURE_COLUMNS if c in df.columns]\n'
        'CONT = [c for c in _T.CONTINUOUS_FEATURE_COLUMNS if c in FEATS]\n'
        'CAT = [c for c in _T.CATEGORICAL_FEATURE_COLUMNS if c in FEATS]\n'
        'assert len(FEATS) == 44')
for a, b in [('OUT = HERE / "輸出"', 'OUT = HERE / "輸出_正式版114"'),
             ('df, FEATS, CONT, CAT = load_data()', LOAD),
             ('ROOT / "ml/features/exposure_proxy_features.csv"', 'ROOT / "ml/features/修正分組_114/exposure_proxy_features.csv"'),
             ('ROOT / "ml/features/accident_detail_features.csv"', 'ROOT / "ml/features/修正分組_114/accident_detail_features.csv"'),
             ('split(df, ["train_y110", "train_y111", "train_y112"], "test_y113")', 'split(df, ["train_y110", "train_y111", "train_y112", "test_y113"], "pred_y114")'),
             ('OUT / "路口風險_113.csv"', 'OUT / "路口風險_114.csv"'),
             ('OUT / "路段風險_113.csv"', 'OUT / "路段風險_114.csv"'),
             ('"note": "XGB64（路口）＋XGBoost Poisson（路段）以 110–112 年資料預測 113 年', '"note": "【正式版】XGB64（路口）＋XGBoost Poisson（路段）以 110–113 年答案訓練、預測 114 年（修正分組資料）')]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
exec(compile(src, str(script), "exec"), {"__name__": "__main__", "__file__": str(script)})
