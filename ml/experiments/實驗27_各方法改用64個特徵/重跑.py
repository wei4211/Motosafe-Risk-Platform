"""實驗27：老師建議之各方法（實驗15–17）改用最終之 64 個特徵重跑（修正後資料）

原本實驗15–17 在新增特徵之前進行，只用 44 個特徵；最終模型則用 64 個（44＋全車種事故 5＋事故紀錄細節 15）。
這裡讓所有方法都用同樣 64 個特徵，模型、參數、種子完全不變，只多併入 20 個特徵。
  - 資料：修正分組（同實驗25）；新特徵取自 ml/features/修正分組/ 的 exposure_proxy_features.csv、accident_detail_features.csv
  - 實驗18（經驗貝氏）不重跑：其 SPF 依定義只用道路／路網／設施，新特徵都是事故紀錄衍生，不屬於 SPF。
正確性：本實驗的 XGBoost Poisson、HGB-Poisson、RF 照比例切，必須與實驗25 重跑之實驗23「＋XP＋ABC」完全一致。

用法（專案根目錄）：.venv/bin/python "ml/experiments/實驗27_各方法改用64個特徵/重跑.py"
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "實驗24_修正事故分組後重跑_試跑"))
import _teacher_common as T  # noqa: E402
from 修正資料 import load_fixed  # noqa: E402

A = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share"]
B = ["dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share"] + [f"dt_type{t}_share" for t in (17, 16, 12, 13, 15)]
C = ["sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
EXTRA = XP + A + B + C
FIX = ROOT / "ml/features/修正分組"


def add_extra(df):
    n0 = len(df)
    x = pd.read_csv(FIX / "accident_detail_features.csv")
    df = df.merge(x[["osmid", "window"] + A + B + C], on=["osmid", "window"], how="left", validate="one_to_one")
    df = df.merge(pd.read_csv(FIX / "exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"], how="left", validate="one_to_one")
    assert len(df) == n0 and df[XP].notna().all().all()
    return df


def load_64():
    df, feats, cont, cat = load_fixed()
    df = add_extra(df)
    assert len(feats + EXTRA) == 64
    return df, feats + EXTRA, cont + EXTRA, cat


load_fixed()
T.load_data = load_64
# ml/train_models 只接受原本 44 個特徵名稱；這裡只關掉名稱檢查，模型與參數不變
sys.path.insert(0, str(ROOT))
import ml.risk_model as _rm  # noqa: E402
import ml.train_models as _tm  # noqa: E402
_rm.validate_feature_columns = _tm.validate_feature_columns = lambda cols: None

PATCH = {
    15: [('HERE.parents[2]', 'HERE.parents[3]'),
         ('HERE.parent / "實驗3_', 'HERE.parents[1] / "實驗3_'),
         ('ROOT / "data/accidents_with_intersection.csv"', 'ROOT / "data/修正分組/accidents_with_intersection.csv"'),
         ('ROOT / "ml/features/intersection_features_ml_net_poi.csv"', 'ROOT / "ml/features/修正分組/intersection_features_ml_net_poi.csv"'),
         ('assert df.loc[df["window"] == "test_y113", orig_test.columns].equals(orig_test), "113 年資料不應改變"', 'pass  # 修正資料'),
         ('assert len(FEATS) == 44\n', 'assert len(FEATS) == 44\ndf = _add_extra(df); FEATS = FEATS + _EXTRA; CONT = CONT + _EXTRA\n')],
}

for n in (15, 16, 17):
    src_dir = next(EXP.glob(f"實驗{n}_*"))
    script = src_dir / f"實驗{n}.py"
    src = script.read_text(encoding="utf-8")
    for a, b in PATCH.get(n, []):
        assert a in src, (n, a)
        src = src.replace(a, b)
    new = HERE / src_dir.name / script.name
    new.parent.mkdir(exist_ok=True)
    t0 = time.time()
    print(f"\n######## 實驗{n}（64 特徵） ########", flush=True)
    exec(compile(src, str(script), "exec"), {"__name__": "__main__", "__file__": str(new), "_add_extra": add_extra, "_EXTRA": EXTRA})
    print(f"######## 實驗{n} 完成（{time.time() - t0:.0f} 秒）", flush=True)

# 正確性檢查：與實驗23（＋XP＋ABC）一致
r23 = json.loads((EXP / "實驗25_修正資料重跑實驗15到23/實驗23_合併新特徵_全車種事故加事故細節/結果/實驗23結果.json").read_text(encoding="utf-8"))["＋XP＋ABC"]
r15 = json.loads((HERE / "實驗15_事故次數預測模型比較_老師建議一/結果/實驗15結果.json").read_text(encoding="utf-8"))
print(json.dumps({k: list(v.keys()) if isinstance(v, dict) else None for k, v in r15.items()}, ensure_ascii=False)[:600])
