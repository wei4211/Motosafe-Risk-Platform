"""匯出平台正式使用的模型（修正分組資料）

和 ml/route/01_路口與路段風險.py、04_平台雛形資料.py（經 實驗24 03/04 換成修正資料）完全相同的資料、特徵、參數與種子，
只是多把訓練好的模型存下來，並檢查存下來的模型算出的數字和 ml/route/輸出_修正分組/ 裡的結果一致。

存下來的東西（本資料夾 模型/）
- 路口_XGB64_seed42/52/62.json：路口期望事故數模型（XGBoost Poisson，64 特徵；平台的 mu ＝ 3 個種子平均）
- 路口_前處理64.json：64 特徵的前處理（補值、標準化），預測前要先套用
- 路口_RF44_seed42/52/62.joblib＋路口_前處理44.json：三級提醒用的四級分類器（平台的 lv 由此合併）
- 路段_XGB_seed42/52/62.json＋路段_前處理.json：路段期望事故數模型
- 特徵說明.json：特徵順序、中文名稱、參數、三級對照
- 路口特徵_113.csv、路段特徵_113.csv：預測 113 年用的輸入特徵（110–112 年資料）

用法（專案根目錄）：.venv/bin/python ml/模型_正式版/01_匯出模型.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "模型"
OUT.mkdir(exist_ok=True)
FIX = ROOT / "ml/route/輸出_修正分組"
sys.path.insert(0, str(ROOT / "ml/experiments"))
sys.path.insert(0, str(ROOT / "ml/experiments/實驗24_修正事故分組後重跑_試跑"))
sys.path.insert(0, str(ROOT / "ml/route"))
sys.path.insert(0, str(ROOT))
from _teacher_common import SEEDS, FeaturePreprocessor, rf3, split  # noqa: E402
from 修正資料 import load_fixed  # noqa: E402


def dump_pre(p, path):
    """前處理存成 JSON（不依賴專案程式碼）：先補值，連續特徵再 (x−平均)/標準差，類別特徵四捨五入成整數。"""
    path.write_text(json.dumps({"特徵順序": p.feature_columns, "連續特徵": p.continuous_columns, "類別特徵": p.categorical_columns,
                                "補值": p.fill_values_, "平均": p.means_, "標準差": p.scales_}, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------- 路段：沿用 01_路口與路段風險.py 前半段（建路段與特徵表），輸出到暫存資料夾，不覆蓋任何結果 ----------
src = (ROOT / "ml/route/01_路口與路段風險.py").read_text(encoding="utf-8")
src = src.split("edge_eval, edge_pred_113 = {}, None")[0]
tmp = tempfile.mkdtemp()
for a, b in [('OUT = HERE / "輸出"', f'OUT = Path(r"{tmp}")'),
             ('ROOT / "data/accidents_with_intersection.csv"', 'ROOT / "data/修正分組/accidents_with_intersection.csv"')]:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
ns = {"__name__": "seg", "__file__": str(ROOT / "ml/route/01_路口與路段風險.py")}
exec(compile(src, "01_路口與路段風險.py(前半)", "exec"), ns)
E, EF, XGB = ns["E"], ns["EF"], ns["XGB"]
tr_e, te_e = E[E["window"].isin(["train_y110", "train_y111", "train_y112"])], E[E["window"] == "test_y113"]
pe = FeaturePreprocessor(EF, EF, []).fit(tr_e[EF].astype(float))
seg_mu = []
for s in SEEDS:
    m = xgb.XGBRegressor(random_state=s, **XGB).fit(pe.transform(tr_e[EF].astype(float)), tr_e["n"].to_numpy(float))
    m.save_model(OUT / f"路段_XGB_seed{s}.json")
    seg_mu.append(m.predict(pe.transform(te_e[EF].astype(float))))
dump_pre(pe, OUT / "路段_前處理.json")
te_e[["seg_id"] + EF].to_csv(OUT / "路段特徵_113.csv", index=False)
seg_mu = np.mean(seg_mu, axis=0)

# ---------- 路口 ----------
df, FEATS, CONT, CAT = load_fixed()
XP = ["xp_all_rate", "xp_car_rate", "xp_large_rate", "xp_ped_rate", "xp_bike_rate"]
ABC = ["rc_last6m_count", "rc_last3m_count", "rc_last6m_share", "dt_inside_share", "dt_core20_rate", "dt_mean_dist", "dt_multi_moto_share",
       "dt_type17_share", "dt_type16_share", "dt_type12_share", "dt_type13_share", "dt_type15_share", "sp_r150_rate", "sp_r300_rate", "sp_r300_minus_own"]
df = (df.merge(pd.read_csv(ROOT / "ml/features/修正分組/exposure_proxy_features.csv")[["osmid", "window"] + XP], on=["osmid", "window"])
        .merge(pd.read_csv(ROOT / "ml/features/修正分組/accident_detail_features.csv")[["osmid", "window"] + ABC], on=["osmid", "window"]))
F64 = FEATS + XP + ABC
tr, te = split(df, ["train_y110", "train_y111", "train_y112"], "test_y113")
p64 = FeaturePreprocessor(F64, CONT + XP + ABC, CAT).fit(tr[F64].astype(float))
X_tr, X_te = p64.transform(tr[F64].astype(float)), p64.transform(te[F64].astype(float))
mu = []
for s in SEEDS:
    m = xgb.XGBRegressor(random_state=s, **XGB).fit(X_tr, tr["n_acc"])
    m.save_model(OUT / f"路口_XGB64_seed{s}.json")
    mu.append(m.predict(X_te))
mu = np.mean(mu, axis=0)
dump_pre(p64, OUT / "路口_前處理64.json")

p44 = FeaturePreprocessor(FEATS, CONT, CAT).fit(tr[FEATS].astype(float))
pr = []
for s in SEEDS:
    rf = RandomForestClassifier(n_estimators=rf3.PARAMS["n_estimators"], max_depth=rf3.PARAMS["max_depth"], min_samples_leaf=rf3.PARAMS["min_samples_leaf"],
                                min_samples_split=rf3.PARAMS["min_samples_split"], max_features=rf3.PARAMS["max_features"], class_weight="balanced",
                                random_state=s, n_jobs=-1).fit(p44.transform(tr[FEATS].astype(float)), tr["risk_level"])
    joblib.dump(rf, OUT / f"路口_RF44_seed{s}.joblib", compress=3)
    pr.append(rf.predict_proba(p44.transform(te[FEATS].astype(float))))
level4 = np.mean(pr, axis=0).argmax(1)
dump_pre(p44, OUT / "路口_前處理44.json")
te[["osmid"] + F64].to_csv(OUT / "路口特徵_113.csv", index=False)

# ---------- 檢查：和平台使用的結果一致 ----------
node = pd.read_csv(FIX / "路口風險_113.csv")
seg = pd.read_csv(FIX / "路段風險_113.csv")
assert (node["osmid"].to_numpy() == te["osmid"].to_numpy()).all() and (seg["seg_id"].to_numpy() == te_e["seg_id"].to_numpy()).all()
chk = {"路口期望事故數 最大差": float(np.abs(node["XGB64"].to_numpy() - mu).max()),
       "路段期望事故數 最大差": float(np.abs(seg["XGB"].to_numpy() - seg_mu).max()),
       "四級分類 不一致路口數": int((node["RF44_level"].to_numpy() != level4).sum())}
print("檢查：", chk)
assert chk["路口期望事故數 最大差"] < 1e-4 and chk["路段期望事故數 最大差"] < 1e-4 and chk["四級分類 不一致路口數"] == 0

LABELS = {}
p4 = (ROOT / "ml/route/04_平台雛形資料.py").read_text(encoding="utf-8")
exec(p4.split("# ---- 路口模型與 SHAP ----")[0].split("OUT = HERE")[0] + "\n" + "LABELS = {**FEATURE_LABELS," + p4.split("LABELS = {**FEATURE_LABELS,")[1].split("# ----")[0], ns2 := {"__name__": "lab", "__file__": str(ROOT / "ml/route/04_平台雛形資料.py")})
(OUT / "特徵說明.json").write_text(json.dumps({
    "說明": "修正分組資料；以 110–112 年資料訓練、預測 113 年（與平台 platform_data.json 相同）",
    "路口特徵順序_64": F64, "路口特徵順序_44（RF 用）": FEATS, "路段特徵順序": EF,
    "中文名稱": {k: ns2["LABELS"][k] for k in F64},
    "XGBoost 參數": XGB, "種子": list(SEEDS), "RF 參數": rf3.PARAMS,
    "四級": {"0": "低", "1": "中", "2": "高", "3": "極高"}, "三級提醒（四級→三級）": {"0": "低", "1": "注意", "2": "注意", "3": "危險"},
    "期望事故數": "3 個種子的預測取平均（件／年）", "檢查結果": chk,
}, ensure_ascii=False, indent=2), encoding="utf-8")
print("已存到", OUT)
