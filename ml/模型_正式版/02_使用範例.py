"""使用範例：載入正式版模型，算出每個路口的期望事故數、三級提醒與主要因素（SHAP），每個路段的期望事故數。

結果會和 ml/route/輸出_修正分組/platform_data.json 逐一比對（期望事故數、三級提醒、主要因素都要一致）。
後端可以照這支程式的 load_models()、predict_nodes()、predict_segments() 使用。

用法（專案根目錄）：.venv/bin/python ml/模型_正式版/02_使用範例.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
M = HERE / "模型"

INFO = json.loads((M / "特徵說明.json").read_text(encoding="utf-8"))
F64, F44, EF = INFO["路口特徵順序_64"], INFO["路口特徵順序_44（RF 用）"], INFO["路段特徵順序"]
SEEDS = INFO["種子"]
LEVEL3 = {0: 0, 1: 1, 2: 1, 3: 2}  # 四級 → 三級（低／注意／危險）


class Pre:
    """讀 *_前處理.json：補值 → 連續特徵標準化 → 類別特徵取整數（與訓練時完全相同）。"""
    def __init__(self, path):
        self.c = json.loads(Path(path).read_text(encoding="utf-8"))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        c = self.c
        x = df[c["特徵順序"]].astype(float).copy().fillna(c["補值"])
        for col in c["連續特徵"]:
            x[col] = (x[col] - c["平均"][col]) / c["標準差"][col]
        for col in c["類別特徵"]:
            x[col] = x[col].round().astype(int)
        return x[c["特徵順序"]].to_numpy(dtype=float)


def load_models():
    def boosters(prefix):
        out = []
        for s in SEEDS:
            b = xgb.Booster(); b.load_model(M / f"{prefix}_seed{s}.json"); out.append(b)
        return out
    return {"p64": Pre(M / "路口_前處理64.json"), "xgb64": boosters("路口_XGB64"),
            "p44": Pre(M / "路口_前處理44.json"), "rf44": [joblib.load(M / f"路口_RF44_seed{s}.joblib") for s in SEEDS],
            "pe": Pre(M / "路段_前處理.json"), "xgb_seg": boosters("路段_XGB")}


def fmt(v):
    if np.isnan(v):
        return "無資料"
    return f"{v:.0f}" if abs(v - round(v)) < 1e-9 else f"{v:.2f}"


def predict_nodes(models, feats: pd.DataFrame) -> pd.DataFrame:
    """feats：每列一個路口，欄位含 osmid 與 64 個特徵（原始值）。"""
    X = models["p64"].transform(feats[F64].astype(float))
    dm = xgb.DMatrix(X)
    mu = np.mean([b.predict(dm) for b in models["xgb64"]], axis=0)
    prob = np.mean([rf.predict_proba(models["p44"].transform(feats[F44].astype(float))) for rf in models["rf44"]], axis=0)
    level3 = pd.Series(prob.argmax(1)).map(LEVEL3).to_numpy()
    contrib = models["xgb64"][0].predict(dm, pred_contribs=True)[:, :-1]  # 主要因素：種子 42 的模型（與平台相同）
    raw = feats[F64].to_numpy(float)
    names = INFO["中文名稱"]
    explain = []
    for i in range(len(feats)):
        c = contrib[i]
        up = [j for j in np.argsort(-c)[:3] if c[j] > 0]
        down = [j for j in np.argsort(c)[:1] if c[j] < 0]
        explain.append([[names[F64[j]], fmt(raw[i, j]), 1] for j in up] + [[names[F64[j]], fmt(raw[i, j]), -1] for j in down])
    return pd.DataFrame({"osmid": feats["osmid"].to_numpy(), "期望事故數": mu, "三級提醒": level3, "主要因素": explain})


def predict_segments(models, feats: pd.DataFrame) -> pd.DataFrame:
    dm = xgb.DMatrix(models["pe"].transform(feats[EF].astype(float)))
    return pd.DataFrame({"seg_id": feats["seg_id"].to_numpy(), "期望事故數": np.mean([b.predict(dm) for b in models["xgb_seg"]], axis=0)})


if __name__ == "__main__":
    models = load_models()
    nodes = predict_nodes(models, pd.read_csv(M / "路口特徵_113.csv"))
    segs = predict_segments(models, pd.read_csv(M / "路段特徵_113.csv"))
    print(nodes.head(3).to_string())

    # 和平台資料比對
    P = json.loads((ROOT / "ml/route/輸出_修正分組/platform_data.json").read_text(encoding="utf-8"))
    n = P["nodes"]
    idx = nodes.set_index("osmid")
    diff_mu, bad_lv, bad_ex, cnt = 0.0, 0, 0, 0
    for o, real, mu, lv in zip(n["osmid"], n["real"], n["mu"], n["lv"]):
        if not real or o not in idx.index:
            continue
        r = idx.loc[o]; cnt += 1
        diff_mu = max(diff_mu, abs(round(float(r["期望事故數"]), 2) - mu))
        bad_lv += int(r["三級提醒"]) != lv
        bad_ex += r["主要因素"] != P["explain"][str(o)]
    seg_ref = pd.read_csv(ROOT / "ml/route/輸出_修正分組/路段風險_113.csv")
    print(f"比對平台資料：路口 {cnt:,} 個；期望事故數最大差 {diff_mu:.3f}（平台四捨五入到 0.01）；三級提醒不一致 {bad_lv}；主要因素不一致 {bad_ex}")
    print("路段期望事故數最大差", float(np.abs(segs["期望事故數"].to_numpy() - seg_ref["XGB"].to_numpy()).max()))
