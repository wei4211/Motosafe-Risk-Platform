"""實驗24 共用：載入修正分組資料（同 _teacher_common.load_data，只換事故檔與特徵資料夾，並拿掉「113 年資料不應改變」的檢查）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _teacher_common as T  # noqa: E402

ROOT = T.ROOT
DATA_DIR, FEAT_DIR = ROOT / "data/修正分組", ROOT / "ml/features/修正分組"


def load_fixed():
    acc = pd.read_csv(DATA_DIR / "accidents_with_intersection.csv", low_memory=False,
                      usecols=["發生年度", "accident_id", "nearest_osmid", "matched", "是否死亡事故"])
    acc = acc[acc["matched"] == True]  # noqa: E712
    T.STAT = acc.groupby(["發生年度", "nearest_osmid"]).agg(n=("accident_id", "nunique"), dead=("是否死亡事故", "sum"))
    df = T.load_training_table(FEAT_DIR / "intersection_features_ml_net_poi.csv").reset_index(drop=True)
    for _, g in df.groupby("window"):
        y = int(g["label_year"].iloc[0])
        st = T.year_stat(y, g["osmid"])
        df.loc[g.index, "risk_level"] = T.fixed_level(y, g["osmid"])
        df.loc[g.index, "hist_recent_risk_level"] = T.fixed_level(y - 1, g["osmid"])
        df.loc[g.index, "n_acc"] = st["n"].to_numpy()
        df.loc[g.index, "dead"] = (st["dead"].to_numpy() > 0).astype(int)
        df.loc[g.index, "n_prev"] = T.year_stat(y - 1, g["osmid"])["n"].to_numpy()
    df["risk_level"] = df["risk_level"].astype(int)
    feats = [c for c in T.FEATURE_COLUMNS if c in df.columns]
    assert len(feats) == 44
    return df, feats, [c for c in T.CONTINUOUS_FEATURE_COLUMNS if c in feats], [c for c in T.CATEGORICAL_FEATURE_COLUMNS if c in feats]
