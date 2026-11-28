"""把『經驗貝氏收縮特徵』合併進特徵表，輸出 4 張新表（原表與實驗6 的表都不動）。

  單年標籤： intersection_features_ml_eb.csv（原特徵+EB）、intersection_features_ml_net_eb.csv（原特徵+路網位置+EB）
  兩年標籤： intersection_features_ml_2yr_eb.csv、intersection_features_ml_2yr_net_eb.csv
列的順序與基礎表完全相同；會檢查列數不變、沒有缺值、基礎欄位的值完全沒被改動。
用法（專案根目錄）：  python ml/merge_eb_features.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "ml" / "features"
JOBS = {  # 輸出名 : (基礎表, EB特徵檔)
    "intersection_features_ml_eb.csv": ("intersection_features_ml.csv", "eb_features.csv"),
    "intersection_features_ml_net_eb.csv": ("intersection_features_ml_net.csv", "eb_features.csv"),
    "intersection_features_ml_2yr_eb.csv": ("intersection_features_ml_2yr.csv", "eb_features_2yr.csv"),
    "intersection_features_ml_2yr_net_eb.csv": ("intersection_features_ml_2yr_net.csv", "eb_features_2yr.csv"),
}
for out_name, (base_name, eb_name) in JOBS.items():
    base = pd.read_csv(F / base_name, encoding="utf-8-sig")
    eb = pd.read_csv(F / eb_name)
    df = base.merge(eb, on=["osmid", "window"], how="left", validate="1:1")
    assert len(df) == len(base)
    assert (df["osmid"].to_numpy() == base["osmid"].to_numpy()).all() and (df["window"].to_numpy() == base["window"].to_numpy()).all()
    assert df[base.columns].equals(base), "基礎欄位被改動"
    new_cols = [c for c in df.columns if c not in base.columns]
    assert not df[new_cols].isna().any().any()
    df.to_csv(F / out_name, index=False, encoding="utf-8-sig")
    print(f"{out_name}: {len(df):,} 列，新增 {len(new_cols)} 欄")
