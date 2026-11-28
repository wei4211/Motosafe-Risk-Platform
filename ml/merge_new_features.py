"""把『路網位置特徵』與『鄰居事故特徵』合併進特徵表，輸出 6 張新表（原表不動）。

  單年標籤（基礎表 intersection_features_ml.csv）
    intersection_features_ml_net.csv        原特徵 + 路網位置
    intersection_features_ml_nbr.csv        原特徵 + 鄰居事故
    intersection_features_ml_net_nbr.csv    原特徵 + 兩者
  兩年標籤（基礎表 intersection_features_ml_2yr.csv）
    intersection_features_ml_2yr_net.csv / _2yr_nbr.csv / _2yr_net_nbr.csv

列的順序與基礎表完全相同；合併後會檢查列數不變、沒有缺值、基礎欄位的值完全沒被改動。
用法（專案根目錄）：  python ml/merge_new_features.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "ml" / "features"
NET = pd.read_csv(F / "network_features.csv")
BASES = {
    "intersection_features_ml": ("intersection_features_ml.csv", "neighbor_accident_features.csv"),
    "intersection_features_ml_2yr": ("intersection_features_ml_2yr.csv", "neighbor_accident_features_2yr.csv"),
}

for stem, (base_name, nbr_name) in BASES.items():
    base = pd.read_csv(F / base_name, encoding="utf-8-sig")
    nbr = pd.read_csv(F / nbr_name)
    variants = {
        "net": base.merge(NET, on="osmid", how="left", validate="m:1"),
        "nbr": base.merge(nbr, on=["osmid", "window"], how="left", validate="1:1"),
    }
    variants["net_nbr"] = variants["net"].merge(nbr, on=["osmid", "window"], how="left", validate="1:1")
    for tag, df in variants.items():
        assert len(df) == len(base), "列數改變"
        assert (df["osmid"].to_numpy() == base["osmid"].to_numpy()).all() and (df["window"].to_numpy() == base["window"].to_numpy()).all(), "列順序改變"
        assert df[base.columns].equals(base), "基礎欄位被改動"
        new_cols = [c for c in df.columns if c not in base.columns]
        assert not df[new_cols].isna().any().any(), "新欄位有缺值"
        out = F / f"{stem}_{tag}.csv"
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"{out.name}: {len(df):,} 列，新增 {len(new_cols)} 欄")
